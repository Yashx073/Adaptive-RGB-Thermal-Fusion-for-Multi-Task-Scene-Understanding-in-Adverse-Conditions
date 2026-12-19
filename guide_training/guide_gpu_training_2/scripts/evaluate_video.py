#!/usr/bin/env python3
"""scripts/evaluate_video.py — E10 sequential paired video inference.

Runs sequential paired inference over FLIR video_rgb_test + video_thermal_test
via rgb_to_thermal_vid_map.json, outputting a per-frame RGB:thermal ratio timeline and timing statistics. Sanity run (--max-frames) locally;
full video on Kaggle.
"""
from __future__ import annotations

import os, sys, csv, json, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import torch
import numpy as np

from src.data.flir_dataset import FLIRDataset
from src.data.transforms import TransformPipeline
from src.data.dataloader import collate_fn
from src.engine.checkpoint import inference_model, write_result_provenance
from src.data.corruptions import CONDITIONS
from torch.utils.data import DataLoader


def main():
    ap = argparse.ArgumentParser(description="E10 paired video inference")
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--flir-root", default="./Teledyne FLIR ADAS Dataset")
    ap.add_argument("--pairing-map", default="./rgb_to_thermal_vid_map.json")
    ap.add_argument("--input-size", type=int)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--num-workers", type=int, default=2)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--max-frames", type=int, default=16,
                    help="max frames to process (sanity)")
    ap.add_argument("--output-dir", default="outputs/video")
    ap.add_argument("--full", action="store_true", help="Evaluate all available frames")
    args = ap.parse_args()
    if args.num_workers < 0:
        ap.error("--num-workers must be nonnegative")

    device = "cuda" if (args.device == "cuda" and torch.cuda.is_available()) else "cpu"
    model, config = inference_model(args.checkpoint, getattr(args, "exp", None), device)
    args.input_size = args.input_size or config.get("input_size", 512)
    if not args.checkpoint:
        print("Sanity run using randomly initialized weights")

    with open("data/thermal_stats.json") as f:
        stats = json.load(f)
    tmean, tstd = stats["mean"], stats["std"]

    ds = FLIRDataset(args.flir_root, pairing_map_path=args.pairing_map,
                     mode="paired", split="test", paired_splits_csv=None, input_size=args.input_size)
    if not len(ds) or args.max_frames <= 0:
        raise ValueError("No video frames selected")
    tf = TransformPipeline(args.input_size, "val",
                           thermal_mean=tmean, thermal_std=tstd, seed=42,
                               align_flir=config.get("align_flir", False),
                               thermal_normalization=config.get("thermal_normalization", "legacy"))

    class _Wrap(torch.utils.data.Dataset):
        def __init__(self, base, tf):
            self.base = base; self.tf = tf
            self.split = getattr(base, "split", "test")
        def __len__(self):
            return len(self.base) if args.full else min(args.max_frames, len(self.base))
        def __getitem__(self, i):
            return self.tf(dict(self.base.__getitem__(i)))

    ds = _Wrap(ds, tf)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.num_workers, collate_fn=collate_fn)



    os.makedirs(args.output_dir, exist_ok=True)
    from src.data.supervision import WEATHER, SIMULATED
    vocab = {"synthetic": CONDITIONS, "audited": WEATHER, "simulated_weather": SIMULATED}.get(config.get("condition_supervision"))
    timeline = []
    t0 = time.time(); n_frames = 0
    with torch.no_grad():
        for batch in loader:
            rgb = batch["rgb"].to(device)
            thermal = batch["thermal"].to(device)
            if device == "cuda":
                torch.cuda.synchronize()
            ts = time.perf_counter()
            out = model(rgb, thermal)
            if device == "cuda":
                torch.cuda.synchronize()
            dt = time.perf_counter() - ts
            for b in range(batch["batch_size"]):
                sample_id = batch["meta"][b]["sample_id"]
                timeline.append({
                    "sample_id": sample_id,
                    "ratio_rgb": float(out["sample_ratio_r"][b]),
                    "ratio_thermal": float(out["sample_ratio_t"][b]),
                    "condition": vocab[out["cond_logits"][b].argmax().item()] if vocab else None,
                    "inference_ms": float(dt * 1000.0 / batch["batch_size"]),
                })
                n_frames += 1
                if not args.full and n_frames >= args.max_frames:
                    break
            if not args.full and n_frames >= args.max_frames:
                break
    elapsed = time.time() - t0
    fps = n_frames / elapsed if elapsed > 0 else 0.0

    # write timeline CSV
    csv_path = os.path.join(args.output_dir, "ratio_timeline.csv")
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["sample_id","ratio_rgb","ratio_thermal",
                                          "condition","inference_ms"])
        w.writeheader(); w.writerows(timeline)
    # summary
    summary = {
        "frames": n_frames, "elapsed_s": round(elapsed, 3), "fps": round(fps, 2),
        "mean_ratio_rgb": round(float(np.mean([t["ratio_rgb"] for t in timeline])), 2) if timeline else 0,
        "mean_ratio_thermal": round(float(np.mean([t["ratio_thermal"] for t in timeline])), 2) if timeline else 0,
        "checkpoint": args.checkpoint,
        "source_commit": config.get("provenance", {}).get("source_commit"),
        "taxonomy_version": config.get("provenance", {}).get("taxonomy_version"),
    }
    with open(os.path.join(args.output_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    write_result_provenance(args.output_dir, config)
    print(json.dumps(summary, indent=2))
    print(f"[E10] timeline written to {csv_path}")
    print("[E10] DONE")




if __name__ == "__main__":
    main()
