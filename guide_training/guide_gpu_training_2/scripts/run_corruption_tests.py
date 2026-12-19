#!/usr/bin/env python3
"""scripts/run_corruption_tests.py — E7 controlled degradation sweeps.

Corruption is applied to raw PIL images before normalization, then the model
runs on normalized tensors. Logs mAP, ECE, predicted scene condition, and mean
RGB:Thermal ratio shift per severity. Sanity checks only; full metrics on Kaggle.
"""
from __future__ import annotations

import os, sys, copy
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import csv
import json

import numpy as np
import torch

from src.data.flir_dataset import FLIRDataset
from src.data.transforms import TransformPipeline
from src.data.corruptions import corrupt_sample, RGB_WEATHER_EFFECTS, SEVERITY_LEVELS
from src.data.dataloader import collate_fn
from src.engine.checkpoint import inference_model, write_result_provenance
from src.metrics.detection_metrics import copy_detection_target, evaluate_detections, detection_matches
from src.metrics.calibration_metrics import ece
from torch.utils.data import DataLoader


def _build_targets(batch):
    targets = []
    for b in range(batch["batch_size"]):
        targets.append({"boxes": batch["boxes"][b],
                        "labels": batch["labels"][b]})
    return targets


def main():
    ap = argparse.ArgumentParser(description="E7 corruption sweep")
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--exp", default=None, choices=["E1","E2","E3","E4","E5","E6"])
    ap.add_argument("--flir-root", default="./Teledyne FLIR ADAS Dataset")
    ap.add_argument("--input-size", type=int)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--num-workers", type=int, default=2)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--split", choices=("val", "test"), default="test")
    ap.add_argument("--max-samples", type=int, default=16)
    ap.add_argument("--output-dir", default="outputs/corruption")
    ap.add_argument("--full", action="store_true", help="Use every held-out pair")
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

    base_ds = FLIRDataset(args.flir_root, mode="paired", split=args.split, flir_fold=config.get("flir_fold"), paired_splits_csv=None,
                          input_size=args.input_size)

    tf = TransformPipeline(args.input_size, "val",
                           thermal_mean=tmean, thermal_std=tstd, seed=42,
                               align_flir=config.get("align_flir", False),
                               thermal_normalization=config.get("thermal_normalization", "legacy"))

    class _Wrap(torch.utils.data.Dataset):
        def __init__(self, base, tf, rgb_corr, th_corr, sev, seed):
            self.base = base; self.tf = tf
            self.rgb_corr = rgb_corr; self.th_corr = th_corr
            self.sev = sev; self.seed = seed
            self.split = getattr(base, "split", "test")
        def __len__(self):
            return len(self.base) if args.full else min(args.max_samples, len(self.base))
        def __getitem__(self, i):
            raw = dict(self.base.__getitem__(i))
            raw = corrupt_sample(raw,
                                 rgb_corruption=self.rgb_corr,
                                 th_corruption=self.th_corr,
                                 severity=self.sev, seed=self.seed)
            return self.tf(dict(raw))



    strides = model.detection.strides
    os.makedirs(args.output_dir, exist_ok=True)
    results = []

    if not len(base_ds):
        raise ValueError("Empty FLIR test split")
    settings = [("none", "none", "uncorrupted", "medium")]
    for sev in SEVERITY_LEVELS:
        for effect in RGB_WEATHER_EFFECTS:
            name = "low_light" if effect == "darkness" else effect
            settings.append((effect, "none", f"{name}_{sev}", sev))
        settings.append(("none", "contrast_compress", f"thermal_degraded_{sev}", sev))
        settings.append(("fog", "contrast_compress", f"both_degraded_{sev}", sev))

    for rgb_corr, th_corr, label, severity in settings:
        rc = None if rgb_corr == "none" else rgb_corr
        tc = None if th_corr == "none" else th_corr
        ds = _Wrap(base_ds, tf, rc, tc, severity, 7)
        loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False,
                            num_workers=args.num_workers, collate_fn=collate_fn)

        det_preds = []; det_gts = []
        ratios_r = []; ratios_t = []
        n = 0
        with torch.no_grad():
            for batch in loader:
                rgb = batch["rgb"].to(device)
                thermal = batch["thermal"].to(device)
                out = model(rgb, thermal)
                decoded = model.detection.decode(out["cls"], out["box"], out["cent"], strides)
                for b, det in enumerate(decoded):
                    det_preds.append({"boxes": det[0].cpu(), "scores": det[1].cpu(),
                                      "labels": det[2].cpu()})
                    det_gts.append(copy_detection_target(batch["boxes"][b], batch["labels"][b]))
                ratios_r.extend(out["sample_ratio_r"].tolist())
                ratios_t.extend(out["sample_ratio_t"].tolist())
                n += batch["batch_size"]

        metrics = evaluate_detections(det_preds, det_gts, num_classes=15,
                                      iou_thresholds=[0.5])
        map05 = metrics.get("map@0.5", 0.0)
        mean_ratio_r = float(np.mean(ratios_r)) if ratios_r else 0.0
        mean_ratio_t = float(np.mean(ratios_t)) if ratios_t else 0.0

        if not results:
            clean_rgb = mean_ratio_r
        matches, _ = detection_matches(det_preds, det_gts, range(15))
        pairs = [pair for records in matches.values() for pair in records]
        calibration = None
        if pairs:
            scores, hits = map(np.asarray, zip(*pairs))
            calibration = ece(scores, np.ones(len(scores)), hits)
        results.append({
            "split": args.split, "simulated": bool(rc or tc), "detection_ece": calibration,
            "setting": label, "rgb_corruption": rgb_corr, "th_corruption": th_corr,
            "map@0.5": round(map05, 4) if map05 is not None else None,
            "mean_ratio_rgb": round(mean_ratio_r, 2),
            "mean_ratio_thermal": round(mean_ratio_t, 2),
            "ratio_shift_rgb": round(mean_ratio_r - clean_rgb, 2),
            "samples": n,
            "checkpoint": args.checkpoint,
            "source_commit": config.get("provenance", {}).get("source_commit"),
            "taxonomy_version": config.get("provenance", {}).get("taxonomy_version"),
        })
        print(f"[E7] {label:22s} map@0.5={map05} "
              f"ratio RGB={mean_ratio_r:.1f}% Thermal={mean_ratio_t:.1f}% samples={n}")

    csv_path = os.path.join(args.output_dir, "corruption_sweep.csv")
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        w.writeheader(); w.writerows(results)
    write_result_provenance(args.output_dir, config)
    print(f"[E7] results written to {csv_path}")
    print("[E7] DONE (sanity sweep; full metrics reserved for Kaggle)")


if __name__ == "__main__":
    main()
