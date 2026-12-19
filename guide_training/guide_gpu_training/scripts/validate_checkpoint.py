#!/usr/bin/env python3
"""Load a checkpoint and run a lightweight forward/decode integrity check.

This command deliberately performs no training. It is intended for cloud
handoff checks after a checkpoint is downloaded and before benchmark runs.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.engine.checkpoint import inference_model


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    ap.add_argument("--input-size", type=int, default=128,
                    help="Smoke-test side length. Use the training size for a full-shape check.")
    ap.add_argument("--batch-size", type=int, default=1)
    args = ap.parse_args()

    if args.input_size < 32 or args.input_size % 32:
        ap.error("--input-size must be at least 32 and divisible by 32")
    if args.batch_size < 1:
        ap.error("--batch-size must be positive")
    if args.device == "cuda" and not torch.cuda.is_available():
        ap.error("CUDA was requested but is unavailable")

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model, config = inference_model(args.checkpoint, device=args.device)
    rgb = torch.randn(args.batch_size, 3, args.input_size, args.input_size, device=args.device)
    thermal = torch.randn(args.batch_size, 1, args.input_size, args.input_size, device=args.device)
    with torch.inference_mode():
        output = model(rgb, thermal)

    required = ("cls", "box", "cent", "alphas", "ratio_r", "ratio_t")
    missing = [key for key in required if key not in output]
    if missing:
        raise RuntimeError(f"Checkpoint output is missing {missing}")

    for kind in ("cls", "box", "cent"):
        for tensor in output[kind]:
            if not torch.isfinite(tensor).all():
                raise RuntimeError(f"Non-finite values in {kind} output")
    for level, (alpha_r, alpha_t) in output["alphas"].items():
        if not torch.isfinite(alpha_r).all() or not torch.isfinite(alpha_t).all():
            raise RuntimeError(f"Non-finite modality weights at {level}")
        if not torch.allclose(alpha_r + alpha_t, torch.ones_like(alpha_r), atol=1e-5):
            raise RuntimeError(f"Modality weights do not sum to one at {level}")

    ratio_r = float(output["ratio_r"])
    ratio_t = float(output["ratio_t"])
    if not (0.0 <= ratio_r <= 100.0 and 0.0 <= ratio_t <= 100.0):
        raise RuntimeError(f"Invalid modality ratio {ratio_r}, {ratio_t}")
    if abs(ratio_r + ratio_t - 100.0) > 1e-4:
        raise RuntimeError("Modality ratios do not sum to 100")

    decoded = model.detection.decode(output["cls"], output["box"], output["cent"], model.detection.strides)
    detections = []
    for boxes, scores, labels in decoded:
        if not torch.isfinite(boxes).all() or not torch.isfinite(scores).all():
            raise RuntimeError("Non-finite decoded detections")
        detections.append(int(scores.numel()))

    provenance = checkpoint.get("provenance", config.get("provenance", {}))
    summary = {
        "checkpoint": os.path.abspath(args.checkpoint),
        "experiment": model.experiment,
        "device": args.device,
        "input_size": args.input_size,
        "batch_size": args.batch_size,
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "detection_counts": detections,
        "ratio_rgb": round(ratio_r, 4),
        "ratio_thermal": round(ratio_t, 4),
        "condition_head": bool(getattr(model, "enable_condition_head", False)),
        "segmentation_head": bool(getattr(model, "enable_seg_head", False)),
        "config_input_size": config.get("input_size"),
        "taxonomy_version": provenance.get("taxonomy_version"),
        "source_commit": provenance.get("source_commit"),
        "canonical_checkpoint": bool(config.get("canonical_checkpoint", False)),
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
