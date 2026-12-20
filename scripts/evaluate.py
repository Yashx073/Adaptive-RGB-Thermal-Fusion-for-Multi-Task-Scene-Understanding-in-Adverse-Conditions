#!/usr/bin/env python3
"""scripts/evaluate.py — evaluate any checkpoint on FLIR / M3FD / LLVIP / KAIST.

Reports metrics separately per dataset with explicit class mapping (never
presenting cross-dataset numbers as directly comparable).
"""
from __future__ import annotations

import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
from pathlib import Path
import yaml
import json

import numpy as np
import torch

from scripts.train import _Wrap
from src.engine.checkpoint import inference_model, result_provenance
from src.data.class_mapping import class_coverage
from src.metrics.detection_metrics import coverage_metrics
from collections import Counter
from src.losses.multitask_loss import MultiTaskLoss
from src.metrics.detection_metrics import (copy_detection_target, detection_matches,
                                           evaluate_detections, precision_recall_f1)
from src.metrics.calibration_metrics import ece, reliability_diagram
from src.data.dataloader import collate_fn
from src.data.transforms import TransformPipeline
from src.data.supervision import AnnotatedPairs, WEATHER, SIMULATED
from src.data.fmb_dataset import FMBPairs
from src.metrics.scene_metrics import segmentation_confusion, segmentation_scores, scene_condition_metrics


def _dataset_adapter(name, root, split, input_size, manifest_out=None, max_samples=None, flir_fold=None):
    if name == "fmb":
        return FMBPairs(root, split)
    if name == "flir":
        from src.data.flir_dataset import FLIRDataset
        return FLIRDataset(root, mode="paired", split=split, input_size=input_size,
                           paired_splits_csv=None, flir_fold=flir_fold)
    if name == "m3fd":
        from src.data.m3fd_dataset import M3FDDataset
        return M3FDDataset(root, split=split, input_size=input_size,
                           build_manifest=manifest_out is not None, manifest_out=manifest_out or "data/m3fd_manifest.csv")
    if name == "llvip":
        from src.data.llvip_dataset import LLVIPDataset
        return LLVIPDataset(root, split=split, input_size=input_size,
                            build_manifest=manifest_out is not None, manifest_out=manifest_out or "data/llvip_manifest.csv")
    if name == "kaist":
        from src.data.kaist_dataset import KAISTDataset
        return KAISTDataset(root, split=split, input_size=input_size,
                            build_manifest=manifest_out is not None, manifest_out=manifest_out or "data/kaist_manifest.csv", max_samples=max_samples,
                            partition_train=split in ("train", "val"))
    raise ValueError(f"unknown dataset {name}")


def main():
    ap = argparse.ArgumentParser(description="Evaluate a checkpoint")
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--exp", default=None, choices=["E1","E2","E3","E4","E5","E6"])
    ap.add_argument("--dataset", required=True, choices=["flir","m3fd","llvip","kaist","fmb"])
    ap.add_argument("--profile-inference", action="store_true", help="Warmed batch-one pipeline timing")
    ap.add_argument("--fmb-root", default="outputs/FMB")
    ap.add_argument("--confidence", type=float, default=.05, help="Precision/recall operating point")
    ap.add_argument("--nms-iou", type=float, default=.5)
    ap.add_argument("--sweep-confidence", action="store_true", help="Validation-only sweep in 0.05 steps")
    ap.add_argument("--align-flir", action=argparse.BooleanOptionalAction, default=None)
    ap.add_argument("--simulate-weather", action="store_true", help="Evaluate simulated conditions separately")
    ap.add_argument("--failure-cases", type=int, default=0, help="Save example mismatches from the evaluated split")
    ap.add_argument("--annotations", help="Audited masks and/or weather labels for this dataset")
    ap.add_argument("--split", default="test")
    ap.add_argument("--paths-config", default="configs/dataset.yaml")
    ap.add_argument("--profile", choices=("local", "kaggle"), default="local")
    for dataset in ("flir", "m3fd", "llvip", "kaist"):
        ap.add_argument(f"--{dataset}-root")
    ap.add_argument("--input-size", type=int)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--num-workers", type=int, default=2)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--output-dir", default="outputs/eval")
    ap.add_argument("--max-batches", type=int, default=None)
    args = ap.parse_args()
    if not .05 <= args.confidence <= 1 or not 0 < args.nms_iou <= 1:
        ap.error("Use confidence in [0.05, 1] and NMS IoU in (0, 1]")
    if args.sweep_confidence and (args.split != "val" or args.dataset == "fmb"):
        ap.error("Choose a detection validation split to sweep confidence")
    if args.num_workers < 0:
        ap.error("--num-workers must be nonnegative")

    device = "cuda" if (args.device == "cuda" and torch.cuda.is_available()) else "cpu"
    roots = yaml.safe_load(Path(args.paths_config).read_text())[args.profile]
    roots[args.dataset] = getattr(args, args.dataset + "_root") or roots[args.dataset]
    model, config = inference_model(args.checkpoint, args.exp, device)
    if args.align_flir is None:
        args.align_flir = config.get("align_flir", False)
    if args.dataset == "fmb" and config.get("segmentation_supervision") != "fmb":
        ap.error("FMB evaluation requires a native FMB segmentation head")
    if args.simulate_weather and config.get("condition_supervision") != "simulated_weather":
        ap.error("Use a simulated-weather checkpoint for the simulation benchmark")
    args.input_size = args.input_size or config.get("input_size", 512)
    os.makedirs(args.output_dir, exist_ok=True)
    ds = _dataset_adapter(args.dataset, roots[args.dataset], args.split,
                          args.input_size, flir_fold=config.get("flir_fold"), max_samples=args.max_batches * args.batch_size if args.max_batches else None)

    if not len(ds):
        raise ValueError(f"Empty {args.dataset} {args.split} split under {roots[args.dataset]}")
    classes = list(getattr(ds, "annotated_classes", range(15)))
    sources = (config.get("class_coverage") or {}).get("train", {})
    training_counts = None
    if sources:
        training_counts = Counter()
        for counts in sources.values():
            training_counts.update(counts)
    coverage_origin = "checkpoint"
    if (training_counts is None and args.dataset == "flir" and config.get("dataset") == "flir"
            and (config.get("exp") in ("E3", "E4", "E5", "E6") or config.get("paired_baselines"))):
        training = _dataset_adapter("flir", roots["flir"], "train", args.input_size,
                                    flir_fold=config.get("flir_fold"))
        training_counts = class_coverage(training.samples)["flir"]
        coverage_origin = "reconstructed_from_current_training_split"

    masks = config.get("segmentation_supervision") == "indexed_masks"
    audited_weather = config.get("condition_supervision") == "audited"
    if args.annotations:
        if args.dataset == "fmb":
            ap.error("FMB already contains its own semantic labels")
        if not (masks or audited_weather):
            ap.error("Checkpoint has no supervised semantic or weather head")
        ds = AnnotatedPairs(ds, args.annotations, masks=masks, weather=audited_weather, labelled_only=False)
    # apply eval transforms (mirrors train.py)
    with open("data/thermal_stats.json") as f:
        stats = json.load(f)
    tf_eval = TransformPipeline(args.input_size, "val", align_flir=args.align_flir,
                                thermal_mean=stats["mean"],
                                thermal_std=stats["std"], seed=42,
                                thermal_normalization=config.get("thermal_normalization", "legacy"))

    ds = _Wrap(ds, tf_eval, simulate_weather=args.simulate_weather)

    from torch.utils.data import DataLoader
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.num_workers, collate_fn=collate_fn)

    criterion = MultiTaskLoss(num_classes=15, dense_detection=config.get("dense_detection", False),
                              p2=config.get("p2", False), box_loss=config.get("box_loss", "iou"))
    det_preds = []; det_gts = []
    confusion = None
    weather_logits, weather_labels, visibility_errors = [], [], []
    weather_ratios = {}
    total_loss = 0.0; n = 0
    strides = model.detection.strides
    with torch.no_grad():
        for i, batch in enumerate(loader):
            if args.max_batches and i >= args.max_batches:
                break
            rgb = batch["rgb"].to(device)
            thermal = batch["thermal"].to(device)
            out = model(rgb, thermal)
            if batch.get("mask") is not None:
                counts = segmentation_confusion(out["seg"], batch["mask"])
                confusion = counts if confusion is None else confusion + counts
            for idx, meta in enumerate(batch["meta"]):
                if args.simulate_weather:
                    weather_logits.append(out["cond_logits"][idx].cpu())
                    weather_labels.append(SIMULATED.index(meta["scene_condition"]))
                elif meta.get("weather"):
                    weather_ratios.setdefault(meta["weather"], []).append(out["sample_ratio_r"][idx].item())
                    weather_logits.append(out["cond_logits"][idx].cpu())
                    weather_labels.append(WEATHER.index(meta["weather"]))
                    visibility_errors.append(abs(out["visibility"][idx].item() - meta["visibility"]))
            if args.dataset == "fmb":
                continue
            targets = []
            for b in range(batch["batch_size"]):
                targets.append({"boxes": batch["boxes"][b].to(device),
                                "labels": batch["labels"][b].to(device), "annotated_classes": classes})
            loss_dict = criterion(out, targets)
            total_loss += float(loss_dict["loss"].detach()); n += 1
            decoded = model.detection.decode(out["cls"], out["box"], out["cent"], strides, nms_thr=args.nms_iou)
            for b, det in enumerate(decoded):
                det_preds.append({"boxes": det[0].cpu(),
                                  "scores": det[1].cpu(),
                                  "labels": det[2].cpu()})
                det_gts.append(copy_detection_target(batch["boxes"][b], batch["labels"][b]))
    metrics = evaluate_detections(det_preds, det_gts, 15, np.linspace(.5, .95, 10), class_ids=classes)
    prf = precision_recall_f1(det_preds, det_gts, 15, class_ids=classes, score_threshold=args.confidence)
    result = {"dataset": args.dataset, "split": args.split, "checkpoint": args.checkpoint,
              "exp": model.experiment, "input_size": args.input_size, "evaluated_classes": classes,
              "thermal_normalization": tf_eval.thermal_normalization,
              "num_images": len(ds) if not args.max_batches else min(len(ds), args.max_batches * args.batch_size),
              "simulation": args.simulate_weather, "align_flir": args.align_flir and args.dataset == "flir"}
    if args.dataset != "fmb":
        result.update(metrics, **prf, mean_loss=total_loss / n, confidence=args.confidence,
                      ap_score_floor=.05, nms_iou=args.nms_iou)
        result["training_class_counts"] = training_counts
        result["coverage_origin"] = coverage_origin if training_counts is not None else "unavailable"
        if training_counts is not None:
            result["coverage_metrics"] = coverage_metrics(
                det_preds, det_gts, training_counts, classes, args.confidence)
    if args.sweep_confidence:
        result["validation_operating_points"] = [
            dict(threshold=t / 20, **precision_recall_f1(det_preds, det_gts, 15,
                 class_ids=classes, score_threshold=t / 20)) for t in range(1, 20)]
    result["provenance"] = result_provenance(config)
    if confusion is not None:
        result["segmentation"] = segmentation_scores(confusion)
    if weather_logits and args.simulate_weather:
        simulated = scene_condition_metrics(torch.stack(weather_logits), torch.tensor(weather_labels))
        result["simulated_weather"] = {"count": len(weather_labels), "classes": SIMULATED,
                                       "accuracy": simulated["accuracy"], "macro_f1": simulated["macro_f1"],
                                       "confusion_matrix": simulated["confusion_matrix"].tolist()}
    elif weather_logits:
        weather = scene_condition_metrics(torch.stack(weather_logits), torch.tensor(weather_labels))
        result["weather"] = {"accuracy": weather["accuracy"], "macro_f1": weather["macro_f1"],
                             "visibility_mae": float(np.mean(visibility_errors)), "count": len(weather_labels),
                             "fusion_by_label": {
                                 name: {"images": len(values), "mean_rgb_percent": float(np.mean(values)),
                                        "mean_thermal_percent": 100 - float(np.mean(values)),
                                        "rgb_std_points": float(np.std(values))}
                                 for name, values in weather_ratios.items()}}
    if args.profile_inference:
        from src.metrics.efficiency_metrics import profile_pipeline
        del rgb, thermal, batch, out
        if args.dataset != "fmb":
            del targets, loss_dict, decoded
        result["efficiency"] = profile_pipeline(model, ds, device, args.confidence, args.nms_iou)
    if args.failure_cases > 0 and args.dataset != "fmb":
        from itertools import islice
        from src.utils.explainability import collect_failure_cases
        result["failure_examples"] = collect_failure_cases(model, islice(loader, args.max_batches), device,
                                                           max_cases=args.failure_cases, score_thr=args.confidence,
                                                           nms_thr=args.nms_iou)
    records, _ = detection_matches(det_preds, det_gts, classes, score_threshold=args.confidence)
    pairs = [pair for values in records.values() for pair in values]
    result["ece"] = None
    if pairs:
        scores, correct = map(np.asarray, zip(*pairs))
        predicted = np.ones(len(scores), dtype=int)
        result["ece"] = ece(scores, predicted, correct)
        reliability_diagram(scores, predicted, correct, os.path.join(args.output_dir, "reliability.png"))
    with open(os.path.join(args.output_dir, f"{args.dataset}_{args.split}_metrics.json"),
              "w") as f:
        json.dump(result, f, indent=2)
    with open(os.path.join(args.output_dir, "provenance.json"), "w") as f:
        json.dump(result["provenance"], f, indent=2)
    print(json.dumps({k: v for k, v in result.items() if k != "per_class_ap"},
                     indent=2))


if __name__ == "__main__":
    main()
