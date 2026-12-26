"""Train a Topic 1 comparison detector on paired FLIR and evaluate its best validation checkpoint."""
import argparse
import csv
from itertools import islice
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
from scripts.train import _Wrap
from src.data.dataloader import make_dataloader
from src.data.flir_dataset import FLIRDataset
from src.data.transforms import TransformPipeline
from src.engine.checkpoint import (save_checkpoint, load_checkpoint, _source_commit,
                                   write_result_provenance)
from src.data.class_mapping import class_coverage, taxonomy_version
from src.metrics.detection_metrics import copy_detection_target, evaluate_detections, precision_recall_f1


METHODS = ("yolo-rgb", "yolo-thermal", "yolo-early", "yolo-mid", "yolo-late", "rtdetr")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", required=True, choices=METHODS)
    parser.add_argument("--yolo11s-weights", help="Official local yolo11s.pt for COCO initialization")
    parser.add_argument("--flir-root", default="Teledyne FLIR ADAS Dataset")
    parser.add_argument("--flir-fold", type=int, choices=(0, 1, 2),
                        help="Development video fold (validation only)")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--input-size", type=int, default=512)
    parser.add_argument("--max-batches", type=int)
    parser.add_argument("--output-dir", default="outputs/comparisons")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--resume")
    parser.add_argument("--seed", type=int, default=42)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--validation-only", action="store_true")
    action.add_argument("--test-only", action="store_true",
                        help="Score an existing validation winner without further training")
    args = parser.parse_args()
    from src.models.comparison import ComparisonDetector, YOLO11S_SHA256

    if args.method == "rtdetr" and args.yolo11s_weights:
        parser.error("--yolo11s-weights requires a YOLO method")
    if min(args.epochs, args.batch_size, args.num_workers + 1,
           args.max_batches if args.max_batches is not None else 1) < 1:
        parser.error("Epochs, batch size and step limits must be positive")
    if args.num_workers < 0:
        parser.error("--num-workers must be nonnegative")
    if args.input_size % 32 or args.input_size < (160 if args.method == "rtdetr" else 64):
        parser.error("Use a multiple of 32, at least 160 for RT-DETR or 64 for YOLO")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    import random
    random.seed(args.seed)
    folder = Path(args.output_dir) / args.method
    ckpts = folder / "checkpoints"
    if args.test_only and (args.resume or not (ckpts / "best.pt").is_file()):
        parser.error("--test-only requires the completed training folder with best.pt")
    if (ckpts / "last.pt").exists() and not args.resume and not args.test_only:
        parser.error("Run already exists. Use --resume or another output directory")
    if args.resume and (Path(args.resume).resolve().parent != ckpts.resolve() or not (ckpts / "best.pt").is_file()):
        parser.error("Resume from last.pt in the output directory with its sibling best.pt")

    # Reconstruct the trained model without needing the original COCO file.
    weights = args.yolo11s_weights
    yolo11s = bool(weights)
    if args.resume or args.test_only:
        saved = torch.load(args.resume or ckpts / "best.pt", map_location="cpu",
                           weights_only=True, mmap=True)["config"]
        yolo11s = saved.get("backbone") == "yolo11s"
        if weights and not yolo11s:
            parser.error("The selected checkpoint was trained with a different architecture")
        weights = None
        if args.flir_fold is None:
            args.flir_fold = saved.get("flir_fold")
        for field in ("method", "seed", "input_size", "max_batches", "flir_fold"):
            if getattr(args, field) != saved.get(field):
                parser.error(f"Use the selected checkpoint's {field} setting")
    if args.flir_fold is not None and args.test_only:
        parser.error("Development folds are for validation only")
    if (args.flir_fold is not None or yolo11s) and not args.test_only:
        args.validation_only = True

    # YOLO probes its detection strides with a forward pass inside __init__.
    # A later .to(cuda) leaves that convolution on the container's CPU BLAS.
    init_device = args.device if args.method.startswith("yolo-") else "cpu"
    with torch.device(init_device):
        model = ComparisonDetector(args.method, yolo11s=yolo11s, weights=weights)
    model = model.to(args.device)
    print(f"Detector: {model.backbone}, method: {args.method}, FLIR classes: 15", flush=True)
    loaders = {}
    report_split = "val" if args.validation_only else "test"
    splits = ["train", "val"] if args.validation_only else ["train", "val", "test"]
    for split in (["test"] if args.test_only else splits):
        base = FLIRDataset(args.flir_root, mode="paired", split=split, paired_splits_csv=None,
                           flir_fold=args.flir_fold)
        transform = TransformPipeline(args.input_size, split, base.thermal_mean, base.thermal_std, seed=args.seed)
        loaders[split], _ = make_dataloader(_Wrap(base, transform), args.batch_size,
                                            shuffle=split == "train", num_workers=args.num_workers,
                                            seed=args.seed)
        if not len(loaders[split]):
            raise ValueError(f"Empty {split} loader")
        print(f"{split} paired samples: {len(base)}", flush=True)
    run_config = vars(args).copy()
    run_config.pop("yolo11s_weights")
    run_config.update(
        dataset="flir", backbone=model.backbone,
        backbone_weights=f"yolo11s.pt sha256:{YOLO11S_SHA256}" if yolo11s else "random",
        class_coverage={split: class_coverage(loader.dataset.base.samples) for split, loader in loaders.items()},
        split_counts={"flir": {split: len(loaders[split].dataset.base)
                                for split in loaders}},
        split_definitions={
            "flir": "sequence-aware split of the authoritative RGB-to-thermal video pairing map",
            "flir_videos": loaders[report_split].dataset.base.video_splits,
        },
        thermal_normalization="by_bit_depth",
        detector_input="unit_range_rgb_and_thermal_2std" if yolo11s else "standardized",
        selection_metric="loss",
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    start, best = 1, float("inf")
    if args.resume:
        old = load_checkpoint(args.resume, model, optimizer, map_location=args.device)
        start, best = old["epoch"] + 1, old["best_metric"]
    if args.test_only:
        start = args.epochs + 1
    else:
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "config.json").write_text(json.dumps(run_config, indent=2))
    for epoch in range(start, args.epochs + 1):
        loaders["train"].dataset.set_epoch(epoch, args.seed)
        loaders["train"].sampler.generator.manual_seed(args.seed + epoch - 1)
        total, steps = 0., 0
        model.train()
        for batch in islice(loaders["train"], args.max_batches):
            optimizer.zero_grad(set_to_none=True)
            loss = model.loss(batch, args.device)
            if not torch.isfinite(loss):
                raise ValueError("Non-finite training loss")
            loss.backward()
            optimizer.step()
            total += loss.item()
            steps += 1
        model.eval()
        with torch.no_grad():
            validation = [model.loss(b, args.device).item() for b in islice(loaders["val"], args.max_batches)]
        score = float(np.mean(validation))
        if not np.isfinite(score):
            raise ValueError("Non-finite validation loss")
        improved = score < best
        best = min(score, best)
        save_checkpoint(str(ckpts), model, optimizer, None, None, epoch, best,
                        run_config, args.seed, improved)
        with (folder / "train.csv").open("a", newline="") as history:
            writer = csv.writer(history)
            if not history.tell():
                writer.writerow(("epoch", "train_loss", "val_loss", "best_loss"))
            writer.writerow((epoch, total / steps, score, best))
        print(f"Epoch {epoch}, validation loss {score:.4f}", flush=True)
    checkpoint = load_checkpoint(ckpts / "best.pt", model, map_location=args.device)
    run_config["provenance"] = checkpoint.get("provenance")
    model.eval()
    preds, targets = [], []
    with torch.no_grad():
        for batch in islice(loaders[report_split], args.max_batches):
            preds.extend(model(batch["rgb"].to(args.device), batch["thermal"].to(args.device)))
            targets.extend(copy_detection_target(boxes, labels)
                           for boxes, labels in zip(batch["boxes"], batch["labels"]))
    result = evaluate_detections(preds, targets, 15, np.linspace(.5, .95, 10))
    result.update(precision_recall_f1(preds, targets, 15), method=args.method, dataset="flir", split=report_split,
                  backbone=model.backbone, flir_fold=args.flir_fold, input_size=args.input_size,
                  max_batches=args.max_batches, seed=args.seed,
                  source_commit=_source_commit(), taxonomy_version=taxonomy_version(),
                  provenance=checkpoint.get("provenance", {}))
    (folder / f"flir_{report_split}_metrics.json").write_text(json.dumps(result, indent=2))
    write_result_provenance(folder, run_config)
    print(f"Completed {report_split} on {len(targets)} pairs: {folder}/flir_{report_split}_metrics.json")


if __name__ == "__main__":
    main()
