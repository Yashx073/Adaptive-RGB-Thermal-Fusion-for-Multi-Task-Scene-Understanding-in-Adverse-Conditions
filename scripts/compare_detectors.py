"""Train a Topic 1 comparison detector on paired FLIR and evaluate its best validation checkpoint."""
import argparse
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
from src.engine.checkpoint import save_checkpoint, load_checkpoint
from src.metrics.detection_metrics import evaluate_detections, precision_recall_f1
from src.models.comparison import ComparisonDetector, METHODS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", required=True, choices=METHODS)
    parser.add_argument("--flir-root", default="Teledyne FLIR ADAS Dataset")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--input-size", type=int, default=512)
    parser.add_argument("--max-batches", type=int)
    parser.add_argument("--output-dir", default="outputs/comparisons")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--resume")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.num_workers + 1,
           args.max_batches if args.max_batches is not None else 1) < 1:
        parser.error("Epochs, batch size and step limits must be positive")
    if args.num_workers < 0:
        parser.error("--num-workers must be nonnegative")
    if args.input_size % 32 or args.input_size < (160 if args.method == "rtdetr" else 64):
        parser.error("Use a multiple of 32, at least 160 for RT-DETR or 64 for YOLO")
    torch.manual_seed(args.seed)
    folder = Path(args.output_dir) / args.method
    ckpts = folder / "checkpoints"
    if (ckpts / "last.pt").exists() and not args.resume:
        parser.error("Run already exists. Use --resume or another output directory")
    loaders = {}
    for split in ("train", "val", "test"):
        base = FLIRDataset(args.flir_root, mode="paired", split=split)
        transform = TransformPipeline(args.input_size, split, base.thermal_mean, base.thermal_std, seed=args.seed)
        loaders[split], _ = make_dataloader(_Wrap(base, transform), args.batch_size,
                                            shuffle=split == "train", num_workers=args.num_workers,
                                            seed=args.seed)
        if not len(loaders[split]):
            raise ValueError(f"Empty {split} loader")
    model = ComparisonDetector(args.method).to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    start, best = 1, float("inf")
    if args.resume:
        if Path(args.resume).resolve().parent != ckpts.resolve() or not (ckpts / "best.pt").is_file():
            parser.error("Resume from last.pt in the output directory with its sibling best.pt")
        old = load_checkpoint(args.resume, model, optimizer, map_location=args.device)
        start, best = old["epoch"] + 1, old["best_metric"]
    for epoch in range(start, args.epochs + 1):
        model.train()
        for batch in islice(loaders["train"], args.max_batches):
            optimizer.zero_grad(set_to_none=True)
            loss = model.loss(batch, args.device)
            if not torch.isfinite(loss):
                raise ValueError("Non-finite training loss")
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            validation = [model.loss(b, args.device).item() for b in islice(loaders["val"], args.max_batches)]
        score = float(np.mean(validation))
        if not np.isfinite(score):
            raise ValueError("Non-finite validation loss")
        improved = score < best
        best = min(score, best)
        save_checkpoint(str(ckpts), model, optimizer, None, None, epoch, best, vars(args), args.seed, improved)
        print(f"Epoch {epoch}, validation loss {score:.4f}", flush=True)
    load_checkpoint(ckpts / "best.pt", model, map_location=args.device)
    model.eval()
    preds, targets = [], []
    with torch.no_grad():
        for batch in islice(loaders["test"], args.max_batches):
            preds.extend(model(batch["rgb"].to(args.device), batch["thermal"].to(args.device)))
            targets.extend(dict(boxes=b, labels=l) for b, l in zip(batch["boxes"], batch["labels"]))
    result = evaluate_detections(preds, targets, 15, np.linspace(.5, .95, 10))
    result.update(precision_recall_f1(preds, targets, 15), method=args.method, dataset="flir", split="test",
                  input_size=args.input_size, max_batches=args.max_batches, seed=args.seed)
    (folder / "flir_test_metrics.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
