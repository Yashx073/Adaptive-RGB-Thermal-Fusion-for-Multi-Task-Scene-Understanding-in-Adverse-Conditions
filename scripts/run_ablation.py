#!/usr/bin/env python3
"""scripts/run_ablation.py — E1-E6 ablation + cross-attention/quality/condition-head ablations.

Runs each experiment for a small number of batches (local sanity, NOT full
multi-epoch training) and aggregates a comparison table into
outputs/tables/comparison_table.csv and Markdown. Full benchmark metrics
reserved for Kaggle.
"""
from __future__ import annotations

import os, sys, json, csv
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import torch

from src.data.flir_dataset import FLIRDataset
from src.data.transforms import TransformPipeline
from src.data.dataloader import make_dataloader
from src.data.corruptions import CONDITIONS
from scripts.train import _Wrap
from src.models.adaptive_rgbt_model import build_model
from src.losses.multitask_loss import MultiTaskLoss


def run_exp(exp, flir_root, input_size, batch_size, max_batches, device,
            use_cross_attention=True, use_residual=True, enable_condition_head=False,
            synthetic_conditions=False, enable_seg_head=False, fixed_ratio=0.5):
    with open("data/thermal_stats.json") as f:
        stats = json.load(f)
    tmean, tstd = stats["mean"], stats["std"]
    mode = "paired" if exp in ("E3","E4","E5","E6") else ("rgb_only" if exp=="E1" else "thermal_only")
    train_ds = FLIRDataset(flir_root, mode=mode, split="train", input_size=input_size)
    val_ds = FLIRDataset(flir_root, mode=mode, split="val", input_size=input_size)
    tf_train = TransformPipeline(input_size, "train", thermal_mean=tmean, thermal_std=tstd, seed=42)
    tf_val = TransformPipeline(input_size, "val", thermal_mean=tmean, thermal_std=tstd, seed=42)
    train_loader, _ = make_dataloader(_Wrap(train_ds, tf_train, synthetic_conditions), batch_size=batch_size,
                                      shuffle=True, num_workers=0, distributed=False, seed=42)
    val_loader, _ = make_dataloader(_Wrap(val_ds, tf_val, synthetic_conditions), batch_size=batch_size,
                                    shuffle=False, num_workers=0, distributed=False, seed=42)
    model = build_model(exp, num_classes=15, fpn_channels=64, backbone="resnet18",
                        pretrained=False, use_cross_attention=use_cross_attention,
                        use_residual=use_residual, fixed_ratio=fixed_ratio,
                        enable_condition_head=enable_condition_head,
                        enable_seg_head=enable_seg_head).to(device)
    criterion = MultiTaskLoss(num_classes=15, lambda_cond=1.0, lambda_gate=0.1)
    def batch_loss(outputs, targets, batch):
        labels = None
        if enable_condition_head:
            labels = torch.tensor([CONDITIONS.index(m["scene_condition"]) for m in batch["meta"]], device=device)
        return criterion(outputs, targets, cond_targets=labels)

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    model.train()
    total_loss = 0.0; n = 0
    last_ratio = (50.0, 50.0)
    for i, batch in enumerate(train_loader):
        if i >= max_batches:
            break
        batch = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()}
        targets = []
        for b in range(batch["batch_size"]):
            targets.append({"boxes": batch["boxes"][b].to(device),
                            "labels": batch["labels"][b].to(device)})
        optimizer.zero_grad(set_to_none=True)
        out = model(batch.get("rgb"), batch.get("thermal"))
        loss_dict = batch_loss(out, targets, batch)
        loss = loss_dict["loss"]
        loss.backward()
        optimizer.step()
        total_loss += float(loss.detach()); n += 1
        last_ratio = (float(out["ratio_r"]), float(out["ratio_t"]))
    # validation
    model.eval()
    val_loss = 0.0; vn = 0
    with torch.no_grad():
        for batch in val_loader:
            if vn >= max(1, max_batches // 2):
                break
            batch = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()}
            targets = []
            for b in range(batch["batch_size"]):
                targets.append({"boxes": batch["boxes"][b].to(device),
                                "labels": batch["labels"][b].to(device)})
            out = model(batch.get("rgb"), batch.get("thermal"))
            loss_dict = batch_loss(out, targets, batch)
            val_loss += float(loss_dict["loss"].detach()); vn += 1
    return {
        "exp": exp, "mode": mode,
        "train_loss": round(total_loss / max(n,1), 4),
        "val_loss": round(val_loss / max(vn,1), 4),
        "ratio_rgb": round(last_ratio[0], 2),
        "ratio_thermal": round(last_ratio[1], 2),
        "batches": n,
    }


def main():
    ap = argparse.ArgumentParser(description="Run E1-E6 ablations (sanity)")
    ap.add_argument("--flir-root", default="./Teledyne FLIR ADAS Dataset")
    ap.add_argument("--input-size", type=int, default=512)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--max-batches", type=int, default=1)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--output-dir", default="outputs/tables")
    args = ap.parse_args()
    device = "cuda" if (args.device == "cuda" and torch.cuda.is_available()) else "cpu"

    VALID_EXPS = ("E1","E2","E3","E4","E5","E6")
    runs = [
        ("E1", dict(use_cross_attention=True, use_residual=True, enable_condition_head=False)),
        ("E2", dict(use_cross_attention=True, use_residual=True, enable_condition_head=False)),
        ("E3", dict()),
        ("E4", dict(fixed_ratio=0.5)),
        ("E5", dict(use_cross_attention=True, use_residual=True)),
        ("E6", dict(use_cross_attention=True, use_residual=True)),
        ("E6-quality-only", dict(use_cross_attention=False, use_residual=False)),
        ("E6-no-crossattn", dict(use_cross_attention=False, use_residual=True)),
        ("E6-no-residual", dict(use_cross_attention=True, use_residual=False)),
        ("E6-no-condhead", dict(synthetic_conditions=True)),
        ("E6-with-condhead", dict(synthetic_conditions=True, enable_condition_head=True)),
    ]
    os.makedirs(args.output_dir, exist_ok=True)
    rows = []
    for exp, kw in runs:
        print(f"[ablation] running {exp} ...")
        torch.manual_seed(42)
        base_exp = exp if exp in VALID_EXPS else "E6"
        row = run_exp(base_exp, args.flir_root, args.input_size, args.batch_size,
                      args.max_batches, device, **kw)
        row["exp"] = exp  # keep the ablation label in the table
        rows.append(row)
        print(f"  {exp}: train_loss={row['train_loss']} val_loss={row['val_loss']} "
              f"ratio RGB={row['ratio_rgb']}% Thermal={row['ratio_thermal']}%")
    csv_path = os.path.join(args.output_dir, "comparison_table.csv")
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    # Markdown
    md_path = os.path.join(args.output_dir, "comparison_table.md")
    with open(md_path, "w") as f:
        f.write("# E1-E6 Ablation Comparison (local sanity, not full training)\n\n")
        f.write("| exp | mode | train_loss | val_loss | ratio_rgb | ratio_thermal | batches |\n")
        f.write("|---|---|---|---|---|---|---|\n")
        for r in rows:
            f.write(f"| {r['exp']} | {r['mode']} | {r['train_loss']} | {r['val_loss']} | "
                    f"{r['ratio_rgb']} | {r['ratio_thermal']} | {r['batches']} |\n")
        f.write("\n*Sanity checks only; full multi-epoch benchmark metrics reserved for Kaggle.*\n")
    print(f"[ablation] table written to {csv_path} and {md_path}")
    print("[ablation] DONE")


if __name__ == "__main__":
    main()
