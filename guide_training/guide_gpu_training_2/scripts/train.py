#!/usr/bin/env python3
"""scripts/train.py — local & general training entrypoint.

Runs a single experiment (E1-E6) on the paired FLIR splits (or single-modality
for E1/E2) with the unified Trainer (AMP, grad accumulation, optional DDP,
CSV + TensorBoard, time-budget auto-stop, --resume).
"""
from __future__ import annotations

import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import json
import random
from pathlib import Path
from src.data.class_mapping import class_coverage

import numpy as np
import yaml
from itertools import islice
from src.data.supervision import AnnotatedPairs, WEATHER, SIMULATED
from src.data.fmb_dataset import FMBPairs, JointPairs
from src.engine.options import add_experiment_options
from src.data.m3fd_dataset import M3FDDataset
from src.data.kaist_dataset import KAISTDataset
from src.data.mixed_dataset import MixedPairs
from src.data.corruptions import corrupt_sample

import torch
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, ReduceLROnPlateau

from src.data.flir_dataset import FLIRDataset
from src.data.transforms import TransformPipeline
from src.data.dataloader import make_dataloader
from src.models.adaptive_rgbt_model import build_model
from src.losses.multitask_loss import MultiTaskLoss
from src.engine.trainer import Trainer
from src.engine.checkpoint import checkpoint_provenance

THERMAL_STATS = "data/thermal_stats.json"


class _Wrap(torch.utils.data.Dataset):
    def __init__(self, base, tf, synthetic_conditions=False, simulate_weather=False):
        self.simulate_weather = simulate_weather
        self.epoch = 0
        self.synthetic_conditions = synthetic_conditions
        self.base = base
        self.tf = tf
        self.split = getattr(base, "split", "train")
    def set_epoch(self, epoch, seed):
        self.epoch = epoch
        self.tf._rng = random.Random(seed + epoch)

    def __len__(self):
        return len(self.base)
    def __getitem__(self, i):
        sample = self.base[i]
        if self.simulate_weather:
            effect = SIMULATED[(i + self.epoch) % len(SIMULATED)]
            severity = ("low", "medium", "high")[(i // len(SIMULATED) + self.epoch) % 3]
            sample = corrupt_sample(sample, None if effect == "unaltered" else effect,
                                    severity=severity, seed=i + 10007 * self.epoch)
            sample.update(scene_condition=effect, simulated_weather=True)
        elif self.synthetic_conditions:
            settings = [(None, None), ("darkness", None), ("fog", None),
                        (None, "contrast_compress"), ("fog", "contrast_compress")]
            rgb, thermal = settings[i % len(settings)]
            sample = corrupt_sample(sample, rgb, thermal, seed=i)
        return self.tf(sample)


class _Limited:
    def __init__(self, loader, max_batches):
        self.sampler = loader.sampler
        self.dataset = loader.dataset
        self.loader = loader
        self.max_batches = max_batches
    def __iter__(self):
        return islice(self.loader, self.max_batches)
    def __len__(self):
        return min(len(self.loader), self.max_batches)


def main():
    ap = argparse.ArgumentParser(description="Train an E1-E6 experiment")
    ap.add_argument("--exp", required=True, choices=["E1","E2","E3","E4","E5","E6"])
    ap.add_argument("--paths-config", default="configs/dataset.yaml")
    ap.add_argument("--profile", choices=("local", "kaggle"), default="local")
    ap.add_argument("--paired-baselines", action="store_true", help="Train unimodal FLIR controls on the paired split")
    ap.add_argument("--flir-root")
    ap.add_argument("--dataset", choices=("flir", "m3fd", "kaist", "mixed"), default="flir")
    ap.add_argument("--m3fd-root")
    ap.add_argument("--kaist-root")
    ap.add_argument("--pretrain-epochs", type=int, default=0, help="Optional RoadScene/TNO encoder pretraining")
    ap.add_argument("--roadscene-root", default="datasets/roadscene")
    ap.add_argument("--tno-root", default="datasets/tno")
    ap.add_argument("--annotations", help="Audited labels keyed by adapter sample_id")
    ap.add_argument("--audited-weather", action="store_true")
    ap.add_argument("--init-checkpoint", help="Initialize matching weights for supervised adaptation")
    ap.add_argument("--input-size", type=int, default=512)
    add_experiment_options(ap)
    ap.add_argument("--fpn-channels", type=int, default=64)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--dense-detection", action="store_true", help="Use center-sampled FCOS targets and validation-driven training")
    ap.add_argument("--patience", type=int, default=25, help="Early stopping patience for dense detection (0 disables)")
    ap.add_argument("--backbone-weights", choices=("imagenet", "random"), default="random")
    ap.add_argument("--matched-budget", action="store_true", help="Limit mixed epochs to FLIR's training step budget")
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--accum-steps", type=int, default=1)
    ap.add_argument("--num-workers", type=int, default=2,
                    help="Data-loader workers per process. Use 0 for constrained local checks.")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--distributed", action="store_true")
    ap.add_argument("--local-rank", type=int, default=int(os.environ.get("LOCAL_RANK", "0")))
    ap.add_argument("--resume", default=None)
    ap.add_argument("--output-dir", default="outputs/runs")
    ap.add_argument("--time-budget-hours", type=float, default=11.2)
    ap.add_argument("--no-time-limit", dest="time_budget_hours", action="store_const", const=None,
                    help="Train through the requested epochs on a workstation")
    ap.add_argument("--max-batches", type=int, default=None)
    ap.add_argument("--lambda-cond", type=float, default=1.0)
    ap.add_argument("--lambda-seg", type=float, default=0.0)
    ap.add_argument("--lambda-gate", type=float, default=0.1)
    ap.add_argument("--use-cross-attention", action="store_true", default=True)
    ap.add_argument("--no-cross-attention", action="store_false", dest="use_cross_attention")
    ap.add_argument("--use-residual", action="store_true", default=True)
    ap.add_argument("--no-residual", action="store_false", dest="use_residual")
    ap.add_argument("--fixed-ratio", type=float, default=0.5)
    ap.add_argument("--enable-condition-head", action="store_true", default=False)
    ap.add_argument("--no-condition-head", action="store_false", dest="enable_condition_head")
    ap.add_argument("--enable-seg-head", action="store_true", default=False)
    args = ap.parse_args()
    if args.lr_patience < 0:
        ap.error("--lr-patience must be nonnegative")
    if args.simulate_weather and (args.audited_weather or args.enable_condition_head):
        ap.error("Choose one condition supervision mode")
    if args.simulate_weather:
        args.enable_condition_head = True
    if args.fmb_root and (args.enable_seg_head or args.lambda_seg > 0):
        ap.error("Native FMB masks and project masks have different class IDs. Use separate runs.")
    if args.fmb_root:
        args.enable_seg_head = True
    if args.sampling != "shuffle" and args.distributed:
        ap.error("Balanced sampling requires single-GPU training")
    if args.flir_fold is not None and args.dataset not in ("flir", "mixed"):
        ap.error("A FLIR fold requires FLIR data")
    if args.patience < 0:
        ap.error("--patience must be nonnegative")
    if args.num_workers < 0:
        ap.error("--num-workers must be nonnegative")
    if args.prefetch and args.num_workers:
        ap.error("--prefetch requires --num-workers 0")

    if args.init_checkpoint and args.resume:
        ap.error("Choose either --init-checkpoint or --resume")
    if args.pretrain_epochs < 0 or (args.pretrain_epochs and (args.distributed or args.init_checkpoint)):
        ap.error("Use a nonnegative pretraining budget on a single workstation GPU with fresh initialization")
    if args.lambda_seg > 0:
        args.enable_seg_head = True
    if args.enable_seg_head and args.lambda_seg <= 0:
        args.lambda_seg = 1.0
    if args.audited_weather:
        args.enable_condition_head = True
    if bool(args.annotations) != ((args.enable_seg_head and not args.fmb_root) or args.audited_weather):
        ap.error("Supply --annotations with --enable-seg-head and/or --audited-weather")
    paths = yaml.safe_load(Path(args.paths_config).read_text())[args.profile]
    args.flir_root = args.flir_root or paths["flir"]
    if args.dataset == "mixed" and args.exp not in ("E4", "E5", "E6"):
        ap.error("Mixed training supports paired E4, E5 and E6")

    device = "cuda" if (args.device == "cuda" and torch.cuda.is_available()) else "cpu"
    if args.device == "cuda" and not torch.cuda.is_available():
        print("[train] CUDA not available; falling back to CPU")

    if args.enable_condition_head and args.exp in ("E1", "E2"):
        ap.error("Synthetic condition training requires paired inputs")
    if args.distributed:
        if device == "cuda":
            torch.cuda.set_device(args.local_rank)
        torch.distributed.init_process_group("nccl" if device == "cuda" else "gloo")
    if min(args.batch_size, args.epochs, args.accum_steps, args.max_batches or 1) < 1 or args.max_batches == 0:
        ap.error("Batch size, epoch count and step limits must be positive")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    if args.resume and not os.path.isfile(args.resume):
        raise FileNotFoundError(args.resume)
    with open(THERMAL_STATS) as f:
        stats = json.load(f)
    tmean, tstd = stats["mean"], stats["std"]

    mode = "paired" if args.exp in ("E3","E4","E5","E6") else \
           ("rgb_only" if args.exp == "E1" else "thermal_only")

    if args.paired_baselines:
        mode = "paired"

    if mode != "paired" and (args.flir_fold is not None or args.align_flir or args.fmb_root):
        ap.error("Use --paired-baselines for these FLIR options")
    split_counts = {}
    flir_videos = {}
    def make_split(split):
        if args.dataset == "mixed":
            roots = {name: getattr(args, name + "_root") or paths[name] for name in ("flir", "m3fd", "kaist")}
            ds = MixedPairs(roots, split, args.input_size, args.flir_fold)
            split_counts[split] = ds.source_sizes
            print(f"{split} paired samples: {ds.source_sizes}", flush=True)
        elif args.dataset == "m3fd":
            root = args.m3fd_root or paths["m3fd"]
            ds = M3FDDataset(root, split=split, input_size=args.input_size, build_manifest=False)
        elif args.dataset == "kaist":
            root = args.kaist_root or paths["kaist"]
            ds = KAISTDataset(root, split=split, input_size=args.input_size,
                              build_manifest=False, partition_train=split in ("train", "val"))
        else:
            ds = FLIRDataset(args.flir_root, mode=mode, split=split, input_size=args.input_size,
                             paired_splits_csv=None, flir_fold=args.flir_fold)
        if hasattr(ds, "video_splits"):
            flir_videos.update(ds.video_splits)
        if args.dataset != "mixed":
            split_counts[split] = {args.dataset: len(ds)}
            print(f"{split} samples: {len(ds)} ({args.dataset})", flush=True)
        if args.annotations:
            project_masks = args.enable_seg_head and not args.fmb_root
            ds = AnnotatedPairs(ds, args.annotations, masks=project_masks, weather=args.audited_weather,
                                labelled_only=args.dataset != "mixed")
            for field, enabled in (("mask_path", project_masks), ("weather", args.audited_weather)):
                if enabled and not any(field in row for row in ds.labels.values()):
                    ap.error(f"No reviewed {field} labels for {split}")
            if args.dataset != "mixed":
                split_counts[split][args.dataset] = len(ds)
        if args.fmb_root:
            semantic = FMBPairs(args.fmb_root, split)
            split_counts[split]["fmb"] = len(semantic)
            ds = JointPairs(ds, semantic)
        return ds

    train_ds, val_ds = make_split("train"), make_split("val")
    coverage = {split: class_coverage(dataset.samples)
                for split, dataset in (("train", train_ds), ("val", val_ds))}
    for source, counts in coverage["val"].items():
        unseen = [c for c, count in counts.items()
                  if count and not coverage["train"].get(source, {}).get(c, 0)]
        if unseen:
            print(f"[{source}] validation classes without source training positives: {unseen}")
    normalization = "by_bit_depth"
    shared_transformer = True
    weather_aware = args.exp in ("E5", "E6")
    previous_state = None
    if args.resume or args.init_checkpoint:
        previous = torch.load(args.resume or args.init_checkpoint, map_location="cpu")
        previous_state = {k.removeprefix("module."): v for k, v in previous["model"].items()}
        normalization = previous.get("config", {}).get("thermal_normalization", "legacy")
        # Architecture and regression units follow the checkpoint on resume/adaptation.
        saved = previous.get("config", {})
        args.dense_detection = saved.get("dense_detection", False)
        shared_transformer = any(k.startswith("context.") for k in previous_state)
        if args.resume:
            for field, default in (("flir_fold", None), ("p2", False), ("align_flir", False),
                                   ("sampling", "shuffle"), ("box_loss", "iou"), ("geometric", False),
                                   ("simulate_weather", False), ("audited_weather", False),
                                   ("backbone", "resnet18"), ("seed", 42)):
                if saved.get(field, default) != getattr(args, field):
                    ap.error(f"Resume requires the original {field} setting")
            if bool(saved.get("fmb_root")) != bool(args.fmb_root):
                ap.error("Resume requires the original FMB setting")
            if previous.get("config", {}).get("dataset", "flir") != args.dataset:
                ap.error("Resume requires the same training datasets as the saved run")
            args.backbone_weights = saved.get("backbone_weights", "random")
            args.matched_budget = saved.get("matched_budget", True)
            args.pretrain_epochs = previous.get("config", {}).get("pretrain_epochs", 0)
            weather_aware = "weather_gate.rgb_mean" in previous_state or "feature_only_log_prior" in previous_state
        elif args.exp == "E6":
            normalization = "by_bit_depth"
        if previous.get("config", {}).get("exp", args.exp) != args.exp:
            ap.error("Checkpoint belongs to another experiment")
        del previous
    if (args.p2 or args.box_loss != "iou") and not args.dense_detection:
        ap.error("Use --dense-detection for P2 or alternative box losses")
    synthetic_conditions = args.enable_condition_head and not (args.audited_weather or args.simulate_weather)
    tf_train = TransformPipeline(args.input_size, "train", align_flir=args.align_flir, geometric=args.geometric,
                                 thermal_mean=tmean, thermal_std=tstd, seed=args.seed, thermal_normalization=normalization)
    tf_val = TransformPipeline(args.input_size, "val", align_flir=args.align_flir,
                               thermal_mean=tmean, thermal_std=tstd, seed=args.seed, thermal_normalization=normalization)

    smoke_check = args.max_batches == 1 and args.epochs == 1
    sampling = args.sampling
    if args.fmb_root and smoke_check:
        if args.batch_size < 2 or args.distributed:
            ap.error("Use one GPU and batch size >= 2 for a joint FMB smoke test")
        # Random draws can omit the semantic source completely in a one-batch run.
        def joint_batch(ds):
            indices = [len(ds.datasets[0]), *range(args.batch_size - 1)]
            subset = torch.utils.data.Subset(ds, indices)
            subset.split = ds.split
            return subset
        train_ds, val_ds = joint_batch(train_ds), joint_batch(val_ds)
        sampling = "shuffle"

    train_loader, _ = make_dataloader(
        _Wrap(train_ds, tf_train, synthetic_conditions, args.simulate_weather), sampling=sampling, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, distributed=args.distributed, seed=args.seed,
        drop_last=False if args.dataset == "mixed" and args.dense_detection and not args.matched_budget else None)
    val_loader, _ = make_dataloader(
        _Wrap(val_ds, tf_val, synthetic_conditions, args.simulate_weather), batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, distributed=False, seed=args.seed)

    if not len(train_loader) or not len(val_loader):
        raise ValueError("Empty training or validation loader. Check dataset root and batch size.")
    if args.dataset == "mixed" and (not args.dense_detection or args.matched_budget):
        # One shuffled pass is capped at the same step budget as the FLIR-only control.
        workers = torch.distributed.get_world_size() if args.distributed else 1
        steps = split_counts["train"]["flir"] // (workers * args.batch_size)
        if steps < 1:
            ap.error("Batch size exceeds the FLIR comparison epoch")
        train_loader = _Limited(train_loader, steps)
    if args.max_batches is not None:
        train_loader = _Limited(train_loader, args.max_batches)
        val_loader = _Limited(val_loader, max(1, args.max_batches // 2))

    model = build_model(args.exp, num_classes=15, fpn_channels=args.fpn_channels,
                        backbone=args.backbone, dense_detection=args.dense_detection, p2=args.p2,
                        pretrained=args.backbone_weights == "imagenet" and previous_state is None,
                        use_cross_attention=args.use_cross_attention,
                        use_residual=args.use_residual,
                        fixed_ratio=args.fixed_ratio,
                        enable_condition_head=args.enable_condition_head,
                        enable_seg_head=args.enable_seg_head, shared_transformer=shared_transformer,
                        seg_classes=15 if args.fmb_root else None,
                        num_conditions=len(SIMULATED) if args.simulate_weather else len(WEATHER) if args.audited_weather else 5,
                        weather_aware=weather_aware, audited_weather=args.audited_weather).to(device)
    if args.init_checkpoint:
        # New supervision heads may have different output vocabularies.
        current = model.state_dict()
        compatible = {k: v for k, v in previous_state.items() if k in current and v.shape == current[k].shape}
        required = {k for k in current if k != "feature_only_log_prior"
                    and not k.startswith(("condition.", "seg.", "weather_gate."))}
        if not required.issubset(compatible):
            ap.error("Adaptation requires matching backbone, pyramid and fusion settings")
        model.load_state_dict(compatible, strict=False)
    del previous_state
    if args.pretrain_epochs and not args.resume:
        from copy import deepcopy
        from src.engine.pair_pretraining import pretrain_encoders
        pretrain_encoders(model, {"roadscene": args.roadscene_root, "tno": args.tno_root}, deepcopy(tf_train), device,
                          args.pretrain_epochs, args.batch_size, args.lr, args.seed, args.max_batches)

    if args.distributed:
        from torch.nn.parallel import DistributedDataParallel as DDP
        if device == "cuda":
            model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model)
        model = DDP(model, find_unused_parameters=True, device_ids=[args.local_rank] if device == "cuda" else None)

    criterion = MultiTaskLoss(num_classes=15, lambda_cond=args.lambda_cond, dense_detection=args.dense_detection,
                              lambda_seg=args.lambda_seg, p2=args.p2, box_loss=args.box_loss,
                              lambda_gate=args.lambda_gate)
    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    out_dir = os.path.join(args.output_dir, args.exp)
    os.makedirs(out_dir, exist_ok=True)
    # A one-batch smoke check can contain only background. AP then has no denominator.
    joint = args.enable_condition_head or args.enable_seg_head
    selection = args.selection_metric
    if selection == "auto":
        selection = "map50" if args.dense_detection and not joint else "loss"
    if smoke_check:
        selection = "loss"
    if selection != "loss" and (not args.dense_detection or joint):
        ap.error("AP selection requires dense detection-only training")
    if args.resume and args.dense_detection and saved["selection_metric"] != selection:
        ap.error("Use a fresh output directory when changing the validation checkpoint metric.")
    # Match the learning-rate signal to checkpoint selection. Legacy resumes
    # retain their loss-based scheduler state.
    lr_metric = selection
    if args.resume:
        lr_metric = saved.get("lr_metric", "loss")
    if args.dense_detection:
        scheduler = ReduceLROnPlateau(optimizer, mode="min" if lr_metric == "loss" else "max",
                                      factor=.5, patience=args.lr_patience, min_lr=1e-6, threshold=0.)
    else:
        scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs)
    condition = None
    if args.simulate_weather:
        condition = "simulated_weather"
    elif args.audited_weather:
        condition = "audited"
    elif synthetic_conditions:
        condition = "synthetic"
    config = dict(vars(args), lr_metric=lr_metric, selection_metric=selection,
                  class_coverage=coverage,
                  split_counts=split_counts, thermal_normalization=normalization, shared_transformer=shared_transformer,
                  weather_aware=weather_aware,
                  segmentation_supervision="fmb" if args.fmb_root else "indexed_masks" if args.enable_seg_head else None,
                  condition_supervision=condition)
    config["split_definitions"] = {
        "flir": "sequence-aware split of the authoritative RGB-to-thermal video pairing map",
        "m3fd": "deterministic sorted filename split at 70/15/15",
        "kaist": "train-all-20 video partition with a deterministic 15% validation video holdout",
        "mixed": "the source-specific definitions above, concatenated per split",
    }
    if flir_videos:
        config["split_definitions"]["flir_videos"] = flir_videos
    if args.fmb_root:
        config["split_definitions"]["fmb"] = "Sorted training triplets 85/15, native semantic IDs 0..14"
    config["provenance"] = checkpoint_provenance(config, args.seed)
    if not args.distributed or torch.distributed.get_rank() == 0:
        with open(os.path.join(out_dir, "config.json"), "w") as f:
            json.dump(config, f, indent=2)
        with open(os.path.join(out_dir, "provenance.json"), "w") as f:
            json.dump(config["provenance"], f, indent=2)

    trainer = Trainer(model, train_loader, val_loader, optimizer, scheduler,
                      criterion, device, out_dir, config,
                      accum_steps=args.accum_steps,
                      distributed=args.distributed,
                      local_rank=args.local_rank,
                      time_budget_hours=args.time_budget_hours,
                      seed=args.seed)
    try:
        trainer.fit(args.epochs, resume_path=args.resume)
    finally:
        if args.distributed:
            torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
