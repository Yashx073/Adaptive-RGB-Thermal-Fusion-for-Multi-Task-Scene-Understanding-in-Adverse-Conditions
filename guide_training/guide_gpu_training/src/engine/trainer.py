"""Unified training loop: single-GPU local sanity + multi-GPU DDP (Kaggle T4 x2).

Features: DistributedDataParallel + SyncBatchNorm + GradScaler (AMP) +
gradient accumulation + TensorBoard (optional) + CSV logging +
wall-clock time-budget auto-stop.
"""
from __future__ import annotations

import csv
import math
import os
import time
from typing import Any, Callable, Dict, Optional

import torch
from torch.amp import GradScaler
from src.data.corruptions import CONDITIONS
from src.data.dataloader import iter_batches
from src.data.supervision import WEATHER, SIMULATED
from src.engine.checkpoint import save_checkpoint, load_checkpoint, copy_checkpoint
from src.metrics.detection_metrics import copy_detection_target, evaluate_detections
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data.distributed import DistributedSampler

try:
    from torch.utils.tensorboard import SummaryWriter
    _HAS_TB = True
except Exception:
    _HAS_TB = False


def is_distributed() -> bool:
    return torch.distributed.is_available() and torch.distributed.is_initialized()


def rank() -> int:
    return torch.distributed.get_rank() if is_distributed() else 0


def world_size() -> int:
    return torch.distributed.get_world_size() if is_distributed() else 1


class Trainer:
    def __init__(self, model, train_loader, val_loader, optimizer, scheduler,
                 criterion, device: str, output_dir: str, config: dict,
                 scaler: Optional[GradScaler] = None, accum_steps: int = 1,
                 distributed: bool = False, local_rank: int = 0,
                 time_budget_hours: Optional[float] = 11.2, log_every: int = 10,
                 seed: int = 42):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.criterion = criterion
        self.device = device
        self.output_dir = output_dir
        self.config = config
        self.prefetch = config.get("prefetch", False)
        self.amp_enabled = torch.device(device).type == "cuda"
        self.scaler = scaler or GradScaler("cuda", init_scale=1024, enabled=self.amp_enabled)
        self.accum_steps = max(1, int(accum_steps))
        self.distributed = distributed
        self.local_rank = local_rank
        self.time_budget_seconds = float("inf") if time_budget_hours is None else time_budget_hours * 3600.0
        self.log_every = log_every
        self.seed = seed

        os.makedirs(output_dir, exist_ok=True)
        self.ckpt_dir = os.path.join(output_dir, "checkpoints")
        os.makedirs(self.ckpt_dir, exist_ok=True)
        self.csv_path = os.path.join(output_dir, "train.csv")
        self._csv_header_written = not os.path.exists(self.csv_path)
        self.writer = None
        if rank() == 0 and _HAS_TB:
            self.writer = SummaryWriter(log_dir=os.path.join(output_dir, "tb"))

        self.start_epoch = 1
        self.dense_detection = config.get("dense_detection", False)
        self.selection_metric = config.get("selection_metric", "loss")
        self.select_by_ap = self.selection_metric in ("map50", "map50-95")
        self.best_metric = -math.inf if self.select_by_ap else math.inf
        self.best_loss = math.inf
        self.best_epoch = 0
        self.t0 = time.time()
        self.global_step = 0

    # ---------------------------------------------------------------- run
    def fit(self, epochs: int, resume_path: Optional[str] = None,
            save_every: int = 1):
        patience = self.config.get("patience", 0) if self.dense_detection else 0
        if resume_path:
            ckpt = load_checkpoint(resume_path, self.model, self.optimizer,
                                   self.scheduler, self.scaler,
                                   map_location=self.device)
            self.start_epoch = int(ckpt.get("epoch", 0)) + 1
            self.best_metric = float(ckpt.get("best_metric", float("inf")))
            selection = ckpt.get("selection_state", {})
            self.best_epoch = selection.get("best_epoch", 0)
            self.best_loss = selection.get("best_loss", math.inf)
            last_epoch = self.start_epoch - 1
            self.global_step = selection.get("global_step", last_epoch * len(self.train_loader))
            del ckpt
            if last_epoch > epochs or (last_epoch == epochs and not self.dense_detection):
                raise ValueError(f"Checkpoint already reached epoch {epochs}")
            if rank() == 0:
                best_path = os.path.join(os.path.dirname(resume_path), "best.pt")
                if self.dense_detection and self.best_epoch == last_epoch:
                    # last.pt is saved first and is sufficient if copying best.pt was interrupted.
                    best_path = resume_path
                if os.path.isfile(best_path):
                    copy_checkpoint(best_path, os.path.join(self.ckpt_dir, "best.pt"))
                else:
                    print("[Trainer] Prior best weights unavailable. Selecting best among resumed epochs.")
                    self.best_metric = -math.inf if self.select_by_ap else math.inf
                    self.best_loss, self.best_epoch = math.inf, 0
            if self.distributed:
                state = torch.tensor([self.best_metric, self.best_loss, self.best_epoch], device=self.device, dtype=torch.float64)
                torch.distributed.broadcast(state, src=0)
                self.best_metric, self.best_loss, epoch = state.tolist()
                self.best_epoch = int(epoch)
            if self.start_epoch > epochs and self.best_epoch == 0:
                raise ValueError("Missing previous best checkpoint. Increase --epochs to select a new best.")
            if rank() == 0:
                print(f"[Trainer] resumed from {resume_path} at epoch {self.start_epoch}")

        for epoch in range(self.start_epoch, epochs + 1):
            if patience and self.best_epoch and epoch - 1 - self.best_epoch >= patience:
                if rank() == 0:
                    print(f"[Trainer] Validation patience reached after epoch {epoch - 1}. "
                          f"Best checkpoint was epoch {self.best_epoch}.")
                break
            elapsed = time.time() - self.t0
            if self._budget_expired(1.0):
                if rank() == 0:
                    print(f"[Trainer] time budget reached ({elapsed/3600:.2f}h); "
                          f"stopping before epoch {epoch}")
                break

            if self.distributed and isinstance(self.train_loader.sampler, DistributedSampler):
                self.train_loader.sampler.set_epoch(epoch)
            elif getattr(getattr(self.train_loader, "sampler", None), "generator", None) is not None:
                # Reproduce the epoch's sampled subset after resuming on one GPU.
                self.train_loader.sampler.generator.manual_seed(self.seed + epoch - 1)

            dataset = getattr(self.train_loader, "dataset", None)
            if hasattr(dataset, "set_epoch"):
                dataset.set_epoch(epoch, self.seed)
            previous_step = self.global_step
            train_metrics = self._train_epoch(epoch)
            val_metrics = self._validate(epoch)

            if self.dense_detection:
                train_metrics["lr"] = self.optimizer.param_groups[0]["lr"]
                if not math.isfinite(val_metrics["loss"]):
                    raise FloatingPointError(f"Nonfinite validation loss at epoch {epoch}")
            if self.scheduler is not None and self.global_step > previous_step:
                if self.dense_detection:
                    self.scheduler.step(val_metrics[self.config.get("lr_metric", "loss")])
                else:
                    self.scheduler.step()

            is_best = self._update_best(val_metrics, epoch)

            if rank() == 0:
                self._log_csv(epoch, train_metrics, val_metrics, elapsed)
                if self.writer:
                    for k, v in {**train_metrics, **val_metrics}.items():
                        if isinstance(v, (int, float)):
                            self.writer.add_scalar(k, v, epoch)
                    self.writer.add_scalar("best_metric", self.best_metric, epoch)
                save_checkpoint(self.ckpt_dir, self.model, self.optimizer,
                                self.scheduler, self.scaler, epoch,
                                self.best_metric, self.config, self.seed,
                                is_best=is_best, selection_state={"best_epoch": self.best_epoch, "best_loss": self.best_loss,
                                                                  "global_step": self.global_step}
                                if self.dense_detection else None)
                print(f"[Trainer] epoch {epoch}/{epochs} "
                      f"train={ {k: round(v,4) for k,v in train_metrics.items()} if isinstance(train_metrics,dict) else train_metrics} "
                      f"val={ {k: round(v,4) for k,v in val_metrics.items()} if isinstance(val_metrics,dict) else val_metrics} "
                      f"best={self.best_metric:.4f}")

            # time-budget: finish current epoch, save, then stop
            if self._budget_expired(0.96):
                if rank() == 0:
                    print("[Trainer] time-budget soft stop; saving checkpoint and exiting.")
                break

        if rank() == 0 and self.writer:
            self.writer.close()

    # ---------------------------------------------------------------- epochs
    def _train_epoch(self, epoch: int) -> Dict[str, float]:
        self.model.train()
        running: Dict[str, float] = {}
        n = 0
        samples = 0
        measure_gpu = self.amp_enabled and rank() == 0
        if measure_gpu:
            torch.cuda.synchronize(self.device)
            torch.cuda.reset_peak_memory_stats(self.device)
            started = time.perf_counter()
        self.optimizer.zero_grad(set_to_none=True)
        for i, batch in enumerate(iter_batches(self.train_loader, prefetch=self.prefetch)):
            samples += batch["batch_size"]
            batch = self._to_device(batch)
            with torch.autocast("cuda", enabled=self.amp_enabled):
                out = self.model(batch.get("rgb"), batch.get("thermal"))
                targets = self._build_targets(batch)
                loss_dict = self._loss(out, targets, batch)
                group_start = i - i % self.accum_steps
                group_size = min(self.accum_steps, len(self.train_loader) - group_start)
                loss = loss_dict["loss"] / group_size
            self.scaler.scale(loss).backward()
            if (i + 1) % self.accum_steps == 0 or i + 1 == len(self.train_loader):
                previous_scale = self.scaler.get_scale()
                self.scaler.step(self.optimizer)
                self.scaler.update()
                self.optimizer.zero_grad(set_to_none=True)
                if self.scaler.get_scale() >= previous_scale:
                    self.global_step += 1
            for k, v in loss_dict.items():
                if torch.is_tensor(v):
                    running[k] = running.get(k, 0.0) + float(v.detach())
                else:
                    running[k] = running.get(k, 0.0) + float(v)
            n += 1
            if rank() == 0 and self.log_every and i % self.log_every == 0:
                print(f"  [epoch {epoch}] step {i}/{len(self.train_loader)} "
                      f"loss={float(loss_dict['loss'].detach()):.4f}")
        if measure_gpu:
            torch.cuda.synchronize(self.device)
            seconds = time.perf_counter() - started
            allocated = torch.cuda.max_memory_allocated(self.device) / 2**30
            reserved = torch.cuda.max_memory_reserved(self.device) / 2**30
            print(f"[train speed] epoch={epoch} samples={samples} seconds={seconds:.2f} "
                  f"samples/s/GPU={samples / seconds:.2f} peak_allocated={allocated:.2f}GiB "
                  f"peak_reserved={reserved:.2f}GiB", flush=True)
        if self.distributed:
            totals = torch.tensor([*running.values(), n], device=self.device, dtype=torch.float64)
            torch.distributed.all_reduce(totals)
            values = totals.tolist()
            return {k: v / values[-1] for k, v in zip(running, values)}
        return {k: v / n for k, v in running.items()}

    def _validate(self, epoch: int) -> Dict[str, float]:
        self.model.eval()
        running: Dict[str, float] = {}
        domains = {}
        head = getattr(self.model, "module", self.model).detection if self.select_by_ap else None
        n = 0
        with torch.no_grad():
            for batch in iter_batches(self.val_loader, prefetch=self.prefetch):
                batch = self._to_device(batch)
                with torch.autocast("cuda", enabled=self.amp_enabled):
                    out = self.model(batch.get("rgb"), batch.get("thermal"))
                    targets = self._build_targets(batch)
                    loss_dict = self._loss(out, targets, batch)
                if head is not None:
                    predictions = head.decode(out["cls"], out["box"], out["cent"], head.strides)
                    for meta, (boxes, scores, labels), gt in zip(batch["meta"], predictions, targets):
                        classes = meta.get("annotated_classes")
                        pred, truth, _ = domains.setdefault(meta["dataset"], ([], [], classes))
                        pred.append({"boxes": boxes.float().cpu(), "scores": scores.float().cpu(), "labels": labels.cpu()})
                        truth.append(copy_detection_target(gt["boxes"], gt["labels"]))
                for k, v in loss_dict.items():
                    running[k] = running.get(k, 0.0) + (float(v.detach()) if torch.is_tensor(v) else float(v))
                n += 1
        metrics = {k: v / max(n, 1) for k, v in running.items()}
        if self.select_by_ap:
            aps = []
            strict_aps = []
            thresholds = [i / 20 for i in range(10, 20)] if self.selection_metric == "map50-95" else [.5]
            for name, (pred, truth, classes) in domains.items():
                detection = evaluate_detections(pred, truth, head.num_classes, thresholds, class_ids=classes)
                ap = detection["map@0.5"]
                if detection.get("map@0.5:0.95") is not None:
                    metrics[f"{name}_map50-95"] = detection["map@0.5:0.95"]
                    strict_aps.append(detection["map@0.5:0.95"])
                if ap is not None:
                    metrics[f"{name}_map50"] = ap
                    aps.append(ap)
            if not aps:
                raise ValueError("Validation AP needs at least one labeled object; check the validation split or batch limit")
            metrics["map50"] = sum(aps) / len(aps)
            if strict_aps:
                metrics["map50-95"] = sum(strict_aps) / len(strict_aps)
        return metrics

    def _update_best(self, metrics, epoch):
        loss = metrics["loss"]
        if self.select_by_ap:
            metric = metrics[self.selection_metric]
            improved = metric > self.best_metric or (metric == self.best_metric and loss < self.best_loss)
        else:
            metric = loss
            improved = metric < self.best_metric
        if improved:
            self.best_metric, self.best_loss, self.best_epoch = metric, loss, epoch
        return improved

    # ---------------------------------------------------------------- helpers
    def _budget_expired(self, fraction):
        expired = time.time() - self.t0 >= fraction * self.time_budget_seconds
        if self.distributed:
            flag = torch.tensor(int(expired), device=self.device)
            torch.distributed.broadcast(flag, src=0)
            return bool(flag.item())
        return expired

    def _loss(self, out, targets, batch):
        kwargs = {}
        if self.config.get("condition_supervision") == "audited":
            kwargs["cond_targets"] = torch.tensor([WEATHER.index(m["weather"]) if m.get("weather") else -100
                                                   for m in batch["meta"]], device=self.device)
            kwargs["visibility_targets"] = torch.tensor([m["visibility"] if m.get("weather") else 0.
                                                         for m in batch["meta"]], device=self.device)
        elif self.config.get("condition_supervision") == "simulated_weather":
            kwargs["cond_targets"] = torch.tensor([SIMULATED.index(m["scene_condition"]) for m in batch["meta"]],
                                                  device=self.device)
        elif self.config.get("enable_condition_head"):
            kwargs["cond_targets"] = torch.tensor([CONDITIONS.index(m["scene_condition"]) for m in batch["meta"]], device=self.device)
        if batch.get("mask") is not None:
            kwargs["seg_targets"] = batch["mask"]
        return self.criterion(out, targets, **kwargs)

    def _to_device(self, batch):
        out = {}
        for k, v in batch.items():
            if torch.is_tensor(v):
                out[k] = v.to(self.device, non_blocking=True)
            else:
                out[k] = v
        return out

    def _build_targets(self, batch):
        # detection targets: list per image {boxes, labels}
        boxes = batch.get("boxes")
        labels = batch.get("labels")
        targets = []
        for b in range(batch["batch_size"]):
            targets.append({
                "annotated_classes": batch["meta"][b].get("annotated_classes"),
                "boxes": boxes[b] if boxes is not None else torch.zeros((0, 4)),
                "labels": labels[b] if labels is not None else torch.zeros((0,), dtype=torch.long),
            })
        return targets

    def _log_csv(self, epoch, train_metrics, val_metrics, elapsed):
        fieldnames = ["epoch", "elapsed_h"] + \
            [f"train_{k}" for k in train_metrics] + \
            [f"val_{k}" for k in val_metrics] + ["best_metric"]
        row = {"epoch": epoch, "elapsed_h": round(elapsed / 3600.0, 4),
               "best_metric": round(self.best_metric, 6)}
        for k, v in train_metrics.items():
            row[f"train_{k}"] = round(v, 6) if isinstance(v, (int, float)) else v
        for k, v in val_metrics.items():
            row[f"val_{k}"] = round(v, 6) if isinstance(v, (int, float)) else v
        write_header = self._csv_header_written
        self._csv_header_written = False
        with open(self.csv_path, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames)
            if write_header:
                w.writeheader()
            w.writerow(row)
