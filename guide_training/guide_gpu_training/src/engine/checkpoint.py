"""Atomic checkpointing: best.pt + last.pt with full --resume support."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

import torch

from src.data.class_mapping import taxonomy_version


def _source_commit() -> str:
    root = Path(__file__).resolve().parents[2]
    try:
        return subprocess.check_output(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            text=True, stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        marker = root / "SOURCE_COMMIT.txt"
        if marker.is_file():
            for line in marker.read_text().splitlines():
                if line.startswith("Canonical package source commit:"):
                    return line.split(":", 1)[1].strip()
        return "unknown"


def source_fingerprint() -> str:
    """Identify the code that actually ran, including changes outside the base commit."""
    root = Path(__file__).resolve().parents[2]
    files = [root / "train_model.py", root / "app.py", root / "requirements-lock.txt"]
    for directory, pattern in (("src", "*.py"), ("scripts", "*.py"), ("configs", "*.yaml")):
        files.extend((root / directory).rglob(pattern))
    digest = hashlib.sha256()
    for path in sorted(files):
        if path.is_file():
            digest.update(path.relative_to(root).as_posix().encode() + b"\0")
            digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def checkpoint_provenance(config: dict, seed: int) -> dict:
    """Return reproducibility metadata stored with every training checkpoint."""
    props = torch.cuda.get_device_properties(0) if torch.cuda.is_available() else None
    return {
        "source_commit": _source_commit(),
        "source_sha256": source_fingerprint(),
        "taxonomy_version": taxonomy_version(),
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "seed": int(seed),
        "input_size": config.get("input_size"),
        "batch_size": config.get("batch_size"),
        "accum_steps": config.get("accum_steps"),
        "epochs": config.get("epochs"),
        "max_batches": config.get("max_batches"),
        "dataset": config.get("dataset"),
        "class_coverage": config.get("class_coverage"),
        "split_counts": config.get("split_counts"),
        "thermal_normalization": config.get("thermal_normalization"),
        "device": config.get("device"),
        "training_budget": {
            "epochs": config.get("epochs"),
            "max_batches": config.get("max_batches"),
            "time_budget_hours": config.get("time_budget_hours"),
            "patience": config.get("patience"),
            "selection_metric": config.get("selection_metric"),
        },
        "split_definitions": config.get("split_definitions"),
        "model_options": {k: config.get(k) for k in (
            "backbone", "backbone_weights", "p2", "box_loss", "sampling", "geometric",
            "align_flir", "flir_fold", "condition_supervision", "segmentation_supervision",
            "lr_metric", "lr_patience")},
        "hardware": {
            "torch": str(torch.__version__),
            "cuda": str(torch.version.cuda) if torch.version.cuda else None,
            "gpu": torch.cuda.get_device_name(0) if props else None,
            "gpu_memory_bytes": props.total_memory if props else None,
        },
    }


def result_provenance(config: dict) -> dict:
    """Return complete provenance for a result directory.

    Training configs already contain the exact record stored in their
    checkpoints. Standalone evaluation and comparison commands may receive a
    smaller config, so fill the same schema from that config when needed.
    """
    saved = config.get("provenance")
    if isinstance(saved, dict) and saved:
        return dict(saved)
    return checkpoint_provenance(config, int(config.get("seed", 42)))


def write_result_provenance(output_dir, config: dict) -> dict:
    """Write the reproducibility record shared by every result command."""
    provenance = result_provenance(config)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    (output / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    return provenance


def _atomic_save(state: Dict[str, Any], path: str):
    """Write state to a temp file then atomically rename (no partial checkpoints)."""
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(os.path.abspath(path)) or ".",
                               prefix=".ckpt_", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as f:
            torch.save(state, f)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def copy_checkpoint(source, destination):
    if os.path.abspath(source) == os.path.abspath(destination):
        return
    with tempfile.NamedTemporaryFile(dir=os.path.dirname(destination), delete=False) as temp:
        tmp = temp.name
    try:
        shutil.copyfile(source, tmp)
        os.replace(tmp, destination)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def save_checkpoint(checkpoint_dir: str, model, optimizer, scheduler, scaler,
                    epoch: int, best_metric: float, config: dict, seed: int,
                    is_best: bool = False, prefix: str = "", selection_state=None):
    """Save last.pt (overwritten) and, when is_best, best.pt. Atomically."""
    os.makedirs(checkpoint_dir, exist_ok=True)
    last_path = os.path.join(checkpoint_dir, f"{prefix}last.pt")
    best_path = os.path.join(checkpoint_dir, f"{prefix}best.pt")

    # Unwrap DDP
    model_state = model.module.state_dict() if hasattr(model, "module") \
        else model.state_dict()
    state = {
        "model": model_state,
        "optimizer": optimizer.state_dict() if optimizer is not None else None,
        "scheduler": scheduler.state_dict() if scheduler is not None else None,
        "scaler": scaler.state_dict() if scaler is not None else None,
        "epoch": epoch,
        "best_metric": best_metric,
        "config": config,
        "seed": seed,
        "provenance": config.get("provenance") or checkpoint_provenance(config, seed),
    }
    if selection_state is not None:
        state["selection_state"] = selection_state
    _atomic_save(state, last_path)
    if is_best:
        copy_checkpoint(last_path, best_path)
    return last_path, best_path if is_best else last_path


def load_checkpoint(path: str, model, optimizer=None, scheduler=None, scaler=None,
                    map_location: Optional[str] = None) -> Dict[str, Any]:
    """Load a checkpoint and return the saved metadata dict."""
    checkpoint = torch.load(path, map_location=map_location or "cpu")
    target = getattr(model, "module", model)
    config = checkpoint.get("config", {})
    if "exp" in config and config["exp"] != getattr(target, "experiment", config["exp"]):
        raise ValueError("Resume checkpoint belongs to another experiment")
    target.load_state_dict(_model_state(checkpoint))
    if optimizer is not None and checkpoint.get("optimizer") is not None:
        optimizer.load_state_dict(checkpoint["optimizer"])
    if scheduler is not None and checkpoint.get("scheduler") is not None:
        scheduler.load_state_dict(checkpoint["scheduler"])
    if scaler is not None and checkpoint.get("scaler"):
        scaler.load_state_dict(checkpoint["scaler"])
    return checkpoint

def _model_state(checkpoint):
    return {name.removeprefix("module."): value for name, value in checkpoint["model"].items()}


def export_project_model(best_path, destination):
    """Export E6's validation-selected weights and inference configuration for the project."""
    checkpoint = torch.load(best_path, map_location="cpu", weights_only=True)
    if checkpoint["config"].get("exp") != "E6":
        raise ValueError("The project model must come from an E6 training run")
    config = dict(checkpoint["config"])
    # Dataset and optimizer paths belong to the training machine. Keeping them
    # in an inference artifact makes a downloaded checkpoint look tied to that
    # machine and can leak irrelevant local paths into reports.
    for key in ("flir_root", "m3fd_root", "kaist_root", "llvip_root",
                "roadscene_root", "tno_root", "output_dir", "resume",
                "init_checkpoint", "annotations", "fmb_root"):
        config.pop(key, None)
    config["exported_for_inference"] = True
    config["canonical_checkpoint"] = True
    config["provenance"] = checkpoint.get("provenance", config.get("provenance", checkpoint_provenance(config, checkpoint.get("seed", 0))))
    _atomic_save({"model": _model_state(checkpoint), "config": config,
                  "epoch": checkpoint["epoch"], "best_metric": checkpoint["best_metric"],
                  "provenance": config["provenance"], "canonical_checkpoint": True}, destination)


def inference_model(path=None, experiment=None, device="cpu"):
    """Reconstruct the training architecture. Older checkpoints use their tensor shapes."""
    from src.models.adaptive_rgbt_model import build_model

    config = {}
    options = {"fpn_channels": 64, "enable_condition_head": True}
    if path:
        checkpoint = torch.load(path, map_location="cpu")
        config = checkpoint.get("config", {})
        state = _model_state(checkpoint)
        if experiment and config.get("exp", experiment) != experiment:
            raise ValueError(f"Requested {experiment} but checkpoint is {config['exp']}")
        options.update(fpn_channels=state["rgb_encoder.fpn.lateral_p5.weight"].shape[0],
                       weather_aware="weather_gate.rgb_mean" in state or "feature_only_log_prior" in state,
                       audited_weather="weather_gate.weather_offset.weight" in state,
                       enable_condition_head=any(k.startswith("condition.") for k in state),
                       shared_transformer=any(k.startswith("context.") for k in state),
                       seg_classes=state["seg.pred.weight"].shape[0] if "seg.pred.weight" in state else None,
                       num_conditions=state["condition.fc.3.weight"].shape[0] if "condition.fc.3.weight" in state else 5,
                       enable_seg_head=any(k.startswith("seg.") for k in state),
                       use_residual=any(k.startswith("fusion.residual_proj.") for k in state))
        for key in ("fpn_channels", "backbone", "fixed_ratio", "use_cross_attention",
                    "use_residual", "p2", "enable_condition_head", "enable_seg_head", "dense_detection"):
            if key in config:
                options[key] = config[key]
    model = build_model(config.get("exp", experiment or "E6"), pretrained=False, **options)
    if path:
        model.load_state_dict(state)
    return model.to(device).eval(), config
