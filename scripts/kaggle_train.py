#!/usr/bin/env python3
"""Run FLIR training and checkpoint-based evaluation with a shared session budget."""
import argparse
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile

import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.engine.checkpoint import export_project_model

BASELINE_EXPS = [f"E{i}" for i in range(1, 7)]
COMPARISONS = ["yolo-rgb", "yolo-thermal", "yolo-early", "yolo-mid", "yolo-late", "rtdetr"]
EXTERNAL = {"E8": "llvip", "E9": "m3fd", "E11": "kaist"}
EXPS = [f"E{i}" for i in range(1, 12)]
MARKERS = {"flir": "video_rgb_test", "llvip": "visible", "m3fd": "Annotation",
           "kaist": "imageSets"}


def _discover(root, names):
    matches = {name: [] for name in names}
    for folder, dirs, _ in os.walk(root):
        parent = Path(folder)
        children = set(dirs)
        for name in names:
            if MARKERS[name] in children and (name != "llvip" or "infrared" in children):
                matches[name].append(parent)
        if children.intersection({"video_rgb_test", "imageSets", "Ir", "infrared", "vi"}) or len(parent.relative_to(root).parts) >= 7:
            dirs.clear()
    return matches


def resolve_roots(paths, overrides, mount=Path("/kaggle/input")):
    """Accept an extracted dataset root or its enclosing Kaggle input folder."""
    roots = {name: Path(overrides.get(name) or paths[name]) for name in MARKERS}
    missing = {name for name, root in roots.items() if not (root / MARKERS[name]).is_dir()}
    automatic = {name for name in missing if not overrides.get(name)}
    matches = _discover(mount, automatic) if automatic and mount.is_dir() else {}
    for name in missing:
        if overrides.get(name):
            matches.update(_discover(roots[name], [name]))
            if not matches[name]:
                raise FileNotFoundError(f"Cannot find {MARKERS[name]}/ under {roots[name]}. "
                                        f"Attach the extracted {name} dataset and check the input path.")
    for name, candidates in matches.items():
        if len(candidates) > 1:
            raise ValueError(f"Multiple {name} datasets: {candidates}. Specify the exact root in {name.upper()}_DIR.")
        if candidates:
            roots[name] = candidates[0]
    return roots


def required_datasets(exp):
    if exp == "all":
        return list(MARKERS)
    return [EXTERNAL.get(exp, "flir")]


def verify_roots(exp, roots):
    for name in required_datasets(exp):
        if not (roots[name] / MARKERS[name]).is_dir():
            raise FileNotFoundError(f"{name} dataset missing under {roots[name]}")


def command(exp, roots, output, config, nproc, remaining, resume=None, checkpoint=None, max_steps=None):
    output = Path(output)
    args = [sys.executable]
    if exp in COMPARISONS:
        args += ["scripts/compare_detectors.py", "--method", exp, "--flir-root", str(roots["flir"]),
                 "--output-dir", str(output), "--epochs", str(config["train"]["epochs"]),
                 "--input-size", str(config["model"]["input_size"]),
                 "--batch-size", str(config["hardware"]["batch_size_per_gpu"]),
                 "--num-workers", str(config["hardware"].get("num_workers", 2))]
        if resume:
            args += ["--resume", str(resume)]
        if max_steps:
            args += ["--max-batches", str(max_steps)]
        return args
    if exp in BASELINE_EXPS:
        if nproc > 1:
            args += ["-m", "torch.distributed.run", "--standalone", f"--nproc_per_node={nproc}"]
        model, train, hardware = (config[k] for k in ("model", "train", "hardware"))
        args += ["scripts/train.py", "--exp", exp, "--flir-root", str(roots["flir"]),
                 "--output-dir", str(output), "--input-size", str(model["input_size"]),
                 "--backbone", model["backbone"], "--fpn-channels", str(model["fpn_channels"]),
                 "--batch-size", str(hardware["batch_size_per_gpu"]),
                 "--accum-steps", str(hardware["gradient_accumulation_steps"]),
                 "--num-workers", str(hardware.get("num_workers", 2)),
                 "--epochs", str(train["epochs"]), "--lr", str(train["lr"]),
                 "--time-budget-hours", str(remaining / 3600)]
        if model.get("dense_detection", False):
            args.append("--dense-detection")
        for key in ("weight_decay", "seed", "lambda_cond", "lambda_gate", "lambda_seg"):
            args += ["--" + key.replace("_", "-"), str(train[key])]
        if not model["use_residual"]:
            args += ["--no-residual"]
        if not model["use_cross_attention"]:
            args += ["--no-cross-attention"]
        if model["enable_condition_head"] and exp not in ("E1", "E2"):
            args += ["--enable-condition-head"]
        if exp == "E6" and train.get("annotations"):
            args += ["--annotations", str(train["annotations"])]
            if train.get("semantic_masks"):
                args += ["--enable-seg-head"]
            if train.get("audited_weather"):
                args += ["--audited-weather"]
        if nproc > 1:
            args += ["--distributed"]
        if resume:
            args += ["--resume", str(resume)]
        if max_steps:
            args += ["--max-batches", str(max_steps)]
        return args
    if exp in EXTERNAL:
        name = EXTERNAL[exp]
        args += ["scripts/evaluate.py", "--dataset", name, f"--{name}-root", str(roots[name])]
    else:
        script = "run_corruption_tests" if exp == "E7" else "evaluate_video"
        args += [f"scripts/{script}.py", "--flir-root", str(roots["flir"])]
    if exp not in EXTERNAL:
        args.append("--full")
    return args + ["--num-workers", str(config["hardware"].get("num_workers", 2)),
                   "--checkpoint", str(checkpoint or output / "E6/checkpoints/best.pt"),
                   "--output-dir", str(output / exp)]


def zip_artifacts(output_dir, exp):
    base = Path(output_dir)
    members = sorted(p for p in (base / exp).rglob("*") if p.is_file())
    if not members:
        raise ValueError(f"No artifacts for {exp} in {base}")
    dest = base / f"kaggle_artifacts_{exp}.zip"
    with tempfile.NamedTemporaryFile(dir=base, delete=False) as temp:
        tmp = Path(temp.name)
    try:
        with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as bundle:
            for member in members:
                bundle.write(member, member.relative_to(base))
        os.replace(tmp, dest)
    finally:
        tmp.unlink(missing_ok=True)
    return dest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exp", required=True, choices=EXPS + COMPARISONS + ["all_baselines", "all"])
    parser.add_argument("--profile", choices=["local", "kaggle"], default="kaggle")
    parser.add_argument("--paths-config", default="configs/dataset.yaml")
    parser.add_argument("--config", default="configs/kaggle_t4x2.yaml")
    for name in MARKERS:
        parser.add_argument(f"--{name.replace('_', '-')}-dir")
    parser.add_argument("--output-dir", default="/kaggle/working/outputs", type=Path)
    parser.add_argument("--checkpoint", type=Path, help="Trained checkpoint for E7–E11")
    parser.add_argument("--resume", type=Path, help="Training state for the first selected baseline")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--max-steps", type=int, help="Limit batches per training epoch")
    parser.add_argument("--annotations", help="E6 audited labels CSV")
    parser.add_argument("--semantic-masks", action="store_true")
    parser.add_argument("--audited-weather", action="store_true")
    args = parser.parse_args()
    if args.annotations or args.semantic_masks or args.audited_weather:
        if args.exp not in ("E6", "all", "all_baselines") or bool(args.annotations) != (args.semantic_masks or args.audited_weather):
            parser.error("Select E6 and supply --annotations with --semantic-masks and/or --audited-weather")
    paths = yaml.safe_load(Path(args.paths_config).read_text())[args.profile]
    roots = resolve_roots(paths, {k: getattr(args, k + "_dir") for k in MARKERS})
    config = yaml.safe_load(Path(args.config).read_text())
    config["train"].update(annotations=args.annotations, semantic_masks=args.semantic_masks, audited_weather=args.audited_weather)
    training = BASELINE_EXPS + COMPARISONS
    exps = BASELINE_EXPS if args.exp == "all_baselines" else EXPS if args.exp == "all" else [args.exp]
    if args.resume and exps[0] not in training:
        parser.error("Use --checkpoint for evaluation")
    if args.checkpoint and all(exp in training for exp in exps):
        parser.error("Use --resume for training")
    if not args.dry_run:
        verify_roots(args.exp, roots)
        if not torch.cuda.is_available():
            parser.error("Training/evaluation on Kaggle requires CUDA. Use --dry-run to inspect commands.")
        args.output_dir.mkdir(parents=True, exist_ok=True)
    nproc = torch.cuda.device_count()
    deadline = time.monotonic() + config["safety"]["wall_clock_hours"] * 3600
    for exp in exps:
        remaining = deadline - time.monotonic()
        checkpoint = args.checkpoint or args.output_dir / "E6/checkpoints/best.pt"
        resume = args.resume if exp == exps[0] else None
        cmd = command(exp, roots, args.output_dir, config, nproc, remaining, resume, checkpoint, args.max_steps)
        print(shlex.join(cmd), flush=True)
        if args.dry_run:
            continue
        if remaining < 300:
            raise SystemExit(f"Session budget exhausted before {exp}")
        if shutil.disk_usage(args.output_dir).free / 1024**3 < config["safety"]["disk_guard_gb"]:
            raise SystemExit(f"Insufficient free space for {exp}")
        if exp not in training and not checkpoint.is_file():
            raise FileNotFoundError(checkpoint)
        last = args.output_dir / exp / "checkpoints/last.pt"
        if exp in training and last.exists() and not resume:
            parser.error(f"Existing run at {last}. Select --resume or another --output-dir.")
        subprocess.run(cmd, check=True, timeout=remaining)
        if exp in training and not last.is_file():
            raise FileNotFoundError(f"Training finished without {last}")
        if exp == "E6":
            destination = args.output_dir / "project_model.pt"
            export_project_model(last.with_name("best.pt"), destination)
            print(f"Project model saved to {destination}", flush=True)
        print(zip_artifacts(args.output_dir, exp), flush=True)


if __name__ == "__main__":
    main()
