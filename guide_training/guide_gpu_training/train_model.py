#!/usr/bin/env python3
"""Train the main E6 RGB-thermal model on one NVIDIA GPU and export project_model.pt."""
import argparse
from pathlib import Path
import subprocess
import sys

from src.engine.options import add_experiment_options


PROJECT = Path(__file__).resolve().parent

# Paths on the training PC. For another drive, use e.g. Path("D:/Datasets").
DATASETS_DIR = PROJECT / "datasets"
FLIR_ROOT = PROJECT / "Teledyne FLIR ADAS Dataset"
M3FD_ROOT = DATASETS_DIR / "M3FD_Detection-001"
KAIST_ROOT = DATASETS_DIR / "kaist-cvpr15"
LLVIP_ROOT = DATASETS_DIR / "LLVIP"
ROADSCENE_ROOT = DATASETS_DIR / "roadscene"
TNO_ROOT = DATASETS_DIR / "tno"
LABELS_DIR = PROJECT / "data" / "labels"
OUTPUT_DIR = PROJECT / "outputs"

# Set True for the six-dataset workflow when running this file without flags.
RUN_ALL_DATASETS = False


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--flir-root", type=Path, default=FLIR_ROOT,
                        help="Extracted FLIR ADAS v2 folder containing video_rgb_test and video_thermal_test")
    parser.add_argument("--training-data", choices=("mixed", "flir", "m3fd", "kaist"), default="mixed",
                        help="Select mixed, FLIR-only, M3FD-only or KAIST-only detection training")
    parser.add_argument("--exp", choices=("E6", "E4"), default="E6", help="Adaptive model or fixed-fusion control")
    parser.add_argument("--m3fd-root", type=Path, default=M3FD_ROOT)
    parser.add_argument("--kaist-root", type=Path, default=KAIST_ROOT)
    parser.add_argument("--all-datasets", action="store_true", default=RUN_ALL_DATASETS,
                        help="Use the configured paths for paired pretraining, mixed detection and post-training evaluation")
    parser.add_argument("--llvip-root", type=Path, help="Evaluate pedestrians on LLVIP test after export")
    parser.add_argument("--roadscene-root", type=Path, help="Measure fusion weights after export")
    parser.add_argument("--tno-root", type=Path, help="Measure fusion weights after export")
    parser.add_argument("--pretrain-epochs", type=int,
                        help="RoadScene/TNO encoder pretraining epochs (one with --all-datasets, otherwise zero)")
    parser.add_argument("--output-dir", type=Path, help="Destination for the model and training checkpoints")
    parser.add_argument("--epochs", type=int, default=200, help="Maximum supervised training epochs")
    parser.add_argument("--patience", type=int, default=25, help="Epochs without a better validation checkpoint before stopping (0 disables)")
    parser.add_argument("--backbone-weights", choices=("imagenet", "random"), default="imagenet",
                        help="Initialize fresh runs with torchvision ImageNet weights or train from scratch")
    parser.add_argument("--matched-budget", action="store_true", help="Limit each mixed epoch to the FLIR-only step count for controlled comparisons")
    parser.add_argument("--batch-size", type=int, default=2, help="Image pairs per GPU batch")
    parser.add_argument("--accum-steps", type=int, default=8, help="Batches per optimizer update")
    parser.add_argument("--num-workers", type=int, default=2,
                        help="Data-loader workers for training, validation and LLVIP evaluation. Use 0 for limited shared memory.")
    parser.add_argument("--input-size", type=int, default=640, help="Input side length in pixels")
    parser.add_argument("--resume", action="store_true", help="Continue the selected experiment in the output folder")
    parser.add_argument("--smoke-test", action="store_true", help="Run one training and one validation batch in a separate output folder by default")
    parser.add_argument("--annotations", type=Path, help="Reviewed task-label CSV or folder of per-dataset CSVs")
    parser.add_argument("--semantic-masks", action="store_true", help="Train semantic segmentation using the CSV masks")
    parser.add_argument("--audited-weather", action="store_true", help="Train weather and visibility using the CSV labels")
    add_experiment_options(parser)
    args = parser.parse_args()

    if args.all_datasets:
        if args.training_data != "mixed":
            parser.error("--all-datasets requires --training-data mixed")
        args.llvip_root = args.llvip_root or LLVIP_ROOT
        args.roadscene_root = args.roadscene_root or ROADSCENE_ROOT
        args.tno_root = args.tno_root or TNO_ROOT
    if args.pretrain_epochs is None:
        args.pretrain_epochs = 1 if args.all_datasets else 0
    if args.semantic_masks or args.audited_weather:
        args.annotations = args.annotations or LABELS_DIR
    if min(args.epochs, args.batch_size, args.accum_steps) < 1 or args.input_size < 32 or args.num_workers < 0:
        parser.error("Use positive epochs, batch size and accumulation steps, nonnegative workers, and an input size of at least 32")
    if args.pretrain_epochs < 0 or (args.pretrain_epochs and args.batch_size < 2):
        parser.error("Use nonnegative pretraining epochs and at least two pairs per contrastive batch")
    if args.patience < 0:
        parser.error("Use nonnegative --patience")
    if bool(args.annotations) != (args.semantic_masks or args.audited_weather):
        parser.error("Supply --annotations with --semantic-masks and/or --audited-weather")
    root = args.flir_root.expanduser().resolve()
    if args.training_data in ("mixed", "flir"):
        for required in ("video_rgb_test/data", "video_rgb_test/coco.json", "video_thermal_test/data"):
            if not (root / required).exists():
                parser.error(f"Missing {root / required}. Set --flir-root to the extracted FLIR ADAS v2 folder.")
    if args.training_data == "mixed":
        for folder, markers, option in ((args.m3fd_root, ("Annotation", "Vis", "Ir"), "--m3fd-root"),
                                        (args.kaist_root, ("images", "annotations-xml-new", "imageSets/train-all-20.txt"), "--kaist-root")):
            for marker in markers:
                if not (folder.expanduser() / marker).exists():
                    parser.error(f"Missing {marker} under {folder}. Check {option} or select --training-data flir.")

    output = OUTPUT_DIR.expanduser().resolve()
    if args.smoke_test:
        output /= "smoke"
    if args.output_dir is not None:
        output = args.output_dir.expanduser().resolve()
    last = output / args.exp / "checkpoints/last.pt"
    project_model = output / "project_model.pt"
    if args.resume and not last.is_file():
        parser.error(f"No training checkpoint at {last}")
    if not args.resume and (last.exists() or last.with_name("best.pt").exists()
                            or (args.exp == "E6" and project_model.exists())):
        parser.error(f"Existing model in {output}. Use --resume or choose a fresh --output-dir.")

    import torch
    from src.engine.checkpoint import export_project_model

    if not torch.cuda.is_available():
        parser.error("PyTorch cannot access the NVIDIA GPU. Check the driver and install CUDA-enabled PyTorch.")
    print(f"Training {args.exp} ({args.training_data}) on {torch.cuda.get_device_name(0)}\nOutputs: {output}", flush=True)
    command = [sys.executable, "-u", str(PROJECT / "scripts/train.py"), "--exp", args.exp, "--dataset", args.training_data,
               "--device", "cuda", "--no-time-limit", "--dense-detection", "--patience", str(args.patience),
               "--backbone-weights", args.backbone_weights, "--flir-root", str(root), "--output-dir", str(output),
               "--fpn-channels", "128", "--input-size", str(args.input_size), "--batch-size", str(args.batch_size),
               "--accum-steps", str(args.accum_steps), "--num-workers", str(args.num_workers),
               "--epochs", str(1 if args.smoke_test else args.epochs)]
    for field in ("backbone", "box_loss", "sampling", "lr_patience", "flir_fold", "selection_metric"):
        value = getattr(args, field)
        if value is not None:
            command.extend(["--" + field.replace("_", "-"), str(value)])
    for flag in ("align_flir", "geometric", "simulate_weather", "p2", "prefetch"):
        if getattr(args, flag):
            command.append("--" + flag.replace("_", "-"))
    if args.fmb_root:
        command.extend(["--fmb-root", str(Path(args.fmb_root).expanduser().resolve())])
    if args.matched_budget:
        command.append("--matched-budget")
    if args.training_data == "mixed":
        command.extend(["--m3fd-root", str(args.m3fd_root.expanduser().resolve()),
                        "--kaist-root", str(args.kaist_root.expanduser().resolve())])
    elif args.training_data == "m3fd":
        command.extend(["--m3fd-root", str(args.m3fd_root.expanduser().resolve())])
    elif args.training_data == "kaist":
        command.extend(["--kaist-root", str(args.kaist_root.expanduser().resolve())])
    if args.smoke_test:
        command.extend(["--max-batches", "1"])
    if args.pretrain_epochs:
        command.extend(["--pretrain-epochs", str(1 if args.smoke_test else args.pretrain_epochs)])
        for name, default in (("roadscene", ROADSCENE_ROOT), ("tno", TNO_ROOT)):
            folder = getattr(args, name + "_root") or default
            command.extend([f"--{name}-root", str(folder.expanduser().resolve())])
    if args.annotations:
        command.extend(["--annotations", str(args.annotations.expanduser().resolve())])
    if args.semantic_masks:
        command.append("--enable-seg-head")
    if args.audited_weather:
        command.append("--audited-weather")
    if args.resume:
        command.extend(["--resume", str(last)])
    subprocess.run(command, cwd=PROJECT, check=True)
    best = last.with_name("best.pt")
    if args.exp == "E6":
        export_project_model(best, project_model)
        best = project_model
    print(f"Best-validation {args.exp} model: {best}", flush=True)
    eval_dir = output / args.exp / "evaluation"
    if args.llvip_root:
        cmd = [sys.executable, "scripts/evaluate.py", "--checkpoint", str(best), "--dataset", "llvip",
               "--split", "test", "--llvip-root", str(args.llvip_root.expanduser().resolve()),
               "--batch-size", str(args.batch_size), "--num-workers", str(args.num_workers),
               "--output-dir", str(eval_dir / "llvip")]
        if args.smoke_test:
            cmd.extend(["--max-batches", "1"])
        subprocess.run(cmd, cwd=PROJECT, check=True)
    if args.roadscene_root or args.tno_root:
        cmd = [sys.executable, "scripts/evaluate_fusion_pairs.py", "--checkpoint", str(best),
               "--output", str(eval_dir / "fusion_ratios.csv")]
        for dataset in ("roadscene", "tno"):
            folder = getattr(args, dataset + "_root")
            if folder:
                cmd.extend([f"--{dataset}-root", str(folder.expanduser().resolve())])
        subprocess.run(cmd, cwd=PROJECT, check=True)


if __name__ == "__main__":
    main()
