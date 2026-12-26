"""Run reproducible, restartable GPU experiments. Development stages use validation only."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import statistics
import subprocess
import sys
from zipfile import ZipFile, ZIP_DEFLATED

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.compare_detectors import METHODS
from src.engine.checkpoint import _source_commit, source_fingerprint
import torch

EXPERIMENTS = ("E1", "E2", "E3", "E4", "E5", "E6")
CHANGES = {
    "control": [],
    "alignment": ["--align-flir"],
    "source": ["--sampling", "source"],
    "sampling": ["--sampling", "source-class"],
    "geometry": ["--geometric"],
    "giou": ["--box-loss", "giou"],
    "diou": ["--box-loss", "diou"],
    "p2": ["--p2"],
    "resnet34": ["--backbone", "resnet34"],
    "resnet50": ["--backbone", "resnet50"],
}
METRICS = ("map@0.5", "map@0.75", "map@0.5:0.95", "precision", "recall", "f1")


def run(script, *arguments):
    command = [sys.executable, "-u", f"scripts/{script}.py", *map(str, arguments)]
    print(" ".join(command), flush=True)
    subprocess.run(command, check=True)


def summarize(rows, folder):
    groups = defaultdict(list)
    for row in rows:
        groups[row["variant"], row["dataset"], row["fold"]].append(row)
    summary = []
    for (variant, dataset, fold), records in groups.items():
        item = dict(variant=variant, dataset=dataset, fold=fold, seeds=[r["seed"] for r in records])
        for key in METRICS:
            values = [r[key] for r in records if r[key] is not None]
            if values:
                item[key] = dict(mean=statistics.mean(values), population_sd=statistics.pstdev(values))
        summary.append(item)
    (folder / "summary.json").write_text(json.dumps(dict(runs=rows, by_seed_group=summary), indent=2))


def archive(folder):
    """Exclude raw frames, working directories, model binaries and unrelated files."""
    report = folder / "reports.zip"
    with ZipFile(report.with_suffix(".zip.part"), "w", compression=ZIP_DEFLATED) as bundle:
        for file in sorted(folder.rglob("*")):
            relative = file.relative_to(folder)
            if any(part.startswith("work.") for part in relative.parts) or file.is_symlink():
                continue
            if file.is_file() and (file.suffix in (".json", ".csv") or file.name == "reliability.png"):
                bundle.write(file, relative)
    report.with_suffix(".zip.part").replace(report)
    print(f"Reports: {report}")


def report(args):
    """Evaluate a frozen export and bundle its training history and evaluation metadata."""
    root = args.output_dir
    checkpoint = root / "project_model.pt"
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    config = saved["config"]
    folder = root / "E6" / "evaluation" / f"v2-{args.split}"
    folder.mkdir(parents=True, exist_ok=True)
    metadata = {k: saved[k] for k in ("epoch", "best_metric", "provenance", "config")}
    metadata.update(evaluator_commit=_source_commit(), evaluator_sha256=source_fingerprint(),
                    confidence=args.confidence, batch_size=args.batch_size, annotations=args.annotations,
                    smoke=args.smoke_test, split=args.split)
    manifest = folder / "checkpoint.json"
    if manifest.exists() and json.loads(manifest.read_text()) != metadata:
        raise ValueError("A different evaluation exists here. Use a separate copy of the run.")
    manifest.write_text(json.dumps(metadata, indent=2))
    del saved
    datasets = ["flir", "m3fd", "kaist"]
    if args.split == "test":
        datasets.append("llvip")
    if config.get("segmentation_supervision") == "fmb":
        datasets.append("fmb")
    base = ["--checkpoint", checkpoint, "--split", args.split, "--batch-size", args.batch_size,
            "--num-workers", 0, "--confidence", args.confidence]
    if args.smoke_test:
        base.extend(["--max-batches", 1])
    for name in datasets:
        options = []
        if name == "flir":
            options.extend(["--profile-inference", "--failure-cases", 20])
        if args.split == "val" and name != "fmb":
            options.append("--sweep-confidence")
        if name == "fmb":
            options.extend(["--fmb-root", args.fmb_root])
        elif args.annotations and (Path(args.annotations) / f"{name}.csv").is_file():
            options.extend(["--annotations", Path(args.annotations) / f"{name}.csv"])
        path = folder / name
        if not (path / f"{name}_{args.split}_metrics.json").is_file():
            run("evaluate", *base, "--dataset", name, "--output-dir", path, *options)
    if config.get("condition_supervision") == "simulated_weather":
        run("evaluate", *base, "--dataset", "flir", "--output-dir", folder / "simulated", "--simulate-weather")
    run("run_corruption_tests", "--checkpoint", checkpoint, "--split", args.split,
        "--output-dir", folder / "degradation", "--num-workers", 0, "--batch-size", args.batch_size,
        *(["--max-samples", 2] if args.smoke_test else ["--full"]))
    if args.split == "val":
        run("export_onnx", "--device", "cpu", "--checkpoint", checkpoint, "--output", root / "model.onnx",
            "--require-parity")
        (folder / "onnx.json").write_text(json.dumps(dict(parity=True, input_size=config["input_size"])))
    archive(root)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("folds", "ablate", "matched", "references", "archive", "report"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--input-size", type=int, default=640)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--accum-steps", type=int, help="Batches per optimizer update for folds, ablate and matched (default 8)")
    parser.add_argument("--prefetch", action="store_true", help="Prepare the next batch in a CPU thread during training and validation")
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--variants", nargs="+", help="Restrict a stage to named variants")
    parser.add_argument("--yolo11s-weights", type=Path, help="Use the official COCO yolo11s.pt in YOLO references")
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--confidence", type=float, default=.05)
    parser.add_argument("--fmb-root", default="outputs/FMB")
    parser.add_argument("--annotations", help="Directory with audited per-dataset labels for the report")
    args = parser.parse_args()
    if args.yolo11s_weights and args.stage != "references":
        parser.error("--yolo11s-weights applies to the references stage")
    native_study = args.stage in ("folds", "ablate", "matched")
    if not native_study and (args.accum_steps is not None or args.prefetch):
        parser.error("--accum-steps and --prefetch apply to folds, ablate and matched")
    if args.accum_steps is None:
        args.accum_steps = 8
    if min(args.batch_size, args.accum_steps) < 1:
        parser.error("Batch size and accumulation steps must be positive")
    if args.stage == "report":
        if not .05 <= args.confidence <= 1:
            parser.error("Use confidence in [0.05, 1]")
        if args.annotations and not Path(args.annotations).is_dir():
            parser.error("--annotations needs a directory of reviewed per-dataset CSVs")
        report(args)
        return
    testing = args.split == "test"
    if testing and args.stage not in ("matched", "references"):
        parser.error("Holdout scoring requires a frozen matched, references or report run")
    if args.stage == "archive":
        if not args.output_dir.is_dir():
            parser.error("Pass an existing result directory")
        archive(args.output_dir)
        return
    options = {"folds": tuple(CHANGES), "ablate": tuple(CHANGES),
               "matched": EXPERIMENTS, "references": METHODS}[args.stage]
    variants = list(args.variants or (("control", "alignment") if args.stage == "folds" else options))
    if set(variants) - set(options) or len(variants) != len(set(variants)):
        parser.error(f"Choose distinct variants from {options}")
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("Seeds must be distinct")
    destination = args.output_dir / args.stage
    plan = destination / "plan.json"
    if testing and not plan.is_file():
        parser.error("Run the validation study before scoring its frozen checkpoints")
    destination.mkdir(parents=True, exist_ok=True)
    protocol = dict(stage=args.stage, source_sha256=source_fingerprint(), epochs=1 if args.smoke_test else args.epochs, seeds=args.seeds,
                    variants=variants, batch_size=args.batch_size, input_size=args.input_size,
                    smoke=args.smoke_test, split="val")
    if native_study:
        protocol.update(accum_steps=args.accum_steps, prefetch=args.prefetch)
    if args.yolo11s_weights:
        if not any(variant.startswith("yolo-") for variant in variants):
            parser.error("--yolo11s-weights requires at least one YOLO variant")
        from src.models.comparison import YOLO11S_SHA256
        protocol["yolo11s_sha256"] = YOLO11S_SHA256
    if plan.exists():
        previous = json.loads(plan.read_text())
        if native_study:
            # Earlier plans always accumulated eight batches without threaded loading.
            previous.setdefault("accum_steps", 8)
            previous.setdefault("prefetch", False)
        if previous != protocol:
            parser.error("Changed protocol. Choose a new output directory.")
    else:
        plan.write_text(json.dumps(protocol, indent=2))
    if native_study and not testing:
        print(f"Batch {args.batch_size} × {args.accum_steps} accumulation steps = "
              f"{args.batch_size * args.accum_steps} pairs per full update, prefetch={args.prefetch}", flush=True)
    summary_dir = destination
    if testing:
        # Check all winners before evaluating any holdout frames.
        summary_dir = destination / "test"
        for seed in args.seeds:
            for variant in variants:
                trial = destination / f"seed-{seed}" / "standard" / variant / variant
                results = trial if args.stage == "references" else trial / "evaluation/val/flir"
                if not (trial / "checkpoints/best.pt").exists() or not (results / "flir_val_metrics.json").exists():
                    parser.error(f"Validation is incomplete in {trial}")
        summary_dir.mkdir(exist_ok=True)
    rows = []
    for seed in args.seeds:
        for fold in (range(3) if args.stage == "folds" else [None]):
            for variant in variants:
                folder = destination / f"seed-{seed}" / (f"fold-{fold}" if fold is not None else "standard") / variant
                exp = variant if args.stage in ("matched", "references") else "E6"
                trial = folder / exp
                last = trial / "checkpoints/last.pt"
                best = trial / "checkpoints/best.pt"
                mixed = args.stage == "ablate"
                sources = ("flir", "m3fd", "kaist") if mixed else ("flir",)
                common = ["--seed", seed, "--input-size", args.input_size, "--epochs", protocol["epochs"],
                          "--batch-size", args.batch_size, "--num-workers", 0, "--output-dir", folder]
                if args.smoke_test:
                    common.extend(["--max-batches", 1])
                if last.exists() and not testing:
                    common.extend(["--resume", last])
                if args.stage == "references":
                    if not (trial / f"flir_{args.split}_metrics.json").exists():
                        mode = "--test-only" if testing else "--validation-only"
                        if args.yolo11s_weights and variant.startswith("yolo-"):
                            common.extend(["--yolo11s-weights", args.yolo11s_weights])
                        run("compare_detectors", "--method", variant, mode, *common)
                elif not testing:
                    training = ["--exp", exp, "--dataset", "mixed" if mixed else "flir", "--paired-baselines",
                                "--backbone-weights", "random" if args.smoke_test else "imagenet",
                                "--fpn-channels", 128, "--accum-steps", args.accum_steps, "--no-time-limit", "--dense-detection",
                                "--patience", 0 if args.stage == "matched" else 12, *CHANGES.get(variant, [])]
                    if args.prefetch:
                        training.append("--prefetch")
                    if fold is not None:
                        training.extend(["--flir-fold", fold])
                    if not (trial / "trained.json").exists():
                        run("train", *training, *common)
                        if not best.is_file():
                            raise RuntimeError(f"Missing validation checkpoint in {trial}")
                        (trial / "trained.json").write_text(json.dumps(protocol, indent=2))
                for name in sources:
                    metrics_dir = trial if args.stage == "references" else trial / "evaluation" / args.split / name
                    metrics_file = metrics_dir / f"{name}_{args.split}_metrics.json"
                    if not metrics_file.exists():
                        run("evaluate", "--dataset", name, "--split", args.split, "--checkpoint", best,
                            "--output-dir", metrics_dir, "--batch-size", args.batch_size, "--num-workers", 0,
                            *(["--max-batches", 1] if args.smoke_test else []))
                    metrics = json.loads(metrics_file.read_text())
                    rows.append(dict(variant=variant, dataset=name, seed=seed, fold=fold, split=args.split,
                                     images=metrics["num_images"], **{k: metrics[k] for k in METRICS}))
                summarize(rows, summary_dir)
    archive(destination)


if __name__ == "__main__":
    main()
