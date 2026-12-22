"""Compare E6 training throughput on paired FLIR without touching any study."""
import argparse
from pathlib import Path
import subprocess
import sys
import tempfile

import torch


ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke-test", action="store_true",
                        help="Check the pipeline with a single prefetched batch of four pairs")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("Run this benchmark on the CUDA training machine.")
    outputs = ROOT / "outputs"
    outputs.mkdir(exist_ok=True)
    logs = Path(tempfile.mkdtemp(prefix="batch-benchmark-", dir=outputs))
    print(f"{torch.cuda.get_device_name(0)} | E6 P2 at 640 | logs in {logs}", flush=True)
    # Warm up for one epoch, then time the same 128 pairs and 8 updates per setting.
    settings = [(2, False), (2, True), (4, True), (8, True), (16, True)]
    epochs = 2
    if args.smoke_test:
        settings = [(4, True)]
        epochs = 1
    for batch, prefetch in settings:
        flags = ["--batch-size", str(batch), "--accum-steps", str(16 // batch)]
        if prefetch:
            flags.append("--prefetch")
        print(" ".join(flags), flush=True)
        log = logs / f"batch-{batch}{'-prefetch' if prefetch else ''}.log"
        with tempfile.TemporaryDirectory(dir=logs) as scratch, log.open("w") as stream:
            command = [
                sys.executable, "-u", "scripts/train.py", "--device", "cuda",
                "--exp", "E6", "--dataset", "flir", "--flir-fold", "0", "--paired-baselines",
                "--p2", "--fpn-channels", "128", "--input-size", "640", "--dense-detection",
                "--backbone-weights", "random", "--seed", "42", "--num-workers", "0",
                "--epochs", str(epochs), "--max-batches", str(1 if args.smoke_test else 128 // batch),
                "--selection-metric", "loss",
                "--output-dir", scratch, *flags,
            ]
            result = subprocess.run(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT)
        output = log.read_text()
        if result.returncode:
            if not args.smoke_test and batch > 2 and "CUDA out of memory" in output:
                print(f"Out of GPU memory at batch {batch}. Stopping the sweep. See {log}")
                break
            raise SystemExit(f"Training failed. See {log}\n{output[-1200:]}")
        speed = [line for line in output.splitlines() if line.startswith(f"[train speed] epoch={epochs} ")]
        if not speed:
            raise SystemExit(f"Missing CUDA measurements in {log}")
        print(speed[0], flush=True)


if __name__ == "__main__":
    main()
