"""Export source annotations and empty human-review fields to a new directory."""
import argparse
import csv
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.flir_dataset import FLIRDataset
from src.data.kaist_dataset import KAISTDataset
from src.data.llvip_dataset import LLVIPDataset
from src.data.m3fd_dataset import M3FDDataset
from src.data.visual_pairs import VisualPairs


def splits(name, root, scratch):
    if name == "llvip":
        yield LLVIPDataset(root, split="test", build_manifest=False)
    elif name in ("roadscene", "tno"):
        yield VisualPairs(name, root)
    else:
        for split in ("train", "val", "test"):
            if name == "flir":
                yield FLIRDataset(root, mode="paired", split=split, paired_splits_csv=str(scratch / "flir.csv"))
            elif name == "m3fd":
                yield M3FDDataset(root, split=split, build_manifest=False)
            else:
                yield KAISTDataset(root, split=split, build_manifest=False, partition_train=split != "test",
                                   imageset="test-all-20" if split == "test" else None)


def main():
    import yaml
    defaults = yaml.safe_load(Path("configs/dataset.yaml").read_text())["local"]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("data/labels"))
    for name in ("flir", "m3fd", "kaist", "llvip", "roadscene", "tno"):
        parser.add_argument(f"--{name}-root", type=Path, default=defaults.get(name, f"datasets/{name}"))
    args = parser.parse_args()
    dest = args.output_dir.resolve()
    if dest.exists():
        parser.error(f"{dest} exists. Select a new output folder to preserve any reviewed labels.")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as tmp:
        scratch = Path(tmp)
        sheets = scratch / "labels"
        sheets.mkdir()
        for name in ("flir", "m3fd", "kaist", "llvip", "roadscene", "tno"):
            root = getattr(args, name + "_root").resolve()
            visual = name in ("roadscene", "tno")
            with (sheets / f"{name}.csv").open("w", newline="", encoding="utf-8") as stream:
                writer = csv.writer(stream)
                writer.writerow(("sample_id", "split", "rgb_path", "thermal_path", "boxes_xyxy", "class_ids",
                                 "mask_path", "weather", "visibility"))
                for dataset in splits(name, root, scratch):
                    if not len(dataset):
                        raise ValueError(f"Empty {name} {dataset.split} under {root}")
                    for s in dataset.samples:
                        writer.writerow((s.sample_id, s.split, Path(s.rgb_path).relative_to(root).as_posix(),
                                         Path(s.thermal_path).relative_to(root).as_posix(),
                                         "" if visual else json.dumps(s.boxes_xyxy, separators=(",", ":")),
                                         "" if visual else json.dumps(s.labels), "", "", ""))
                    print(f"{name} {dataset.split}: {len(dataset)} pairs", flush=True)
        sheets.rename(dest)


if __name__ == "__main__":
    main()
