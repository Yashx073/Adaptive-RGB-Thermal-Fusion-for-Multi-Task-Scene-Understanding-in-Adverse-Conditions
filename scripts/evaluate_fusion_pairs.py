"""Measure per-image fusion weights on unlabeled RoadScene/TNO pairs."""
import argparse
import csv
import json
import os
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.corruptions import corrupt_rgb, corrupt_thermal
from src.data.transforms import TransformPipeline
from src.data.visual_pairs import VisualPairs
from src.engine.checkpoint import inference_model, result_provenance
from src.data.class_mapping import taxonomy_version


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--roadscene-root", type=Path)
    parser.add_argument("--tno-root", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not (args.roadscene_root or args.tno_root):
        parser.error("Supply --roadscene-root and/or --tno-root")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, config = inference_model(args.checkpoint, device=device)
    stats = json.loads(Path("data/thermal_stats.json").read_text())
    transform = TransformPipeline(config.get("input_size", 512), "val", thermal_mean=stats["mean"],
                                  thermal_std=stats["std"], thermal_normalization=config.get("thermal_normalization", "legacy"))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    tmp = NamedTemporaryFile("w", dir=args.output.parent, newline="", encoding="utf-8", delete=False)
    try:
        with tmp, torch.inference_mode():
            writer = csv.writer(tmp)
            writer.writerow(("dataset", "sample_id", "condition", "rgb_percent", "thermal_percent"))
            for name, root in (("roadscene", args.roadscene_root), ("tno", args.tno_root)):
                if root is None:
                    continue
                for sample in VisualPairs(name, root):
                    for condition in ("original", "rgb_darkness", "thermal_contrast_compression"):
                        item = sample.copy()
                        if condition == "rgb_darkness":
                            item["rgb"], _ = corrupt_rgb(item["rgb"], "darkness", "high", seed=42)
                        if condition == "thermal_contrast_compression":
                            item["thermal"], _ = corrupt_thermal(item["thermal"], "contrast_compress", "high", seed=42)
                        batch = transform(item)
                        out = model(batch["rgb"][None].to(device), batch["thermal"][None].to(device))
                        writer.writerow((name, sample["sample_id"], condition,
                                         out["sample_ratio_r"].item(), out["sample_ratio_t"].item()))
        os.replace(tmp.name, args.output)
        provenance = result_provenance(config)
        provenance["taxonomy_version"] = provenance.get("taxonomy_version", taxonomy_version())
        provenance["checkpoint"] = str(args.checkpoint)
        Path(args.output).with_name("provenance.json").write_text(json.dumps(provenance, indent=2))
    finally:
        Path(tmp.name).unlink(missing_ok=True)
    print(f"Fusion measurements saved to {args.output}")


if __name__ == "__main__":
    main()
