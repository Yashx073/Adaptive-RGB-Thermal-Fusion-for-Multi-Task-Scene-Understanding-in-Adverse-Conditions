"""Join audited labels to an adapter by sample ID, before geometric transforms."""
import csv
from pathlib import Path

import numpy as np
from PIL import Image
from torch.utils.data import Dataset


WEATHER = ("clear", "fog", "rain", "snow", "smoke", "dust")
SIMULATED = ("unaltered", "darkness", "fog", "rain", "snow", "smoke", "dust")


class AnnotatedPairs(Dataset):
    def __init__(self, base, manifest, *, masks=False, weather=False, labelled_only=True):
        self.base = base
        self.split = base.split
        path = Path(manifest)
        required = {"sample_id"}
        if masks:
            required.add("mask_path")
        if weather:
            required.update(("weather", "visibility"))
        labels = {}
        sources = ([path / f"{name}.csv" for name in sorted({s.dataset for s in base.samples})]
                   if path.is_dir() else [path])
        for source in sources:
            with source.open(newline="", encoding="utf-8-sig") as handle:
                reader = csv.DictReader(handle)
                if not required.issubset(reader.fieldnames or []):
                    raise ValueError(f"{source} needs columns {sorted(required)}")
                for row in reader:
                    key = row["sample_id"].strip()
                    if not key or key in labels:
                        raise ValueError(f"Missing or duplicate sample_id {key!r}")
                    if masks and row.get("mask_path"):
                        row["mask_path"] = source.parent / row["mask_path"]
                    labels[key] = row

        self.indices = []
        self.labels = {}
        for i, sample in enumerate(base.samples):
            key = sample.sample_id
            row = labels.get(key, {})
            annotation = {}
            if masks and row.get("mask_path"):
                mask = row["mask_path"]
                if not mask.is_file():
                    raise FileNotFoundError(mask)
                annotation["mask_path"] = mask
            if weather and (row.get("weather") or row.get("visibility")):
                if row.get("weather") not in WEATHER:
                    raise ValueError(f"Invalid weather for {key}. Expected one of {WEATHER}")
                visibility = float(row["visibility"])
                if not 0 <= visibility <= 1:
                    raise ValueError(f"Expected normalized visibility in [0,1] for {key}")
                annotation.update(weather=row["weather"], visibility=visibility)
            complete = (not masks or "mask_path" in annotation) and (not weather or "weather" in annotation)
            if complete or not labelled_only:
                self.indices.append(i)
            if annotation:
                self.labels[key] = annotation
        if not self.labels or not self.indices:
            raise ValueError(f"No matching annotations for {base.dataset} {base.split}")

    @property
    def samples(self):
        return [self.base.samples[i] for i in self.indices]

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        item = self.base[self.indices[index]]
        annotation = self.labels.get(item["sample_id"], {})
        item.update(annotation)
        if "mask_path" in annotation:
            with Image.open(annotation["mask_path"]) as mask:
                values = np.asarray(mask)
                if item["rgb"] is None or mask.size != item["rgb"].size:
                    raise ValueError(f"Mask must match native RGB dimensions for {item['sample_id']}")
                if values.ndim != 2 or values.dtype.kind not in "ui":
                    raise ValueError("Semantic mask must contain a single plane of integer class IDs")
                valid = values != 255
                if not valid.any() or values[valid].min() < 0 or values[valid].max() > 15:
                    raise ValueError("Semantic mask needs labelled pixels in 0..15 (255 means ignore)")
                item["mask"] = Image.fromarray(values.astype(np.uint8))
                item["has_mask"] = True
        return item
