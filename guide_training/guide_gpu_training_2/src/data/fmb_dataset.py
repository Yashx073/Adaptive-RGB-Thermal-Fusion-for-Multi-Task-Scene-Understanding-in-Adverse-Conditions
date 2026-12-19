"""Read the authors' original FMB archives without extracting or relabeling pixels."""
from io import BytesIO
import os
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image
from torch.utils.data import ConcatDataset, Dataset

from .base_dataset import Sample


class FMBPairs(Dataset):
    dataset = "fmb"
    annotated_classes = []  # Semantic-only samples supply no detection negatives.

    def __init__(self, root, split):
        if split not in ("train", "val", "test"):
            raise ValueError("FMB split must be train, val or test")
        self.split = split
        folder = "test" if split == "test" else "train"
        self.path = Path(root) / f"{folder}.zip"
        self._archive = None
        with ZipFile(self.path) as archive:
            files = set(archive.namelist())
        ids = sorted(Path(name).name for name in files if name.startswith(f"{folder}/Label/")
                     and name.lower().endswith(".png"))
        if not ids:
            raise ValueError(f"Missing FMB label images in {self.path}")
        if split != "test":
            cut = int(.85 * len(ids))
            ids = ids[:cut] if split == "train" else ids[cut:]
        self.samples = []
        for name in ids:
            rgb, thermal, mask = (f"{folder}/{source}/{name}" for source in ("Visible", "Infrared", "Label"))
            if not {rgb, thermal, mask}.issubset(files):
                raise ValueError(f"Incomplete FMB triplet for {name}")
            self.samples.append(Sample(f"fmb/{folder}/{name}", rgb, thermal, dataset="fmb", split=split,
                                       has_boxes=False, has_mask=True, mask_path=mask))

    def __len__(self):
        return len(self.samples)

    def __getstate__(self):
        return dict(self.__dict__, _archive=None)

    def __getitem__(self, index):
        if self._archive is None or self._pid != os.getpid():
            self._archive = ZipFile(self.path)
            self._pid = os.getpid()
        sample = self.samples[index]

        def read(name):
            with Image.open(BytesIO(self._archive.read(name))) as image:
                return image.copy()

        rgb, thermal, mask = read(sample.rgb_path), read(sample.thermal_path), read(sample.mask_path)
        ids = np.asarray(mask)
        if (ids.ndim != 2 or ids.dtype.kind not in "ui" or ids.max() >= 15
                or rgb.size != thermal.size or mask.size != rgb.size):
            raise ValueError(f"Invalid FMB mask or image dimensions for {sample.sample_id}")
        return dict(sample.to_dict(), rgb=rgb.convert("RGB"), thermal=thermal.convert("L"),
                    mask=Image.fromarray(ids.astype(np.uint8)), annotated_classes=[])


class JointPairs(ConcatDataset):
    """Join independent datasets without attaching one scene's labels to another."""
    def __init__(self, detection, semantic):
        super().__init__([detection, semantic])
        self.split = detection.split
        self.samples = detection.samples + semantic.samples
