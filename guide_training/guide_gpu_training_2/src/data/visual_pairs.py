"""Unique visible/IR pairs in the RoadScene and TNO prediction lists."""
from pathlib import Path

from .base_dataset import RGBTBaseDataset, Sample


class VisualPairs(RGBTBaseDataset):
    def __init__(self, name, root, split="visual"):
        self.root = Path(root)
        super().__init__(name, split)

    def _build_samples(self):
        listing = "train.txt" if self.split == "train" else "pred.txt"
        names = (self.root / "meta" / listing).read_text().split()
        samples = []
        for name in dict.fromkeys(names):
            rgb, thermal = self.root / "vi" / name, self.root / "ir" / name
            if not rgb.is_file() or not thermal.is_file():
                raise FileNotFoundError(f"Incomplete {self.dataset} pair: {name}")
            samples.append(Sample(f"{self.dataset}/visual/{name}", str(rgb), str(thermal),
                                  dataset=self.dataset, split=self.split, scene_condition="", has_boxes=False))
        if not samples:
            raise ValueError(f"Empty {self.dataset} prediction list under {self.root}")
        return samples
