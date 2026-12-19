"""Supervised workstation experiment using paired FLIR, M3FD and KAIST."""
from .base_dataset import RGBTBaseDataset
from .flir_dataset import FLIRDataset
from .kaist_dataset import KAISTDataset
from .m3fd_dataset import M3FDDataset


class MixedPairs(RGBTBaseDataset):
    def __init__(self, roots, split, input_size, flir_fold=None):
        self.flir_fold = flir_fold
        self.roots = roots
        self.source_sizes = {}
        self.annotated_classes = {}
        super().__init__("mixed", split, input_size)

    def _build_samples(self):
        samples = []
        for name, adapter in (("flir", FLIRDataset), ("m3fd", M3FDDataset), ("kaist", KAISTDataset)):
            options = {"mode": "paired", "flir_fold": self.flir_fold, "paired_splits_csv": None} if name == "flir" else {"build_manifest": False}
            if name == "kaist":
                options["partition_train"] = True
            ds = adapter(self.roots[name], split=self.split, input_size=self.input_size, **options)
            if name == "flir":
                self.video_splits = ds.video_splits
            if not len(ds) or not any(s.labels for s in ds.samples):
                raise ValueError(f"No usable {name} detection labels for {self.split} under {self.roots[name]}")
            self.annotated_classes[name] = list(ds.annotated_classes)
            self.source_sizes[name] = len(ds)
            samples.extend(ds.samples)
        return samples

    def __getitem__(self, index):
        item = super().__getitem__(index)
        item["annotated_classes"] = self.annotated_classes[item["dataset"]]
        return item
