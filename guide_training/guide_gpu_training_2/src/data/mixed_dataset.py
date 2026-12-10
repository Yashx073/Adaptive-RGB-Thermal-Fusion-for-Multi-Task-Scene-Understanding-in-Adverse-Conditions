"""Supervised workstation experiment using paired FLIR, M3FD and KAIST."""
from .base_dataset import RGBTBaseDataset
from .flir_dataset import FLIRDataset
from .kaist_dataset import KAISTDataset
from .m3fd_dataset import M3FDDataset


class MixedPairs(RGBTBaseDataset):
    def __init__(self, roots, split, input_size):
        self.roots = roots
        self.source_sizes = {}
        self.annotated_classes = {}
        super().__init__("mixed", split, input_size)

    def _build_samples(self):
        samples = []
        for name, adapter in (("flir", FLIRDataset), ("m3fd", M3FDDataset), ("kaist", KAISTDataset)):
            options = {"mode": "paired"} if name == "flir" else {"build_manifest": False}
            if name == "kaist":
                options["partition_train"] = True
            ds = adapter(self.roots[name], split=self.split, input_size=self.input_size, **options)
            if not len(ds) or not any(s.labels for s in ds.samples):
                raise ValueError(f"No usable {name} detection labels for {self.split} under {self.roots[name]}")
            mapping = ds.coco_to_project if name == "flir" else ds.name_to_project
            self.annotated_classes[name] = sorted(set(mapping.values()))
            self.source_sizes[name] = len(ds)
            samples.extend(ds.samples)
        return samples

    def __getitem__(self, index):
        item = super().__getitem__(index)
        item["annotated_classes"] = self.annotated_classes[item["dataset"]]
        return item
