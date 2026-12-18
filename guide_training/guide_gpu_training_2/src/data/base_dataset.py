"""Abstract normalized sample schema for RGB-Thermal datasets.

Every dataset adapter returns a :class:`Sample` carrying a canonical internal
format so the rest of the pipeline (transforms, model, loss, metrics) is
dataset-agnostic.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Dict, Any, Tuple
from abc import ABC, abstractmethod

from PIL import Image
from torch.utils.data import Dataset


@dataclass
class Sample:
    """Normalized sample shared by every RGB-T dataset adapter.

    Boxes are in *native image pixels* (xyxy) and are scaled to the model input
    size by the synchronized geometric transform. Thermal may be 8-bit JPEG (mode
    "L") or 16-bit TIFF (mode "I;16"); the transform/normalization documents the
    conversion and preserves dynamic range where required.
    """
    sample_id: str
    rgb_path: str
    thermal_path: Optional[str]
    boxes_xyxy: List[List[float]] = field(default_factory=list)
    labels: List[int] = field(default_factory=list)
    scene_condition: str = "clear_day"
    dataset: str = "unknown"
    split: str = "train"
    sequence_id: Optional[str] = None
    has_boxes: bool = True
    has_mask: bool = False
    mask_path: Optional[str] = None
    thermal_is_tiff: bool = False
    native_size: Optional[Tuple[int, int]] = None  # (w, h) of the RGB image

    def to_dict(self) -> Dict[str, Any]:
        return {
            "sample_id": self.sample_id,
            "rgb_path": self.rgb_path,
            "thermal_path": self.thermal_path,
            "boxes_xyxy": [list(b) for b in self.boxes_xyxy],
            "labels": list(self.labels),
            "scene_condition": self.scene_condition,
            "dataset": self.dataset,
            "split": self.split,
            "sequence_id": self.sequence_id,
            "has_boxes": self.has_boxes,
            "has_mask": self.has_mask,
            "mask_path": self.mask_path,
            "thermal_is_tiff": self.thermal_is_tiff,
            "native_size": self.native_size,
        }


class RGBTBaseDataset(Dataset, ABC):
    """Abstract base: every adapter builds a list of :class:`Sample` lazily.

    Images are opened in :meth:`__getitem__` (never full-data-in-RAM).
    """

    def __init__(self, dataset: str, split: str, input_size: int = 512):
        self.dataset = dataset
        self.split = split
        self.input_size = int(input_size)
        self.samples: List[Sample] = self._build_samples()

    @abstractmethod
    def _build_samples(self) -> List[Sample]:
        raise NotImplementedError

    def __len__(self) -> int:
        return len(self.samples)

    def get_sample(self, idx: int) -> Sample:
        return self.samples[idx]

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        s = self.get_sample(idx)
        out = s.to_dict()
        annotated_classes = getattr(self, "annotated_classes", None)
        if annotated_classes is not None:
            out["annotated_classes"] = list(annotated_classes)
        if s.rgb_path:
            try:
                out["rgb"] = Image.open(s.rgb_path).convert("RGB")
                out["rgb"].load()
            except Exception as e:
                raise FileNotFoundError(f"rgb image not openable: {s.rgb_path}: {e}")
        else:
            out["rgb"] = None
        if s.thermal_path:
            try:
                out["thermal"] = Image.open(s.thermal_path)
                out["thermal"].load()
                out["thermal_is_tiff"] = s.thermal_is_tiff
            except Exception as e:
                raise FileNotFoundError(f"thermal image not openable: {s.thermal_path}: {e}")
        else:
            out["thermal"] = None
        if out["rgb"] is not None:
            out["orig_size"] = s.native_size or out["rgb"].size
        elif out["thermal"] is not None:
            out["orig_size"] = s.native_size or out["thermal"].size
        else:
            out["orig_size"] = s.native_size or (0, 0)
        return out


def collate_samples(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Identity collate placeholder; real collate lives in src/data/dataloader.py."""
    return batch
