"""LLVIP adapter (VOC XML annotations).

visible/train + visible/test and infrared/train + infrared/test; 15488 pairs
(12025 train / 3463 test), shared filename `010001.jpg`.. Annotations: one VOC
XML per image in `Annotations/<stem>.xml`. Pedestrian-only (`person` -> FLIR
class 0).
"""
from __future__ import annotations

import csv
import os
import xml.etree.ElementTree as ET
from typing import Dict, List, Optional, Tuple

import yaml
from PIL import Image

from .base_dataset import RGBTBaseDataset, Sample
from .class_mapping import source_classes

CLASS_MAP_PATH = "configs/class_mappings.yaml"
IMG_EXTS = (".jpg", ".jpeg", ".png")


def _load_name_map(dataset_key: str) -> Dict[str, int]:
    with open(CLASS_MAP_PATH) as f:
        cfg = yaml.safe_load(f) or {}
    return (cfg.get(dataset_key, {}) or {}).get("name_to_project", {}) or {}


def _parse_voc_xml(ann_path: str, name_to_project: Dict[str, int],
                   img_w: int, img_h: int):
    boxes: List[List[float]] = []
    labels: List[int] = []
    root = ET.parse(ann_path).getroot()
    size = root.find("size")
    w = img_w; h = img_h
    if size is not None:
        w = int(size.findtext("width", str(w or 0)) or str(w or 0))
        h = int(size.findtext("height", str(h or 0)) or str(h or 0))
    for obj in root.findall("object"):
        name = obj.findtext("name", "").strip()
        bnd = obj.find("bndbox")
        if bnd is None:
            continue
        try:
            x1 = float(bnd.findtext("xmin", "0"))
            y1 = float(bnd.findtext("ymin", "0"))
            x2 = float(bnd.findtext("xmax", "0"))
            y2 = float(bnd.findtext("ymax", "0"))
        except (TypeError, ValueError):
            continue
        if x2 <= x1 or y2 <= y1:
            continue
        if x1 < 0 or y1 < 0 or x2 > (w or 0) or y2 > (h or 0):
            continue
        pid = name_to_project.get(name)
        if pid is None:
            continue
        boxes.append([x1, y1, x2, y2])
        labels.append(pid)
    return boxes, labels


class LLVIPDataset(RGBTBaseDataset):
    def __init__(self, root: str = "datasets/LLVIP", split: str = "train",
                 input_size: int = 512, manifest_out: str = "data/llvip_manifest.csv",
                 build_manifest: bool = True):
        self.root = root
        self.split = split
        self.input_size = int(input_size)
        self.manifest_out = manifest_out
        self.name_to_project = _load_name_map("llvip")
        self.annotated_classes = source_classes(self.name_to_project)
        self.vis_dir = os.path.join(root, "visible", split)
        self.th_dir = os.path.join(root, "infrared", split)
        self.ann_dir = os.path.join(root, "Annotations")
        super().__init__(dataset="llvip", split=split, input_size=self.input_size)
        if build_manifest:
            self._write_manifest()

    def _build_samples(self) -> List[Sample]:
        samples: List[Sample] = []
        if not os.path.isdir(self.vis_dir):
            return samples
        vis_files = sorted(fn for fn in os.listdir(self.vis_dir)
                           if fn.lower().endswith(IMG_EXTS))
        for fn in vis_files:
            stem = os.path.splitext(fn)[0]
            rgb_path = os.path.join(self.vis_dir, fn)
            th_path = os.path.join(self.th_dir, fn)
            ann_path = os.path.join(self.ann_dir, stem + ".xml")
            w = h = None
            try:
                with Image.open(rgb_path) as im:
                    w, h = im.size
            except Exception:
                pass
            # Thermal must exist for a pair.
            if not os.path.isfile(th_path):
                continue
            boxes, labels = _parse_voc_xml(ann_path, self.name_to_project, w or 0, h or 0)
            samples.append(Sample(
                sample_id=f"llvip/{self.split}/{stem}",
                rgb_path=rgb_path,
                thermal_path=th_path,
                boxes_xyxy=boxes,
                labels=labels,
                scene_condition="low_light_night",
                dataset="llvip",
                split=self.split,
                sequence_id=stem,
                has_boxes=len(boxes) > 0,
                has_mask=False,
                thermal_is_tiff=False,
                native_size=(w, h) if w and h else None,
            ))
        return samples

    def _write_manifest(self):
        os.makedirs(os.path.dirname(self.manifest_out) or ".", exist_ok=True)
        with open(self.manifest_out, "w", newline="") as f:
            wcsv = csv.writer(f)
            wcsv.writerow(["split", "sample_id", "rgb_path", "thermal_path",
                           "boxes_xyxy", "labels", "scene_condition", "dataset",
                           "sequence_id", "has_boxes", "has_mask", "native_w", "native_h"])
            for s in self.samples:
                native_w = native_h = ""
                if s.native_size:
                    native_w, native_h = s.native_size
                wcsv.writerow([s.split, s.sample_id, s.rgb_path, s.thermal_path or "",
                               ";".join(f"{b[0]},{b[1]},{b[2]},{b[3]}" for b in s.boxes_xyxy),
                               ",".join(str(l) for l in s.labels), s.scene_condition,
                               s.dataset, s.sequence_id or "", int(s.has_boxes),
                               int(s.has_mask), native_w, native_h])
        print(f"wrote {self.manifest_out} ({len(self.samples)} samples, split={self.split})")
