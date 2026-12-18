"""KAIST CVPR15 multispectral pedestrian benchmark (VOC XML annotations).

images/set00..set11/<V000..>/{visible,lwir}/; annotations under
annotations-xml-new/setXX/V000/I00000.xml (sanitized copy also present).
Splits come from imageSets/{train,test}-all-*.txt. Pedestrian-only (`person`),
with `occluded` instances documented/excluded by default.

Available frames are intersected with the selected imageSets lists.
"""
from __future__ import annotations

import csv
import os
import random
import xml.etree.ElementTree as ET
from typing import Dict, List, Optional, Tuple

import yaml
from PIL import Image

from .base_dataset import RGBTBaseDataset, Sample
from .class_mapping import source_classes

CLASS_MAP_PATH = "configs/class_mappings.yaml"
IMG_EXTS = (".jpg", ".jpeg", ".png", ".tif", ".tiff")


def _load_name_map(dataset_key: str) -> Dict[str, int]:
    with open(CLASS_MAP_PATH) as f:
        cfg = yaml.safe_load(f) or {}
    return (cfg.get(dataset_key, {}) or {}).get("name_to_project", {}) or {}


def _parse_voc_xml(ann_path: str, name_to_project: Dict[str, int],
                   img_w: int, img_h: int, exclude_occluded: bool = True):
    boxes: List[List[float]] = []
    labels: List[int] = []
    excluded_occ = 0
    excluded_unmapped = 0
    root = ET.parse(ann_path).getroot()
    size = root.find("size")
    w = img_w; h = img_h
    if size is not None:
        w = int(size.findtext("width", str(w or 0)) or str(w or 0))
        h = int(size.findtext("height", str(h or 0)) or str(h or 0))
    for obj in root.findall("object"):
        name = obj.findtext("name", "").strip()
        occluded = obj.findtext("occlusion", obj.findtext("occluded", "0"))
        if exclude_occluded and str(occluded).strip() not in ("0", ""):
            excluded_occ += 1
            continue
        bnd = obj.find("bndbox")
        if bnd is None:
            continue
        try:
            if bnd.find("x") is not None:
                x1, y1, bw, bh = (float(bnd.findtext(k)) for k in ("x", "y", "w", "h"))
                x2, y2 = x1 + bw, y1 + bh
            else:
                x1, y1, x2, y2 = (float(bnd.findtext(k)) for k in ("xmin", "ymin", "xmax", "ymax"))
        except (TypeError, ValueError):
            continue
        if x2 <= x1 or y2 <= y1:
            continue
        if x1 < 0 or y1 < 0 or x2 > (w or 0) or y2 > (h or 0):
            continue
        pid = name_to_project.get(name)
        if pid is None:
            excluded_unmapped += 1
            continue
        boxes.append([x1, y1, x2, y2])
        labels.append(pid)
    return boxes, labels, excluded_occ, excluded_unmapped


class KAISTDataset(RGBTBaseDataset):
    def __init__(self, root: str = "datasets/kaist-cvpr15", split: str = "train",
                 input_size: int = 512, manifest_out: str = "data/kaist_manifest.csv",
                 build_manifest: bool = True, exclude_occluded: bool = True,
                 imageset: Optional[str] = None, max_samples: Optional[int] = None,
                 partition_train: bool = False):
        self.root = root
        self.split = split
        self.input_size = int(input_size)
        self.manifest_out = manifest_out
        self.name_to_project = _load_name_map("kaist")
        self.annotated_classes = source_classes(self.name_to_project)
        self.exclude_occluded = exclude_occluded
        self.imageset = imageset
        self.max_samples = max_samples
        self.partition_train = partition_train
        super().__init__(dataset="kaist", split=split, input_size=self.input_size)
        if build_manifest:
            self._write_manifest()

    def _split_entries(self) -> List[str]:
        entries: List[str] = []
        image_sets = os.path.join(self.root, "imageSets")
        if self.partition_train:
            if self.split not in ("train", "val") or self.imageset:
                raise ValueError("The video partition uses train-all-20 for train and val")
            lists = ["train-all-20"]
        elif self.imageset:
            lists = [self.imageset]
        else:
            lists = [f"{self.split}-all-01", f"{self.split}-all-20",
                     f"{self.split}-day-01", f"{self.split}-night-01"]
        for name in lists:
            path = os.path.join(image_sets, name + ".txt")
            if os.path.isfile(path):
                with open(path) as f:
                    for line in f:
                        line = line.strip()
                        if line:
                            entries.append(line)
        seen = set(); uniq = []
        for e in entries:
            if e not in seen:
                seen.add(e); uniq.append(e)
        if self.partition_train:
            videos = sorted({e.rsplit("/", 1)[0] for e in uniq})
            random.Random(42).shuffle(videos)
            held = set(videos[:max(1, round(0.15 * len(videos)))])
            return [e for e in uniq if (e.rsplit("/", 1)[0] in held) == (self.split == "val")]
        return uniq

    def _index_available_frames(self) -> Dict[Tuple[str, str, str], Tuple[str, str]]:
        """Scan images/ once -> {(set_dir, vid, frame): (rgb_path, th_path)}."""
        index: Dict[Tuple[str, str, str], Tuple[str, str]] = {}
        images_root = os.path.join(self.root, "images")
        if not os.path.isdir(images_root):
            return index
        for set_dir in os.listdir(images_root):
            sdir = os.path.join(images_root, set_dir)
            if not os.path.isdir(sdir):
                continue
            for vid in os.listdir(sdir):
                vdir = os.path.join(sdir, vid)
                vis_dir = os.path.join(vdir, "visible")
                lwir_dir = os.path.join(vdir, "lwir")
                if not (os.path.isdir(vis_dir) and os.path.isdir(lwir_dir)):
                    continue
                vis_files = {os.path.splitext(f)[0]: f for f in os.listdir(vis_dir)
                             if os.path.splitext(f)[1].lower() in IMG_EXTS}
                lwir_files = {os.path.splitext(f)[0]: f for f in os.listdir(lwir_dir)
                              if os.path.splitext(f)[1].lower() in IMG_EXTS}
                for frame in vis_files:
                    if frame in lwir_files:
                        index[(set_dir, vid, frame)] = (
                            os.path.join(vis_dir, vis_files[frame]),
                            os.path.join(lwir_dir, lwir_files[frame]),
                        )
        return index

    def _build_samples(self) -> List[Sample]:
        samples: List[Sample] = []
        entries = self._split_entries()
        index = self._index_available_frames()
        images_root = os.path.join(self.root, "images")
        ann_root = os.path.join(self.root, "annotations-xml-new")
        tot_occ = 0; tot_unmap = 0
        for entry in entries:
            parts = entry.split("/")
            if len(parts) != 3:
                continue
            key = (parts[0], parts[1], parts[2])
            if key not in index:
                continue  # frame not present in this on-disk sample
            set_dir, vid, frame = parts
            rgb_path, th_path = index[key]
            ann_path = os.path.join(ann_root, set_dir, vid, frame + ".xml")
            w = h = None
            try:
                with Image.open(rgb_path) as im:
                    w, h = im.size
            except Exception:
                pass
            boxes, labels, exc_occ, exc_unmap = _parse_voc_xml(
                ann_path, self.name_to_project, w or 0, h or 0,
                exclude_occluded=self.exclude_occluded)
            tot_occ += exc_occ
            tot_unmap += exc_unmap
            samples.append(Sample(
                sample_id=f"kaist/{self.split}/{entry}",
                rgb_path=rgb_path,
                thermal_path=th_path,
                boxes_xyxy=boxes,
                labels=labels,
                scene_condition="clear_day",
                dataset="kaist",
                split=self.split,
                sequence_id=f"{set_dir}/{vid}",
                has_boxes=len(boxes) > 0,
                has_mask=False,
                thermal_is_tiff=False,
                native_size=(w, h) if w and h else None,
            ))
            if self.max_samples and len(samples) >= self.max_samples:
                break
        if tot_occ:
            print(f"[KAIST {self.split}] excluded occluded: {tot_occ}, unmapped: {tot_unmap}")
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
