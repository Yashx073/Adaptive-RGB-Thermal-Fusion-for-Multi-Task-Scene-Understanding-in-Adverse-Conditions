"""FLIR ADAS v2 dataset loader.

Modes
-----
"rgb_only"   single-modality RGB train/val (images_rgb_train/val), unpaired.
"thermal_only" single-modality thermal train/val (images_thermal_train/val),
               preferring 16-bit TIFF from analyticsData/ when present,
               else 8-bit JPEG.
"paired"     paired RGB<->thermal test frames via rgb_to_thermal_vid_map.json,
             split sequence-aware by video_id into train/val/test
             (zero frame leakage).

Pairing comes ONLY from rgb_to_thermal_vid_map.json. Train/val share zero
video_ids between RGB and thermal and are never paired (AGENTS.md ground rule).
"""
from __future__ import annotations

import csv
import json
import math
import os
import re
import yaml
from collections import defaultdict
from typing import List, Optional, Tuple, Dict, Any

import numpy as np
from PIL import Image

from .base_dataset import RGBTBaseDataset, Sample
from .class_mapping import source_classes

EXTENSIONS = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}
FRAME_RE = re.compile(r"^video-([A-Za-z0-9]+)-frame-(\d+)-([A-Za-z0-9]+)\.jpg$", re.IGNORECASE)

# (split, modality) -> data folder relative to FLIR root
SPLIT_FOLDERS = {
    ("train", "rgb"): "images_rgb_train/data",
    ("train", "thermal"): "images_thermal_train/data",
    ("val", "rgb"): "images_rgb_val/data",
    ("val", "thermal"): "images_thermal_val/data",
    ("test", "rgb"): "video_rgb_test/data",
    ("test", "thermal"): "video_thermal_test/data",
}

# split_dir -> coco-relative folder (without trailing /data)
COCO_DIR = {
    "images_rgb_train": "images_rgb_train",
    "images_thermal_train": "images_thermal_train",
    "images_rgb_val": "images_rgb_val",
    "images_thermal_val": "images_thermal_val",
    "video_rgb_test": "video_rgb_test",
    "video_thermal_test": "video_thermal_test",
}


def _list_images(folder: str) -> List[str]:
    if not os.path.isdir(folder):
        return []
    return sorted(
        fn for fn in os.listdir(folder)
        if os.path.splitext(fn)[1].lower() in EXTENSIONS
        and os.path.isfile(os.path.join(folder, fn))
    )


def _parse_frame(fn: str) -> Tuple[Optional[str], Optional[int]]:
    m = FRAME_RE.match(fn)
    if not m:
        return None, None
    return m.group(1), int(m.group(2))


def _load_coco(root: str, split_dir: str):
    """Return (images_by_basename, anns_by_image_id, categories)."""
    coco_path = os.path.join(root, split_dir, "coco.json")
    with open(coco_path) as f:
        coco = json.load(f)
    images = {os.path.basename(im["file_name"]): im for im in coco.get("images", [])}
    anns_by_id: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    for a in coco.get("annotations", []):
        anns_by_id[a["image_id"]].append(a)
    cats = {c["id"]: c["name"] for c in coco.get("categories", [])}
    return images, anns_by_id, cats


def _resolve_thermal(root: str, split_dir: str, thermal_fn: str, use_tiff: bool = True) -> Tuple[str, bool]:
    """Prefer 16-bit TIFF from analyticsData/; fall back to 8-bit JPEG in data/.

    Returns (path, is_tiff). Path may be "" if neither exists.
    """
    stem = os.path.splitext(thermal_fn)[0]
    if use_tiff:
        tiff_path = os.path.join(root, split_dir, "analyticsData", stem + ".tiff")
        if os.path.isfile(tiff_path):
            return tiff_path, True
    jpg_path = os.path.join(root, split_dir, "data", thermal_fn)
    if os.path.isfile(jpg_path):
        return jpg_path, False
    return "", False


def _compute_thermal_stats(root: str, max_pixels: Optional[int] = None) -> Dict[str, Any]:
    """Online mean/std of training thermal images in [0, 1].

    Uses TIFF (analyticsData/) when present, else 8-bit JPEG. Preserves the
    16-bit dynamic range by scaling TIFF values by 1/65535 before statistics.
    """
    split_dir = "images_thermal_train"
    data_dir = os.path.join(root, split_dir, "data")
    tiff_dir = os.path.join(root, split_dir, "analyticsData")
    files = _list_images(data_dir)
    count = 0
    total = 0.0
    total_sq = 0.0
    mn = float("inf")
    mx = float("-inf")
    for fn in files:
        tiff = os.path.join(tiff_dir, os.path.splitext(fn)[0] + ".tiff")
        jpg = os.path.join(data_dir, fn)
        path = tiff if (os.path.isfile(tiff)) else jpg
        try:
            with Image.open(path) as im:
                im.load()
                arr = np.asarray(im, dtype=np.float64)
        except Exception:
            continue
        if arr.ndim == 3:
            arr = arr[..., 0]
        if im.mode == "I;16":
            arr = arr / 65535.0
        else:
            arr = arr / 255.0
        flat = arr.ravel()
        total += float(flat.sum())
        total_sq += float((flat ** 2).sum())
        count += int(flat.size)
        vmin = float(flat.min())
        vmax = float(flat.max())
        if vmin < mn:
            mn = vmin
        if vmax > mx:
            mx = vmax
        if max_pixels is not None and count >= max_pixels:
            break
    if count == 0:
        return {"mean": 0.5, "std": 0.2, "min": 0.0, "max": 1.0,
                "count": 0, "bit_depth": 16, "source": "none"}
    mean = total / count
    var = total_sq / count - mean * mean
    std = math.sqrt(max(var, 0.0)) + 1e-6
    return {
        "mean": float(mean),
        "std": float(std),
        "min": float(mn),
        "max": float(mx),
        "count": int(count),
        "bit_depth": 16,
        "source": f"{split_dir}/analyticsData (TIFF preferred, JPEG fallback)",
    }


def _map_label(cid: int, coco_to_project: Dict[int, int]) -> Optional[int]:
    return coco_to_project.get(int(cid))


def _boxes_from_anns(anns: List[Dict[str, Any]], img_w: int, img_h: int,
                     coco_to_project: Dict[int, int]) -> Tuple[List[List[float]], List[int]]:
    boxes: List[List[float]] = []
    labels: List[int] = []
    for a in anns:
        box = a.get("bbox")
        if not box or len(box) != 4:
            continue
        x, y, w, h = [float(v) for v in box]
        if w <= 0 or h <= 0:
            continue
        if x < 0 or y < 0 or x + w > img_w or y + h > img_h:
            continue
        pid = _map_label(a.get("category_id", 0), coco_to_project)
        if pid is None:
            continue  # exclude unmapped COCO classes (16-80)
        boxes.append([x, y, x + w, y + h])
        labels.append(pid)
    return boxes, labels


def _sequence_aware_split(video_ids: List[str], seed: int = 42,
                          ratios: Tuple[float, float, float] = (0.7, 0.15, 0.15)):
    """Split grouped video ids into train/val/test with no frame leakage."""
    rnd = __import__("random").Random(seed)
    ids = sorted(video_ids)
    rnd.shuffle(ids)
    n = len(ids)
    n_tr = int(round(ratios[0] * n))
    n_va = int(round(ratios[1] * n))
    n_te = max(0, n - n_tr - n_va)
    train_ids = set(ids[:n_tr])
    val_ids = set(ids[n_tr:n_tr + n_va])
    test_ids = set(ids[n_tr + n_va:n_tr + n_va + n_te])
    return train_ids, val_ids, test_ids


def development_fold(train, val, sizes, fold):
    """Greedily balance frames over three video-disjoint development folds."""
    videos = train | val
    if fold not in range(3) or len(videos) < 3:
        raise ValueError("FLIR cross-validation needs three development videos and fold 0, 1 or 2")
    groups = [set() for _ in range(3)]
    totals = [0, 0, 0]
    for video in sorted(videos, key=lambda name: (-sizes[name], name)):
        # Give every validation group a second sequence before adding a third.
        index = min(range(3), key=lambda i: (len(groups[i]), totals[i]))
        groups[index].add(video)
        totals[index] += sizes[video]
    return videos - groups[fold], groups[fold]


class FLIRDataset(RGBTBaseDataset):
    """FLIR ADAS v2 loader supporting rgb_only / thermal_only / paired modes."""

    def __init__(self, flir_root: str, pairing_map_path: str = "./rgb_to_thermal_vid_map.json",
                 mode: str = "paired", split: str = "train", input_size: int = 512,
                 use_tiff: bool = True, thermal_stats_path: str = "data/thermal_stats.json",
                 recompute_stats: bool = False, stats_max_pixels: Optional[int] = None,
                 paired_splits_csv: str = "data/flir_paired_splits.csv",
                 paired_seed: int = 42, flir_fold=None):
        self.flir_fold = flir_fold
        self.flir_root = flir_root
        self.pairing_map_path = pairing_map_path
        self.mode = mode
        self.split = split
        self.input_size = int(input_size)
        self.use_tiff = use_tiff
        self.thermal_stats_path = thermal_stats_path
        self.paired_splits_csv = paired_splits_csv
        self.paired_seed = paired_seed

        self.pair_map: Dict[str, str] = {}
        if self.mode == "paired":
            with open(pairing_map_path) as f:
                self.pair_map = json.load(f)
        # COCO category_id -> project id mapping (15-class subset)
        self.coco_to_project: Dict[int, int] = {}
        cm_path = "configs/class_mappings.yaml"
        with open(cm_path) as f:
            cm = yaml.safe_load(f) or {}
        self.coco_to_project = {int(k): int(v) for k, v in
                                    (cm.get("flir", {}).get("coco_to_project", {}) or {}).items()}
        self.annotated_classes = source_classes(self.coco_to_project)

        # Thermal normalization stats (training-split-only).
        if recompute_stats or not os.path.isfile(thermal_stats_path):
            stats = _compute_thermal_stats(flir_root, max_pixels=stats_max_pixels)
            os.makedirs(os.path.dirname(thermal_stats_path) or ".", exist_ok=True)
            with open(thermal_stats_path, "w") as f:
                json.dump(stats, f, indent=2)
        else:
            with open(thermal_stats_path) as f:
                stats = json.load(f)
        self.thermal_mean = float(stats.get("mean", 0.5))
        self.thermal_std = float(stats.get("std", 0.2))

        super().__init__(dataset="flir", split=split, input_size=self.input_size)

    # ------------------------------------------------------------------ build
    def _build_samples(self) -> List[Sample]:
        if self.mode == "paired":
            return self._build_paired_samples()
        if self.mode == "rgb_only":
            return self._build_single_samples("rgb")
        if self.mode == "thermal_only":
            return self._build_single_samples("thermal")
        raise ValueError(f"unknown FLIR mode: {self.mode}")

    def _build_single_samples(self, modality: str) -> List[Sample]:
        """Unpaired single-modality train/val inventory (never paired)."""
        samples: List[Sample] = []
        split, mod = self.split, modality
        folder = SPLIT_FOLDERS[(split, mod)]
        split_dir = folder.rsplit("/", 1)[0]
        images, anns_by_id, cats = _load_coco(self.flir_root, split_dir)
        data_dir = os.path.join(self.flir_root, folder)
        for fn in _list_images(data_dir):
            rec = images.get(fn)
            if rec is None:
                continue  # No verified ground truth for this on-disk file.
            w, h = int(rec.get("width", 0)), int(rec.get("height", 0))
            abs_path = os.path.join(self.flir_root, folder, fn)
            if not w or not h:
                with Image.open(abs_path) as im:
                    w, h = im.size
            video_id, frame_index = _parse_frame(fn)
            sequence_id = f"video-{video_id}" if video_id is not None else None
            anns = anns_by_id.get(rec["id"], []) if rec is not None else []
            boxes, labels = _boxes_from_anns(anns, w or 0, h or 0,
                                             self.coco_to_project)
            thermal_path = ""
            thermal_is_tiff = False
            if mod == "thermal":
                thermal_path, thermal_is_tiff = _resolve_thermal(
                    self.flir_root, split_dir, fn, self.use_tiff)
            samples.append(Sample(
                sample_id=f"{split}/{mod}/{fn}",
                rgb_path=abs_path if mod == "rgb" else "",
                thermal_path=thermal_path if mod == "thermal" else "",
                boxes_xyxy=boxes,
                labels=labels,
                scene_condition="clear_day",
                dataset="flir",
                split=split,
                sequence_id=sequence_id,
                has_boxes=len(boxes) > 0,
                has_mask=False,
                thermal_is_tiff=thermal_is_tiff,
                native_size=(w, h) if w and h else None,
            ))
        return samples

    def _build_paired_samples(self) -> List[Sample]:
        """Sequence-aware splits of the 3,749 verified paired test frames.

        Writes data/flir_paired_splits.csv (split, video_id, rgb_path,
        thermal_path, rgb_file, thermal_file, num_frames).
        """
        samples: List[Sample] = []
        rgb_dir = os.path.join(self.flir_root, SPLIT_FOLDERS[("test", "rgb")])
        th_dir = os.path.join(self.flir_root, SPLIT_FOLDERS[("test", "thermal")])
        rgb_files = _list_images(rgb_dir)
        th_files = set(_list_images(th_dir))

        # Authoritative pairing: rgb filename -> thermal filename (from the map).
        pair_map = self.pair_map  # rgb_fn -> th_fn

        # Group pairs by video_id for sequence-aware splitting.
        by_video: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for rgb_fn in rgb_files:
            th_fn = pair_map.get(rgb_fn)
            if not th_fn or th_fn not in th_files:
                continue  # only fully-paired, on-disk entries
            video_id, frame_index = _parse_frame(rgb_fn)
            by_video[video_id or rgb_fn].append({
                "rgb_fn": rgb_fn, "th_fn": th_fn, "video_id": video_id,
                "frame_index": frame_index,
            })

        train_ids, val_ids, test_ids = _sequence_aware_split(
            list(by_video.keys()), seed=self.paired_seed)

        if self.flir_fold is not None:
            sizes = {video: len(entries) for video, entries in by_video.items()}
            train_ids, val_ids = development_fold(train_ids, val_ids, sizes, self.flir_fold)
        self.video_splits = dict(train=sorted(train_ids), val=sorted(val_ids), test=sorted(test_ids))
        split_of = {}
        for vid in train_ids:
            split_of[vid] = "train"
        for vid in val_ids:
            split_of[vid] = "val"
        for vid in test_ids:
            split_of[vid] = "test"

        # A training or evaluation run can opt out of writing any manifest.
        if self.paired_splits_csv and self.flir_fold is None:
            os.makedirs(os.path.dirname(self.paired_splits_csv) or ".", exist_ok=True)
            from tempfile import NamedTemporaryFile
            with NamedTemporaryFile("w", newline="", dir=os.path.dirname(self.paired_splits_csv) or ".", delete=False) as f:
                wcsv = csv.writer(f)
                wcsv.writerow(["split", "video_id", "rgb_file", "thermal_file",
                               "rgb_path", "thermal_path", "num_frames"])
                for vid in sorted(by_video):
                    sp = split_of[vid]
                    entries = sorted(by_video[vid], key=lambda e: e["frame_index"] or 0)
                    wcsv.writerow([sp, vid, entries[0]["rgb_fn"], entries[0]["th_fn"],
                                   os.path.join(SPLIT_FOLDERS[("test", "rgb")], entries[0]["rgb_fn"]),
                                   os.path.join(SPLIT_FOLDERS[("test", "thermal")], entries[0]["th_fn"]),
                                   len(entries)])

            os.replace(f.name, self.paired_splits_csv)

        # Load annotation indexes for boxes (RGB side is authoritative for boxes).
        rgb_images, rgb_anns_by_id, _ = _load_coco(self.flir_root, "video_rgb_test")

        target_split = self.split
        for vid in sorted(by_video):
            if split_of[vid] != target_split:
                continue
            for entry in sorted(by_video[vid], key=lambda e: e["frame_index"] or 0):
                rgb_fn = entry["rgb_fn"]
                th_fn = entry["th_fn"]
                video_id = entry["video_id"]
                frame_index = entry["frame_index"]

                rgb_abs = os.path.join(self.flir_root, SPLIT_FOLDERS[("test", "rgb")], rgb_fn)
                th_abs, th_is_tiff = _resolve_thermal(
                    self.flir_root, "video_thermal_test", th_fn, self.use_tiff)

                w = h = None
                rec = rgb_images.get(rgb_fn)
                if rec is not None:
                    w = int(rec.get("width", 0))
                    h = int(rec.get("height", 0))
                if not w or not h:
                    with Image.open(rgb_abs) as im:
                        w, h = im.size

                anns = rgb_anns_by_id.get(rec["id"], []) if rec is not None else []
                boxes, labels = _boxes_from_anns(anns, w or 0, h or 0,
                                                 self.coco_to_project)

                # (mapping already applied above)
                samples.append(Sample(
                    sample_id=f"flir/test/paired/{video_id}/frame-{frame_index:06d}",
                    rgb_path=rgb_abs,
                    thermal_path=th_abs,
                    boxes_xyxy=boxes,
                    labels=labels,
                    scene_condition="clear_day",
                    dataset="flir",
                    split=target_split,
                    sequence_id=f"video-{video_id}" if video_id else None,
                    has_boxes=len(boxes) > 0,
                    has_mask=False,
                    thermal_is_tiff=th_is_tiff and self.use_tiff,
                    native_size=(w, h) if w and h else None,
                ))
        return samples
