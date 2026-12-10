#!/usr/bin/env python3
"""Build data/manifest.csv for FLIR ADAS v2.

Authoritative RGB->thermal pairing comes ONLY from rgb_to_thermal_vid_map.json
(root of the FLIR tree / repo root). Filenames are never sorted or assumed to
correspond across directories (AGENTS.md ground rule).

Paths are relative to the FLIR root so the manifest is identical locally
(./Teledyne FLIR ADAS Dataset) and on Kaggle (/kaggle/input/flir-adas).

Split pairing status in this extract:
  test   - fully paired by the map (3749 RGB <-> 3749 thermal, bijective).
  train/val - NO map coverage and zero shared video_ids between RGB and
              thermal: independent single-modality collections, listed as
              unpaired inventory (never invented).
"""
import argparse
import csv
import json
import os
import re
import sys
from PIL import Image

EXTENSIONS = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}
FRAME_RE = re.compile(r"^video-([A-Za-z0-9]+)-frame-(\d+)-([A-Za-z0-9]+)\.jpg$", re.IGNORECASE)

# (split, modality, data folder relative to FLIR root)
SPLITS = [
    ("train", "rgb", "images_rgb_train/data"),
    ("train", "thermal", "images_thermal_train/data"),
    ("val", "rgb", "images_rgb_val/data"),
    ("val", "thermal", "images_thermal_val/data"),
    ("test", "rgb", "video_rgb_test/data"),
    ("test", "thermal", "video_thermal_test/data"),
]

FIELDS = [
    "split", "modality", "path", "file_name", "video_id", "frame_index",
    "width", "height", "mode", "openable", "exists",
    "num_boxes", "category_ids",
    "paired_with", "paired_split", "pair_source", "pair_ok", "notes",
]


def list_images(folder):
    return sorted(
        fn for fn in os.listdir(folder)
        if os.path.splitext(fn)[1].lower() in EXTENSIONS
        and os.path.isfile(os.path.join(folder, fn))
    )


def parse_frame(file_name):
    m = FRAME_RE.match(file_name)
    if not m:
        return None, None
    return m.group(1), int(m.group(2))


def load_coco_index(root, split_dir):
    """coco.json lives at <root>/<split_dir>/coco.json; image file_name is
    'data/<basename>'. Returns (images_by_basename, anns_by_image_id, categories)."""
    with open(os.path.join(root, split_dir, "coco.json")) as f:
        coco = json.load(f)
    images = {os.path.basename(im["file_name"]): im for im in coco.get("images", [])}
    anns = {}
    for a in coco.get("annotations", []):
        anns.setdefault(a["image_id"], []).append(a)
    cats = {c["id"]: c["name"] for c in coco.get("categories", [])}
    return images, anns, cats


def main():
    ap = argparse.ArgumentParser(description="Build FLIR ADAS v2 manifest")
    ap.add_argument("--flir-root", default=os.environ.get("FLIR_ROOT", "./Teledyne FLIR ADAS Dataset"))
    ap.add_argument("--pairing-map", default=os.environ.get("PAIRING_MAP", "./rgb_to_thermal_vid_map.json"))
    ap.add_argument("--out", default="data/manifest.csv")
    args = ap.parse_args()

    root = args.flir_root
    if not os.path.isdir(root):
        sys.exit(f"FLIR root not found: {root}")

    # Authoritative pairing map: rgb filename -> thermal filename
    with open(args.pairing_map) as f:
        pair_map = json.load(f)
    if not isinstance(pair_map, dict):
        sys.exit("pairing map must be a JSON object")

    # Enumerate files per split
    files_by_split = {}
    for split, modality, folder in SPLITS:
        files_by_split[(split, modality)] = list_images(os.path.join(root, folder))

    # Thermal filename -> (split, folder) for on-disk thermal files
    thermal_loc = {}
    for split, modality, folder in SPLITS:
        if modality != "thermal":
            continue
        for fn in files_by_split[(split, modality)]:
            thermal_loc.setdefault(fn, []).append((split, folder))

    # Coco index per split dir (strip "/data")
    coco_index = {}
    for split, modality, folder in SPLITS:
        split_dir = folder.rsplit("/", 1)[0]
        if split_dir not in coco_index:
            coco_index[split_dir] = load_coco_index(root, split_dir)

    rows = []
    for split, modality, folder in SPLITS:
        split_dir = folder.rsplit("/", 1)[0]
        images, anns, cats = coco_index[split_dir]
        for fn in files_by_split[(split, modality)]:
            rel = f"{folder}/{fn}"
            abs_path = os.path.join(root, rel)
            exists = os.path.isfile(abs_path)
            openable = False
            width = height = None
            mode = None
            if exists:
                try:
                    with Image.open(abs_path) as im:
                        im.load()
                        width, height = im.size
                        mode = im.mode
                        openable = True
                except Exception:
                    openable = False

            rec = images.get(fn)
            video_id, frame_index = parse_frame(fn)
            if rec is not None:
                video_id = rec.get("extra_info", {}).get("video_id", video_id)
                width = rec.get("width", width)
                height = rec.get("height", height)
            split_anns = anns.get(rec["id"], []) if rec is not None else []
            cat_ids = sorted({a.get("category_id") for a in split_anns if a.get("category_id") is not None})
            num_boxes = len(split_anns)

            paired_with = paired_split = ""; pair_source = "none"; pair_ok = ""
            notes = []
            if modality == "rgb":
                thermal_fn = pair_map.get(fn)
                if thermal_fn:
                    locs = thermal_loc.get(thermal_fn, [])
                    if locs:
                        paired_split, t_folder = locs[0]
                        paired_with = f"{t_folder}/{thermal_fn}"
                        pair_source = "map"
                        pair_ok = "yes" if os.path.isfile(os.path.join(root, paired_with)) else "missing_on_disk"
                    else:
                        pair_source = "map"
                        pair_ok = "not_on_disk"
                        notes.append(f"map target {thermal_fn} not found in any thermal split")
                else:
                    pair_source = "none"
                    notes.append("no map coverage for this split (train/val are unpaired in this extract)")
            rows.append({
                "split": split, "modality": modality, "path": rel, "file_name": fn,
                "video_id": video_id if video_id is not None else "",
                "frame_index": frame_index if frame_index is not None else "",
                "width": width if width is not None else "", "height": height if height is not None else "",
                "mode": mode or "", "openable": openable, "exists": exists,
                "num_boxes": num_boxes, "category_ids": ",".join(str(c) for c in cat_ids),
                "paired_with": paired_with, "paired_split": paired_split,
                "pair_source": pair_source, "pair_ok": pair_ok,
                "notes": "; ".join(notes),
            })

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)

    # Summary
    from collections import Counter
    cnt = Counter((r["split"], r["modality"]) for r in rows)
    paired = [r for r in rows if r["pair_source"] == "map"]
    print(f"manifest written: {args.out} ({len(rows)} rows)")
    for k in sorted(cnt):
        print(f"  {k[0]} {k[1]}: {cnt[k]}")
    print(f"  map-backed pairs: {len(paired)}")


if __name__ == "__main__":
    main()
