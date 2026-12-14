"""Pytest tests for FLIR ADAS v2 RGB-thermal pairing (Phase 1 deliverable).

Reads data/manifest.csv (paths relative to the FLIR root) and checks pairing
integrity against the filesystem. FLIR root defaults to
./Teledyne FLIR ADAS Dataset; override with FLIR_ROOT (e.g. /kaggle/input/flir-adas).
"""
import csv
import json
import os
import re
from PIL import Image

ROOT = os.environ.get("FLIR_ROOT", "./Teledyne FLIR ADAS Dataset")
MANIFEST = "data/manifest.csv"
EXTENSIONS = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}


def load_rows():
    assert os.path.exists(MANIFEST), f"{MANIFEST} missing (run scripts/build_manifest.py)"
    with open(MANIFEST) as f:
        return list(csv.DictReader(f))


ROWS = load_rows()


def test_manifest_exists_and_non_empty():
    assert os.path.exists(MANIFEST)
    assert ROWS, "manifest has no rows"


def test_required_columns():
    required = {"split", "modality", "path", "paired_with", "pair_source", "pair_ok"}
    assert required.issubset(set(ROWS[0].keys())), f"missing columns: {required - set(ROWS[0].keys())}"


def test_all_manifest_paths_exist_on_disk():
    missing = [r["path"] for r in ROWS if not os.path.isfile(os.path.join(ROOT, r["path"]))]
    assert not missing, f"missing on disk: {missing[:10]}"


def test_no_duplicate_paths():
    paths = [r["path"] for r in ROWS]
    assert len(paths) == len(set(paths)), f"duplicate paths: {len(paths) - len(set(paths))}"


def test_each_file_in_one_split_only():
    locs = {}
    for r in ROWS:
        locs.setdefault(r["path"], set()).add((r["split"], r["modality"]))
    multi = {p: v for p, v in locs.items() if len(v) > 1}
    assert not multi, f"file in multiple splits: {multi}"


def test_test_split_fully_paired_by_map():
    test_rgb = [r for r in ROWS if r["split"] == "test" and r["modality"] == "rgb"]
    test_th = [r for r in ROWS if r["split"] == "test" and r["modality"] == "thermal"]
    assert test_rgb, "no test RGB rows"
    assert test_th, "no test thermal rows"
    unpaired = [r for r in test_rgb if r["pair_source"] != "map" or r["pair_ok"] != "yes"]
    assert not unpaired, f"test RGB rows without valid pair: {len(unpaired)}"
    with open(os.environ.get("PAIRING_MAP", "rgb_to_thermal_vid_map.json")) as f:
        expected = json.load(f)
    assert {r["file_name"]: os.path.basename(r["paired_with"]) for r in test_rgb} == expected
    # every paired thermal exists on disk
    for r in test_rgb:
        assert os.path.isfile(os.path.join(ROOT, r["paired_with"])), f"pair missing: {r['paired_with']}"


def test_test_split_one_to_one():
    targets = [r["paired_with"] for r in ROWS if r["split"] == "test" and r["modality"] == "rgb"]
    assert len(targets) == len(set(targets)), "two test RGB rows map to the same thermal file"
    th_disk = {fn for fn in os.listdir(os.path.join(ROOT, "video_thermal_test/data")) if os.path.splitext(fn)[1].lower() in EXTENSIONS}
    targeted = {os.path.basename(t) for t in targets}
    assert targeted == th_disk, f"{len(th_disk) - len(targeted)} thermal test files not paired"


def test_train_val_not_paired():
    for r in ROWS:
        if r["split"] in ("train", "val"):
            assert r["pair_source"] == "none", f"{r['path']} unexpectedly paired"
            assert r["paired_with"] == "", f"{r['path']} has paired_with set"


def test_categories_in_range():
    bad = []
    import json
    for split_dir in ("images_rgb_train", "images_thermal_train", "images_rgb_val", "images_thermal_val", "video_rgb_test", "video_thermal_test"):
        p = os.path.join(ROOT, split_dir, "coco.json")
        if not os.path.isfile(p):
            continue
        with open(p) as f:
            coco = json.load(f)
        cats = {c["id"] for c in coco.get("categories", [])}
        for a in coco.get("annotations", []):
            if a.get("category_id") not in cats:
                bad.append((split_dir, a["id"], a.get("category_id")))
    assert not bad, f"annotations with unknown category_id: {bad[:5]}"


def test_boxes_positive_and_in_bounds():
    import json
    problems = []
    for split_dir in ("images_rgb_train", "images_thermal_train", "images_rgb_val", "images_thermal_val", "video_rgb_test", "video_thermal_test"):
        p = os.path.join(ROOT, split_dir, "coco.json")
        if not os.path.isfile(p):
            continue
        with open(p) as f:
            coco = json.load(f)
        ims = {im["id"]: im for im in coco.get("images", [])}
        for a in coco.get("annotations", []):
            im = ims.get(a["image_id"])
            if im is None:
                continue
            box = a.get("bbox", [])
            if len(box) != 4:
                problems.append((split_dir, a["id"], "malformed bbox")); continue
            x, y, w, h = box
            if w <= 0 or h <= 0:
                problems.append((split_dir, a["id"], f"non-positive box {box}"))
            if x < 0 or y < 0 or x + w > im["width"] or y + h > im["height"]:
                problems.append((split_dir, a["id"], f"bbox {box} outside {im['width']}x{im['height']}"))
    assert not problems, f"box problems: {problems[:5]}"
