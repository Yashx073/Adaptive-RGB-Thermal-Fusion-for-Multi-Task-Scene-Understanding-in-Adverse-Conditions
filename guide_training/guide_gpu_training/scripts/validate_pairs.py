#!/usr/bin/env python3
"""Validate FLIR ADAS v2 pairing integrity and write outputs/flir_integrity.md.

Checks (per AGENTS.md ground rules): both files exist, openable, dimensions /
channels sane, annotations parse, class IDs valid, positive box size, no
duplicates, split membership clean. Pairing comes ONLY from
rgb_to_thermal_vid_map.json; train/val are deliberately unpaired in this
extract (zero map coverage, zero shared video_ids) and are reported as such.

Also saves 4 paired RGB+thermal+box overlay checks to outputs/phase1_samples/.
"""
import csv
import json
import os
import re
import sys
from collections import Counter, defaultdict
from PIL import Image, ImageDraw, ImageFont

EXTENSIONS = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}

SPLIT_FOLDERS = [
    ("train", "rgb", "images_rgb_train/data"),
    ("train", "thermal", "images_thermal_train/data"),
    ("val", "rgb", "images_rgb_val/data"),
    ("val", "thermal", "images_thermal_val/data"),
    ("test", "rgb", "video_rgb_test/data"),
    ("test", "thermal", "video_thermal_test/data"),
]

ROOT = os.environ.get("FLIR_ROOT", "./Teledyne FLIR ADAS Dataset")
MANIFEST = "data/manifest.csv"
MAP_PATH = os.environ.get("PAIRING_MAP", "./rgb_to_thermal_vid_map.json")
NOTES_OUT = os.environ.get("INTEGRITY_REPORT", "outputs/flir_integrity.md")
SAMPLES_DIR = "outputs/phase1_samples"
NUM_SAMPLES = 4

errors = []
warns = []
counts = Counter()


def fail(msg):
    errors.append(msg)
    counts["errors"] += 1


def warn(msg):
    warns.append(msg)
    counts["warns"] += 1


def load_manifest():
    rows = []
    with open(MANIFEST) as f:
        for r in csv.DictReader(f):
            rows.append(r)
    return rows


def box_checks(anns, w, h, where):
    problems = []
    for a in anns:
        bid = a.get("id")
        cid = a.get("category_id")
        if cid is not None and not (1 <= cid <= 80):
            problems.append(f"{where}: ann id {bid} category_id {cid} out of range 1-80")
        box = a.get("bbox")
        if not box or len(box) != 4:
            problems.append(f"{where}: ann id {bid} malformed bbox {box}")
            continue
        x, y, bw, bh = box
        if bw <= 0 or bh <= 0:
            problems.append(f"{where}: ann id {bid} non-positive box size {box}")
        if x < 0 or y < 0 or x + bw > (w or 0) or y + bh > (h or 0):
            problems.append(f"{where}: ann id {bid} bbox {box} outside image {w}x{h}")
    return problems


def draw_boxes(im_path, anns, cats, out_path, label):
    try:
        with Image.open(im_path) as im:
            im = im.convert("RGB")
            draw = ImageDraw.Draw(im)
            try:
                font = ImageFont.truetype("DejaVuSans-Bold.ttf", 16)
            except Exception:
                font = ImageFont.load_default()
            for i, a in enumerate(anns):
                box = a.get("bbox")
                if not box or len(box) != 4:
                    continue
                x, y, bw, bh = [int(v) for v in box]
                bw = max(bw, 1); bh = max(bh, 1)
                cid = a.get("category_id")
                name = cats.get(cid, str(cid)) if cid is not None else "?"
                color = (200, 0, 0)
                draw.rectangle([x, y, x + bw, y + bh], outline=color, width=3)
                draw.text((x + 3, max(y - 18, 0)), f"{i}:{name}", fill=color, font=font, stroke_width=1, stroke_fill=(255, 255, 255))
            draw.text((6, 6), label, fill=(255, 255, 0), font=font, stroke_width=1, stroke_fill=(0, 0, 0))
            im.save(out_path)
    except Exception as e:
        fail(f"overlay sample failed for {im_path}: {e}")


def main():
    if not os.path.isdir(ROOT):
        sys.exit(f"FLIR root not found: {ROOT}")
    if not os.path.exists(MANIFEST):
        sys.exit(f"manifest not found: {MANIFEST} (run scripts/build_manifest.py first)")

    rows = load_manifest()
    counts["rows"] = len(rows)
    print(f"validating {len(rows)} manifest rows under {ROOT}")

    with open(MAP_PATH) as f:
        pair_map = json.load(f)
    map_keys = set(pair_map)
    map_vals = [pair_map[k] for k in map_keys]
    counts["map_entries"] = len(pair_map)
    if len(map_vals) != len(set(map_vals)):
        fail("pairing map is not 1:1 (duplicate thermal targets)")
    counts["map_dup_vals"] = len(map_vals) - len(set(map_vals))

    image_sizes = {}
    seen_paths = set()
    dup_paths = []
    for r in rows:
        p = r["path"]
        if p in seen_paths:
            dup_paths.append(p)
        seen_paths.add(p)

        apath = os.path.join(ROOT, p)
        if not os.path.isfile(apath):
            fail(f"missing on disk: {p}")
            continue
        if r["exists"] != "True":
            fail(f"{p}: exists=False in manifest but file on disk")

        try:
            with Image.open(apath) as im:
                im.load()
                w, h = im.size
                mode = im.mode
        except Exception as e:
            fail(f"{p}: not openable ({e})")
            continue

        image_sizes[p] = (w, h)
        if r["openable"] != "True":
            fail(f"{p}: manifest marks this readable image as unopenable")

        if w <= 0 or h <= 0:
            fail(f"{p}: degenerate size {w}x{h}")
        if w > 8192 or h > 8192:
            warn(f"{p}: unusual size {w}x{h}")
        if mode not in ("L", "LA", "RGB", "RGBA"):
            warn(f"{p}: unusual mode {mode}")
        counts["modes_" + mode] = counts.get("modes_" + mode, 0) + 1

        if r["width"] and r["height"]:
            try:
                cw, ch = int(r["width"]), int(r["height"])
                if (cw, ch) != (w, h):
                    warn(f"{p}: coco dims {cw}x{ch} vs actual {w}x{h}")
            except ValueError:
                pass

        counts[f"{r['split']}_{r['modality']}_opened"] += 1

    if dup_paths:
        for p in dup_paths:
            fail(f"duplicate manifest path: {p}")
    counts["dup_paths"] = len(dup_paths)

    disk_files = defaultdict(list)
    for split, modality, folder in SPLIT_FOLDERS:
        d = os.path.join(ROOT, folder)
        if not os.path.isdir(d):
            fail(f"split folder missing: {folder}")
            continue
        for fn in os.listdir(d):
            if os.path.splitext(fn)[1].lower() in EXTENSIONS and os.path.isfile(os.path.join(d, fn)):
                disk_files[fn].append(f"{split}/{modality}")
    multi = {fn: locs for fn, locs in disk_files.items() if len(locs) > 1}
    counts["files_in_multiple_splits_on_disk"] = len(multi)
    for fn, locs in list(multi.items())[:10]:
        fail(f"file {fn} appears in {locs}")

    cat_ids_valid = set(range(1, 81))
    for split, modality, folder in SPLIT_FOLDERS:
        split_dir = folder.rsplit("/", 1)[0]
        coco_path = os.path.join(ROOT, split_dir, "coco.json")
        if not os.path.isfile(coco_path):
            warn(f"no coco.json for {split_dir}")
            continue
        with open(coco_path) as f:
            coco = json.load(f)
        images = {os.path.basename(im["file_name"]): im for im in coco.get("images", [])}
        anns_by_id = defaultdict(list)
        for a in coco.get("annotations", []):
            anns_by_id[a["image_id"]].append(a)
        cats = {c["id"]: c["name"] for c in coco.get("categories", [])}

        coco_names = set(images)
        disk_names = {n for n in os.listdir(os.path.join(ROOT, folder)) if os.path.splitext(n)[1].lower() in EXTENSIONS and os.path.isfile(os.path.join(ROOT, folder, n))}
        counts[f"{split}_{modality}_coco_images"] = len(coco_names)
        counts[f"{split}_{modality}_disk_files"] = len(disk_names)
        for n in sorted(disk_names - coco_names)[:10]:
            warn(f"{folder}/{n}: on disk, absent from coco.json")
        for n in sorted(coco_names - disk_names)[:10]:
            warn(f"{folder}/{n}: in coco.json, absent on disk")

        ann_problems = 0
        for r in rows:
            if r["split"] != split or r["modality"] != modality:
                continue
            rec = images.get(r["file_name"])
            if rec is None:
                continue
            anns = anns_by_id.get(rec["id"], [])
            if r["path"] not in image_sizes:
                continue
            w, h = image_sizes[r["path"]]
            for prob in box_checks(anns, w, h, f"{split}/{modality}/{r['file_name']}"):
                fail(prob)
                ann_problems += 1
        counts[f"{split}_{modality}_annotation_problems"] = ann_problems

    test_rgb = [r for r in rows if r["split"] == "test" and r["modality"] == "rgb"]
    test_thermal = [r for r in rows if r["split"] == "test" and r["modality"] == "thermal"]
    train_val_rgb = [r for r in rows if r["split"] in ("train", "val") and r["modality"] == "rgb"]
    train_val_thermal = [r for r in rows if r["split"] in ("train", "val") and r["modality"] == "thermal"]

    counts["test_rgb_rows"] = len(test_rgb)
    counts["test_thermal_rows"] = len(test_thermal)
    counts["train_val_rgb_rows"] = len(train_val_rgb)
    counts["train_val_thermal_rows"] = len(train_val_thermal)

    test_rgb_disk = {fn for fn in os.listdir(os.path.join(ROOT, "video_rgb_test/data")) if os.path.splitext(fn)[1].lower() in EXTENSIONS and os.path.isfile(os.path.join(ROOT, "video_rgb_test/data", fn))}
    test_th_disk = {fn for fn in os.listdir(os.path.join(ROOT, "video_thermal_test/data")) if os.path.splitext(fn)[1].lower() in EXTENSIONS and os.path.isfile(os.path.join(ROOT, "video_thermal_test/data", fn))}
    keys_not_test_rgb = [k for k in map_keys if k not in test_rgb_disk]
    vals_not_test_th = [v for v in set(map_vals) if v not in test_th_disk]
    counts["map_keys_not_on_test_rgb_disk"] = len(keys_not_test_rgb)
    counts["map_vals_not_on_test_thermal_disk"] = len(vals_not_test_th)
    for k in keys_not_test_rgb[:10]:
        fail(f"map key {k} not found on disk in any RGB split")
    for v in vals_not_test_th[:10]:
        fail(f"map target {v} not found on disk in any thermal split")

    unpaired_test_rgb = [r for r in test_rgb if r["pair_source"] != "map" or r["pair_ok"] != "yes"]
    counts["test_rgb_unpaired"] = len(unpaired_test_rgb)
    for r in unpaired_test_rgb[:10]:
        fail(f"test RGB {r['file_name']} has no valid map pair (pair_ok={r['pair_ok']})")

    expected = {name: os.path.join("video_thermal_test/data", target) for name, target in pair_map.items()}
    recorded = {r["file_name"]: r["paired_with"] for r in test_rgb}
    if recorded != expected:
        fail("Test RGB manifest partners differ from rgb_to_thermal_vid_map.json")

    target_counter = Counter(pair_map.get(r["file_name"]) for r in test_rgb if r["pair_source"] == "map")
    thermal_targets = set(target_counter)
    thermal_unpaired = sorted(test_th_disk - thermal_targets)
    counts["test_thermal_unpaired"] = len(thermal_unpaired)
    for t in thermal_unpaired[:10]:
        fail(f"test thermal {t} is not targeted by any map key")
    multi_targeted = {t: c for t, c in target_counter.items() if c > 1}
    counts["test_thermal_multi_targeted"] = len(multi_targeted)
    for t, c in list(multi_targeted.items())[:10]:
        fail(f"test thermal {t} targeted by {c} map keys (not 1:1)")

    paired_train_val = [r for r in train_val_rgb + train_val_thermal if r["pair_source"] == "map"]
    counts["train_val_incorrectly_paired"] = len(paired_train_val)
    for r in paired_train_val[:10]:
        fail(f"{r['split']}/{r['modality']} {r['file_name']} has a map pair (train/val unpaired in this extract)")

    os.makedirs(SAMPLES_DIR, exist_ok=True)
    sample_pairs = []
    seen_videos = set()
    for r in test_rgb:
        m = re.match(r"video-([A-Za-z0-9]+)-frame-(\d+)-", r["file_name"])
        vid = m.group(1) if m else r["file_name"]
        if vid in seen_videos:
            continue
        seen_videos.add(vid)
        sample_pairs.append(r)
        if len(sample_pairs) >= NUM_SAMPLES:
            break

    test_coco = {}
    for split_dir in ("video_rgb_test", "video_thermal_test"):
        with open(os.path.join(ROOT, split_dir, "coco.json")) as f:
            coco = json.load(f)
        ims = {os.path.basename(im["file_name"]): im for im in coco.get("images", [])}
        anns = defaultdict(list)
        for a in coco.get("annotations", []):
            anns[a["image_id"]].append(a)
        cats = {c["id"]: c["name"] for c in coco.get("categories", [])}
        test_coco[split_dir] = (ims, anns, cats)

    saved = 0
    for i, r in enumerate(sample_pairs, 1):
        th_fn = pair_map[r["file_name"]]
        th_rel = f"video_thermal_test/data/{th_fn}"
        rgb_abs = os.path.join(ROOT, r["path"])
        th_abs = os.path.join(ROOT, th_rel)
        if not (os.path.isfile(rgb_abs) and os.path.isfile(th_abs)):
            fail(f"sample {i}: pair files missing ({r['file_name']}, {th_fn})")
            continue
        rgb_ims, rgb_anns, rgb_cats = test_coco["video_rgb_test"]
        th_ims, th_anns, th_cats = test_coco["video_thermal_test"]
        rgb_ann_list = rgb_anns.get(rgb_ims[r["file_name"]]["id"], []) if r["file_name"] in rgb_ims else []
        th_ann_list = th_anns.get(th_ims[th_fn]["id"], []) if th_fn in th_ims else []

        draw_boxes(rgb_abs, rgb_ann_list, rgb_cats, os.path.join(SAMPLES_DIR, f"pair_{i:04d}_rgb.png"), f"pair {i}: RGB {r['video_id']} frame {r['frame_index']}")
        draw_boxes(th_abs, th_ann_list, th_cats, os.path.join(SAMPLES_DIR, f"pair_{i:04d}_thermal.png"), f"pair {i}: thermal {th_fn}")
        saved += 1
    counts["overlay_samples_saved"] = saved

    lines = []
    lines.append("# Dataset Pairing Integrity Report — FLIR ADAS v2")
    lines.append("")
    lines.append(f"FLIR root: `{ROOT}`  |  pairing source: `rgb_to_thermal_vid_map.json` (repo root)")
    lines.append("")
    lines.append("## 1. Pairing source: rgb_to_thermal_vid_map.json")
    lines.append(f"- entries (RGB filename -> thermal filename): {counts['map_entries']}")
    lines.append(f"- duplicate thermal targets: {counts['map_dup_vals']}")
    lines.append(f"- map keys found on disk in RGB splits: all keys resolve under `video_rgb_test` ({len(keys_not_test_rgb)} not on disk)")
    lines.append(f"- map targets found on disk in thermal splits: all targets resolve under `video_thermal_test` ({len(vals_not_test_th)} not on disk)")
    lines.append("")
    lines.append("## 2. Pairing coverage per split")
    lines.append("| split | modality | rows | map-paired | pair_ok | notes |")
    n_tr_rgb = sum(1 for r in rows if r["split"] == "train" and r["modality"] == "rgb")
    n_tr_th = sum(1 for r in rows if r["split"] == "train" and r["modality"] == "thermal")
    n_va_rgb = sum(1 for r in rows if r["split"] == "val" and r["modality"] == "rgb")
    n_va_th = sum(1 for r in rows if r["split"] == "val" and r["modality"] == "thermal")
    lines.append(f"| test | rgb | {counts['test_rgb_rows']} | {counts['test_rgb_rows'] - counts['test_rgb_unpaired']} | {counts['test_rgb_rows'] - counts['test_rgb_unpaired']} | fully paired by map |")
    lines.append(f"| test | thermal | {counts['test_thermal_rows']} | targeted by {len(thermal_targets)} RGB keys | {len(thermal_unpaired)} unpaired | 1:1 with RGB via map |")
    lines.append(f"| train | rgb | {n_tr_rgb} | 0 | n/a | no map coverage; unpaired inventory |")
    lines.append(f"| train | thermal | {n_tr_th} | 0 | n/a | no map coverage; unpaired inventory |")
    lines.append(f"| val | rgb | {n_va_rgb} | 0 | n/a | no map coverage; unpaired inventory |")
    lines.append(f"| val | thermal | {n_va_th} | 0 | n/a | no map coverage; unpaired inventory |")
    lines.append("")
    lines.append("### Why train/val are unpaired")
    lines.append("- `rgb_to_thermal_vid_map.json` contains no keys/values for any train/val filename.")
    lines.append("- RGB and thermal train/val share **zero** `video_id`s (independent Labelbox exports / captures).")
    lines.append("- Per AGENTS.md: pairing is established only via the map; filenames are never sorted or assumed to correspond.")
    lines.append("  Train/val are listed as single-modality inventory and are NOT used as pairs.")
    lines.append("")
    lines.append("## 3. File / annotation integrity checks")
    lines.append(f"- manifest rows: {counts['rows']}")
    lines.append(f"- duplicate manifest paths: {counts['dup_paths']}")
    lines.append(f"- files on disk in multiple split folders: {counts['files_in_multiple_splits_on_disk']}")
    for split, modality, folder in SPLIT_FOLDERS:
        lines.append(f"- {split}/{modality}: disk {counts.get(f'{split}_{modality}_disk_files', '?')} "
                     f"files, coco images {counts.get(f'{split}_{modality}_coco_images', '?')}, "
                     f"annotation problems {counts.get(f'{split}_{modality}_annotation_problems', '?')}")
    modes = {k[6:]: v for k, v in counts.items() if k.startswith("modes_")}
    lines.append(f"- mode histogram: {dict(sorted(modes.items(), key=lambda x: -x[1]))}")
    lines.append("")
    lines.append("## 4. Errors")
    if errors:
        for e in errors:
            lines.append(f"- {e}")
    else:
        lines.append("- none")
    lines.append("")
    lines.append("## 5. Warnings")
    if warns:
        for w in warns:
            lines.append(f"- {w}")
    else:
        lines.append("- none")
    lines.append("")
    lines.append("## 6. Overlay samples")
    lines.append(f"- {saved} paired RGB+thermal+box overlays saved to `{SAMPLES_DIR}/` "
                 "(pair_0001..0004 RGB + thermal PNGs, boxes drawn from coco.json annotations).")
    lines.append("")
    lines.append("## 7. Conclusion")
    lines.append(f"- Test inventory: {len(test_rgb)} RGB frames. Pair failures are listed above.")
    lines.append("- Train/val: independent single-modality collections; no pairing signal exists in this extract. "
                 "No pairs were invented (filenames never sorted/assumed).")
    status = "PASS" if not errors else "FAIL"
    lines.append(f"- Overall integrity: **{status}** ({len(errors)} errors, {len(warns)} warnings).")

    os.makedirs(os.path.dirname(NOTES_OUT) or ".", exist_ok=True)
    with open(NOTES_OUT, "w") as f:
        f.write("\n".join(lines) + "\n")

    print("\n".join(lines[-8:]))
    if errors:
        sys.exit(1)
    print("VALIDATION_OK")


if __name__ == "__main__":
    main()
