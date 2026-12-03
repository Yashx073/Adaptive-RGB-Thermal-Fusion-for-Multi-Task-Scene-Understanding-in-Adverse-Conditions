# Dataset Pairing Integrity Report — FLIR ADAS v2

FLIR root: `./Teledyne FLIR ADAS Dataset`  |  pairing source: `rgb_to_thermal_vid_map.json` (repo root)

## 1. Pairing source: rgb_to_thermal_vid_map.json
- entries (RGB filename -> thermal filename): 3749
- duplicate thermal targets: 0
- map keys found on disk in RGB splits: all keys resolve under `video_rgb_test` (0 not on disk)
- map targets found on disk in thermal splits: all targets resolve under `video_thermal_test` (0 not on disk)

## 2. Pairing coverage per split
| split | modality | rows | map-paired | pair_ok | notes |
| test | rgb | 3749 | 3749 | 3749 | fully paired by map |
| test | thermal | 3749 | targeted by 3749 RGB keys | 0 unpaired | 1:1 with RGB via map |
| train | rgb | 10319 | 0 | n/a | no map coverage; unpaired inventory |
| train | thermal | 10742 | 0 | n/a | no map coverage; unpaired inventory |
| val | rgb | 1085 | 0 | n/a | no map coverage; unpaired inventory |
| val | thermal | 1144 | 0 | n/a | no map coverage; unpaired inventory |

### Why train/val are unpaired
- `rgb_to_thermal_vid_map.json` contains no keys/values for any train/val filename.
- RGB and thermal train/val share **zero** `video_id`s (independent Labelbox exports / captures).
- Per AGENTS.md: pairing is established only via the map; filenames are never sorted or assumed to correspond.
  Train/val are listed as single-modality inventory and are NOT used as pairs.

## 3. File / annotation integrity checks
- manifest rows: 30788
- duplicate manifest paths: 0
- files on disk in multiple split folders: 0
- train/rgb: disk 10319 files, coco images 10318, annotation problems 0
- train/thermal: disk 10742 files, coco images 10742, annotation problems 0
- val/rgb: disk 1085 files, coco images 1085, annotation problems 0
- val/thermal: disk 1144 files, coco images 1144, annotation problems 0
- test/rgb: disk 3749 files, coco images 3749, annotation problems 0
- test/thermal: disk 3749 files, coco images 3749, annotation problems 0
- mode histogram: {'L': 15635, 'RGB': 15153}

## 4. Errors
- none

## 5. Warnings
- images_rgb_train/data/video-GNhgScttHWdvYkPke-frame-000000-JQkmaAp6qjNJu4w5H.jpg: on disk, absent from coco.json

## 6. Overlay samples
- 4 paired RGB+thermal+box overlays saved to `outputs/phase1_samples/` (pair_0001..0004 RGB + thermal PNGs, boxes drawn from coco.json annotations).

## 7. Conclusion
- Test split: 3749 RGB <-> 3749 thermal pairs confirmed via `rgb_to_thermal_vid_map.json`, all files present on both sides, bijective 1:1 mapping.
- Train/val: independent single-modality collections; no pairing signal exists in this extract. No pairs were invented (filenames never sorted/assumed).
- Overall integrity: **PASS** (0 errors, 1 warnings).
