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


# External Datasets Audit (verified on disk)

## 2. LLVIP (`datasets/LLVIP`)
- Structure: `visible/train`, `visible/test`, `infrared/train`, `infrared/test`, `Annotations/` (VOC XML)
- Pairs: 15488 annotations; visible train 12025 / test 3463; infrared mirrors visible
- Filename scheme: `010001.jpg`.. shared between visible/infrared and annotations
- Annotation format: VOC XML (`<annotation><object><name>person</name><bndbox>...</bndbox></object></annotation>`), one XML per image with the same basename
- Classes: pedestrian (`person`) only
- Resolution: variable; verified per sample at loader build time
- Use: E8 zero-shot + low-light ratio verification + optional adaptation
- Class mapping: `person` -> canonical project ID 0 (FLIR source category 1)

## 3. M3FD_Detection-001 (`datasets/M3FD_Detection-001`)
- Structure: `Vis/`, `Ir/`, `Annotation/` (VOC XML)
- Pairs: 4200 Vis + 4200 Ir + 4200 annotations (filename-aligned `00000.png`..`04199.png`)
- Native resolution: 1024x768 (width x height), depth 3
- XML class counts across all 4,200 annotations: Car 18,296, People 11,477, Lamp 2,405, Truck 1,008, Bus 700 and Motorcycle 521.
- Classes: mapped to `flir-active-15-v1` via `configs/class_mappings.yaml` (`People`->0, `Car`->2, `Motorcycle`->3, `Bus`->4, `Truck`->6); Lamp is excluded and source-aware classification masks exclude unsupported project classes
- Use: E9 zero-shot + optional adaptation
- Class mapping: explicit overlapping class mapping required; reported separately from FLIR

## 4. kaist-cvpr15 (`datasets/kaist-cvpr15`)
- Structure: `images/set00..set11/<V000..>/{visible,lwir}/`, `annotations-xml-new/` and `annotations-xml-new-sanitized/` (VOC XML), `imageSets/` (train/test split lists)
- Image scheme: `setXX/V000/I00000` style; each V-vid folder has `visible/` and `lwir/` frames paired by frame index
- Annotations: VOC XML under `annotations-xml-new/setXX/V000/I00000.xml` etc.; sanitized copy also present
- imageSets: `train-all-01/02/04/20.txt`, `train-day/night-*.txt`, `test-all/day/night-01/20.txt`
- Classes: `person` (pedestrian), with `occluded` tags documented; excluded classes listed in `configs/class_mappings.yaml`
- Filtering/protocol: E11 intersects available RGB/LWIR frame pairs with the deduplicated test-all-01, test-all-20, test-day-01 and test-night-01 lists. It uses annotations-xml-new, canonical person ID 0, and excludes nonzero occlusion tags. The current parser reads native x/y/width/height boxes and the occlusion field; rerun any older KAIST evaluations that used the corner-only reader. Report project detection AP separately from the official KAIST miss-rate protocol.
- Use: E11 zero-shot / benchmark eval; results reported separately from FLIR

The workstation mixed training protocol uses separate KAIST training and validation videos from the train-all-20 list. It also trains on M3FD. See the [workstation split and annotation details](experiments.md#workstation-multi-dataset-protocol).

## Summary table

| Dataset | Role | Pairs | Labels | Annotation format | Experiment |
|---------|------|-------|--------|-------------------|------------|
| FLIR ADAS v2 | Primary (supervised) | 3749 test pairs (1:1 via map); train/val single-modality unpaired | Yes | COCO JSON | E1–E7, E10 |
| M3FD_Detection-001 | External supervised | 4200 | Yes | VOC XML | E9 |
| LLVIP | External supervised | 15488 | Yes | VOC XML | E8 |
| kaist-cvpr15 | External supervised | set00–set11 | Yes | VOC XML | E11 |

Notes:
- FLIR thermal train/val also ship 16-bit TIFFs in `analyticsData/` (mode `I;16`, 640x512) alongside 8-bit JPEG (mode `L`, 640x512); test thermal is 8-bit JPEG.
- FLIR RGB train is 1800x1600; FLIR RGB test is 1224x1024. All native resolutions are preserved and boxes scaled to the configured input size.
- External-dataset metrics are never presented as directly comparable to FLIR without documenting preprocessing and class-mapping differences.
