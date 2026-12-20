# Project handoff for adaptive RGB–thermal fusion

**20 December 2026 · M.Tech CSE · Branch `main` · Latest verified training code `8c546da1`**

*Context-Aware Adaptive RGB–Thermal Fusion for Multi-Task Scene Understanding under Adverse Weather and Low-Light Conditions*

The project studies whether using image quality to weight RGB and thermal features improves object detection and semantic segmentation. Comparing E5 with E6 isolates the contribution of quality cues. [Research specification](topic1.txt) · [Project instructions](AGENTS.md) · [GPU runbook](docs/gpu_v2.md) · [Results](docs/results.md)

| Work | Latest evidence | Next decision |
|---|---|---|
| V1 detector | `E6_long` completed 200 epochs. Epoch 15 won at 39.26% mean validation mAP@50. Four test reports cover 49,459 pairs. | Keep the epoch-15 export as the reference. FLIR test mAP@50 was 8.42%. |
| V2 joint model | The user's RTX A4000 completed a 640 × 640 one-batch smoke test and reloaded the export with both optional heads enabled. | Full V2 training, held-out accuracy and target-device timing are pending. |
| FLIR alignment study | On 20 December the GPU log reached `Reports: outputs/study/folds/reports.zip`. The runner prints this after completing its configured trials and writing the archive. | Collect the plan, summary and six detailed validation reports to assess alignment. All six summary rows were received on 20 December. See the completed fold results below. |
| Supervision | FMB provides 1,500 pairs with semantic masks. The smoke test used simulated conditions. | Obtain reviewed weather and visibility targets for the original pairs. |

[GPU status checks](#check-the-existing-session) · [V2 changes](#v2-implementation-and-verification) · [V1 checkpoint](#which-checkpoint-to-use) · [Test scores](#gpu-test-results) · [Alignment audit](#flir-alignment-and-localization) · [Next experiments](#remaining-work-in-order) · [Guide briefing](#one-minute-guide-update)

## Start here on the GPU

The user runs long jobs manually in the `student-rgbt` container. Give them commands for `/workspace` and interpret the output they return. The laptop and GPU have separate `outputs/` directories. The latest remote log reports the completed archive `outputs/study/folds/reports.zip`. The archive and its metrics have yet to be supplied locally.

### Check the existing session

The latest log reached the runner's final archive step. Exit `tail -f` with `Ctrl+C`, then read `outputs/study/folds/plan.json` and `outputs/study/folds/summary.json`. Verify all three folds have both control and alignment results using the read-only table command below. The last displayed ECE was `0.05987120439804299` (5.99%). Its trial identity needs confirmation from the full report, and the value alone cannot establish an accuracy improvement. The earlier duplicate-session message has been superseded by this completion output.

```bash
cd /workspace
git rev-parse HEAD
tmux ls
tmux list-panes -t v2-folds -F '#{pane_current_command} pid=#{pane_pid} dead=#{pane_dead}'
ps -eo pid,ppid,etime,time,stat,pcpu,args | grep -E '[s]cripts/(run_v2|train|evaluate)\.py'
tail -n 35 outputs/v2-folds.log
nvidia-smi
```

- **Active.** Look for a Python `run_v2.py folds` process and a training or evaluation child under `outputs/study/folds`. Watch `tail -f outputs/v2-folds.log` for advancing steps. `Ctrl+C` exits the log viewer. A detached tmux job continues across browser disconnects while the container stays up. The container can show an empty GPU process table during active training.
- **Possibly complete.** Check for six distinct fold and variant combinations, their validation JSON files and `outputs/study/folds/reports.zip`. The runner updates `summary.json` after each trial, so it can appear partway through the study.
- **Interrupted.** If the Python processes have exited, inspect the last traceback and `outputs/study/folds/plan.json`. Address the cause first. The runner resumes from each trial's `last.pt` and skips completed work. Preserve the plan, logs and checkpoints. A changed source fingerprint, seed list or budget requires a fresh study directory.

Use the original launch command below only for an incomplete, inactive study with the session name free. Keep one active training job on the A4000.

```bash
tmux new-session -d -s v2-folds -c /workspace '
python3 -u scripts/run_v2.py folds \
  --seeds 42 \
  --epochs 40 \
  --output-dir outputs/study \
  >> outputs/v2-folds.log 2>&1'
```

### Interpret the alignment study

The [study runner](scripts/run_v2.py) trains six fresh **detection-only** E6 models on paired FLIR. Each fold compares `control` with `alignment`, changing only `--align-flir`. Each run uses ImageNet ResNet-18 encoders, 128 FPN channels, 640-pixel input, batch 2, accumulation 8, zero workers, seed 42, up to 40 epochs and early stopping after 12 epochs without improvement. Selection uses validation mAP@50 with lower loss breaking ties.

The following counts were verified with the local [FLIR adapter](src/data/flir_dataset.py) and pairing map. They describe the planned splits. Each of the 3,523 development pairs appears in validation once. The held-out video `FkqCGijjAKpABetZZ` and its 226 frames stay outside all three folds.

| Fold | Train pairs | Validation pairs | Validation videos | Classes present in validation | Person boxes in validation |
|---:|---:|---:|---:|---:|---:|
| 0 | 2,152 | 1,371 | 2 | 8 | 8,467 |
| 1 | 2,547 | 976 | 2 | 3 | 0 |
| 2 | 2,347 | 1,176 | 3 | 7 | 2,278 |

**Compare alignment against its own control within each fold.** Fold 1 contains only car, truck and sign annotations in validation. Pedestrian recall is undefined there. Class coverage differs across folds, and each fold has one planned seed. Report the paired changes in mAP@50, mAP@75, mAP@50–95, recall and false positives per image. Check per-class AP and label counts before interpreting means. Registration remains an open decision.

Trial paths follow `outputs/study/folds/seed-42/fold-{0,1,2}/{control,alignment}/E6/`. Look for `config.json`, `provenance.json`, `train.csv`, `checkpoints/{best,last}.pt` and `evaluation/val/flir/flir_val_metrics.json`. The detailed JSON includes false positives and class AP. Run this read-only check from `/workspace` to see which trials have finished evaluation.

```bash
python3 - <<'PY'
import json
from pathlib import Path

root = Path("outputs/study/folds/seed-42")
print("fold variant      images  AP50%  AP75%  AP50-95%  recall%  FP/image")
for fold in range(3):
    for variant in ("control", "alignment"):
        trial = root / f"fold-{fold}" / variant / "E6"
        path = trial / "evaluation/val/flir/flir_val_metrics.json"
        if not path.is_file():
            print(fold, variant, "awaiting validation report")
            continue
        m = json.loads(path.read_text())
        n = m["num_images"]
        print(f"{fold:4} {variant:10} {n:7} {100*m['map@0.5']:6.2f} "
              f"{100*m['map@0.75']:6.2f} {100*m['map@0.5:0.95']:9.2f} "
              f"{100*m['recall']:8.2f} {m['fp']/n:9.2f}")
PY
```


## Completed fold results received on 20 December

The user supplied the GPU plan and all six summary rows. The plan matches source fingerprint `352be1424d0d3053a014a9fa825cb5510397b7680620dcf589510038e71eee63`, seed 42, a 40-epoch ceiling, 640-pixel input, batch 2, validation split and smoke disabled. The remote archive is 232 KB. Actual stopping epochs and per-class errors still require the detailed reports.

All scores below are percentages.

| Fold | Variant | Images | mAP@50 | mAP@75 | mAP@50–95 | Precision | Recall | F1 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 0 | control | 1371 | 3.88 | 0.33 | 1.02 | 24.24 | 12.22 | 16.25 |
| 0 | alignment | 1371 | 4.65 | 0.70 | 1.60 | 26.07 | 13.70 | 17.96 |
| 1 | control | 976 | 2.54 | 1.06 | 1.22 | 14.54 | 4.00 | 6.28 |
| 1 | alignment | 976 | 2.01 | 1.32 | 1.26 | 5.40 | 1.52 | 2.37 |
| 2 | control | 1176 | 5.24 | 0.43 | 1.42 | 9.53 | 12.88 | 10.96 |
| 2 | alignment | 1176 | 5.64 | 0.66 | 1.63 | 12.44 | 13.59 | 12.99 |

| Equal-weight fold mean | mAP@50 | mAP@75 | mAP@50–95 | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|
| control | 3.89 | 0.61 | 1.22 | 16.11 | 9.70 | 11.16 |
| alignment | 4.10 | 0.90 | 1.50 | 14.64 | 9.60 | 11.11 |

Alignment improves AP@50 on folds 0 and 2 and reduces it on fold 1. It improves AP@75 and AP@50–95 on all three folds. The mean AP@50 gain is only 0.21 percentage points. Fold 1 precision falls from 14.54% to 5.40% and recall from 4.00% to 1.52%. Overall generalization remains poor with either preprocessing choice.

These fold means are descriptive averages across different class distributions. Fold 1 has no pedestrian labels. One seed gives no estimate of seed variability, so the reported zero population standard deviations cannot establish stability. The fold scores use fresh FLIR-only training and different validation videos from V1's mixed-source run.

Keep alignment experimental until the fold 1 regression is understood. Next collect the archive, inspect per-class AP, TP/FP/FN, training CSVs, selected epochs and overlays across all folds. Check class coverage and geometry before choosing the final candidate. A broader data or evaluation issue remains possible and needs inspection. Freeze the test split throughout this diagnosis.

## V2 implementation and verification

### Code and environment

| Revision | Role |
|---|---|
| `6692183e9231e0330223e3e781a0820704209657` | V1 training code recorded in the exported checkpoint |
| `a7cf35d87faec526df9b82852193aea95937bafa` | V2 model, data, evaluation and experiment runner |
| `8c546da1ba8a78eb07893bff60a8022008c02927` | Pillow 10 thermal resize fix, confirmed in local Git and the A4000 smoke export |

- **GPU.** NVIDIA RTX A4000, 16 GB, Python 3.11, PyTorch 2.5.1+cu124, CUDA 12.4. Use `--num-workers 0` for training and evaluation. The container has 64 MiB of shared memory and originally had a soft open-file limit of 1,024. Earlier runs hit both limits. LLVIP evaluation succeeded with zero workers in `llvip_retry`. The launcher now forwards this setting and the metrics code copies targets out of worker storage.
- **Laptop.** RTX 3050 Laptop GPU, 4 GB. Limit local training to one-batch checks or a 16-sample overfit check. Run manifest-generating tests in a scratch copy with its own `data/`. Preserve datasets, pairing maps, manifests, thermal statistics, archives and weights. Keep the demo local. Publishing, deploying and pushing require an explicit request.
- **Source package.** Edit the repository root. Both guide folders and all 79 entries in the [GPU ZIP](guide_training/guide_gpu_training.zip) matched at verification. Its marker records the V2 base commit plus the resize patch. Source SHA-256 is `352be1424d0d3053a014a9fa825cb5510397b7680620dcf589510038e71eee63`. Keep both copies and the ZIP synchronized when changing packaged code.
- **Local verification.** The earlier V1 check recorded 84 passes and one skipped ONNX check. The latest V2 scratch run recorded 99 passes, including thermal resizing and ONNX comparison. The pinned Python 3.11, Pillow 10.4.0 and PyTorch 2.5.1 stack passed a CPU joint batch. The laptop GPU passed the [launcher](train_model.py) and checkpoint check with newer libraries. A separate check covered one frame from each of seven development videos at 320, 640 and 800 pixels, including 8-bit and 16-bit thermal data.

### What changed

| Area | Implementation and entry points |
|---|---|
| Alignment | Bounded edge correlation estimates scale and translation from the image pair. Thermal images move into RGB coordinates. Overlays show RGB labels in green and predictions in orange on both views. [Registration](src/data/registration.py) · [Audit](scripts/audit_flir.py) |
| Augmentation and sampling | Shared zoom, translation, cropping and flipping keep RGB, thermal, boxes and masks aligned. Source balancing uses weighted draws. The class-aware variant caps rare-frame weighting at fourfold. [Transforms](src/data/transforms.py) · [Data loader](src/data/dataloader.py) |
| Detection | Optional stride-4 P2 features for small objects, IoU/GIoU/DIoU losses and ResNet-18/34/50 backbones. Source-specific masks suppress classification gradients for unsupported categories. [Options](src/engine/options.py) · [Losses](src/losses/multitask_loss.py) |
| Model selection | Detection supports mAP@50 or `--selection-metric map50-95`. Joint training selects by validation loss. New dense runs reduce the learning rate when the selected metric plateaus. [Training](scripts/train.py) · [Trainer](src/engine/trainer.py) |
| Evaluation | Configurable confidence and NMS IoU, validation-only threshold sweeps, per-class AP, calibration, failure examples, staged latency, corruption tests and ONNX Runtime parity. The demo supports optional semantic and condition outputs. [Evaluation](scripts/evaluate.py) · [Demo](app.py) |

### A4000 joint smoke test — passed

The initial `outputs/v2-smoke` attempt failed during geometric zoom with `ValueError: image has wrong mode`. Pillow 10.4.0 rejected bilinear interpolation on `I;16` TIFFs. The shared resize function now interpolates in signed 32-bit mode and restores unsigned 16-bit values for both letterboxing and zoom. The successful retry used `outputs/v2-smoke-fixed`.

The user ran the following recipe on the GPU. Use a fresh output directory for any repeat.

```bash
python3 train_model.py --smoke-test --backbone-weights random --num-workers 0 \
  --align-flir --sampling source-class --geometric --p2 --box-loss diou \
  --simulate-weather --fmb-root outputs/FMB --output-dir outputs/v2-smoke-fixed
python3 scripts/validate_checkpoint.py \
  --checkpoint outputs/v2-smoke-fixed/project_model.pt --device cuda --input-size 640
```

| A4000 measurement | Train | Validation |
|---|---:|---:|
| Total loss | 7.6088 | 7.1729 |
| Detection classification | 1.1664 | 1.1404 |
| Bounding box | 0.9785 | 0.9713 |
| Centerness | 0.6880 | 0.6886 |
| Simulated condition | 1.8711 | 1.8110 |
| FMB segmentation | 2.9059 | 2.5629 |
| Gate regularization | −0.0118 | −0.0124 |
| Positive detection locations | 9 | 21 |

The run used one training batch and one validation batch, random initialization and a learning rate of 0.0001. The smoke path deliberately picks one detection pair and one FMB pair at batch size 2, then shuffles that subset. Full source-balanced sampling still needs a full training run.

The [checkpoint validator](scripts/validate_checkpoint.py) loaded 27,699,081 parameters at 640 × 640 on CUDA. It reported `condition_head=true`, `segmentation_head=true`, `canonical_checkpoint=true` and taxonomy `flir-active-15-v1`. Its one random tensor pair yielded zero detections and weights of 37.0133% RGB and 62.9867% thermal. These values check execution only. V2 detection accuracy, segmentation mIoU and real weather performance remain unmeasured. The oneDNN messages and `torch.load` future warning accompanied a successful exit.

### Semantic and scene supervision

- **FMB.** The [official SegMiF release](https://github.com/JinyuanLiu-CV/SegMiF) supplied 1,500 visible, infrared and indexed-mask triplets with matching dimensions. The [downloader](scripts/fetch_fmb.py) verifies SHA-256, ZIP checksums and file counts. Both archives are under `outputs/FMB/`. The user ran the downloader on the A4000 and the smoke run read the training archive.
- **Split.** The [FMB adapter](src/data/fmb_dataset.py) uses 1,037 training and 183 validation pairs from 1,220 sorted training names, plus the official 280 test pairs. Sequence independence of the project validation split is unverified. FMB's native semantic IDs 0–14 have their own meanings. FMB samples supply semantic targets and zero detection classification weight.
- **Simulated conditions.** `--simulate-weather` teaches unaltered input, darkness, fog, rain, snow, smoke and dust. Unaltered means that the pipeline applied no synthetic effect. The actual weather remains unknown.
- **Reviewed conditions.** Local copies at `outputs/review/flir.csv`, `outputs/review/m3fd.csv` and `outputs/review/kaist.csv` have empty `weather`, `visibility` and `mask_path` fields. Preserve IDs and splits. Review the exact pairs for clear, fog, rain, snow, smoke or dust and use an agreed visibility scale from 0 (obscured) to 1 (fully visible). Leave uncertain rows blank. Have a second reviewer resolve disagreements. Use `--annotations outputs/review --audited-weather` in a fresh run after review. Record weather macro-F1 and visibility MAE separately from synthetic effects.
- **Original detection frames.** FLIR box-corner polygons provide detection boxes. For semantic supervision on these frames, collect native-resolution indexed PNGs with background 0, project class ID plus 1 and ignore 255. Supply `mask_path` relative to the CSV and select `--semantic-masks` in a separate run. [Annotation instructions](docs/gpu_v2.md#7-get-reviewed-weather-and-visibility-labels)

## V1 reference model and results

### Which checkpoint to use

Use the **epoch-15 export from `E6_long`** for comparisons and guide demonstrations. The local file's SHA-256 matches `outputs/v2-review/checkpoint.json`.

| Location | File or directory | Purpose |
|---|---|---|
| Laptop | `E6_long/project_model.pt` | Verified V1 inference export, 104.8 MB, 26,138,872 parameters |
| GPU | `/workspace/outputs/E6_long/project_model.pt` | Same run's exported validation winner |
| GPU | `outputs/E6_long/E6/checkpoints/` | `best.pt` for epoch 15 and `last.pt` for epoch 200, with training state |
| GPU | `outputs/E6_long/E6/train.csv` | Epoch log and validation history |
| GPU | `outputs/E6_long/E6/evaluation/` | Completed test reports in `flir/`, `m3fd/`, `kaist/` and `llvip_retry/` |
| Laptop | `outputs/v2-review/` | V1 metadata, overlays, audit, validation comparison, timing, degradation sweep and review slides |

V1 export SHA-256 is `857874a9010865d206e2a1dffa12c6373e214ad6dd183f6eff0b8697442060c8`. Compare with `sha256sum E6_long/project_model.pt` locally. The empty `E6_long/project_model.pt.tmp` is a transfer remnant. The GPU's `/workspace/project_model.pt` is a separate read-only file. The local `outputs/eval/flir_test/flir_test_metrics.json` refers to an older 16-image check with a different checkpoint. Use the four GPU reports for the results below.

### Training and model selection

E6 uses two ImageNet-initialized ResNet-18 encoders, multi-scale feature pyramids, cross-attention and a shared transformer. A spatial gate uses exposure and image detail to weight RGB and thermal features. A dense FCOS detector predicts classes and boxes. V1 trained only the detection task. Both the segmentation and condition heads were disabled. [Architecture](docs/architecture.md) · [Experimental protocol](docs/experiments.md)

| Setting | V1 value |
|---|---|
| Budget | 200 epochs in approximately 28 h 12 min on the A4000, early stopping disabled |
| Inputs | 640 × 640, seed 42, thermal normalization by bit depth |
| Optimization | AdamW, initial learning rate 0.0001, weight decay 0.0001, mixed precision |
| Batch | 2 pairs × 8 accumulation steps, effective batch 16 |
| Selection | Highest equal-weight mean validation mAP@50 across FLIR, M3FD and KAIST. Lower validation loss breaks ties. |

| Dataset | Train | Validation | Test | Scope |
|---|---:|---:|---:|---|
| FLIR | 3,185 | 338 | 226 | Project video holdout, four classes present |
| M3FD | 2,940 | 630 | 630 | Held-out split, five mapped classes |
| KAIST | 2,147 | 353 | 45,140 | Held-out visible pedestrians |
| LLVIP | 0 | 0 | 3,463 | Zero-shot low-light pedestrians |
| **Total pairs** | **8,272** | **1,321** | **49,459** | |

- **FLIR.** The authoritative `rgb_to_thermal_vid_map.json` links 3,749 unique pairs from eight videos in the source video test collection. The standard project split assigns six whole videos to training, one to validation and one to testing. Use the same test video throughout V2.
- **M3FD.** The sorted filename split is 70/15/15. The project maps person, car, motorcycle, bus and truck. It excludes `Lamp` because that label is ambiguous for traffic lights.
- **KAIST.** The project holds out validation videos from `train-all-20`. The full test covers 45,140 unique pairs and excludes 11,991 occluded and 9,788 unmapped annotations. The 2,252-frame `test-all-20` subset belongs to the annotation worksheet. An official KAIST miss-rate result would require a separate protocol.
- **LLVIP.** Pedestrians map to project ID 0. All 3,463 test pairs stayed outside training, checkpoint selection and confidence tuning. [Class mappings](configs/class_mappings.yaml) · [Dataset notes](docs/dataset_notes.md)

| Epoch | Train loss | Validation loss | Mean validation mAP@50 |
|---:|---:|---:|---:|
| **15** | — | — | **39.26%** |
| 69 | 0.7398 | 1.3873 | 36.59% |
| 107 | 0.7311 | 1.4184 | 36.27% |
| 108 | 0.7328 | 1.4335 | 36.30% |
| 112 | 0.7308 | 1.4208 | 36.52% |
| 123 | 0.7296 | 1.4450 | 35.98% |
| 170 | 0.7239 | 1.4823 | 36.00% |
| 200 | 0.7176 | 1.5044 | 35.38% |

The stored best score was `0.3926434492640558`. The supplied epoch-15 record lacks both loss values. Validation mAP@50 fell 3.88 percentage points from the peak while training loss continued to decline, consistent with overfitting. All four GPU tests used the epoch-15 export.

| Validation mAP@50 | FLIR | M3FD | KAIST | Equal-weight mean |
|---|---:|---:|---:|---:|
| Epoch 15, laptop FP32 rerun | 49.86% | 20.38% | 47.51% | 39.25% |
| Epoch 200, A4000 training log | 48.31% | 20.19% | 37.65% | 35.38% |

Use the training run's recorded 39.26% for model selection. The local FP32 rerun provides an independent check.

### GPU test results

Report each dataset separately because class coverage and filtering differ. The original evaluation used a confidence floor of 0.05. All score columns below are percentages.

| Dataset | mAP@50 | mAP@75 | mAP@50–95 | Precision | Recall | F1 | ECE |
|---|---:|---:|---:|---:|---:|---:|---:|
| FLIR | 8.42 | 8.42 | 6.70 | 15.07 | 13.59 | 14.29 | 18.05 |
| M3FD | 32.63 | 13.22 | 15.46 | 29.57 | 72.47 | 42.00 | 10.53 |
| KAIST | 49.42 | 6.23 | 17.22 | 29.54 | 75.51 | 42.46 | 5.06 |
| LLVIP | 45.02 | 12.49 | 18.42 | 27.82 | 59.78 | 37.97 | 7.84 |

| Dataset | Labeled objects | Correct (TP) | False alarms (FP) | Missed (FN) |
|---|---:|---:|---:|---:|
| FLIR | 1,663 | 226 | 1,274 | 1,437 |
| M3FD | 4,293 | 3,111 | 7,411 | 1,182 |
| KAIST | 34,532 | 26,075 | 62,207 | 8,457 |
| LLVIP | 8,302 | 4,963 | 12,879 | 3,339 |

Average precision (AP) summarizes the precision–recall curve. Class-mean AP (mAP) averages over evaluated classes with labeled positives. AP and mAP coincide for pedestrian-only evaluation. Intersection over union (IoU) measures box overlap. AP@50 requires IoU of at least 0.50. AP@50–95 averages ten thresholds at 0.05 intervals. Precision and recall count correct detections at IoU 0.50 as a fraction of detections and labeled objects respectively. F1 is their harmonic mean. Lower expected calibration error (ECE) indicates closer agreement between confidence and observed correctness.

| Test AP (%) by IoU | .50 | .55 | .60 | .65 | .70 | .75 | .80 | .85 | .90 | .95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FLIR, four-class mean | 8.42 | 8.42 | 8.42 | 8.42 | 8.42 | 8.42 | 8.42 | 8.04 | 0.00 | 0.00 |
| LLVIP, person | 45.02 | 39.02 | 32.92 | 26.69 | 19.33 | 12.49 | 6.63 | 1.75 | 0.28 | 0.01 |

Mean test loss was 2.1778 on the recorded local FLIR rerun and 1.6990 in the GPU LLVIP report. The supplied M3FD and KAIST summaries include AP@50, AP@75 and the ten-threshold mean. Read the full GPU JSON files for the intermediate thresholds.

### Main failure modes

- **FLIR.** The recorded local rerun reproduced test mAP and detection counts. E6 matched 226 of 678 cars, one similarly positioned car per frame. It missed all 533 people, 226 trucks and 226 signs. Car AP@50 was 33.66%. Each other class scored 0%. The validation video contains 338 people and 338 cars. Trucks and signs enter the test mean without contributing to the FLIR validation mean.
- **M3FD.** The detector reached 72.47% recall with 7,411 false alarms. Inspect errors by class and object size.
- **KAIST.** Recall reached 75.51%. AP fell from 49.42% at IoU 0.50 to 6.23% at 0.75. Inspect box placement and compare localization losses.
- **LLVIP.** V1 found 4,963 of 8,302 pedestrians and produced 3.72 false alarms per image. This measures low-light transfer. The benefit of fusion over RGB alone needs matched controls.

## Validation experiments with frozen V1 weights

### FLIR alignment and localization

The local audit used 16 evenly spaced training frames from each of six videos and all 338 frames from the validation video. The following two validation runs used the same export, input size 640, batch 2, confidence 0.05 and NMS IoU 0.50. Their JSON files are `outputs/v2-review/original/flir_val_metrics.json` and `outputs/v2-review/validation/flir_val_metrics.json`.

| Validation metric | Original | Registered |
|---|---:|---:|
| True positives | 374 | 523 |
| False positives | 424 | 196 |
| False negatives | 302 | 153 |
| Precision | 46.87% | 72.74% |
| Recall | 55.33% | 77.37% |
| F1 | 50.75% | 74.98% |
| mAP@50 | 49.86% | 66.65% |
| mAP@75 | 0.04% | 0.34% |
| mAP@50–95 | 10.00% | 9.00% |
| ECE | 24.84% | 32.79% |
| Mean loss | 1.5447 | 1.3801 |

Registration removed 228 false positives on the validation video. Stricter mean AP fell by 1.00 percentage point and calibration worsened. The single-frame audit in `outputs/v2-review/audit/audit.json` provides the following breakdown. Its registered validation mAP@50 was 66.62%, slightly different from the batched 66.65% above.

| Audit measure | Original | Registered |
|---|---:|---:|
| Validation median pedestrian center gap, input pixels | 22.75 | 4.64 |
| Validation small objects missed, out of 338 below 32² pixels | 282 | 123 |
| Validation medium objects missed, out of 338 | 20 | 30 |
| Validation pedestrian TP | 56 | 215 |
| Validation pedestrian FP | 366 | 141 |
| Training sample median pedestrian center gap, input pixels | 18.19 | 6.57 |
| Training sample small objects missed, out of 1,695 | 762 | 862 |
| Training sample mAP@50, 96 frames | 51.81% | 43.63% |

The gap measures each RGB pedestrian center against its nearest thermal annotation. Crowded frames can pair different people. A smaller gap alone cannot establish better detection. Review the original and registered overlays in `outputs/v2-review/audit/` and the paired fold results before enabling registration for a long run.

The full paired FLIR training split contains 29,877 car boxes and only 17 dog boxes. Across the three mixed training sources, 11 of 15 classes have positives. The four classes without training examples are `train` (rail), `skateboard`, `stroller` and `scooter`. Reweighting can increase exposure to rare examples. The four absent classes need additional labeled examples.

### Confidence selection

The historical sweep used the original V1 preprocessing on all 1,321 validation pairs. Precision, recall and F1 were computed separately at IoU 0.50 for each source and then averaged with equal source weights. LLVIP and all test splits stayed outside this decision.

| Cutoff | Mean precision (%) | Mean recall (%) | Mean F1 (%) |
|---:|---:|---:|---:|
| 0.05 | 34.68 | 63.10 | 43.39 |
| 0.10 | 47.21 | 58.74 | 51.74 |
| 0.15 | 54.74 | 55.37 | 54.53 |
| 0.20 | 59.57 | 51.91 | 54.91 |
| 0.25 | 64.39 | 49.43 | 55.33 |
| 0.30 | 68.42 | 46.91 | 55.05 |
| 0.35 | 71.84 | 44.20 | 54.05 |
| 0.40 | 75.56 | 40.61 | 52.24 |
| 0.45 | 80.27 | 37.65 | 50.70 |
| 0.50 | 84.87 | 34.94 | 48.94 |
| 0.55 | 89.22 | 31.38 | 45.78 |
| 0.60 | 92.82 | 25.61 | 39.21 |
| 0.65 | 94.48 | 8.77 | 15.10 |
| 0.70 | 58.65 | 2.95 | 5.51 |
| 0.75 | 58.38 | 0.99 | 1.90 |
| 0.80 | 33.33 | 0.29 | 0.57 |
| 0.85 | 0.00 | 0.00 | 0.00 |
| 0.90 | 0.00 | 0.00 | 0.00 |
| 0.95 | 0.00 | 0.00 | 0.00 |

**0.25 gave the highest mean F1 of 55.33%.** Relative to 0.05, F1 improved 11.94 percentage points and recall fell 13.67 points. At 0.15, F1 stayed within 0.80 points of the best value with higher recall. These are candidate demo settings. The four V1 test reports use 0.05.

The **registered FLIR validation video alone** gave different operating points. Recompute the sweep for the selected V2 export. Keep the same 0.05 AP score floor and the same operating point for direct V1/V2 comparisons.

| Cutoff | Precision | Recall | F1 | False positives |
|---:|---:|---:|---:|---:|
| 0.05 | 72.74% | 77.37% | 74.98% | 196 |
| 0.15 | 79.94% | 77.22% | 78.56% | 131 |
| 0.25 | 80.91% | 75.89% | 78.32% | 121 |

## Demo, robustness and speed

### Show the learned gate to the guide

From the laptop project root, use a Python environment with PyTorch and Gradio. The system Python currently lacks Gradio. The [pinned environment](requirements-lock.txt) includes it. Set the checkpoint explicitly so the demo uses V1.

```bash
RGBTHERMAL_CHECKPOINT=E6_long/project_model.pt python3 app.py
```

Open `http://127.0.0.1:7860`. Run the preloaded FLIR pair, then apply medium darkness to RGB only and repeat. Compare the boxes, Grad-CAM, gate map and weights. The following values came from the local inference function on that pair.

| Input | RGB weight | Thermal weight |
|---|---:|---:|
| Original pair | 62.0% | 38.0% |
| Simulated darkness on RGB only | 37.9% | 62.1% |

Thermal weight rose by 24.1 percentage points. This example demonstrates gate response. The effect on detection needs the matched comparisons below.

A separate exploratory sweep covered 16 validation frames under 25 settings, including the unmodified baseline. The mean thermal weight rose from 71.63% to 94.41% under medium simulated RGB darkness, while mAP@50 stayed at 50.00% for those two settings. The full CSV is `outputs/v2-review/corruptions/corruption_sweep.csv`. Run the full fixed-severity evaluation for darkness, fog and thermal degradation before drawing conclusions about robustness. Report simulated effects separately from reviewed weather observations.

### Local speed measurement

The V1 pipeline ran on a laptop RTX 3050 with registered 640 × 640 input, FP32, batch 1, five warmups and 30 timed iterations. The Gradio timer covers the model forward pass. The full pipeline measurement includes input preparation and decoding.

| Preprocessing | Forward | Decoding | End to end | FPS | Peak allocated GPU memory | Model state |
|---:|---:|---:|---:|---:|---:|---:|
| 81.52 ms | 37.53 ms | 3.67 ms | 122.73 ms | 8.15 | 171.66 MiB | 99.79 MiB |

Preprocessing accounted for about two thirds of local latency. Repeat this measurement on the intended device with the final export. Record hardware, precision, input size, batch, warmups, parameter count and model size with the stage timings.

## Remaining work in order

1. **Review the completed fold study.** The GPU log reports the final archive. Obtain `plan.json`, the six validation reports and the final fold summary. Compare the changes within each fold. Document the alignment decision and any trade-off in localization or false alarms.
2. **Isolate each V2 change.** Run `ablate` on the mixed sources with seed 42 and up to 40 epochs. Compare the control with alignment, source balancing, source plus class balancing, geometry, GIoU, DIoU, P2, ResNet-34 and ResNet-50 individually. Check per-source AP, AP@75, errors by size, false positives per image, calibration and compute cost.
3. **Test the research hypothesis.** Run `matched` on the same paired FLIR frames for E1 RGB, E2 thermal, E3 feature concatenation, E4 fixed fusion, E5 adaptive feature gates and a fresh E6 with quality cues. The runner uses `--paired-baselines`, disables registration, matches initialization of shared components, and fixes 640 pixels, batch 2, accumulation 8, 40 epochs and validation AP@50 selection. Use seeds 42, 43 and 44. Report the mean and population standard deviation, with paired E5/E6 differences for each seed.
4. **Run external references.** The YOLO11n RGB, thermal, early-, mid- and late-fusion paths and RGB RT-DETR-L have small-batch checks. Run `references` for all seeds. Document their own losses, random initialization and validation-loss selection. Keep any supervised M3FD adaptation comparison separate from zero-shot transfer. [Comparison commands](docs/gpu_v2.md#4-compare-changes-and-baselines)
5. **Train the selected V2 candidate.** Use a fresh directory such as `outputs/E6_v2` and retain changes supported by validation. The example budget is 80 epochs with early stopping patience 12 and learning-rate patience 3. Joint training selects by validation loss. A detection-only candidate can use `--selection-metric map50-95`. Keep V1 available for comparison. Run FMB segmentation and simulated conditions first if reviewed scene labels are still pending. Record mIoU, Dice, pixel accuracy and per-split mask coverage. Train and evaluate reviewed conditions separately. [Candidate recipe](docs/gpu_v2.md#5-train-the-candidate-after-reviewing-validation)
6. **Freeze the evaluation protocol.** Run `report --split val`, inspect calibration, adverse-condition curves and failure cases, select the confidence policy on validation and verify the final ONNX output against PyTorch. Freeze weights, preprocessing, NMS, confidence and class mappings before test scoring. Compare V1 and V2 with the same evaluator and 0.05 operating point. Use the independent LLVIP test only for low-light transfer. Score the frozen matched and reference winners on the fixed FLIR test video. [Reporting and archive commands](docs/gpu_v2.md#6-validate-profile-export-and-archive)
7. **Preserve evidence and refresh academic materials.** Save the export alongside `reports.zip`, which contains JSON, CSV and calibration plots. Keep the source commit and fingerprint, run configuration, training history, checkpoint metadata, split counts and seeds. Save overlays, logs and ONNX files separately. Keep raw data, weights and generated outputs outside Git. Update the results record, dissertation, manuscript and presentation after verified comparisons. [Results](docs/results.md) · [Dissertation](docs/dissertation.md) · [Manuscript](docs/manuscript.md)

The literature survey, research protocol and initial drafts are available in [docs](docs/). For the meeting, use the five-slide `outputs/v2-review/E6_review.pptx` and the validation overlays. The local `outputs/v2-review/reports.zip` contains V1 diagnostics. The neighboring `joint_smoke_reports.zip` contains a local pipeline check. The A4000 study artifacts must be collected separately.

## One-minute guide update

> I trained the first RGB–thermal detector for 200 epochs and evaluated the best checkpoint on 49,459 pairs across four datasets. It peaked at 39.26% mean validation mAP@50 at epoch 15 and reached 45.02% pedestrian AP@50 on the unseen LLVIP dataset. On the single FLIR test video it detected one car per frame and missed every pedestrian. Aligning the two sensors reduced false alarms from 424 to 196 on the validation video, but stricter box accuracy and calibration worsened. The next decision depends on results across seven development videos. I also verified joint training on the A4000 with real FMB masks and simulated weather for one batch. Full joint evaluation and human-reviewed weather labels are still pending.

### Decisions for the meeting

- Can we prioritize matched RGB, thermal, fixed and adaptive fusion comparisons and allocate GPU time for three seeds?
- Should the application prioritize pedestrian recall or fewer false alarms when choosing the operating point?
- Can we agree on a weather and visibility rubric, assign two reviewers and decide whether to collect pixel masks for the original detection frames?

## Downloaded fold archive inspected

The local archive at `/home/yashx073/Downloads/E6_long/folds_reports.zip` is 236,932 bytes and passed ZIP integrity verification. All six configurations, training CSVs and detailed validation reports are present. Reports were read directly from the archive. The transfer completed using Base64 piped through Wormhole text mode.

| Fold | Variant | Last epoch | Best logged AP50 epoch | TP | FP | FN |
|---|---|---:|---:|---:|---:|---:|
| 0 | control | 24 | 12 | 6,290 | 19,660 | 45,187 |
| 0 | alignment | 25 | 13 | 7,052 | 19,995 | 44,425 |
| 1 | control | 21 | 9 | 353 | 2,074 | 8,462 |
| 1 | alignment | 24 | 12 | 134 | 2,346 | 8,681 |
| 2 | control | 18 | 6 | 2,941 | 27,911 | 19,890 |
| 2 | alignment | 24 | 12 | 3,103 | 21,833 | 19,728 |

Each run ended 12 epochs after its best logged AP50 epoch, consistent with configured early stopping. All use ImageNet initialization and complete validation with confidence 0.05. Small differences between logged AP and separate evaluation appear in several runs and should be retained as separate measurements.

The class breakdown identifies the limited scope of the alignment gain.

- Fold 0 car AP50 improves from 29.14% to 36.24%, while pedestrian AP50 falls from 0.85% to 0.44%. False positives rise by 335.
- Fold 1 car AP50 falls from 1.67% to 1.09% and sign AP50 from 5.94% to 4.95%. Truck AP50 is zero with either configuration. False positives rise by 272.
- Fold 2 pedestrian AP50 improves from 11.60% to 12.30% and sign AP50 from 1.38% to 3.42%, while car AP50 falls from 23.55% to 22.96%. False positives fall by 6,078.
- Multiple evaluated classes have zero AP. Classes with null AP have no validation positives and must retain that distinction.
- The last displayed ECE of 0.0598712 belongs to fold 2 alignment.

Early stopping is functioning. Extending the same training recipe is unsupported by these curves. The next diagnostic should inspect paired RGB/thermal ground-truth and prediction overlays, annotation coordinate handling, class coverage and assignment for the failing videos. Select geometry and sampling changes using development data. These reports establish limited generalization and inconsistent alignment benefits, but cannot identify a single causal implementation defect without inspecting images and the data pipeline.


## Sampled fold audit received on 20 December

The six JSON files in `/home/yashx073/Downloads/E6_long/fold-audit-metrics.zip` passed ZIP integrity checks. This audit samples eight frames per video. The table uses original preprocessing for control checkpoints and registered preprocessing for alignment checkpoints. Scores are percentages and describe the sampled frames.

| Fold | Variant | Train / validation frames | Train mAP50 | Validation mAP50 | Small validation objects missed / total |
|---|---|---:|---:|---:|---:|
| fold-0 | alignment | 40 / 16 | 51.08 | 6.46 | 336 / 362 |
| fold-0 | control | 40 / 16 | 51.50 | 4.73 | 342 / 362 |
| fold-1 | alignment | 40 / 16 | 46.96 | 0.00 | 122 / 122 |
| fold-1 | control | 40 / 16 | 46.17 | 0.20 | 118 / 122 |
| fold-2 | alignment | 32 / 24 | 45.74 | 5.79 | 340 / 374 |
| fold-2 | control | 32 / 24 | 33.20 | 5.18 | 341 / 374 |

The sampled training scores greatly exceed held-out-video scores. Class distributions also differ. Fold 0 validation contains motor and dog examples absent from its training split. Fold 1 validation includes trucks absent from its training split. Fold 2 validation includes other_vehicle examples absent from its training split. These gaps limit interpretation of aggregate mAP and require explicit class-coverage reporting. Preserve the video-disjoint test protocol.

Small-object misses dominate folds 0 and 2. Registration reduces pedestrian center discrepancies, but detection remains poor on held-out videos. More training on the same recipe has no demonstrated benefit. Inspect representative validation overlays before attributing failures to coordinate bugs or selecting geometry changes. Then compare synchronized augmentation and P2 individually against the same control, with common-class metrics alongside the complete class results.

The metrics-only archive contains no images. The GPU archive `outputs/fold-audit.zip` retains the overlays needed for visual verification. Full-fold metrics remain the primary validation results. The sampled audit supports diagnosis.

## Corrections after the sampled audit

The current working changes record full-split detection class counts by source in training configurations and checkpoint provenance. Evaluation adds separate trained-class and unseen-class metrics while retaining the original all-class metrics. Legacy paired FLIR-only checkpoints reconstruct coverage from the current training split and record that origin. Coverage for other legacy checkpoints remains unavailable unless it was saved.

The fold runner now accepts isolated geometry, P2, sampling, loss and backbone variants while retaining the default control/alignment study. Default variant lists now round-trip through JSON consistently when resuming. Use a fresh study directory for the changed source fingerprint. Both packaged copies and the GPU archive have been synchronized.

These changes correct missing coverage reporting and enable matched experiments on the failing folds. Additional independent labeled videos are still necessary for classes confined to one video. Accuracy gains from augmentation and P2 remain pending GPU measurement. The follow-up command and interpretation are in the final section of `docs/gpu_v2.md`.

Verification for these corrections completed in `/tmp/rgbt-coverage-sdhzkqqe` with a scratch copy of `data/`. The suite passed 100 tests and skipped the ONNX check because this Python environment lacks `onnx`. A CPU one-batch run through `scripts/train.py` with synchronized geometry and P2 completed, and `scripts/evaluate.py` reloaded its checkpoint and emitted both primary and coverage metrics. Configuration, checkpoint provenance and evaluation class counts matched. These smoke scores are functional checks only. The current source fingerprint is `0e5cf695015798f51d2209543cbba55c1a7cb7585ccef8489d62ba565fbb2b43`.
