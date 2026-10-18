# Adaptive RGB–Thermal Fusion for Multi-Task Scene Understanding in Adverse Conditions

## 1. Project Overview

This project investigates **adaptive RGB–thermal fusion for robust scene understanding in adverse conditions**. It combines visible-spectrum RGB imagery with thermal infrared imagery so a model can use complementary information from both modalities.

> **Research objective:** Develop an adaptive multimodal perception system that learns when to trust RGB features, when to trust thermal features, and how to combine them for robust scene understanding under varying illumination and adverse conditions.

The primary dataset is **Teledyne FLIR ADAS v2**. **LLVIP** and **M3FD** are planned external evaluation datasets, subject to data-access terms, annotation compatibility, and successful preprocessing.

This document describes the proposed architecture and target repository structure. It does not imply that all modules have already been implemented.

## 2. Overall System Architecture

```text
                    MULTIMODAL DATASETS
                FLIR ADAS v2 | LLVIP | M3FD
                           |
                           v
               DATA INGESTION AND VALIDATION
        Pair mapping | annotations | image integrity
                           |
                           v
              MODALITY-SPECIFIC PREPROCESSING
                 +-----------------------+
                 |                       |
                 v                       v
            RGB PIPELINE           THERMAL PIPELINE
       Decode / resize /          Decode / preserve bit
       normalize / augment        depth / normalize / augment
                 |                       |
                 v                       v
             RGB ENCODER           THERMAL ENCODER
                 |                       |
                 v                       v
             RGB FEATURES          THERMAL FEATURES
                 +-----------+-----------+
                             |
                             v
                  ADAPTIVE FUSION MODULE
          Reliability features | learned gates | fusion
                             |
                             v
                   MULTI-TASK PREDICTION
                  +-----------------------+
                  |                       |
                  v                       v
             OBJECT DETECTION       OPTIONAL CONDITION
          classes / boxes / score   ESTIMATION HEAD
                                    day/night or other
                                    reliable labels only
                  |                       |
                  +-----------+-----------+
                              |
                              v
                    TRAINING AND EVALUATION
           losses | ablations | metrics | latency | FPS
```

The proposed research contribution is primarily the **adaptive fusion module**. The data pipeline, prediction heads, and evaluation framework support controlled experiments that test whether the proposed fusion method improves performance.

## 3. Dataset Strategy

### 3.1 Primary dataset: FLIR ADAS v2

Use FLIR as the primary development dataset for:

- RGB and thermal data loading
- Annotation parsing
- Preprocessing and augmentation
- Training and validation
- RGB-only and thermal-only baselines
- Fusion experiments
- Paired video evaluation

The project previously verified the video mapping file and reported:

```text
Total mappings : 3749
RGB exists     : 3749
Thermal exists : 3749
Both exist     : 3749
```

These are local verification results for the mapping available at that time. Rerun the check before relying on them for a final experiment.

Use `rgb_to_thermal_vid_map.json` to establish RGB-to-thermal video correspondence. Do not pair frames by independently sorting filenames or assuming directory order is meaningful.

### 3.2 External benchmark: LLVIP

Use LLVIP as a planned external benchmark for low-light and pedestrian-focused evaluation.

Before evaluation:

- Verify the downloaded version and its usage terms.
- Identify the visible and infrared directories.
- Parse its annotations.
- Map its categories to the model's supported classes.
- Report its results separately from FLIR results.

LLVIP is a research benchmark, not an industry-provided dataset.

### 3.3 External benchmark: M3FD

Use M3FD as a planned external benchmark for RGB–infrared multi-class detection and generalization.

Before evaluation:

- Verify the downloaded files and usage terms.
- Identify visible and infrared pairs.
- Parse the provided annotations.
- Harmonize class names and label IDs.
- Report dataset-specific results separately.

M3FD is a research benchmark, not an industry-provided dataset.

### 3.4 Dataset usage rules

Do not combine all datasets into one training set at the beginning. First establish a reliable FLIR-only pipeline and baseline. External-dataset evaluation should use documented preprocessing and class mappings.

A model trained on FLIR cannot be evaluated fairly on another dataset by blindly reusing its category IDs. If a dataset lacks compatible labels for a task, report the limitation rather than inventing labels.

## 4. Proposed Repository Structure

The following is the target structure. Create modules incrementally; not every file needs to exist immediately.

```text
Adaptive-RGB-Thermal-Fusion/
|
|-- configs/
|   |-- dataset.yaml
|   |-- model.yaml
|   |-- train.yaml
|   `-- evaluation.yaml
|
|-- datasets/                         # Local only; ignored by Git
|   |-- FLIR/
|   |   |-- images_rgb_train/
|   |   |-- images_rgb_val/
|   |   |-- images_thermal_train/
|   |   |-- images_thermal_val/
|   |   |-- video_rgb_test/
|   |   |-- video_thermal_test/
|   |   `-- rgb_to_thermal_vid_map.json
|   |-- LLVIP/
|   |   |-- visible/
|   |   |-- infrared/
|   |   `-- annotations/
|   `-- M3FD/
|       |-- visible/
|       |-- infrared/
|       `-- annotations/
|
|-- src/
|   |-- data/
|   |   |-- flir_dataset.py
|   |   |-- llvip_dataset.py
|   |   |-- m3fd_dataset.py
|   |   |-- paired_dataset.py
|   |   |-- annotations.py
|   |   |-- transforms.py
|   |   `-- validators.py
|   |
|   |-- models/
|   |   |-- rgb_encoder.py
|   |   |-- thermal_encoder.py
|   |   |-- adaptive_fusion.py
|   |   |-- detection_head.py
|   |   |-- condition_head.py
|   |   `-- adaptive_rgbt_model.py
|   |
|   |-- losses/
|   |   |-- detection_loss.py
|   |   `-- multitask_loss.py
|   |
|   |-- engine/
|   |   |-- trainer.py
|   |   |-- evaluator.py
|   |   |-- inference.py
|   |   `-- checkpoint.py
|   |
|   |-- metrics/
|   |   |-- detection_metrics.py
|   |   |-- condition_metrics.py
|   |   `-- efficiency_metrics.py
|   |
|   `-- utils/
|       |-- seed.py
|       |-- logger.py
|       |-- visualization.py
|       `-- device.py
|
|-- scripts/
|   |-- inspect_dataset.py
|   |-- validate_pairs.py
|   |-- convert_annotations.py
|   |-- train.py
|   |-- evaluate.py
|   |-- evaluate_video.py
|   `-- run_ablation.py
|
|-- tests/
|   |-- test_pairing.py
|   |-- test_annotations.py
|   |-- test_model_shapes.py
|   `-- test_fusion.py
|
|-- outputs/                           # Ignored by Git
|   |-- checkpoints/
|   |-- logs/
|   |-- predictions/
|   `-- figures/
|
|-- notebooks/
|   `-- exploratory_analysis.ipynb
|
|-- docs/
|   |-- architecture.md
|   |-- experiments.md
|   `-- results.md
|
|-- main.py
|-- requirements.txt
|-- .gitignore
|-- dataset.md
`-- README.md
```

### Repository notes

- If FLIR currently exists at the repository root, you do not need to move it immediately. Set the correct paths in the dataset configuration first.
- Dataset files, archives, model weights, and generated outputs should not be committed to Git.
- Keep source code, configuration, mapping/documentation files, and reproducibility instructions in the repository.
- Retain ignore rules for the dataset's actual current location.

## 5. Module Responsibilities

| Module | Responsibility |
|---|---|
| `paired_dataset.py` | Return paired RGB and thermal samples with annotations. |
| `annotations.py` | Parse COCO JSON and convert boxes/classes to the detector's expected format. |
| `transforms.py` | Apply compatible geometric transformations to both modalities and bounding boxes. |
| `validators.py` | Check file existence, readability, dimensions, annotations, and pairing. |
| `rgb_encoder.py` | Extract visible-spectrum features. |
| `thermal_encoder.py` | Extract thermal features and support one-channel input. |
| `adaptive_fusion.py` | Estimate modality contributions and fuse features. |
| `detection_head.py` | Predict object classes, boxes, and confidence scores. |
| `condition_head.py` | Optional condition prediction, only if reliable labels exist. |
| `trainer.py` | Run training, validation, checkpoint selection, and logging. |
| `evaluator.py` | Compute detection and robustness metrics. |
| `evaluate_video.py` | Run inference on synchronized video pairs and report frame-level results. |
| `run_ablation.py` | Compare baseline and proposed architectures under controlled settings. |

Use PyTorch as the primary deep-learning framework. Keep the detector modular so a suitable pretrained detector can be used rather than implementing every component from scratch.

## 6. Proposed Model Architecture

### 6.1 Input representation

A synchronized input pair can be represented as:

\[
X_r \in \mathbb{R}^{3 \times H \times W},
\qquad
X_t \in \mathbb{R}^{1 \times H \times W}
\]

where \(X_r\) is RGB, \(X_t\) is thermal, and \(H,W\) are common model-input dimensions after preprocessing.

The two images must correspond to the same observation. If their native resolutions differ, resize or otherwise align them as required by the selected architecture. Resizing alone does not necessarily correct camera-registration differences.

### 6.2 Dual-stream encoders

The encoders produce modality-specific feature maps:

\[
F_r = E_r(X_r), \qquad F_t = E_t(X_t)
\]

- \(E_r\): RGB feature encoder.
- \(E_t\): thermal feature encoder.

For the first implementation, a pretrained CNN backbone or compatible detector backbone is a practical starting point. The thermal branch must accept one-channel data or explicitly convert the input according to the selected design.

### 6.3 Adaptive fusion module

A learnable gating design can estimate modality weights:

\[
[\alpha_r,\alpha_t]
=
\operatorname{Softmax}\left(G([F_r,F_t])\right)
\]

where \(G\) is a learned gating network and \([F_r,F_t]\) denotes feature concatenation.

The fused representation is:

\[
F_{\mathrm{fused}}
=
\alpha_r \odot F_r + \alpha_t \odot F_t
\]

where \(\odot\) denotes element-wise multiplication with appropriate broadcasting.

Weights may be learned per spatial location, channel, or feature scale, depending on the implementation.

**Research hypothesis:** adaptive weighting may help the model emphasize thermal information when it is more useful and RGB information when visible features provide stronger evidence. This must be demonstrated experimentally; it should not be assumed to improve performance in advance.

A later variant may condition gates on illumination, feature quality, or learned cross-modal agreement. Compare variants through ablation experiments.

### 6.4 Multi-task output heads

#### Task A: Object detection (required)

Predict object class, bounding box, and confidence score using compatible detection annotations.

#### Task B: Scene-condition estimation (optional)

Potential labels include day/night or another clearly defined condition. Add this task only when reliable labels can be obtained or derived using a documented method.

Do not assume every FLIR frame has ground-truth adverse-weather labels. If these labels are unavailable, use condition-specific evaluation groups only where the condition can be established reliably.

A possible combined loss is:

\[
\mathcal{L}_{\mathrm{total}}
=
\mathcal{L}_{\mathrm{det}}
+
\lambda_c \mathcal{L}_{\mathrm{condition}}
\]

Omit the condition loss if the optional task is not implemented.

## 7. End-to-End Implementation Workflow

1. **Audit the dataset.** Verify paths, image readability, annotation formats, category distributions, and RGB–thermal correspondence.
2. **Build the paired loader.** Return RGB, thermal, bounding boxes, and labels from one sample.
3. **Implement preprocessing.** Resize and normalize each modality appropriately. Apply the same geometric transformations to both images and their boxes.
4. **Train the RGB-only baseline.** Establish visible-spectrum performance.
5. **Train the thermal-only baseline.** Establish thermal performance.
6. **Implement simple fusion.** Start with feature concatenation or fixed weighted fusion.
7. **Implement adaptive fusion.** Add the learned gating module and verify tensor dimensions and gradients.
8. **Run controlled ablations.** Keep training protocols comparable across variants.
9. **Select the model using validation data.** Do not tune the model using the final test set.
10. **Evaluate paired video.** Use the RGB-to-thermal mapping and report per-frame results and latency.
11. **Evaluate external benchmarks.** Use LLVIP and M3FD after their labels and preprocessing are compatible.
12. **Prepare reproducible results.** Save configurations, checkpoints, logs, metric tables, and visualizations.

## 8. Experimental Matrix

| Experiment | Method | Purpose |
|---|---|---|
| E1 | RGB-only detector | Visible baseline |
| E2 | Thermal-only detector | Thermal baseline |
| E3 | RGB + thermal concatenation | Simple fusion baseline |
| E4 | Fixed weighted fusion | Weighted-fusion baseline |
| E5 | RGB + thermal adaptive learned fusion | Main proposed method |
| E6 | Adaptive fusion without optional condition extension | Fusion ablation |
| E7 | Adaptive fusion with condition-aware gating | Test an additional contribution, if implemented |
| E8 | FLIR-trained model evaluated on LLVIP | Low-light external evaluation |
| E9 | FLIR-trained model evaluated on M3FD | Cross-dataset evaluation |
| E10 | Sequential paired video inference | Video-level robustness and latency |

For external evaluation, document class mapping, excluded classes, annotation conversions, and preprocessing differences. Do not present metrics from different datasets as directly comparable without explaining their differences.

### Metrics

**Detection**
- mAP@0.5
- mAP@0.5:0.95
- Precision
- Recall
- Per-class AP

**Robustness**
- Day/night results where reliable labels exist
- Per-condition metrics where condition labels can be established
- RGB-only vs thermal-only vs fusion comparison

**Efficiency**
- Parameter count
- Model size
- Inference latency
- FPS and hardware details

**Optional condition classification**
- Accuracy
- Macro-F1
- Confusion matrix

## 9. Configuration Files

Store paths and experiment parameters in configuration files rather than hard-coding them throughout the source.

Example `configs/dataset.yaml`:

```yaml
dataset:
  primary: FLIR
  root: ./datasets/FLIR

  rgb_train: images_rgb_train
  rgb_val: images_rgb_val

  thermal_train: images_thermal_train
  thermal_val: images_thermal_val

  rgb_video_test: video_rgb_test
  thermal_video_test: video_thermal_test

  video_pair_map: rgb_to_thermal_vid_map.json

  image_size: 640
```

`image_size: 640` is an initial example, not a fixed requirement. Select the final resolution after testing GPU memory, object detail, and detection performance.

Record at least:
- Batch size
- Optimizer
- Learning rate and scheduler
- Number of epochs
- Random seed
- Precision mode
- Checkpoint-selection metric
- Model/backbone configuration
- Dataset version and paths

## 10. Git and Dataset Storage

Keep large dataset files on the local machine and out of the Git repository.

Suggested ignore rules to adapt to the current repository:

```gitignore
# Local datasets
datasets/
images_rgb_train/
images_rgb_val/
images_thermal_train/
images_thermal_val/
video_rgb_test/data/
video_thermal_test/data/
video_thermal_test/analyticsData/

# Model outputs
outputs/
checkpoints/
*.pth
*.pt
*.onnx

# Environment and cache
.venv/
venv/
__pycache__/
*.pyc
```

Do not blindly replace the existing `.gitignore`. Preserve ignore rules for the dataset's actual current paths. Avoid committing raw images, thermal TIFF files, ZIP archives, model weights, or generated outputs.

Keep lightweight source code, configuration, documentation, and the mapping needed for reproducibility.

## 11. Recommended Build Milestones

- [ ] **Milestone 1:** Validate FLIR files, annotations, and RGB–thermal pairs.
- [ ] **Milestone 2:** Implement paired data loading and preprocessing.
- [ ] **Milestone 3:** Train RGB-only and thermal-only baselines.
- [ ] **Milestone 4:** Implement and test simple feature fusion.
- [ ] **Milestone 5:** Implement and test adaptive fusion.
- [ ] **Milestone 6:** Run ablations and FLIR video evaluation.
- [ ] **Milestone 7:** Evaluate on LLVIP and M3FD.
- [ ] **Milestone 8:** Prepare final metrics, figures, and thesis results.

Implement Milestones 1–5 before optional multi-task extensions or external-dataset training.

The key research result is not merely that the fused model runs. It is demonstrating through controlled baselines and ablations that adaptive fusion improves detection or robustness without unacceptable computational cost.

## 12. Research and Reproducibility Notes

- Treat FLIR ADAS v2 as the primary dataset and LLVIP/M3FD as external research benchmarks.
- Verify each dataset's license and permitted use before redistribution or publication.
- Preserve original dataset files; perform preprocessing in code or generated working directories.
- Use the RGB–thermal mapping rather than sorting filenames to pair video frames.
- Keep training, validation, and test data separate.
- Record dataset versions, configuration files, random seeds, checkpoints, and evaluation scripts.
- State clearly which components are implemented and which remain planned.
- Do not claim adaptive fusion improves performance until experiments establish it.

## 13. Summary

The proposed system is a dual-stream RGB–thermal perception model with a learned adaptive fusion module and an object-detection head. An optional condition-estimation head may be added if reliable labels are available.

The project proceeds from FLIR data validation and single-modality baselines to simple fusion, adaptive fusion, ablation experiments, paired-video evaluation, and external evaluation on LLVIP and M3FD.

The main contribution is the adaptive fusion strategy, supported by a carefully controlled and reproducible experimental protocol.