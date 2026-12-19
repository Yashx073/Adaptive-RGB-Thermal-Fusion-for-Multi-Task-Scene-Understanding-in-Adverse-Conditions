# Research results record

## E6_long V1 detection

The completed mixed run used 8,272 training pairs, 640-pixel inputs, ImageNet ResNet-18 encoders and an effective batch of 16 on an RTX A4000. Validation selected epoch 15 at 39.26% mean source mAP50. Epoch 200 reached 35.38% after 28.20 hours. The exported checkpoint has 26,138,872 parameters. The four GPU test reports supplied for this project give the following percentages at the original 0.05 score floor.

| Test set | Images | mAP50 | mAP75 | mAP50–95 | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| FLIR paired | 226 | 8.42 | 8.42 | 6.70 | 15.07 | 13.59 | 14.29 |
| M3FD | 630 | 32.63 | 13.22 | 15.46 | 29.57 | 72.47 | 42.00 |
| KAIST visible pedestrians | 45,140 | 49.42 | 6.23 | 17.22 | 29.54 | 75.51 | 42.46 |
| LLVIP zero-shot pedestrians | 3,463 | 45.02 | 12.49 | 18.42 | 27.82 | 59.78 | 37.97 |

FLIR, M3FD and KAIST contributed training images from disjoint partitions. LLVIP was reserved for external testing. The datasets have different class coverage and filtering. The FLIR holdout covers one video with four present classes.

## FLIR development audit

The same V1 weights ran with original preprocessing and with edge-based thermal registration. The table covers all 338 paired validation frames from a single video at 640 pixels, batch 2, confidence 0.05. Each frame has a person and car annotation. Positive matches require a correct class and IoU of at least 0.50.

| Preprocessing | TP | FP | FN | Precision | Recall | F1 | mAP50 | mAP75 | mAP50–95 | ECE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Original | 374 | 424 | 302 | 46.87% | 55.33% | 50.75% | 49.86% | 0.04% | 10.00% | 24.84% |
| Registered | 523 | 196 | 153 | 72.74% | 77.37% | 74.98% | 66.65% | 0.34% | 9.00% | 32.79% |

The median gap from an RGB pedestrian center to its nearest thermal annotation fell from 22.75 to 4.64 input pixels. The single-frame audit counted 282 and 123 missed small objects respectively, out of 338 below 32² pixels. At confidence 0.15 the registered validation run reached 79.94% precision and 77.22% recall. This threshold is exploratory. The stricter mean AP and calibration worsened. On 96 training frames sampled across six videos, registration reduced AP50 from 51.81% to 43.63%. The training manifest contains 29,877 car boxes and 17 dog boxes. Balanced sampling can reweight these classes, while absent positives require new data.

Use the [GPU protocol](gpu_v2.md) to rerun the overlays, grouped folds and single-change ablations before selecting a candidate. Keep the 226-frame FLIR test video fixed. The audit outputs live under `outputs/v2-review`.

## Local pipeline measurement

On the RTX 3050 Laptop GPU with FP32, batch one and 640-pixel registered input, V1 averaged 81.52 ms preprocessing, 37.53 ms forward and 3.67 ms decoding. Total latency was 122.73 ms or 8.15 FPS over 30 samples after five warmups. Peak allocated CUDA memory was 171.66 MiB and the model state occupied 99.79 MiB. The A4000 needs a separate measurement.

## Verified locally

The [FMB release](https://github.com/JinyuanLiu-CV/SegMiF) supplied 1,500 RGB–infrared pairs with matching indexed masks. The auxiliary decoder uses 15 native labels. A one-batch joint check exercised those masks, the detector and simulated condition classification. The synthetic class vocabulary describes applied effects. Real weather and visibility evaluation requires review of the exact scene pairs.

A boxed FLIR example previously ran through the guide demo with a legacy sanity checkpoint. The demo now accepts the canonical `outputs/project_model.pt` export and does not auto-select root-level or intermediate checkpoints. One-batch runs exercised YOLO11 comparisons and RT-DETR, model updates, checkpoint selection and held-out inference. Generated semantic masks and scene labels exercised joint model training and evaluation. The exported joint graph was compared with PyTorch in ONNX Runtime. Fixture metrics and local sanity losses are excluded from benchmark results.

## Measurements outstanding

| Research question | Required evidence |
|---|---|
| Does explicit quality improve detection? | Matched E5/E6 FLIR test mAP@50, mAP@50:95, precision, recall and F1 alongside the YOLO and RT-DETR baselines. |
| Does the gate help in adverse conditions? | Held-out degradation curves and low-light pedestrian results, with class subsets, image counts and per-condition uncertainty. |
| Does joint learning improve semantic boundaries? | Human-annotated masks on disjoint splits, per-split label coverage, aggregate mIoU, Dice and pixel accuracy. |
| Do the scene estimates transfer? | An audited weather vocabulary and visibility annotation scale, held-out accuracy, macro-F1 and visibility MAE. |
| Is inference real-time on the intended hardware? | Device, precision, batch size, input size, latency, FPS, weight size and peak GPU memory. Record preprocessing and decoding separately from model forward time. |
| Does supervised adaptation help? | Source-only and M3FD-adapted checkpoints compared on the same held-out target images. |

Use separate output directories per experiment and retain the configuration, commit or source snapshot, training logs, checkpoint and metric JSON. Publication and dissertation results depend on these measurements.
