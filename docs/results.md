# Research results record

## Verified locally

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
