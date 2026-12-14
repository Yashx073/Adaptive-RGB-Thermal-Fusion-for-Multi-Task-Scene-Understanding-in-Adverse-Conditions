# Project scope and operating instructions

Use [topic1.txt](topic1.txt) as the research specification. The deliverable is a context-aware RGB–thermal model for joint object detection and semantic segmentation under adverse weather and low light. The working tree contains a demonstrable prototype. Full experimental results and final academic deliverables remain open.

## Dataset and execution rules

- Preserve every dataset, archive, pairing map, manifest and thermal statistics file. Run tests that generate manifests in a scratch working directory with a copy of `data/`. Keep raw images and weights out of Git.
- Use `rgb_to_thermal_vid_map.json` for FLIR pairing and group splits by RGB video. The extract has 3,185 paired training frames, 338 validation frames and 226 test frames. Native FLIR train and validation collections also support unimodal detection.
- Hold LLVIP out for low-light evaluation. The workstation mixed configuration enables supervised training on FLIR, M3FD and KAIST; use independent test splits. FLIR-only runs support external zero-shot evaluation. Report each separately with its split, class mapping and filtering. Optional BDD100K lies outside the current implementation.
- The local `data/` contains manifests and thermal statistics. External manifests have no semantic masks. FLIR annotation polygons inspected represent box corners. Human-annotated indexed masks are a dependency for semantic training. Preserve 16-bit thermal source precision.
- Limit local training to one-batch checks and a 16-sample overfit sanity run. Use Kaggle or an approved larger GPU for full runs. Keep the holdout out of checkpoint selection. Label synthetic scene supervision and fixture outputs explicitly.
- Verify the normal entry points before handoff. Keep the demo local. Publishing, deployment and pushing require an explicit request.

## Topic 1 implementation record

| Proposal area | Implementation and evidence |
|---|---|
| Data and survey (§12, §26) | Four supervised dataset adapters, FLIR pairing audit, class mappings and literature review workbook in `docs/`. |
| Adaptive representation (§7–11, §17) | Two encoders and FPNs, quality descriptors, bidirectional cross-attention at P5, channel/spatial attention, per-location modality gates and shared shifted-window Swin blocks. New E6 checkpoints adjust the gate using exposure and relative image detail. Runs with reviewed weather labels can learn an additional correction from predicted weather probabilities and visibility. Historical evaluation reconstructs the stored gate. |
| Joint tasks (§6–9, §15) | `scripts/train.py` joins a supplied annotation CSV to the training and validation splits. Detection and 16-class segmentation share the representation. Optional audited weather classification and normalized visibility regression run through the same trainer. `scripts/evaluate.py` aggregates mask and scene metrics. Local fixture checks exercise this path. |
| Domain adaptation (§6) | Supervised FLIR-to-M3FD fine-tuning through `--init-checkpoint`, independent of optimizer resume. Choose a fresh output directory. |
| Baselines and ablations (§16–19) | RGB, thermal, concat, fixed, adaptive with/without descriptors, attention and residual switches. The comparison runner supports YOLO11n RGB, thermal, early, mid and late fusion and RGB RT-DETR-L. |
| Explainability and efficiency (§15, §18) | Demo detection overlay, Grad-CAM, gate maps and timing. Evaluation supports calibration, failure examples, parameter count, model memory size, peak CUDA memory and warmed latency/FPS. ONNX exposes raw predictions from all detection scales plus enabled task heads. |
| Research outputs (§21–26) | Local guide demo, research survey, [method and experiments](docs/experiments.md), [paper draft](docs/manuscript.md) and [dissertation draft](docs/dissertation.md). Final conclusions depend on the benchmark runs. |

## Verification and remaining dependencies

The local suite passed 66 tests, including dense target assignment, validation checkpoint selection, early stopping and resume, per-image gate response, weather-to-detection gradients, checkpoint round-trip and legacy thermal preprocessing. A prediction through the running Gradio interface returned the detection overlay, Grad-CAM and modality weights for a held-out pair. The six notebook code cells were exercised with local mounts, one RTX 3050 and a one-batch comparison run. The notebook checked the split, produced a YOLO mid-fusion checkpoint and verified the output ZIP. All five YOLO variants passed a gradient, validation and prediction check. RT-DETR passed a one-batch train/validation/test run. A generated annotation fixture exercised joint training, evaluation and ONNX Runtime equivalence. The local 16-sample E6 checkpoint supports a guide demonstration of detection and gating.

The Kaggle notebook exposes the dataset and source paths in its first code cell. E6 exports the best validation checkpoint to `outputs/project_model.pt`, which the demo can load automatically. A one-batch RTX 3050 run exercised the six notebook code cells with paired FLIR data. Exported predictions matched the training checkpoint exactly, and the optional ONNX export passed its ONNX Runtime check.

The guide's GPU workstation defaults to joint-source detection training on FLIR, M3FD and KAIST with source-specific class coverage. New workstation runs use ImageNet-initialized encoders, center-sampled FCOS detection and full mixed training epochs. Detection-only runs select the best checkpoint by equally weighted per-dataset validation mAP@0.50, with early stopping. On 16 M3FD training pairs, local E6 sanity-check loss fell from 2.63 to 1.31 and same-sample mAP@0.50 rose from 0 to 0.28. Full held-out accuracy remains unmeasured. LLVIP is reserved for testing. Optional RoadScene/TNO encoder pretraining and fusion inspection use image pairs. Run `python train_model.py --training-data flir` for the FLIR control. Annotation sheets, results paths and split definitions are described in [the workstation protocol](docs/experiments.md#workstation-multi-dataset-protocol).

Open research work comprises acquiring audited semantic and weather/visibility labels, training on the full splits, running matched comparisons and ablations, measuring target-hardware performance, and completing the results and discussion. No measured superiority, adverse-weather improvement or real-time guarantee follows from smoke tests.
