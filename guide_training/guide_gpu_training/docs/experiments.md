# Topic 1 experiments

| Selection | Experiment |
|---|---|
| E1, E2 | RGB or thermal detector. FLIR defaults to the native single-modality train/validation collections. Pass `--paired-baselines` to train on the same frames as fusion. |
| E3, E4 | Feature concatenation or a fixed RGB/thermal mixture. |
| E5, E6 | Matched adaptive gates. E5 receives zeros in the quality channels. E6 receives the measured descriptors. Match the attention and residual settings. |
| E7 | Controlled corruption sweeps on paired FLIR. |
| E8, E9, E11 | Held-out LLVIP, M3FD and KAIST detection, respectively. Report each class subset separately. |
| E10 | Chronological paired inference, timing and gate weights. |
| yolo-rgb, yolo-thermal | Single-stream YOLO11n on the paired FLIR split. |
| yolo-early | A four-channel YOLO11n input stem. |
| yolo-mid | Separate stems through stride four, followed by a learned projection and shared YOLO11n stages. |
| yolo-late | Two independent YOLO11n detectors, supervised separately. Class-aware NMS merges decoded predictions. |
| rtdetr | RGB RT-DETR-L on the same paired FLIR split. |

The default YOLO11n and RT-DETR comparisons train from scratch. They use the project transforms, canonical classes and held-out detection evaluator. Run `python scripts/compare_detectors.py --help` for standalone settings or select a method in the notebook. E1/E2 training collections, image size, optimization settings, training budget, seed and the number of evaluated images must accompany reported comparisons.

The [pretrained comparison](gpu_v2.md#pretrained-yolo11s-detection-on-paired-flir) uses YOLO11s with COCO initialization and fresh 15-class output projections. It converts standardized RGB back to [0, 1] and maps thermal z-scores from −2 to +2 onto [0, 1] with clipping. The thermal stem sums the three pretrained input kernels. Early fusion initializes the thermal channel to zero. Mid fusion starts with two independent copies of the pretrained stem and a trainable equal average. Late fusion merges the RGB and thermal detections with class-aware NMS. Report the architecture and initialization for each run because the pretrained comparison changes both.

## Workstation multi-dataset protocol

| Dataset | Paired images used by the workstation experiment | Supervision |
|---|---|---|
| FLIR ADAS v2 | 3,185 train, 338 validation, 226 test. Disjoint RGB videos from the verified map. | FLIR COCO boxes in the 15-class mapping. |
| M3FD Detection | 2,940 train, 630 validation, 630 test. Contiguous 70/15/15 split by sorted filename. | People→0, Car→2, Motorcycle→3, Bus→4 and Truck→6. Lamp is excluded. |
| KAIST | 2,147 train and 353 validation from the official `train-all-20` list. Shuffle sorted video IDs with seed 42 and reserve 15% of videos for validation. The CSV also indexes 2,252 official `test-all-20` pairs. | Visible pedestrians from `annotations-xml-new`. Convert native `x,y,w,h` to pixel corners and exclude nonzero occlusion tags. |
| LLVIP | 3,463 official test pairs. | Held-out pedestrian detection. |
| RoadScene and TNO | 42 and 37 prediction-list pairs for fusion inspection. Optional pretraining uses 39 and 22 distinct source training pairs respectively. | Image pairing supplies the self-supervised signal. |

The workstation launcher shuffles all 8,272 training pairs each epoch. At batch size two, that gives 4,136 batches. For a fixed-budget comparison, `--matched-budget` limits a mixed epoch to the FLIR control's 1,592 batches. Use identical supervised epochs and `--patience 0` for both controls. Classification loss uses only the categories covered by each source. For example, KAIST supplies pedestrian classification gradients and M3FD masks the other ten project logits. The external LLVIP result is written to `E6/evaluation/llvip/llvip_test_metrics.json`. M3FD and KAIST test evaluations of a mixed-trained model are within-dataset tests. Zero-shot results require a model that never used that dataset for training or selection.

Both encoders initialize from ImageNet ResNet-18 weights. The thermal encoder averages the first convolution across RGB channels for a single-channel input. The detector supervises multiple pyramid locations near each object center and assigns shared locations to the smallest eligible box. The losses are focal classification, centerness-weighted IoU regression and centerness binary cross-entropy.

The default optimizer is AdamW with learning rate 0.0001, weight decay 0.0001 and an effective batch size of 16 pairs. Validation runs over 1,321 pairs after each full epoch. For detection, the trainer logs mAP@0.50 for each dataset over its annotated classes and selects the highest unweighted mean. A lower validation loss breaks ties. With auxiliary heads, selection uses joint validation loss. The one-batch smoke check also uses loss because its validation batch can contain only background. New dense runs halve the learning rate when their selected metric plateaus (default scheduler patience 4, floor 0.000001). A detection run can instead select mean AP across IoU 0.50–0.95 with `--selection-metric map50-95`. See the [V2 protocol](gpu_v2.md) for the three development folds, architecture comparisons and FMB supervision. Training stops after 25 epochs without a better checkpoint or at the 200-epoch ceiling. The launcher exports the validation winner to `outputs/project_model.pt`. Resume the same command with `--resume` to restore optimizer, scheduler and checkpoint-selection state.

New training runs write a provenance record with the base commit, source SHA-256, taxonomy version, source split counts and definitions, seed, input size, thermal normalization, training budget and hardware. Evaluation JSON files carry the same checkpoint provenance. `outputs/project_model.pt` is the only canonical inference artifact. A root-level `project_model.pt` is treated as a legacy input and is not selected before the canonical output.

Optional pretraining globally pools the two encoders' P5 features and applies a symmetric contrastive loss. Each paired frame is a positive match. Other pairs in the batch supply negatives. Only the encoder weights transfer to supervised training. The source training lists contain 61 distinct RGB/thermal pairs in total after deduplication by file content. Record this extra compute when comparing with supervised-only training.

Each CSV in `data/labels/` contains one row per indexed image pair. The `boxes_xyxy` and `class_ids` columns contain parallel JSON arrays in native RGB coordinates and canonical class order. An empty array indicates a labeled frame with zero accepted boxes. RoadScene/TNO have blank detection fields. The train/val/test or visual role is in the `split` column. Use `sample_id` for optional supervision and resolve image paths from the matching dataset root. Use `python scripts/prepare_label_csvs.py --output-dir NEW_FOLDER` to regenerate the sheets for another copy of the datasets. The generator requires a fresh destination to preserve manual edits.

In mixed training, all detection frames remain available when optional labels are supplied. Each auxiliary loss uses only its reviewed examples. Include at least one reviewed example of each enabled task in both train and validation. The mask, weather and visibility columns below are initially empty.

## Audited annotations

Supply a CSV covering the required splits. Each row has a unique adapter `sample_id`. For M3FD it has the form `m3fd/train/00000`; FLIR paired IDs have the form `flir/test/paired/<video_id>/frame-000000`. The literal `test` in FLIR IDs refers to the source video collection. Use the adapter's assigned split for experiments.

- `mask_path` points to an indexed, single-channel image aligned to the native RGB image. Paths are relative to the CSV or absolute. ID 0 is background, IDs 1–15 equal the canonical detection ID plus one, and 255 is void. The transform uses nearest-neighbour resampling and void padding.
- `weather` takes one of `clear,fog,rain,snow,smoke,dust`. `visibility` is an audited score from 0 to 1. Record the annotation rubric and annotators before reporting results. Weather and visibility training requires both columns.
- Single-dataset training selects frames with all requested supervision in both the training and validation splits. Evaluation scores annotated pixels or scenes and reports their counts. Detection runs over the selected evaluation split. Document any subset used for joint training.

With audited labels mounted, these commands train and evaluate the joint model.

```bash
python scripts/train.py --exp E6 --dataset m3fd --annotations /path/to/labels.csv --enable-seg-head --audited-weather --output-dir outputs/m3fd-joint
python scripts/evaluate.py --dataset m3fd --annotations /path/to/labels.csv --checkpoint outputs/m3fd-joint/E6/checkpoints/best.pt --output-dir outputs/m3fd-joint/eval
```

For segmentation alone omit `--audited-weather`. For supervised detection adaptation use `--dataset m3fd --init-checkpoint /path/to/flir-best.pt` with a fresh output directory and matching backbone, pyramid and fusion settings. Evaluate that checkpoint on M3FD test separately from the FLIR checkpoint's zero-shot result. M3FD uses a deterministic 70/15/15 filename split because the local extract supplies no official lists.

For weather-conditioned fusion without masks, use `--annotations /path/to/labels.csv --audited-weather` on a new E6 training run. Evaluation with the held-out CSV reports the sample count, mean gate percentages and RGB-weight standard deviation in percentage points for each observed weather label under `weather.fusion_by_label`. E7 measures synthetic perturbations separately, using the unmodified input pair as its reference.

## Ablations and export

Run `scripts/run_ablation.py` for bounded checks. For benchmark ablations train E6 to the same epoch budget with `--no-cross-attention` or `--no-residual` and evaluate each checkpoint separately. Compare E5 and E6 with matched settings to isolate quality descriptors. E3 and E4 remove the adaptive gate. Run `scripts/export_onnx.py --checkpoint PATH` to export classification, regression and centerness at all enabled detection scales, per-image weights and enabled task heads. Export uses a fixed spatial input size and supports a variable batch dimension. ONNX Runtime checks the raw output tensors against PyTorch.
