# How to finish the RGB–thermal project

**Start with two tasks in parallel.** Train the corrected-taxonomy detection model on the paired FLIR data you already have. At the same time, obtain human-reviewed pixel masks for joint detection and segmentation. The root-level 16-sample checkpoint is a legacy artifact and is not selected by the demo. Place a newly exported E6 checkpoint at `outputs/project_model.pt` after the fresh run.

Run the commands below from the project root. Keep the original datasets, archives, pairing map, manifests and thermal statistics intact. Use a fresh output directory for each training run. The research scope is defined in [topic1.txt](topic1.txt).

## 1. Train a detector for new image pairs

On the guide's GPU PC, place the six datasets in the documented folders and run `python train_model.py --all-datasets`. Detection trains on FLIR, M3FD and KAIST. Inspect per-dataset validation mAP@0.50 and the learning rate in `outputs/E6/train.csv`. Use the exported `outputs/project_model.pt` for the demo and report the independent LLVIP test result separately. Workstation setup and resume instructions are in the [README](README.md#train-the-main-model-on-a-gpu-pc). The following checklist covers the Kaggle option.

- [ ] Open the [Kaggle notebook](notebooks/kaggle_runner.ipynb), select a GPU (T4 ×2 if available) and attach the extracted FLIR dataset and current project source through **Input → Add Input**. In the first code cell, set `FLIR_DIR` to the FLIR folder and `SOURCE` to the mounted `kaggle_source.zip` or its extracted project directory.
- [ ] Set `EXP = "E6"`. For detection training, leave `ANNOTATIONS = None`, `SEMANTIC_MASKS = False` and `AUDITED_WEATHER = False`. Check the preflight output for **3,185 training, 338 validation and 226 test frames**, with disjoint videos. Use validation to select checkpoints and settings.
- [ ] For a full run, use the training epoch budget in the Kaggle config and `MAX_STEPS = None`. Keep laptop training to one batch or the 16-sample sanity run. Save the notebook version with outputs. Download the corrected `outputs/project_model.pt` for inference and the E6 ZIP for its training log and resumable checkpoints. See the [Kaggle guide](docs/kaggle_training_guide.md).

## 2. Prepare the missing supervision

- [ ] Obtain or manually annotate aligned RGB–thermal frames from M3FD Detection or paired FLIR. Include examples from the existing train, validation and test splits. Record the label source and counts per split. The local detection XMLs and FLIR box-corner polygons supply bounding boxes. Semantic masks need pixel-level object boundaries.
- [ ] Save each mask as a single-channel indexed image at the native RGB dimensions. Use `0` for background, the canonical detection ID plus one for foreground, and `255` for ignored pixels. Overlay a sample from each split on its RGB frame and check both alignment and class identity. Use the [class mapping](configs/class_mappings.yaml).
- [ ] Create a CSV with one unique adapter `sample_id` and `mask_path` per annotated frame. Resolve relative mask paths from the CSV directory. For the weather and visibility tasks, add `weather` and `visibility`, agree on a consistent 0–1 visibility rubric with your guide, and record how the labels were reviewed. The accepted weather names and sample ID formats are in the [annotation guide](docs/experiments.md).

## 3. Train and evaluate the joint model

For FLIR, use a fresh E6 notebook run, set `ANNOTATIONS` to the mounted CSV and set `SEMANTIC_MASKS = True`. Enable `AUDITED_WEATHER` when the CSV includes reviewed weather and visibility labels. For M3FD, use the following commands on a training GPU. Replace the first two paths with your actual mounts.

```bash
M3FD_ROOT=/path/to/M3FD_Detection-001
LABELS=/path/to/annotations.csv
RUN=outputs/m3fd-joint

python scripts/train.py --exp E6 --dataset m3fd --m3fd-root "$M3FD_ROOT" \
  --annotations "$LABELS" --enable-seg-head --epochs 50 --output-dir "$RUN"

python scripts/evaluate.py --dataset m3fd --m3fd-root "$M3FD_ROOT" \
  --checkpoint "$RUN/E6/checkpoints/best.pt" --annotations "$LABELS" \
  --split test --profile-inference --failure-cases 10 --output-dir "$RUN/eval"
```

- [ ] Check that the training log records segmentation loss and that the test JSON includes the evaluated pixel count, mIoU, Dice and pixel accuracy. For a weather-supervised run, add `--audited-weather` to training and record weather accuracy, macro-F1 and visibility mean absolute error.

## 4. Test the research question

| Question | What to run and record |
|---|---|
| Do quality measurements help? | Compare E5 and E6 on identical frames with the same seed, image size, attention settings and training budget. Include E1/E2 unimodal controls, E3 concatenation, E4 fixed fusion and an E6 run with `--no-cross-attention`. Use `scripts/train.py --paired-baselines` with E1/E2 for a same-frame comparison. Report mAP@50, mAP@50:95, precision, recall and F1. |
| How does E6 compare with other detectors? | Select `yolo-rgb`, `yolo-thermal`, `yolo-early`, `yolo-mid`, `yolo-late` and `rtdetr` individually in the notebook. Keep each method’s checkpoint and test metrics. |
| Does it work in difficult scenes? | Run E7 for controlled degradation, E8 for LLVIP low light, E9 for M3FD and E11 for KAIST. Report each dataset with its evaluated classes. For domain adaptation, compare a FLIR checkpoint with a copy fine-tuned using `--init-checkpoint` on M3FD train, then score both on the same M3FD test frames. |
| Is it fast enough for the demo? | Run E10 on held-out video and profile the final checkpoint on the intended hardware. Record batch size, input size, latency, FPS, model size and peak GPU memory. Distinguish model-forward timing from end-to-end demo timing. |

## 5. Demonstrate and submit

- [ ] Copy the downloaded `project_model.pt` into the demo project's `outputs/` directory. Run `python app.py` and open `http://127.0.0.1:7860`. Upload an unseen RGB image and the matching thermal image of the same scene. Inspect the boxes and class labels. Repeat with RGB darkness enabled and compare the detections, gate weights and Grad-CAM. A mask-trained checkpoint also displays semantic predictions.
- [ ] Save one correct prediction and one failure with their input pairs, checkpoint and settings. Explain what changed under degradation and whether the detected objects were still correct. Use the held-out metrics to judge reliability.
- [ ] If ONNX is needed, set `EXPORT_ONNX = True` in the notebook or run `python scripts/export_onnx.py --checkpoint outputs/project_model.pt` locally. Check the ONNX Runtime equivalence message. Add measured results, hardware settings and limitations to the [results record](docs/results.md). Use that evidence to finish the [dissertation](docs/dissertation.md), [paper](docs/manuscript.md) and guide presentation.
