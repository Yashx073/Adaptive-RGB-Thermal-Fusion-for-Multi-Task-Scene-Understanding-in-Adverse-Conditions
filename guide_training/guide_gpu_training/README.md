# Context-aware adaptive RGB–thermal fusion

This is the implementation of the M.Tech proposal in [topic1.txt](topic1.txt). The model detects objects in paired RGB and thermal frames and supports a jointly supervised semantic segmentation head. The local demo shows detections, modality weights, Grad-CAM and the optional scene and semantic outputs.

## E6 V2 workstation run

Start with the [GPU commands and label instructions](docs/gpu_v2.md). Keep the completed V1 export at `outputs/E6_long/project_model.pt` on the GPU. Use fresh folders for the smoke check, development folds and candidate models. The model supports a separate FMB semantic source, simulated effects and a reviewed weather and visibility mode. The downloaded FMB archives stay under `outputs/FMB`.

The V1 audit found fewer false positives after thermal registration on the 338-frame validation video. Stricter localization scores declined, so registration remains a controlled experiment. The [results record](docs/results.md) gives the counts and the held-out V1 scores.

## Demonstrate the prototype

From the repository root in a compatible PyTorch environment, run the following commands.

```bash
python -m pip install -r requirements.txt
RGBTHERMAL_CHECKPOINT=outputs/project_model.pt python app.py
```

Open `http://127.0.0.1:7860`, run the preloaded held-out FLIR pair, then apply RGB darkness or thermal contrast compression to that same pair. Compare the detection overlay, gate weights and Grad-CAM. The demo uses `outputs/project_model.pt` as its single canonical checkpoint path. The displayed latency measures model forward time. A checkpoint trained with indexed masks also produces a semantic class image. A new full E6 export must be placed at that path before reporting benchmark results.

The RGB controls also simulate fog, rain, snow, smoke and dust at three severities. E6 estimates usable detail from the images each time you run inference, including when you upload your own pair. The demo labels the image-quality gate preview when it uses older weights. A new E6 trained with `--audited-weather` can also learn how weather probabilities and predicted visibility should shift the ratio.

## Train the main model on a GPU PC

Extract `guide_gpu_training.zip` on the training PC. All six dataset roots, the optional reviewed-label folder and the output directory are grouped at the top of [train_model.py](train_model.py). The defaults below are relative to the extracted project. If the PC stores the datasets on another drive, edit those paths there or pass individual CLI overrides.

```text
train_model.py
Teledyne FLIR ADAS Dataset/     # video_rgb_test/ and video_thermal_test/
datasets/M3FD_Detection-001/    # Vis/, Ir/, Annotation/
datasets/kaist-cvpr15/          # images/, annotations-xml-new/, imageSets/
datasets/LLVIP/                 # optional held-out pedestrian evaluation
datasets/roadscene/             # optional encoder pretraining and fusion inspection
datasets/tno/                   # optional encoder pretraining and fusion inspection
```

Use Python 3.10 through 3.13 with CUDA 12.4 and the pinned PyTorch 2.5.1 baseline. The lock file installs the runtime packages used by the demo, TensorBoard, Ultralytics comparisons, ONNX export and ONNX Runtime checks. From the extracted project folder run the following commands.

```sh
python -m pip install -r requirements.txt
python train_model.py
```

The default E6 detector trains on **8,272 paired images from FLIR, M3FD Detection and KAIST** per epoch. Both ResNet-18 encoders start from ImageNet weights. Torchvision downloads the weights on first use. An offline PC can use its cached weights or start from scratch with `--backbone-weights random`.

Training allows up to 200 epochs and stops after 25 consecutive epochs without a better checkpoint. For detection, each of the three validation datasets contributes equally to the mean mAP@0.50. Lower validation loss breaks ties. Runs with segmentation or weather supervision select by joint validation loss. The learning rate decreases when the selected validation metric plateaus. Use `--selection-metric map50-95` to emphasize localization in a detection-only run. Set a higher ceiling with `--epochs` or change the stopping window with `--patience`. The epoch log is `outputs/E6/train.csv`.

Run `python train_model.py --all-datasets` on the separate CUDA training machine for the six-dataset workflow. Direct controls are available with `--training-data flir`, `--training-data m3fd` and `--training-data kaist`. LLVIP supplies an independent pedestrian test after export. The trainer records source commit, taxonomy version, split counts, split definitions, seed, normalization, input size, budget and hardware in `config.json`, `provenance.json` and every checkpoint. Copy the exported **`outputs/project_model.pt`** to the demo project, or set `RGBTHERMAL_CHECKPOINT` to its path. For an interrupted supervised run, repeat the same command with `--resume`. Use a fresh output folder for the new recipe if you have checkpoints from an older run. Use `--smoke-test` only on the training machine for one GPU batch per training stage and one validation batch under `outputs/smoke/`. Use `--batch-size`, `--accum-steps`, `--num-workers` or `--input-size` to fit the GPU.

In containers with limited `/dev/shm`, use `--num-workers 0` for training, validation and the LLVIP test. If LLVIP evaluation fails after E6 exports its model, retry only the test. For a custom run, replace `outputs` below with the run's output directory. Check for `"num_images": 3463` in `llvip_test_metrics.json` after the full test.

```sh
python scripts/evaluate.py --checkpoint outputs/project_model.pt --dataset llvip --split test \
  --llvip-root datasets/LLVIP --device cuda --batch-size 2 --num-workers 0 \
  --output-dir outputs/E6/evaluation/llvip_retry
```

Validate a downloaded checkpoint before benchmark evaluation with the following commands.

```bash
python scripts/validate_checkpoint.py --checkpoint outputs/project_model.pt
python scripts/validate_checkpoint.py --checkpoint outputs/project_model.pt --device cuda --input-size 640
```

**Controlled comparisons.** For equal supervised update budgets, fix epochs, disable early stopping and give mixed runs the FLIR-only batch count with `--matched-budget`. Use the same input size, batch size, accumulation and initialization for each run.

```sh
python train_model.py --training-data flir --epochs 50 --patience 0 --output-dir outputs/flir_only --llvip-root datasets/LLVIP
python train_model.py --matched-budget --epochs 50 --patience 0 --output-dir outputs/mixed --llvip-root datasets/LLVIP
python train_model.py --exp E4 --matched-budget --epochs 50 --patience 0 --output-dir outputs/fixed --llvip-root datasets/LLVIP
python train_model.py --all-datasets --matched-budget --epochs 50 --patience 0 --output-dir outputs/pretrained
```

The last command adds one self-supervised encoder epoch on RoadScene and TNO. Set `RUN_ALL_DATASETS = True` at the top of the launcher to make the six-dataset workflow the default. Supplying RoadScene or TNO paths also writes per-image fusion weights for the original pair, darkened RGB and compressed thermal contrast to `E6/evaluation/fusion_ratios.csv` inside the run. These are descriptive measurements on the prediction lists, which overlap the source pretraining lists. Use the untouched LLVIP test set to compare transfer. The E4 control saves its fixed-fusion weights in `E4/checkpoints/best.pt`.

**Labels.** Training reads boxes from FLIR COCO JSON and M3FD/KAIST XML. The canonical taxonomy is `flir-active-15-v1` and maps person, bike, car, motor, bus, train, truck, light, hydrant, sign, dog, skateboard, stroller, scooter and other vehicle to project IDs 0–14. Source-specific class masks prevent an adapter from treating unannotated categories as negatives. The ZIP includes six portable CSVs in `data/labels/` with sample IDs, local dataset-relative image paths and the available mapped boxes and class IDs. To train additional heads, copy the sheets to `outputs/review`, fill in reviewed mask paths or weather/visibility labels and supply `--annotations outputs/review` with `--semantic-masks` and/or `--audited-weather`. See the [split protocol and CSV format](docs/experiments.md#workstation-multi-dataset-protocol).

## Run experiments

```bash
python scripts/kaggle_train.py --exp all --profile local --dry-run
python scripts/train.py --exp E6 --epochs 1 --max-batches 1 --batch-size 2 --num-workers 0 --input-size 128 --output-dir outputs/topic1-smoke
python scripts/evaluate.py --dataset flir --checkpoint outputs/topic1-smoke/E6/checkpoints/best.pt --profile-inference --failure-cases 10
```

Use a fresh `--output-dir` for a new training run. The first command prints the experiment commands. The second performs a local smoke check. For a FLIR-only Kaggle run, attach the extracted FLIR dataset and project source to Kaggle. Set `FLIR_DIR` and `SOURCE` at the top of the first code cell. Download `outputs/project_model.pt` from the saved notebook version, place it in your local `outputs/` directory and run `python app.py`. Evaluation scripts accept the same file through `--checkpoint`. See the [runner notebook](notebooks/kaggle_runner.ipynb) and [Kaggle guide](docs/kaggle_training_guide.md).

## Data and research status

FLIR provides 3,749 mapped pairs grouped by video. The mixed workstation experiment uses the training partitions of M3FD Detection and KAIST. LLVIP provides an external pedestrian test. FMB supplies indexed semantic masks on its own image pairs. Audited semantic masks, weather classes and normalized visibility scores for the detection datasets can be attached by sample ID. Full V2 training, E1–E6 matched comparisons and target-device profiling remain scheduled GPU work. The annotation contract, adaptation command and comparison methods are in the [experiment guide](docs/experiments.md).

The [project record](AGENTS.md) maps the proposal to code and evidence. The [research manuscript](docs/manuscript.md) and [dissertation draft](docs/dissertation.md) record the methodology and outstanding research questions. [Results](docs/results.md) distinguishes software verification from benchmark evidence.
