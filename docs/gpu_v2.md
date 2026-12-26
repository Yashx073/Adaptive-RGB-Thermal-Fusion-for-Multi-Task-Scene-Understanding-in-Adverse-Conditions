# GPU runbook for E6 V2

Run commands from the project root inside the GPU container. First sync the edited source, either by committing and pushing it from your PC before the Git pull below, or by transferring the source archive and working from a fresh extraction with the dataset mounts. Skip the pull for an extracted archive. Keep the old export in `outputs/E6_long/project_model.pt`. All new runs use separate folders. These commands use the container's existing Python 3.11 and CUDA-enabled PyTorch. Zero workers avoids the 64 MiB shared-memory limit.

## 1. Check the installation and download the semantic labels

```bash
cd /workspace
git pull --ff-only
python3 -m pip install -r requirements.txt
mkdir -p outputs
python3 scripts/fetch_fmb.py --with-test
```

The downloader checks both archives against SHA-256 and ZIP checksums and resumes partial downloads. If Drive limits downloads, copy the verified local files from `outputs/FMB/` or download `train.zip` and `test.zip` from the [authors' FMB folder](https://drive.google.com/drive/folders/1T_jVi80tjgyHTQDpn-TjfySyW4CK1LlF). Keep those names and place both under `/workspace/outputs/FMB/`. Rerun the verification command.

FMB supplies its own visible images, infrared images and indexed masks. The model retains its native semantic IDs 0–14. The detection vocabulary remains the project's FLIR taxonomy. Only FMB samples supervise the FMB decoder, and they have zero classification weight in the box detector. The first 1,037 sorted training names supply training masks, the remaining 183 supply validation masks, and all 280 test pairs stay separate. The ordering is a project split without verified sequence metadata. [SegMiF repository](https://github.com/JinyuanLiu-CV/SegMiF)

## 2. Run one batch and verify all heads

```bash
python3 train_model.py --smoke-test --backbone-weights random --num-workers 0 \
  --align-flir --sampling source-class --geometric --p2 --box-loss diou \
  --simulate-weather --fmb-root outputs/FMB --output-dir outputs/v2-smoke
python3 scripts/validate_checkpoint.py --checkpoint outputs/v2-smoke/project_model.pt --device cuda --input-size 640
```

The smoke batch includes both a detection frame and an FMB mask. Look for finite losses, positive semantic and condition losses, and both optional heads enabled. A smoke checkpoint tests plumbing only. For another attempt, choose a new output directory.

## 3. Check alignment across development videos

```bash
python3 scripts/audit_flir.py --checkpoint outputs/E6_long/project_model.pt --output-dir outputs/v1-audit
tmux new-session -d -s v2-folds -c /workspace 'python3 -u scripts/run_v2.py folds --seeds 42 --epochs 40 --output-dir outputs/study > outputs/v2-folds.log 2>&1'
tail -n 20 outputs/v2-folds.log
```

The audit draws RGB ground truth in green and predictions in orange on both views. It uses 16 evenly spaced training frames per video and the complete validation video. Use `--train-per-video 0` for a full training audit. Thermal person boxes serve only to measure nearest-center distances. Registration estimates scale and translation from image edges. A closer annotation center can belong to a different person in crowded frames.

The folds stage trains two fresh paired FLIR E6 models per fold, one with alignment and one without. Seven development videos rotate through three independent validation partitions. The original 226-frame test video stays fixed. Compare AP50, AP75, AP50–95, recall and false positives across all folds before accepting registration. Each stage writes a summary and reports.zip. Rerunning the same command resumes saved runs. Use a new folder for a changed protocol.

## 4. Compare changes and baselines

Run one command at a time on the A4000. These are long experiments. Start with one seed for exploration.

```bash
python3 scripts/run_v2.py ablate --seeds 42 --epochs 40 --output-dir outputs/study
python3 scripts/run_v2.py matched --seeds 42 43 44 --epochs 40 --output-dir outputs/study
python3 scripts/run_v2.py references --seeds 42 43 44 --epochs 40 --output-dir outputs/study
```

- `ablate` compares the mixed control with individual changes for alignment, source and class sampling, geometry, GIoU, DIoU, P2, ResNet-34 and ResNet-50. Use `--variants control alignment diou` for a shorter study. The `source` variant balances datasets in expectation. The `sampling` variant adds rare-class reweighting with a cap of four per frame. It cannot supply missing positive classes.
- `matched` runs E1 RGB, E2 thermal, E3 concatenation, E4 fixed fusion, E5 feature gates and E6 quality gates. All use paired FLIR, identical seed sets, initialization of common layers, 640 pixels, batch 2, accumulation 8, fixed epochs and best validation AP50. Registration is off for this comparison to keep the thermal control independent of RGB. Review mean and standard deviation across seeds. Compare E5 and E6 for the effect of quality cues.
- `references` runs YOLO11n RGB, thermal, early, mid and late fusion plus RGB RT-DETR-L on paired FLIR. These external models use their own losses, random initialization and validation-loss selection. Their results provide separate references. These commands use validation only. Each stage locks the code fingerprint, seed set, input size and budget in `plan.json`.

### Pretrained YOLO11s detection on paired FLIR

Use the [official YOLO11s COCO detection file](https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11s.pt) at `outputs/weights/yolo11s.pt`. Ultralytics runs a forward pass during construction to measure detection strides. With `--device cuda`, the comparison script runs that pass on the GPU to avoid the A4000 container's NVBLAS error during CPU convolution. The command below enables Python fault traces for startup diagnostics.

```bash
env -u LD_PRELOAD python3 -u -X faulthandler scripts/compare_detectors.py \
  --method yolo-rgb --yolo11s-weights outputs/weights/yolo11s.pt \
  --flir-fold 1 --validation-only --seed 42 --input-size 640 \
  --batch-size 2 --num-workers 0 --device cuda --epochs 1 --max-batches 1 \
  --output-dir outputs/yolo11s-smoke
```

Fold 1 has 2,547 training pairs and 976 validation pairs. This check uses two of each. Read `yolo-rgb/train.csv` and `yolo-rgb/flir_val_metrics.json` in the chosen output folder. The 15-class detector selects the lowest validation loss. Development folds 0–2 always use validation. Use a distinct output directory per fold and training budget. For a full development run, remove `--max-batches 1` and set the epoch budget. To resume, pass `--resume` with the method's `checkpoints/last.pt` and the same training settings. The checkpoint carries its own weights.

For the standard video split, `scripts/run_v2.py references` accepts the same `--yolo11s-weights` option for all five YOLO methods. Use a fresh study directory and repeat the option when scoring the frozen study. The runner records the official weights digest in `plan.json`. [Initialization and input scaling](experiments.md)

## 5. Train the candidate after reviewing validation

This example combines candidate options. Remove any change that performs poorly across the development folds. Use the same command with `--resume` to recover from the last complete epoch. The launcher exports the best checkpoint after training. Keep the run directory for resume.

```bash
tmux new-session -d -s e6-v2 -c /workspace 'python3 -u train_model.py \
  --output-dir outputs/E6_v2 --training-data mixed --backbone resnet18 \
  --backbone-weights imagenet --epochs 80 --patience 12 --lr-patience 3 \
  --input-size 640 --batch-size 2 --accum-steps 8 --num-workers 0 \
  --align-flir --sampling source-class --geometric --p2 --box-loss diou \
  --fmb-root outputs/FMB --simulate-weather > outputs/e6-v2.log 2>&1'
tail -n 20 outputs/e6-v2.log
tail -n 3 outputs/E6_v2/E6/train.csv
```

The joint model selects by validation loss. For a detection-only run, remove `--fmb-root outputs/FMB --simulate-weather`, add `--selection-metric map50-95`, and change the output and log names. The stricter selector evaluates ten overlaps each epoch. The scheduler follows the checkpoint metric. Patience 12 stops after twelve epochs without a better checkpoint. Check disk space for multiple runs and keep only one active training job per GPU.

## 6. Validate, profile, export and archive

```bash
python3 scripts/run_v2.py report --output-dir outputs/E6_v2 --split val
```

The report covers FLIR, M3FD, KAIST and FMB when enabled. It records validation confidence sweeps, calibration, error examples, simulated sensor effects, FP32 pipeline timing and ONNX parity. Preprocessing includes file reading, transforms, registration when configured and host transfer. Decoding includes NMS and moving detections back to the CPU. The exported graph consumes already preprocessed tensors and returns raw outputs.

Select one confidence threshold using only validation and the guide's precision/recall objective. AP always uses the same 0.05 score floor. For V1 comparisons use the original 0.05 operating point for both models. After freezing all choices, run the following once per selected export.

```bash
python3 scripts/run_v2.py report --output-dir outputs/E6_v2 --split test --confidence 0.05
python3 scripts/run_v2.py archive --output-dir outputs/E6_long
python3 scripts/run_v2.py matched --seeds 42 43 44 --epochs 40 --output-dir outputs/study --split test
python3 scripts/run_v2.py references --seeds 42 43 44 --epochs 40 --output-dir outputs/study --split test
```

For a direct V1 comparison, use the same report commands with `outputs/E6_long` and the same confidence. The last two commands require completed validation winners for every configured seed and variant. They read those weights, score FLIR and write a separate `test/summary.json` within each study stage. The final E6 report includes the independent LLVIP pedestrian test. Save `reports.zip` and `project_model.pt` from each run together. The ZIP bundles configuration, CSV, JSON and calibration plots. Keep weights, raw data and local outputs outside Git. The validation and test folders have separate paths. Use `RGBTHERMAL_CHECKPOINT=outputs/E6_v2/project_model.pt python3 app.py` for the local demo.

## 7. Get reviewed weather and visibility labels

The simulation head recognizes unaltered inputs and synthetic darkness, fog, rain, snow, smoke and dust. Its predictions describe the training effects. Real weather and visibility require reviewed observations of the exact frames.

1. Copy the three development label sheets with `mkdir -p outputs/review` and `cp -n data/labels/{flir,m3fd,kaist}.csv outputs/review/`. Keep the original sample IDs, splits and image paths.
2. Have reviewers inspect the RGB and thermal pair at the paths in each row. Record one of `clear`, `fog`, `rain`, `snow`, `smoke` or `dust` in `weather`. Agree on a visibility scale with your guide before labeling. Enter a value in [0,1] where 0 means obscured and 1 means fully visible. Leave both cells empty if uncertain. A second reviewer should resolve disagreements, and the review record should identify the rubric and reviewers. Include confirmed examples in both training and validation, and review the final test independently.
3. Supply those three CSVs for integration. Replace `--simulate-weather` with `--annotations outputs/review --audited-weather` and choose a fresh run directory. For `scripts/run_v2.py report`, pass `--annotations outputs/review` with reviewed CSVs covering the evaluated split. The single-dataset `scripts/evaluate.py` command accepts one reviewed CSV. Omit sheets with no reviewed rows for that split. The real head predicts six classes and visibility. Report macro-F1 and visibility MAE on reviewed frames separately.
4. For semantic labels on the original detection images, use a polygon annotation tool such as CVAT. Export native-resolution single-channel PNGs with background 0, project ID plus 1 for each class, and 255 for ignored pixels. Put relative paths in `mask_path`. Replace `--fmb-root` with `--semantic-masks --annotations outputs/review`. These project masks have a different taxonomy from FMB.

## Follow-up after the three-fold audit

The first fold study found validation-only classes and extensive small-object misses. New training records full-split detection class counts by source in the configuration and checkpoint provenance. Evaluation keeps the original all-class metrics and adds `coverage_metrics` for classes represented in training and unseen classes. Empty groups have null AP. For older FLIR-only paired checkpoints, evaluation reconstructs training coverage from the current dataset and the stored fold, recording that origin. Other legacy checkpoints without coverage retain an unavailable status.

Keep the seven development videos and frozen test split. A class occurring in only one video cannot appear in both training and validation while preserving video independence. Additional labeled videos are needed to measure supervised generalization for that class.

The fold runner now accepts the same isolated changes as the ablation runner. Use a fresh directory because the source fingerprint has changed. On the GPU, compare synchronized geometry and P2 features against a new control with the same seed, input size and budget.

```bash
tmux new-session -d -s fold-improvements -c /workspace '
set -e
exec > outputs/fold-improvements.log 2>&1
python3 -u scripts/run_v2.py folds   --variants control geometry p2   --seeds 42 --epochs 40   --output-dir outputs/study-small-objects
'
```

This runs nine detection-only trials with early stopping and zero data-loader workers. Registration stays off for these variants. Review AP50, AP75, AP50–95, trained-class scores, class-specific recall and false positives before combining changes. Existing audit images should be checked for box correctness first. Improvements remain unmeasured until the GPU comparison completes.

## Tune batch size on the A4000

Check which job owns the GPU before syncing code or benchmarking. An active study starts new Python processes from the checkout for each trial. Let it finish on its original revision. The second command refreshes every two seconds until Ctrl+C.

```bash
ps -eo pid,etime,args | grep -E '[s]cripts/(run_v2|train|evaluate|benchmark_batches)\.py'
nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total,power.draw --format=csv -l 2
```

On an idle GPU, sync the updated code and run the following from `/workspace`.

```bash
python3 -u scripts/benchmark_batches.py
```

The benchmark runs E6 with P2 on FLIR development fold 0 at 640 pixels. It uses random initialization, automatic mixed precision and zero loader workers. Each setting has a warm-up epoch followed by a timed epoch of 128 training pairs with eight scheduled optimizer updates. The two batch-2 runs isolate the effect of `--prefetch`, which prepares the next CPU batch in one thread during training and validation. This avoids multiprocessing in the 64 MiB shared-memory container. Larger trials use 4 × 4, 8 × 2 and 16 × 1. A CUDA memory error at a larger batch ends the sweep. Logs stay in `outputs/batch-benchmark-*/`. The script discards its temporary benchmark checkpoints. Use `--smoke-test` for a one-batch functional check.

Compare `samples/s/GPU` across settings. This includes loading and training, excluding validation and checkpoint writing. Peak allocated and reserved GiB describe PyTorch memory. Check total usage with `nvidia-smi` and leave room for memory peaks. Retest for a different resolution, backbone or joint model. Accuracy requires validation on each fold.

Use the fastest stable flags consistently across a **new** study. For example, if 8 × 2 wins and the small-object study is still pending, run

```bash
tmux new-session -d -s folds-b8 -c /workspace '
python3 -u scripts/run_v2.py folds --variants control geometry p2 \
  --seeds 42 --epochs 40 --batch-size 8 --accum-steps 2 --prefetch \
  --output-dir outputs/study-small-objects-b8 > outputs/folds-b8.log 2>&1'
```

`folds`, `ablate` and `matched` default to 2 × 8 and lock batch size, accumulation and prefetch in `plan.json`. Repeat all flags when resuming or scoring the matched winners. Each configuration above processes 16 pairs per full optimizer update. BatchNorm statistics, loss normalization and the last partial group can vary with physical batch size. For `train_model.py`, include `--num-workers 0` when using `--prefetch`.
