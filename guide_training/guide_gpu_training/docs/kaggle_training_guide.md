# Running RGB–thermal experiments on Kaggle

Import `notebooks/kaggle_runner.ipynb` into Kaggle and enable a GPU accelerator. T4 ×2 uses two workers for E6. A single CUDA GPU uses one worker. The notebook expects compatible PyTorch/torchvision, Pillow, NumPy, SciPy, PyYAML and Matplotlib.

## Source and dataset setup

1. In the notebook’s **Input** panel, choose **Add Input**. Attach the extracted Teledyne FLIR ADAS v2 dataset. The default E6 training run uses FLIR. Attach LLVIP, M3FD Detection or KAIST when running their external evaluations.
2. Attach the current project code as another input. The supplied local `outputs/kaggle_source.zip` contains the scripts, model code, configs, pairing map and thermal statistics. Upload it as a private Kaggle dataset and attach that input. The notebook accepts the ZIP or its extracted project folder. With `SOURCE` empty, it tries a Git clone, which requires internet and a published revision containing these changes.
3. In the **first code cell**, paste the actual paths shown in the Input panel into `FLIR_DIR` and `SOURCE`. For example, `FLIR_DIR = "/kaggle/input/my-flir"` and `SOURCE = "/kaggle/input/my-project-code"`. A source directory should contain `kaggle_source.zip` or `scripts/`. If Kaggle nests the files deeper, copy the path to that file or directory. A dataset path may be the mount folder or its inner extracted root. Leave optional dataset fields empty for auto-discovery.

Leave `EXP = "E6"` (the default) for the project model. Preflight prints the resolved roots and checks the 3,749 FLIR pairs across disjoint video splits. The FLIR root contains `video_rgb_test/` and `video_thermal_test/`.

## Download the model for the project

After E6 training, the launcher exports `/kaggle/working/outputs/project_model.pt` from the checkpoint with the best validation loss. It includes the inference weights and configuration and is written before optional evaluations. The final cell verifies the project loader can open it. **Save Version** with outputs, open the saved version’s **Output** tab and download `outputs/project_model.pt`. Place it in the local project’s `outputs/` directory and run `python app.py`. To load the file from another directory, use the following command.

```bash
RGBTHERMAL_CHECKPOINT=/path/to/project_model.pt python app.py
```

The default model performs detection and adaptive fusion. Segmentation and weather outputs require training the corresponding supervised heads. For an additional ONNX export, install `onnx` and `onnxruntime` in the notebook runtime and set `EXPORT_ONNX = True` in the first cell. The final cell writes `outputs/project_model.onnx`. Keep `E6/checkpoints/last.pt` and its sibling `best.pt` in the experiment ZIP for resuming training.

## Selecting an experiment

| Selection | Inputs | Result |
|---|---|---|
| E1–E6 | FLIR | Training logs, config and best/last checkpoints |
| E7 / E10 | Trained checkpoint and FLIR | Full corruption sweep or held-out video timeline |
| E8 / E9 / E11 | Trained checkpoint and LLVIP / M3FD Detection / KAIST respectively | Separate zero-shot metrics |
| all_baselines / all | Required datasets for the selected chain | Sequential experiments sharing one time budget |

For evaluation, set `CHECKPOINT` to an attached best checkpoint. The default is `OUT/E6/checkpoints/best.pt`. For training, use `RESUME` to continue from a previous run's `last.pt`. Keep its sibling `best.pt` when available. Save a Kaggle notebook version with outputs, then attach the saved outputs in the next session. Select a fresh writable output directory. A resumed run uses the saved architecture's matching training settings.

The default `POST_EVAL = False` goes directly to the model handoff after training. For a single training experiment, `POST_EVAL = True` runs FLIR evaluation, a bounded corruption check and any available external benchmarks using that experiment's best checkpoint. Standalone E7–E11 selections dispatch directly to their evaluators.

## Command-line equivalents

Run from the repository root.

```bash
python scripts/kaggle_train.py --exp all --dry-run
python scripts/kaggle_train.py --exp E6 --flir-dir /kaggle/input/flir-adas
python scripts/kaggle_train.py --exp E6 --resume /kaggle/input/previous/E6/checkpoints/last.pt
python scripts/kaggle_train.py --exp E8 --llvip-dir /kaggle/input/llvip --checkpoint /kaggle/input/previous/E6/checkpoints/best.pt
```

The launcher reads `configs/dataset.yaml` and `configs/kaggle_t4x2.yaml`. E1–E6 use the dense center-sampled detector, and the configured data-loader worker count is applied per GPU process. Child failures stop the run. The launcher checks free disk space before starting an experiment and limits the child process to the remaining session budget. Each completed experiment produces `kaggle_artifacts_<exp>.zip` containing that experiment's output directory. The notebook checks the archive and its contents before reporting completion.

After downloading a project checkpoint, run the inference-only integrity check before evaluation:

```bash
python scripts/validate_checkpoint.py --checkpoint outputs/project_model.pt
```

## Local checks

Use `python scripts/kaggle_train.py --exp all --profile local --dry-run` to inspect dispatch. The repository's local training limit is one batch for shape and gradient checks or a 16-sample overfit sanity test. Full multi-epoch training and benchmark reporting belong on Kaggle.

## Topic 1 joint tasks and detector comparisons

For an E6 run on FLIR with audited annotations, set `ANNOTATIONS` to the mounted CSV, `SEMANTIC_MASKS` to enable indexed masks and `AUDITED_WEATHER` to enable supervised weather and normalized visibility. Post-training FLIR evaluation uses the same CSV. Supply rows for the held-out split to obtain its task metrics. The M3FD joint training and adaptation commands are in the [experiment guide](experiments.md).

For the proposal comparisons set `EXP` to `yolo-rgb`, `yolo-thermal`, `yolo-early`, `yolo-mid`, `yolo-late` or `rtdetr`. Install `ultralytics==8.3.253` in the runtime for those selections. Each trains on paired FLIR on one GPU, selects by validation loss, evaluates the best checkpoint and archives the detection metrics. Choose these methods individually. The `all` selection runs E1–E11. For a smoke check set `MAX_STEPS = 1` and the training config to one epoch.
