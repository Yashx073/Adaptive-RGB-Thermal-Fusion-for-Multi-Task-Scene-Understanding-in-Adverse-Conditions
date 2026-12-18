# Topic 1 progress report for guide review

**Context-aware adaptive RGB–thermal fusion for multi-task scene understanding**  
8 December 2026

The project has a working prototype that accepts an RGB image and a thermal image of the same scene, predicts object boxes and shows how the model weights each camera. An earlier guide demo used a 16-sample legacy checkpoint. The corrected taxonomy now requires a fresh E6 export at `outputs/project_model.pt` before presenting model predictions. The full model also supports joint detection and semantic segmentation. That training and evaluation path has been verified locally with generated pixel labels.

## Work completed

| Area | What is ready to present |
|---|---|
| Dataset preparation | Verified **3,749 one-to-one FLIR image pairs** against the supplied camera mapping, with zero duplicate thermal targets. Grouped the eight source videos into six for training (3,185 frames), one for validation (338) and one for testing (226). This keeps neighbouring frames from the same video together. Added separate loaders and class mappings for LLVIP, M3FD Detection and KAIST. [Dataset audit](docs/dataset_notes.md) |
| Adaptive fusion model | Built separate visible and thermal encoders. The proposed model measures properties such as brightness, contrast and edges, exchanges information between cameras through attention, and learns a weight for each modality at each location. A shared Swin Transformer feeds the detection and segmentation heads. [Architecture](docs/architecture.md) |
| Multi-task training | Connected bounding boxes and indexed pixel masks to joint training. The semantic head predicts background plus 15 object classes. Added training support for reviewed weather labels and normalized visibility scores, as well as checkpoint-based fine-tuning on M3FD. [Training and annotation protocol](docs/experiments.md) |
| Comparison experiments | Implemented RGB-only, thermal-only, concatenation, fixed-weight and adaptive fusion baselines. E5 and E6 allow a controlled test of whether explicit quality measurements help. Added YOLO11n single-camera, early-, mid- and late-fusion variants, an RT-DETR comparison, controlled sensor degradation and video inference. [Experiment matrix](docs/experiments.md) |
| Evaluation and explainability | Implemented detection mAP, precision, recall and F1, plus segmentation mIoU, Dice and pixel accuracy. The evaluator can collect false detections and misses, assess confidence calibration and measure inference speed and memory. The demo displays gate maps and Grad-CAM alongside predictions. [Evaluation protocol](docs/results.md) |
| Research writing | Prepared the literature review workbook and drafted the methodology, dataset description, architecture and experimental design for the dissertation and paper. [Literature review](<docs/MTech_RGB_Thermal_Literature_Review_Filled(1).xlsx>) · [Dissertation draft](docs/dissertation.md) · [Paper draft](docs/manuscript.md) |

## What ran successfully

- **81 automated tests passed locally, with one optional ONNX test skipped because ONNX is not installed in this shell.** A held-out FLIR pair also went through the Gradio interface and returned a detection overlay, modality weights and Grad-CAM. [Verification record](AGENTS.md)
- **All six Kaggle notebook code cells ran on the local RTX 3050** with local dataset paths and a one-batch training limit. The run produced a YOLO mid-fusion checkpoint, evaluated it and verified its output ZIP. All five YOLO variants passed gradient, validation and prediction checks. RT-DETR completed a one-batch train, validation and test run. [Kaggle runner](notebooks/kaggle_runner.ipynb)
- **The joint model trained, saved and reloaded a checkpoint** using generated masks and scene labels. Evaluation produced semantic, weather and visibility metrics on those fixtures. The exported joint model’s outputs matched PyTorch in ONNX Runtime. [Results record](docs/results.md)

## What to show in the meeting

1. Open the local demo and run the preloaded FLIR pair. Point out the detection overlay, the RGB and thermal gate percentages, and the forward-pass time. [Demo launch instructions](README.md)
2. After a corrected E6 export is placed at `outputs/project_model.pt`, select **darkness** for RGB, keep the thermal image unchanged and run the same pair again. Compare the weights and detections. Fog, rain, snow, smoke and dust can also be simulated. The gate heatmap shows where the model weighted each camera. Grad-CAM highlights regions that influenced a detection score.

**Current research status.** The prototype demonstrates inference and the software checks establish that training and evaluation run end to end. Full-dataset training, reviewed semantic and weather/visibility labels, and held-out benchmark comparisons are still needed to quantify accuracy, adverse-weather robustness and real-time performance. [Remaining work](future.md)
