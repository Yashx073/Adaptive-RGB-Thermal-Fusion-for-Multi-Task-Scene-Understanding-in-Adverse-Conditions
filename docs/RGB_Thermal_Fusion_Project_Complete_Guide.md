# Reliability-Guided Adaptive RGB--Thermal Fusion for Multi-Task Scene Understanding in Adverse Conditions

**Project documentation \| Author: Yash Mohadikar \| Primary dataset:
FLIR ADAS v2**

> **Status note:** This document distinguishes proposed design from
> completed work. The architecture and experiments below are a research
> plan unless implementation logs, checkpoints, and measurements
> demonstrate completion. Do not report expected improvements as
> measured results.

## Contents

1.  Project overview
2.  Motivation and problem
3.  Objectives and research questions
4.  Technical background
5.  Research positioning and novelty
6.  Datasets
7.  Dataset preparation
8.  Proposed architecture
9.  Mathematical formulation
10. Quality estimation
11. Fusion baselines
12. Prediction tasks
13. Training methodology
14. Experimental protocol
15. Metrics
16. Robustness experiments
17. Calibration and reliability
18. Ablation studies
19. Software stack
20. Repository structure
21. End-to-end roadmap
22. Inference demo
23. Hardware planning
24. Risks and limitations
25. Review questions and answers
26. Completion criteria
27. Final checklist
28. References
29. Glossary

------------------------------------------------------------------------

## 1. Project overview

The project investigates whether a model can improve visual perception
by combining visible-light RGB imagery and thermal imagery according to
the estimated quality of each modality.

An RGB camera captures visible light and provides color, texture, and
appearance information. A thermal camera captures infrared radiation and
provides heat-related contrast. These modalities can complement each
other, but neither is dependable in every condition. RGB can become weak
in darkness, glare, underexposure, or visually degraded scenes. Thermal
can become weak when an object's temperature is close to its
surroundings, thermal contrast is low, or the sensor is noisy.

The proposed system uses two modality-specific encoders, a
quality-estimation component, and a learned fusion gate. The gate uses
both image features and quality descriptors to calculate how much each
modality contributes to the fused representation. An object-detection
head uses this representation. A second scene-condition classification
head is optional and should only be included if dependable labels are
available.

**Central research question:** Can explicit RGB and thermal quality
estimates guide adaptive feature fusion and improve object-detection
robustness under adverse conditions compared with conventional fusion
methods?

This is a feature-level multimodal perception project, not simply a
pixel-blending or image-enhancement project.

## 2. Motivation and problem

### RGB limitations

-   Low illumination and darkness.
-   Glare, strong backlighting, and overexposure.
-   Shadows and exposure changes.
-   Haze, fog, and reduced visual contrast.
-   Motion blur and image noise.

### Thermal limitations

-   Low temperature contrast between an object and its background.
-   Similar temperatures across different objects.
-   Limited fine texture and color information.
-   Sensor noise, saturation, and resolution limitations.
-   Environmental and material effects on thermal appearance.

### Why fusion?

RGB provides appearance and texture; thermal provides heat-related cues.
Their usefulness changes with scene conditions. A fixed fusion rule
gives them predetermined contributions and cannot explicitly respond to
a degraded stream. The project tests whether a quality-informed gate can
adapt the combination.

The system is not based on the assumption that thermal is always better
at night or RGB is always better during the day. That must be learned
and evaluated, not assumed.

## 3. Objectives and research questions

### Objectives

1.  Inspect and prepare a paired RGB--thermal dataset.
2.  Train RGB-only and thermal-only detection baselines.
3.  Implement feature-concatenation and fixed-weight fusion.
4.  Implement learned adaptive fusion.
5.  Design and validate a modality-quality estimator.
6.  Use quality estimates to guide adaptive feature fusion.
7.  Evaluate on held-out data and under controlled modality degradation.
8.  Measure confidence calibration and computational cost.
9.  Perform ablations to isolate the contribution of quality estimation.
10. Evaluate scene-condition classification only if reliable labels can
    be established.

### Research questions

-   Does multimodal detection outperform either modality alone?
-   Does adaptive fusion outperform concatenation and fixed weighting?
-   Does explicit quality information improve over a learned gate that
    uses features alone?
-   Does the method degrade more gracefully when RGB or thermal is
    corrupted?
-   Are detection confidence scores calibrated?
-   What accuracy, latency, memory, and model-size trade-offs are
    introduced?
-   Does the method generalize to another RGB--thermal dataset?

**Working hypothesis:** Explicit quality information may help the gate
reduce the contribution of a degraded modality. This is a hypothesis,
not a result.

## 4. Technical background

-   **RGB imagery:** Three-channel visible-light data encoding color,
    texture, edges, and appearance.
-   **Thermal imagery:** Infrared measurements represented as an image;
    it is not simply a grayscale RGB image.
-   **Multimodal learning:** Learning from more than one input modality.
-   **Encoder/backbone:** A neural network that converts an image into
    learned feature maps.
-   **Feature-level fusion:** Combining learned representations rather
    than blending raw pixels.
-   **Adaptive fusion:** Calculating modality contributions from the
    current input rather than using fixed weights.
-   **Object detection:** Predicting object classes and bounding boxes.
-   **Multi-task learning:** Training shared representations for more
    than one prediction task.

Image quality and task reliability are related but not identical.
Brightness, contrast, blur, and noise are quality indicators; they do
not automatically prove how useful a stream is for detecting a
particular object. The estimator must be validated against task outcomes
or controlled degradation.

## 5. Research positioning and novelty

RGB--thermal fusion, attention-based fusion, adaptive weighting, and
reliability-aware perception already exist in the literature. Therefore,
the project must not claim that RGB--thermal fusion itself is new or
that it is the first adaptive fusion method.

A defensible research focus is:

> Explicitly estimate the quality of RGB and thermal streams, supply
> those estimates to a learned fusion gate, and test whether this signal
> improves robustness beyond a learned adaptive gate that receives
> features alone.

Evidence required: 1. A literature comparison. 2. A precisely defined
quality estimator. 3. A fully specified fusion gate. 4. A direct
comparison of adaptive fusion with and without quality inputs. 5.
Controlled RGB-only and thermal-only degradation experiments. 6.
Ablations and reproducible metrics.

## 6. Datasets

### 6.1 Primary dataset: FLIR ADAS v2

FLIR ADAS v2 is the primary dataset because it provides visible and
thermal data for automotive perception and object annotations.

-   Official dataset information:
    <https://oem.flir.com/en-gb/solutions/automotive/adas-dataset-form/>
-   Download portal: <https://adas-dataset-v2.flirconservator.com/>

Commonly cited collection-level figures include 26,442 annotated frames,
approximately 520,000 bounding boxes, 15 classes, and 7,498 video
frames. These are collection-level figures, not the number of files in
the user's local training and validation folders. Record the exact
release and calculate local counts from the actual files and
annotations.

### 6.2 Previously inspected local data

Earlier inspection of the user's extraction recorded:

  Asset                                      Observed count
  ---------------------------------------- ----------------
  `images_rgb_train/`                                10,319
  `images_thermal_train/`                            10,742
  `images_rgb_val/`                                   1,085
  `images_thermal_val/`                               1,144
  `rgb_to_thermal_vid_map.json` mappings              3,749
  Thermal TIFF files                                 10,742

A previous pairing check found 3,749 mappings for which the RGB file,
thermal file, and both referenced files existed. Re-run this check
against the final dataset copy. These figures do not establish that
every file in the folders is paired, pixel-registered, or in an official
split.

### 6.3 Thermal file observations

Earlier local inspection found thermal TIFFs of 640 × 512 pixels, PIL
mode `I;16`, and observed extrema of 7038--8599 in the inspected set.
These are observations from those files, not universal limits for the
entire dataset.

Do not convert 16-bit thermal data to 8-bit without documenting the
conversion, because this may discard dynamic range. Decide whether the
experiment uses processed thermal JPEGs or 16-bit TIFFs, and keep
preprocessing consistent.

### 6.4 External datasets

Use external datasets for separate generalization evaluation, not casual
merging.

**LLVIP** - Visible--infrared paired dataset focused on low-light
scenes. - Commonly cited size: 15,488 pairs. - Useful for low-light
pedestrian generalization. - Dataset:
<https://bupt-ai-cz.github.io/LLVIP/> - Paper DOI:
<https://doi.org/10.1109/ICCVW54120.2021.00389>

**M3FD** - RGB--infrared dataset used in detection and fusion
research. - Commonly cited main set: 4,200 registered pairs. - Common
categories include person, car, bus, motorcycle, truck, and lamp. -
Authors' repository: <https://github.com/JinyuanLiu-CV/TarDAL>

**KAIST multispectral pedestrian benchmark** - Visible--thermal
pedestrian benchmark, commonly described as containing approximately
95,000 pairs. - Dataset:
<https://soonminhwang.github.io/rgbt-ped-detection/>

**CVC-14** - Visible/infrared pedestrian benchmark. - Known alignment
and data-quality concerns should be considered. - Background:
<https://pmc.ncbi.nlm.nih.gov/articles/PMC10926344/>

Recommended strategy: FLIR as primary; M3FD for broader object
categories or LLVIP for low-light pedestrian generalization. Report
external results separately. Before comparing datasets, address class
mapping, annotation conventions, registration, splits, preprocessing,
and evaluation differences.

## 7. Dataset preparation

Dataset correctness is foundational. Incorrect pairs or leakage can
invalidate results.

### 7.1 Build a manifest

Create one record per paired sample, with: - `sample_id` - `rgb_path` -
`thermal_path` - `annotation_path` - `split` - `sequence_id` if
available - `source_dataset` - `pairing_source`

Treat `rgb_to_thermal_vid_map.json` as the authoritative pairing source
where applicable. Do not infer pairing from similar-looking filenames
alone.

### 7.2 Verify every pair

For each sample: 1. Confirm both files exist. 2. Open both images. 3.
Check dimensions and channels. 4. Parse the annotation. 5. Check class
IDs and positive box width/height. 6. Check duplicates and split
membership. 7. Record errors in a report.

### 7.3 Pairing versus registration

A mapping means that two files are intended to correspond; it does not
prove pixel-level alignment. The sensors may have different viewpoints,
fields of view, resolutions, and distortions. Inspect overlays. If
alignment is imperfect, document it and decide whether to use the
supplied correspondence, apply a documented alignment procedure, use a
fusion design tolerant of mismatch, or exclude samples using a defined
criterion. Do not claim pixel registration without measurement.

### 7.4 Split integrity

Keep training, validation, and test sets separate. Use sequence-aware
splitting where possible so adjacent frames from the same video do not
leak across training and test. Tune only on validation data; reserve
test data for final evaluation.

### 7.5 Preprocessing

RGB: - Decode and convert to the expected channel order. - Resize or
letterbox to the detector input size. - Normalize using documented
statistics. - Apply paired geometric transformations consistently.

Thermal: - Preserve 16-bit values if using TIFF. - Define scaling and
normalization using training data. - Avoid undocumented per-image
transformations that erase meaningful contrast. - Convert to the tensor
format expected by the encoder. - Document whether a one-channel image
is used or replicated into three channels.

Geometric augmentations such as flips, crops, and resizing must be
synchronized across RGB, thermal, and boxes. Modality-specific
photometric augmentation should differ: do not apply RGB color
transformations to thermal data.

Potential augmentations include realistic RGB brightness, contrast,
gamma, blur, and noise, plus thermal contrast, noise, and blur. Define
strengths and keep them consistent across comparisons.

## 8. Proposed architecture

The system has: 1. Paired RGB and thermal inputs. 2. Separate modality
encoders. 3. A quality-estimation module. 4. Feature
projection/alignment if needed. 5. An adaptive fusion gate. 6. A fused
feature representation. 7. An object-detection head. 8. An optional
scene-condition head.

### 8.1 Two-stream encoders

The RGB encoder extracts visible features and the thermal encoder
extracts thermal features. Their architectures may be similar, but
weights should not automatically be shared because the modalities have
different statistics. The choice of independent, partially shared, or
shared weights should be explicit.

### 8.2 Feature compatibility

Before fusion, check spatial dimensions, channels, strides, and padding.
If channel counts differ, use projection layers such as 1×1
convolutions. Document all resizing and alignment operations.

### 8.3 Quality estimation

The quality estimator produces descriptors: \[
q_r=Q_r(I_r,F_r),`\qquad `{=tex}q_t=Q_t(I_t,F_t) \] The implementation
must define the exact inputs, outputs, scale, normalization, and
training target.

Possible designs: - **Hand-crafted indicators:** RGB brightness,
contrast, blur, saturation, noise; thermal contrast, noise, clipping.
Interpretable but not necessarily task-relevant. - **Learned
estimator:** a small network operating on image or feature
representations. Requires a defensible target or auxiliary objective. -
**Corruption-supervised estimator:** train on controlled degradations
with known corruption type/severity. Provides a supervision signal but
synthetic corruption may not represent real sensor failures.

A hybrid is possible but adds complexity. Start with one well-defined
design.

### 8.4 Adaptive gate

The gate receives modality features and quality descriptors. It predicts
weights for RGB and thermal. The weight granularity must be decided: one
scalar per image, per-channel, spatial, or spatial-and-channel. It must
also be decided whether fusion happens at one feature level or multiple
feature-pyramid levels.

### 8.5 Fused representation

The gate weights the compatible feature maps and combines them. The
implementation must ensure tensor dimensions and broadcasting are
correct and that weights are finite and normalized.

### 8.6 Detection head

The fused representation is passed to a detector that predicts classes,
boxes, and confidence scores. Use the same detector design for the
principal fusion comparisons so differences can be attributed more
confidently to fusion.

### 8.7 Optional scene-condition head

A second head may classify day/night or another clearly defined scene
condition. Use it only if reliable labels exist or a defensible labeling
process is created and audited. If labels are unavailable, remove the
second task and change the project title to:

**Reliability-Guided Adaptive RGB--Thermal Fusion for Robust Object
Detection in Adverse Conditions.**

## 9. Mathematical formulation

Feature extraction: \[ F_r=E_r(I_r),`\qquad `{=tex}F_t=E_t(I_t) \]

Quality estimation: \[ q_r=Q_r(I_r,F_r),`\qquad `{=tex}q_t=Q_t(I_t,F_t)
\]

Fusion weights: \[
\[`\alpha`{=tex}\_r,`\alpha`{=tex}\_t\]=`\operatorname{Softmax}`{=tex}(G(F_r,F_t,q_r,q_t))
\]

For a two-modality softmax, the weights sum to one along the modality
dimension: \[ `\alpha`{=tex}\_r+`\alpha`{=tex}\_t=1 \]

Fused features: \[
F_f=`\alpha`{=tex}\_r`\odot `{=tex}F_r+`\alpha`{=tex}\_t`\odot `{=tex}F_t
\]

Detection: \[ `\hat{Y}`{=tex}*{det}=H*{det}(F_f) \]

Optional scene prediction: \[ `\hat{Y}`{=tex}*{scene}=H*{scene}(F_f) \]

A general multi-task objective is: \[
`\mathcal{L}`{=tex}=`\mathcal{L}`{=tex}*{det}+`\lambda`{=tex}*{scene}`\mathcal{L}`{=tex}\_{scene}+`\lambda`{=tex}\_q`\mathcal{L}`{=tex}\_q
\]

Here, (`\mathcal{L}`{=tex}*{det}) is the detector loss;
(`\mathcal{L}`{=tex}*{scene}) is optional scene-classification loss;
(`\mathcal{L}`{=tex}\_q) is an optional quality-estimation loss; and the
lambdas control auxiliary-loss contributions. Omit the scene term if the
task is not used. Define the quality target and objective before
including (`\mathcal{L}`{=tex}\_q); it must not remain a placeholder.

## 10. Quality estimation and validation

This is a critical design decision.

A quality estimator must predict a defined signal. It is not enough to
calculate brightness or contrast and label it reliability.

Validation procedure: 1. Create clean and controlled-degradation
versions of held-out samples. 2. Measure estimator output as corruption
severity increases. 3. Check that output responds in the expected
direction. 4. Observe gate weights under RGB-only and thermal-only
degradation. 5. Compare gate changes with changes in detection
performance. 6. Compare quality-guided fusion with adaptive fusion
without quality inputs. 7. Report failure cases.

A high RGB fusion weight does not prove RGB is reliable. It is a model
decision. Quality estimates, fusion weights, and detector confidence are
distinct quantities and should be analyzed separately.

## 11. Fusion baselines

  -----------------------------------------------------------------------
  Experiment              Method                  Purpose
  ----------------------- ----------------------- -----------------------
  E1                      RGB-only detector       Visible-only baseline

  E2                      Thermal-only detector   Thermal-only baseline

  E3                      Feature concatenation   Simple feature-level
                                                  fusion

  E4                      Fixed-weight fusion     Predetermined modality
                                                  weighting

  E5                      Learned adaptive fusion Gate uses features only

  E6                      Quality-guided adaptive Gate uses features and
                          fusion                  quality descriptors
  -----------------------------------------------------------------------

Feature concatenation: \[
F\_{concat}=`\operatorname{Concat}`{=tex}(F_r,F_t) \]

Fixed fusion: \[ F\_{fixed}=`\beta`{=tex}\_rF_r+`\beta`{=tex}\_tF_t \]

Learned adaptive fusion: \[
\[`\alpha`{=tex}\_r,`\alpha`{=tex}\_t\]=`\operatorname{Softmax}`{=tex}(G(F_r,F_t))
\]

Proposed quality-guided fusion: \[
\[`\alpha`{=tex}\_r,`\alpha`{=tex}\_t\]=`\operatorname{Softmax}`{=tex}(G(F_r,F_t,q_r,q_t))
\]

Use the same splits, annotation processing, evaluation code, input
resolution, and comparable training budgets. Keep test-time augmentation
and detector thresholds consistent. Report model size and inference
time.

## 12. Prediction tasks

### Primary: object detection

Specify exact class names and IDs, ignored classes, box format,
annotation conversion, detector architecture, input resolution,
confidence threshold, and NMS settings.

### Optional: scene-condition classification

Before adding this task: - Confirm labels exist or define an auditable
labeling process. - Define classes unambiguously. - Audit label quality
and class balance. - Avoid sequence leakage. - Report accuracy,
macro-F1, per-class precision/recall, and a confusion matrix.

If this cannot be done, keep the project detection-only. Do not claim
multi-task completion merely because a second head appears in a diagram.

## 13. Training methodology

### Recommended sequence

1.  **Environment:** create repository and Python environment; install
    and pin dependencies; record hardware/software versions.
2.  **Data inspection:** inspect folders, parse mapping, build manifest,
    verify pairs and annotations, inspect thermal range, visualize
    samples.
3.  **Data loader:** implement paired loading, synchronized transforms,
    normalization, annotation conversion, and tests.
4.  **RGB baseline:** train, validate, checkpoint, and evaluate.
5.  **Thermal baseline:** train with documented thermal normalization.
6.  **Simple fusion:** implement concatenation and fixed fusion.
7.  **Adaptive fusion:** implement feature-conditioned gate; log weights
    and train.
8.  **Quality estimator:** define estimator and validate under
    corruption.
9.  **Quality-guided fusion:** condition gate on quality descriptors and
    compare against E5.
10. **Robustness/ablation:** run controlled corruptions and
    component-removal tests.
11. **Optional second task:** add only after dependable labels and
    primary detection are stable.
12. **Demo and final report:** freeze configurations, run final tests,
    document limitations and references.

### Debugging before full training

-   Load a small subset.
-   Verify RGB, thermal, and boxes visually.
-   Run a forward pass and check shapes.
-   Run one training batch and confirm finite loss.
-   Overfit a tiny subset as a debugging check.
-   Confirm prediction decoding and validation work.

### Checkpoints and reproducibility

Save model weights, optimizer/scheduler state, epoch, best validation
metric, config, random seed, class mapping, manifest version, and code
revision. Record Python, PyTorch, torchvision, CUDA, driver, GPU, input
resolution, batch size, optimizer, learning rate, scheduler, epochs,
augmentations, split, and evaluator settings.

## 14. Experimental protocol

1.  Freeze dataset splits.
2.  Use validation for tuning and model selection.
3.  Keep test data untouched until final evaluation.
4.  Train baselines with comparable settings.
5.  Use the same evaluator and matching rules.
6.  Report per-class metrics.
7.  Run controlled corruption tests.
8.  Run ablations.
9.  Record latency, memory, parameters, and checkpoint size.
10. Repeat seeds if compute permits; otherwise state the single-run
    limitation.

Results table template---populate only after experiments:

  ------------------------------------------------------------------------------------------------
  Model              mAP@0.5   mAP@0.5:0.95   Precision    Recall       ECE       FPS   Parameters
  ---------------- --------- -------------- ----------- --------- --------- --------- ------------
  RGB only               TBD            TBD         TBD       TBD       TBD       TBD          TBD

  Thermal only           TBD            TBD         TBD       TBD       TBD       TBD          TBD

  Concatenation          TBD            TBD         TBD       TBD       TBD       TBD          TBD

  Fixed fusion           TBD            TBD         TBD       TBD       TBD       TBD          TBD

  Adaptive fusion        TBD            TBD         TBD       TBD       TBD       TBD          TBD

  Quality-guided         TBD            TBD         TBD       TBD       TBD       TBD          TBD
  fusion                                                                              
  ------------------------------------------------------------------------------------------------

## 15. Metrics

### Intersection over Union

\[ IoU=`\frac{\text{Area of intersection}}{\text{Area of union}}`{=tex}
\]

### Precision and recall

\[
Precision=`\frac{TP}{TP+FP}`{=tex},`\qquad `{=tex}Recall=`\frac{TP}{TP+FN}`{=tex}
\]

### Average Precision and mAP

AP summarizes a class's precision--recall curve. mAP averages AP over
classes. Report mAP@0.5, mAP@0.5:0.95, and per-class AP. State the
evaluator and its conventions.

### Expected Calibration Error

\[
ECE=`\sum`{=tex}\_{b=1}\^{B}`\frac{|S_b|}{N}`{=tex}`\left`{=tex}\|`\operatorname{acc}`{=tex}(S_b)-`\operatorname{conf}`{=tex}(S_b)`\right`{=tex}\|
\]

For object detection, define correctness: class agreement, IoU matching,
duplicate handling, unmatched predictions, confidence definition, and
binning. ECE measures predictive-confidence calibration; it does not
prove that fusion weights estimate sensor reliability.

### Computational metrics

Report latency in milliseconds per paired sample, throughput, parameter
count, checkpoint size, peak GPU memory, hardware, and batch size. State
whether preprocessing is included in timing.

## 16. Robustness experiments

Apply controlled degradations independently to RGB and thermal inputs.

RGB examples: - Reduced brightness/underexposure. - Noise. - Blur. -
Reduced contrast. - Glare or saturation simulation, if implemented
realistically.

Thermal examples: - Reduced thermal contrast. - Noise. - Blur. -
Clipping/saturation. - Missing thermal input only if explicitly
supported.

Use defined severity levels (for example low, medium, high) with exact
reproducible parameters.

  Condition             RGB        Thermal
  --------------------- ---------- ----------
  Clean                 Clean      Clean
  RGB degraded          Degraded   Clean
  Thermal degraded      Clean      Degraded
  Both degraded         Degraded   Degraded
  RGB unavailable       Missing    Clean
  Thermal unavailable   Clean      Missing

Missing-modality tests are valid only if the model supports those cases.
For each condition measure mAP, per-class AP, precision/recall, relative
performance drop, quality outputs, fusion weights, and latency.

\[
Drop(%)=`\frac{Metric_{clean}-Metric_{corrupt}}{Metric_{clean}}`{=tex}`\times100`{=tex}
\]

Use the same metric and protocol in both cases. The system should be
judged by detection performance, not merely by whether fusion weights
change. Synthetic corruption is a controlled test and does not perfectly
reproduce real weather or hardware failure.

## 17. Calibration and reliability

Keep two questions separate:

**Predictive-confidence calibration:** When the detector reports a
confidence, how often are detections correct under the specified
matching protocol? Use reliability diagrams, ECE, and confidence
histograms.

**Modality reliability estimation:** Does the quality estimator/gate
identify which stream is more useful under a condition? Examine quality
outputs, controlled corruption, fusion weights, modality ablations, and
task performance.

A calibrated detector may still have poor modality-quality estimates. A
plausible gate response does not guarantee calibrated detection
confidence.

## 18. Ablation studies

Recommended: 1. Remove quality descriptors but retain adaptive fusion.
2. Replace adaptive gate with fixed weights. 3. RGB-only. 4.
Thermal-only. 5. Remove optional scene head. 6. Compare hand-crafted and
learned quality inputs if both exist. 7. Compare scalar, channel-wise,
and spatial gates only if feasible. 8. Remove the auxiliary quality loss
if one is used.

The key research comparison is **E5 versus E6**. It isolates the value
of explicit quality information more directly than comparing only with
unimodal models.

## 19. Software stack

  -----------------------------------------------------------------------
  Component                           Intended tool
  ----------------------------------- -----------------------------------
  Language                            Python

  Deep learning                       PyTorch

  Vision                              torchvision, OpenCV, Pillow

  Numerical processing                NumPy

  Annotations                         JSON / dataset annotation format;
                                      COCO tools where appropriate

  Metrics                             COCO evaluation or documented
                                      compatible evaluator

  Configurations                      YAML

  Logging                             TensorBoard

  Testing                             pytest

  Version control                     Git and GitHub

  Demo                                Gradio

  Visualization                       Matplotlib / OpenCV
  -----------------------------------------------------------------------

Pin versions after the pipeline is stable. MLflow, Kubernetes, and
production-serving infrastructure are not required to prove this
research contribution; add them only if a concrete requirement exists.

## 20. Recommended repository structure

``` text
Adaptive-RGB-Thermal-Fusion/
├── configs/
│   ├── dataset.yaml
│   ├── model.yaml
│   ├── train_rgb.yaml
│   ├── train_thermal.yaml
│   ├── train_fusion.yaml
│   └── evaluation.yaml
├── data/
│   └── README.md
├── docs/
│   ├── project_overview.md
│   ├── dataset_notes.md
│   ├── methodology.md
│   └── experiment_protocol.md
├── src/
│   ├── data/
│   │   ├── dataset.py
│   │   ├── pairing.py
│   │   ├── transforms.py
│   │   └── validation.py
│   ├── models/
│   │   ├── encoders.py
│   │   ├── quality_estimator.py
│   │   ├── fusion.py
│   │   ├── detector.py
│   │   └── multitask_model.py
│   ├── losses/objectives.py
│   ├── engine/
│   │   ├── train.py
│   │   ├── validate.py
│   │   └── inference.py
│   ├── metrics/
│   │   ├── detection.py
│   │   ├── calibration.py
│   │   └── robustness.py
│   └── utils/
│       ├── checkpoint.py
│       ├── logging.py
│       ├── seed.py
│       └── visualization.py
├── scripts/
│   ├── build_manifest.py
│   ├── verify_pairs.py
│   ├── train.py
│   ├── evaluate.py
│   └── run_corruption_tests.py
├── tests/
│   ├── test_pairing.py
│   ├── test_dataset.py
│   ├── test_model_shapes.py
│   └── test_fusion.py
├── app.py
├── main.py
├── requirements.txt
├── .gitignore
└── README.md
```

Keep datasets and large checkpoints out of Git unless licensing and
project needs explicitly permit them. Document acquisition and expected
folder structure. Track configurations and code revisions with each
experiment.

## 21. End-to-end roadmap

### Phase 0 --- Environment and repository

Create the repository and virtual environment, install dependencies,
record versions, create folders and `.gitignore`. **Deliverable:**
reproducible environment.

### Phase 1 --- Dataset inspection

Inspect FLIR folders, parse mapping, build manifest, verify pairs and
annotations, inspect thermal data, visualize samples, check duplicates
and leakage. **Deliverable:** manifest and integrity report.

### Phase 2 --- Data loader

Implement paired loading, synchronized transforms, normalization,
annotation conversion, and tests. **Deliverable:** stable batch
pipeline.

### Phase 3 --- RGB baseline

Train, validate, checkpoint, and evaluate RGB-only detection.
**Deliverable:** checkpoint and metrics.

### Phase 4 --- Thermal baseline

Train with documented thermal preprocessing. **Deliverable:** checkpoint
and metrics.

### Phase 5 --- Conventional fusion

Implement and evaluate concatenation and fixed-weight fusion.
**Deliverable:** E3 and E4 results.

### Phase 6 --- Learned adaptive fusion

Implement feature-conditioned gate, verify weights, log gate behavior,
train and evaluate. **Deliverable:** E5 results.

### Phase 7 --- Quality-guided fusion

Define and validate quality estimator, add descriptors to gate, train,
and compare against E5. **Deliverable:** E6 results and quality
analysis.

### Phase 8 --- Robustness and ablation

Implement repeatable corruptions, evaluate severity levels, run
ablations, calibration, and compute measurements. **Deliverable:**
robustness and ablation tables.

### Phase 9 --- Optional second task

Verify scene labels, define classes, add head/loss, and evaluate
independently. If not feasible, document detection-only scope.
**Deliverable:** multi-task results or justified removal.

### Phase 10 --- Inference demo

Load checkpoint, accept paired inputs, preprocess, infer, draw boxes,
and display results. **Deliverable:** working paired-image demo.

### Phase 11 --- Final report

Freeze configurations, run final test, verify figures and references,
document limitations and hardware. **Deliverable:** reproducible code,
paper, presentation, and demo.

## 22. Inference demo

The first demo should accept one RGB image and its corresponding thermal
image. It should: 1. Validate both uploads. 2. Apply training-consistent
preprocessing. 3. Run both encoders. 4. Estimate modality quality. 5.
Calculate fusion weights. 6. Fuse features and run detection. 7. Convert
boxes to original-image coordinates. 8. Display boxes, class names, and
confidence. 9. Display quality descriptors and fusion weights for
research transparency. 10. Report latency and handle invalid inputs.

A simple Gradio interface can include two image uploads, a run button,
annotated output, detection list, quality estimates, fusion weights, and
latency. The inputs must correspond to the same scene/time. Do not claim
RGB-only inference performs fusion. Missing-modality fallback is
supported only if implemented and evaluated. Start with still images;
add video/live-camera support only after paired-image inference works.

## 23. Hardware and compute planning

A comfortable target for two-stream experimentation is an NVIDIA GPU
with roughly 12--16 GB VRAM or more, 32 GB system RAM, multi-core CPU,
and sufficient SSD capacity. An RTX 3060 12 GB can be a workable
starting point for smaller models.

The user's previously discussed laptop configuration was Ryzen 7 4800H,
16 GB DDR4, RTX 3050 Laptop GPU with 4 GB VRAM, and 512 GB SSD. If this
is still the active machine, it is constrained for two-stream detector
training. Start with a small model and lower resolution, use small
batches, mixed precision if stable, gradient accumulation where
appropriate, avoid loading all data into RAM, and consider a lab/cloud
GPU for larger runs. Record the actual hardware. Do not claim GPU
training without logs confirming it.

## 24. Risks and limitations

  -----------------------------------------------------------------------
  Risk                    Impact                  Mitigation
  ----------------------- ----------------------- -----------------------
  Incorrect pairing       Mismatched scene inputs Verify mapping and
                                                  every file

  Imperfect registration  Features may refer to   Inspect alignment and
                          different locations     document

  Data leakage            Inflated test           Sequence-aware split
                          performance             

  Thermal range loss      Information discarded   Preserve/document bit
                          by conversion           depth

  Quality score not       Gate may be misled      Validate under
  task-relevant                                   controlled corruption

  Novelty overlap         Contribution may be     Compare with prior
                          overstated              reliability-aware
                                                  methods

  Missing scene labels    Multi-task claim        Remove second task or
                          unsupported             audit labels

  Domain bias             Poor transfer to other  Separate external
                          sensors/scenes          evaluation

  Compute limits          Training infeasible     Compact model and
                                                  staged experiments

  Calibration confusion   Invalid reliability     Analyze confidence and
                          claims                  modality quality
                                                  separately

  Synthetic corruption    Limited real-world      State scope and
  mismatch                inference               limitations
  -----------------------------------------------------------------------

Other limitations: dependence on paired inputs, imperfect registration,
sensor-specific distributions, additional compute/latency, possible
dataset bias, and imperfect quality estimates. The method may help some
conditions but not others; report negative and mixed findings.

## 25. Review questions and defensible answers

**Why both cameras?** RGB provides color and texture; thermal provides
heat-related contrast. Their information is complementary.

**Why not thermal only?** Thermal may help in low light but can have low
thermal contrast and limited texture. RGB may still be informative.

**Why not simple concatenation?** Concatenation does not explicitly
represent changing modality usefulness. The project tests whether a
quality signal adds value.

**What is adaptive fusion?** The contribution of each modality is
calculated from the current input rather than fixed for every sample.

**What is the novelty?** Explicit quality descriptors are supplied to
the fusion gate, and their added value is tested against learned
adaptive fusion without those descriptors.

**How is quality calculated?** Explain the implemented estimator's exact
inputs, output, range, training target, and validation. Do not describe
a proposed estimator as implemented.

**How do you know quality is correct?** Test outputs under held-out
controlled degradation, inspect gate behavior, and compare detection
performance and modality ablations.

**Why FLIR?** It provides paired visible and thermal automotive data
with object annotations relevant to the detection task.

**What if RGB is degraded?** The gate is intended to reduce reliance on
a less informative RGB stream; RGB-only degradation experiments must
demonstrate whether it works.

**What if both are degraded?** The model may still fail if both streams
lose useful information. This is a limitation to measure.

**What is ECE?** A measure of predictive-confidence calibration across
confidence bins under a defined correctness/matching protocol.

**Does ECE prove fusion weights are reliable?** No. ECE concerns
detector confidence. Modality reliability needs separate quality and
corruption analysis.

**Why ablations?** They isolate whether the quality estimator and
adaptive gate actually contribute.

**Why multi-task?** Only if detection and scene-condition classification
are both implemented and evaluated. Otherwise describe it as
detection-only.

**Expected outcome?** A reproducible framework and evidence showing
whether explicit quality-guided fusion improves robustness. The
magnitude and even direction of gains are not known before experiments.

**Can it work with RGB alone?** Not as paired RGB--thermal fusion unless
a missing-modality pathway is implemented and evaluated.

**How prevent leakage?** Keep held-out sequences separate where possible
and do not tune on the test set.

## 26. Completion criteria

  -----------------------------------------------------------------------
  Component                           Evidence required
  ----------------------------------- -----------------------------------
  Dataset preparation                 Manifest, pairing report,
                                      annotation checks, split
                                      documentation

  Data loader                         Tests, visualizations, successful
                                      batches

  RGB baseline                        Logs, checkpoint, metrics

  Thermal baseline                    Logs, checkpoint, metrics

  Concatenation/fixed fusion          Code, config, checkpoint, metrics

  Adaptive fusion                     Gate implementation, weight logs,
                                      metrics

  Quality estimator                   Definition and
                                      controlled-degradation validation

  Quality-guided fusion               E6 implementation and E5 comparison

  Robustness                          Corruption config and per-severity
                                      results

  Calibration                         Defined correctness protocol and
                                      results

  Ablation                            Controlled component-removal
                                      results

  Multi-task                          Verified labels, trained head, task
                                      metrics

  Demo                                Actual predictions from trained
                                      checkpoint

  Reproducibility                     Configs, seeds, versions, commands
  -----------------------------------------------------------------------

A slide, equation, architecture diagram, or planned experiment is not
proof of implementation.

## 27. Final checklist

### Research

-   [ ] Title matches actual tasks.
-   [ ] Research question is explicit.
-   [ ] Literature comparison supports the contribution.
-   [ ] Proposed and completed work are separated.

### Data

-   [ ] FLIR release/version recorded.
-   [ ] Local counts regenerated.
-   [ ] Pair mappings verified.
-   [ ] Annotation integrity checked.
-   [ ] Thermal format and normalization documented.
-   [ ] Leakage checked.
-   [ ] License and citation recorded.

### Model

-   [ ] Encoders defined.
-   [ ] Feature compatibility tested.
-   [ ] Quality estimator fully specified.
-   [ ] Gate dimensions specified.
-   [ ] Detection head defined.
-   [ ] Optional task labels verified.
-   [ ] Losses fully defined.

### Experiments

-   [ ] RGB and thermal baselines.
-   [ ] Concatenation and fixed fusion.
-   [ ] Adaptive fusion and quality-guided fusion.
-   [ ] Fair evaluation protocol.
-   [ ] Controlled degradation.
-   [ ] E5 versus E6.
-   [ ] Ablations.
-   [ ] Calibration.
-   [ ] Runtime and model size.

### Deliverables

-   [ ] Clean repository and setup instructions.
-   [ ] Dataset manifest and integrity report.
-   [ ] Configurations, logs, checkpoints.
-   [ ] Evaluation tables and plots.
-   [ ] Working paired-image demo.
-   [ ] Final paper and verified references.
-   [ ] Presentation with no unsupported claims.

## 28. References and useful resources

Verify exact author lists, titles, publication venues, years, and DOI
metadata from original papers/publisher pages before final submission.

1.  Teledyne FLIR, **FLIR ADAS Dataset**.
    <https://oem.flir.com/en-gb/solutions/automotive/adas-dataset-form/>
2.  **FLIR ADAS v2 download portal.**
    <https://adas-dataset-v2.flirconservator.com/>
3.  X. Jia et al., **"LLVIP: A Visible-Infrared Paired Dataset for
    Low-Light Vision,"** ICCV Workshops, 2021. DOI:
    <https://doi.org/10.1109/ICCVW54120.2021.00389>
4.  S. Hwang et al., **"Multispectral Pedestrian Detection: Benchmark
    Dataset and Baseline,"** CVPR, 2015.
    <https://soonminhwang.github.io/rgbt-ped-detection/>
5.  J. Liu et al., TarDAL and M3FD resources.
    <https://github.com/JinyuanLiu-CV/TarDAL>
6.  W. El Ahmar et al., **"Enhanced Thermal-RGB Fusion for Robust Object
    Detection,"** CVPR Workshops, 2023.
    <https://openaccess.thecvf.com/content/CVPR2023W/PBVS/html/Ahmar_Enhanced_Thermal-RGB_Fusion_for_Robust_Object_Detection_CVPRW_2023_paper.html>
7.  **"Illumination-Guided RGBT Object Detection With Inter- and
    Intra-Modality Fusion,"** IEEE Transactions on Instrumentation and
    Measurement, 2023. DOI: <https://doi.org/10.1109/TIM.2023.3251414>
8.  Q. Wang et al., **"RGB-T Object Detection With Failure Scenarios,"**
    IEEE Journal of Selected Topics in Applied Earth Observations and
    Remote Sensing, 2025. DOI:
    <https://doi.org/10.1109/JSTARS.2024.3523408>
9.  CVC-14 background:
    <https://pmc.ncbi.nlm.nih.gov/articles/PMC10926344/>
10. PyTorch: <https://pytorch.org/docs/stable/index.html>
11. Torchvision: <https://pytorch.org/vision/stable/index.html>
12. COCO: <https://cocodataset.org/>
13. Gradio: <https://www.gradio.app/docs>

## 29. Glossary

  -----------------------------------------------------------------------
  Term                                Meaning
  ----------------------------------- -----------------------------------
  RGB                                 Red, green, blue visible-light
                                      image

  Thermal / infrared                  Image derived from infrared
                                      radiation

  Modality                            A type/source of input data

  Multimodal                          Using more than one modality

  Encoder/backbone                    Network that extracts features

  Feature map                         Learned tensor representation

  Feature fusion                      Combining representations from
                                      multiple inputs

  Adaptive fusion                     Input-dependent modality weighting

  Quality estimator                   Component estimating defined
                                      quality indicators or usefulness

  Fusion gate                         Network producing modality
                                      contribution weights

  Softmax                             Function producing normalized
                                      positive weights

  Object detection                    Predicting classes and bounding
                                      boxes

  IoU                                 Intersection over Union

  AP                                  Average Precision

  mAP                                 Mean Average Precision

  ECE                                 Expected Calibration Error

  Ablation                            Removing/changing a component to
                                      measure contribution

  Data leakage                        Evaluation information
                                      unintentionally influencing
                                      training/model selection

  Domain shift                        Difference between training and
                                      deployment distributions

  Robustness                          Performance under defined
                                      changes/degradation

  FPS                                 Frames or paired samples per
                                      second, as defined

  Checkpoint                          Saved model/training state
  -----------------------------------------------------------------------

------------------------------------------------------------------------

## Final project summary

This project studies **quality-guided adaptive feature fusion for paired
RGB--thermal object detection**. It begins with FLIR ADAS v2
verification and a leakage-aware paired data pipeline. It then
establishes RGB-only and thermal-only baselines, implements conventional
fusion, develops learned adaptive fusion, and adds an explicit quality
estimator. The method is evaluated through detection metrics, controlled
modality degradation, calibration analysis, computational measurements,
and ablation studies. A paired-image demo provides a practical
demonstration.

Scene-condition classification remains optional until dependable labels
are available. The central contribution is not the mere use of two
sensors or a gate; it is the experimentally demonstrated value, if any,
of explicit quality information compared with adaptive fusion that uses
features alone. Report only components that are implemented and results
that are measured.
