# Context-aware adaptive RGB–thermal fusion for multi-task scene understanding

Research paper draft for guide review. Benchmark measurements are pending.

## Abstract

We investigate whether explicit measures of scene quality help a two-stream detector choose between visible texture and thermal structure when illumination deteriorates. The proposed model learns spatial RGB and thermal weights across a feature pyramid and shares a shifted-window Transformer between detection and semantic segmentation. The evaluation design separates changes in architecture from changes in training images and class coverage. A local prototype demonstrates executable inference and the flow of supervision through both heads. The research hypothesis remains open pending matched runs and supervised evaluation of the FMB decoder.

## Method

For modality features (R_l,T_l) at level (l), a gate predicts a pair of weights that sum to one at each location. RGB queries thermal features and thermal queries RGB at the coarsest scale. Channel and spatial attention then modulate the streams. The gate uses image statistics and pooled feature statistics to weight their sum. A residual projection can mix the original two streams. P5 context from consecutive regular and shifted Swin windows feeds all active output levels, including the optional stride-four feature map. The detector predicts classes, box distances and centerness. The semantic decoder upsamples and combines the levels before predicting per-pixel classes.

The joint objective adds classification, box regression, centerness, masked semantic cross entropy and gate regularization. Audited weather and normalized visibility targets optionally add classification and regression terms. Ignored and padded pixels make no contribution to the semantic objective.

## Experimental design

The primary comparison trains E5 and E6 with matching data, initialization policy, attention, residual projection and training budget. E5 zeroes the quality channels. E6 uses measured descriptors. Fixed fusion and early, mid and late YOLO fusion locate the contribution of learning weights relative to the stage of fusion. RT-DETR provides a second detector family. Controlled RGB darkening and thermal degradation test whether each model remains accurate as a modality deteriorates. Changes in gate weight alone do not establish improved detection.

FLIR pairing uses the provided map with video-level separation. LLVIP tests transfer to low-light pedestrians. M3FD and KAIST use their supported class subsets. Supervised M3FD adaptation must be reported as a distinct condition. Segmentation evaluation aggregates a confusion matrix over all labelled pixels. Detection evaluation uses class-aware one-to-one matching.

## Results and limitations

V1 selected the fifteenth epoch of mixed training. Its paired FLIR test mAP50 was 8.42% on 226 frames. In a separate development experiment, applying thermal registration to the same weights on 338 validation frames reduced false positives from 424 to 196 and raised mAP50 from 49.86% to 66.65%. Mean AP over IoU 0.50–0.95 declined from 10.00% to 9.00%. The validation video contains only two classes. Three video-grouped folds are planned to estimate how this effect varies across scenes. [Results and protocol](results.md)

FMB contributes 1,220 development masks and 280 held-out masks paired to its own sensors. Reviewed weather and normalized visibility targets for the detection images remain outstanding. Box-corner polygons cannot answer whether the model recovers semantic boundaries. The held-out FLIR split contains one video, limiting claims about variation between test drives. A submission requires measured detection and segmentation scores, the corresponding parameter budgets and timing protocol, qualitative failures and a completed comparison against the survey.
