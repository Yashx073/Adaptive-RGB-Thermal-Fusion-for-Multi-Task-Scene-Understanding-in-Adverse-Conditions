# Dissertation working draft

## 1. Introduction

The project studies perception when RGB and thermal cameras observe the same road scene. Low illumination can suppress RGB texture, while thermal compression can obscure object boundaries. Reliability can vary across objects in a single frame. A global fixed weight cannot express that spatial variation.

## 2. Literature review

The project survey records work on multispectral detection, tracking and feature selection, including TFDet and the Removal then Selection approach. Their tasks, datasets and protocols inform the comparison design. Only matched detection and segmentation protocols can establish a performance difference for this project. The working bibliography and extraction notes are in the [literature review workbook](<MTech_RGB_Thermal_Literature_Review_Filled(1).xlsx>).

## 3. Problem statement

Given a paired visible and thermal observation, predict object classes, boxes and a semantic class for each labelled pixel. Determine whether explicit image-quality information improves prediction over a feature-only adaptive gate when both models have the same training budget.

## 4. Proposed methodology

Use video-grouped splits and one validation criterion per experiment. Apply paired geometric transformations and preserve each sensor's intensity encoding. Compare single modalities, fixed fusion and learned fusion. Use synthetic degradation to vary one sensor at a time and use separate real benchmarks to assess transfer.

## 5. Dataset description

The FLIR mapping yields 3,749 pairs across eight source videos. Six videos train the fusion model, one selects the checkpoint and one supplies the held-out evaluation. External pedestrian benchmarks restrict evaluation to the person class. M3FD contributes only mapped classes for its detection evaluation. Its local VOC XML files supply object boxes. Audited pixel masks and weather/visibility annotations must be obtained for the corresponding supervised experiments.

## 6. Model architecture

The proposed model computes quality descriptors from image and feature statistics, exchanges features across modalities and learns a two-way gate at each pyramid level. The shared Transformer distributes coarse context to both task heads. The ablation that removes quality descriptors preserves the gate's input width and attention settings. The [architecture](architecture.md) describes the layers and output conventions.

## 7. Experimental results

Local trials verified training and loading a joint model using generated label fixtures and demonstrating detection on a held-out FLIR frame using a small checkpoint. These checks establish that the software delivers the expected outputs. Quantitative research results are pending. The [results record](results.md) specifies the metrics and outstanding evidence.

## 8. Discussion

A thermal weight increase under darkening can reflect model response without yielding a correct detection. Interpret gate maps alongside detection errors, confidence and Grad-CAM. A single held-out video limits generalization across routes. Native unimodal training data, external class coverage and pixel annotation coverage can change performance independently of fusion.

## 9. Conclusion

The implementation supports a controlled test of quality-guided RGB–thermal fusion. A conclusion about improved nighttime perception requires trained checkpoints, held-out measurements and uncertainty across evaluation conditions.

## 10. Future scope

The immediate research dependency is independently audited pixel and scene labels. After the primary study, deployment-oriented work could evaluate quantization, TensorRT and end-to-end sensor latency on a specified edge device. These extensions lie beyond the current experimental claims.
