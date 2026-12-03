# FLIR ADAS v2 Dataset Documentation

## 1. Dataset Overview

This project uses the **Teledyne FLIR ADAS Dataset v2**, a multimodal RGB-thermal dataset designed for Advanced Driver Assistance Systems (ADAS), autonomous driving, object detection, and visible-thermal (RGBT) sensor-fusion research.

The official Teledyne FLIR specification reports:

- **26,442 fully annotated frames**
- **520,000 bounding-box annotations**
- **15 object categories**
- **9,233 RGB training/validation images**
- **9,711 thermal training/validation images**
- **7,498 total video frames**
- Video recorded at **24 Hz**
- **1:1 correspondence** between thermal and visible video frames
- Includes **16-bit pre-AGC thermal frames**

These are official dataset-wide statistics. Local file counts in this project may differ because this repository contains the downloaded dataset plus project-specific metadata and verification files.

## 2. Dataset Purpose

The dataset provides visible-spectrum and thermal imagery for research involving:

- Object detection
- Object classification
- Automotive perception
- Advanced Driver Assistance Systems (ADAS)
- Autonomous-vehicle perception
- RGB-thermal sensor fusion
- Low-light and adverse-condition perception
- Multimodal deep learning

For this project, it is used for **adaptive RGB-thermal fusion for multi-task scene understanding in adverse conditions**.

## 3. Dataset Modalities

### RGB / Visible Spectrum

RGB images provide color, texture, fine visual details, and scene context.

### Thermal / Infrared

Thermal images provide complementary infrared information and can improve object visibility in conditions where visible imagery is degraded, including low light and some adverse weather conditions.

The two modalities are complementary and are intended to be used together for RGBT research.

## 4. Official Dataset Statistics

| Property | Official value |
|---|---:|
| Fully annotated frames | 26,442 |
| Bounding-box annotations | 520,000 |
| Object categories | 15 |
| RGB training/validation images | 9,233 |
| Thermal training/validation images | 9,711 |
| Total video frames | 7,498 |
| Video frame rate | 24 Hz |
| Thermal/visible video correspondence | 1:1 |
| Frame annotation labels | Over 375,000 |
| Video annotation labels | Over 145,000 |

The official 26,442-frame count refers to the complete dataset described by Teledyne FLIR.

## 5. Object Categories

The dataset contains 15 categories:

1. Person
2. Bike
3. Car
4. Motorcycle
5. Bus
6. Train
7. Truck
8. Traffic Light
9. Fire Hydrant
10. Street Sign
11. Dog
12. Skateboard
13. Stroller
14. Scooter
15. Other Vehicle

## 6. Camera Specifications

### Thermal Camera

- **Camera:** Teledyne FLIR Tau 2
- **Resolution:** 640 × 512
- **Lens:** 13 mm
- **Aperture:** f/1.0
- **HFOV:** 45°
- **VFOV:** 37°

### RGB / Visible Camera

- **Camera:** Teledyne FLIR Blackfly S BFS-U3-51S5C
- **Sensor:** Sony IMX250
- **Lens:** Edmund Optics
- **HFOV:** 52.8°

## 7. File Formats

According to the official specification:

| Data | Format |
|---|---|
| Raw thermal | 14-bit TIFF, no AGC |
| Processed thermal | 8-bit JPEG, AGC applied |
| RGB | 8-bit JPEG |
| Object annotations | MS COCO JSON |
| Additional annotations | Conservator JSON |

### Thermal representation

The official specification describes raw thermal data as **14-bit TIFF without AGC** and also states that the dataset includes **16-bit pre-AGC frames**.

When loaded with Python/Pillow, a raw thermal TIFF may appear as:

```text
Mode: I;16
Bands: ('I',)
```

`I;16` is the image-library representation of the stored 16-bit container. It should not be interpreted as 16-bit native sensor precision; the official raw format is specified as 14-bit TIFF.

## 8. Dataset Directory Structure Used in This Project

The project keeps the downloaded dataset locally and excludes large files from Git.

```text
Adaptive-RGB-Thermal-Fusion-for-Multi-Task-Scene-Understanding-in-Adverse-Conditions/
│
├── images_rgb_train/
│   ├── data/
│   ├── coco.json
│   ├── index.json
│   └── annotation metadata
│
├── images_rgb_val/
│   ├── data/
│   ├── coco.json
│   ├── index.json
│   └── annotation metadata
│
├── images_thermal_train/
│   ├── data/
│   └── analyticsData/
│
├── images_thermal_val/
│   ├── data/
│   └── analyticsData/
│
├── video_rgb_test/
│   ├── data/
│   ├── coco.json
│   ├── index.json
│   ├── annotation_counts.tsv
│   └── annotation_counts.txt
│
├── video_thermal_test/
│   ├── data/
│   ├── analyticsData/
│   ├── coco.json
│   └── index.json
│
└── rgb_to_thermal_vid_map.json
```

The exact metadata files present can depend on the downloaded archive.

## 9. Dataset Organization Used in This Project

### Training

```text
images_rgb_train/
images_thermal_train/
```

### Validation

```text
images_rgb_val/
images_thermal_val/
```

### Video Evaluation

```text
video_rgb_test/
video_thermal_test/
```

This describes the organization used by this project. It should not be interpreted as claiming that these directory names constitute an independently defined official FLIR train/validation/test protocol.

## 10. RGB-Thermal Video Pairing

The project uses:

```text
rgb_to_thermal_vid_map.json
```

to establish RGB-to-thermal video-frame correspondence.

Example structure:

```json
{
    "RGB_filename.jpg": "thermal_filename.jpg"
}
```

The mapping file should be treated as the authoritative pairing mechanism.

RGB and thermal frames should **not** be paired simply by sorting filenames, assuming identical filenames, relying on directory order, or zipping two independent file lists.

## 11. Local RGB-Thermal Mapping Verification

The mapping was verified directly against the files available in the project.

```text
Total mappings : 3749
RGB exists     : 3749
Thermal exists : 3749
Both exist     : 3749
```

Therefore:

- **3,749 RGB filenames** from the mapping were found locally.
- **3,749 corresponding thermal files** were found locally.
- **3,749 RGB-thermal pairs** were successfully verified.

This is a **local mapping verification result**, not the official dataset-wide video-frame count.

The official specification reports **7,498 total video frames** with 1:1 thermal/visible correspondence. Thus, 3,749 RGB files + 3,749 thermal files represent 7,498 individual modality frames.

## 12. Example Verified RGB-Thermal Pair

One locally verified pair is:

```text
RGB:
video-BzZspxAweF8AnKhWK-frame-000745-SSCRtAHcFjphNPcz.jpg

Thermal:
video-4FRnNpmSmwktFJKjg-frame-000745-L6K5SC6fYjHNC8uff.jpg
```

The files were successfully found and opened.

### RGB frame

```text
Resolution : 1224 × 1024
Format     : JPEG
Mode       : RGB
```

### Thermal frame

```text
Resolution : 640 × 512
Format     : JPEG/TIFF depending on the selected dataset representation
```

The local verification also confirmed raw 16-bit thermal TIFF files as described in the next section.

## 13. Local Raw Thermal TIFF Verification

A raw thermal TIFF was inspected from:

```text
images_thermal_train/analyticsData/
```

Example:

```text
video-xEYBrQ5tarcDbiw9p-frame-007479-Dqtiro2povn7fwDPA.tiff
```

The locally inspected file reported:

```text
Size      : (640, 512)
Mode      : I;16
Format    : TIFF
Bands     : ('I',)
Extrema   : (7038, 8599)
```

This confirms that the local dataset contains high-bit-depth thermal TIFF data with a spatial resolution of 640 × 512.

## 14. Annotations

The dataset provides machine-readable object annotations.

### MS COCO

The project contains files such as:

```text
coco.json
```

which can contain:

- Images
- Categories
- Bounding boxes
- Annotation IDs
- Image IDs
- Category IDs
- Image dimensions

### Index Files

Files such as:

```text
index.json
```

provide dataset indexing and metadata information.

### Annotation Count Files

Some video directories contain:

```text
annotation_counts.tsv
annotation_counts.txt
```

These can be used to inspect annotation statistics without loading the complete annotation data.

## 15. Thermal Data Processing

Thermal data should not automatically be treated as ordinary RGB data.

Important considerations:

- Raw thermal TIFF data can contain substantially more information than an 8-bit visualization.
- AGC can change the displayed intensity distribution.
- Raw thermal values should be normalized consistently.
- RGB images normally have three channels.
- Thermal images normally have one channel.
- RGB and thermal images have different spatial resolutions.

For example:

```text
RGB:
1224 × 1024 × 3

Thermal:
640 × 512 × 1
```

Depending on the architecture, thermal data may be resized, normalized, converted to tensors, replicated to three channels, or processed by a dedicated thermal encoder.

## 16. RGB-Thermal Fusion Pipeline

A general fusion pipeline for this project can be represented as:

```text
RGB Image ───────► RGB Encoder ───────┐
                                      │
                                      ├──► Fusion Module ───► Task Heads
                                      │
Thermal Image ───► Thermal Encoder ───┘
```

Possible fusion strategies include:

- Early fusion
- Mid-level feature fusion
- Late fusion
- Cross-attention
- Channel attention
- Spatial attention
- Adaptive modality weighting
- Transformer-based fusion

The exact method should be specified in the model documentation once the architecture is finalized.

## 17. Multi-Task Scene Understanding

Depending on the implementation, the dataset can support tasks such as:

### Object Detection

Predict:

```text
class + bounding box
```

for objects in the scene.

### Classification

Predict an object category from the available 15 categories.

### RGB-Thermal Fusion

Combine visible and thermal information to improve perception.

### Adverse-Condition Perception

Evaluate whether thermal information improves perception when RGB information is degraded.

The exact multi-task objectives used by this project should be defined by the implemented model and training pipeline rather than assumed solely from the dataset.

## 18. Recommended Data Pipeline

```text
Dataset Files
     │
     ├── RGB image
     │
     └── Thermal image
             │
             ▼
     RGB-Thermal Pairing
     using mapping JSON
             │
             ▼
       File Validation
             │
             ▼
        Preprocessing
       ┌─────┴─────┐
       │           │
      RGB       Thermal
       │           │
       ▼           ▼
    Resize       Resize
    Normalize    Normalize
       │           │
       └─────┬─────┘
             ▼
        Model Input
             │
             ▼
       Feature Encoders
             │
             ▼
        Fusion Module
             │
             ▼
         Task Heads
             │
             ▼
        Predictions
```

## 19. Data Validation Before Training

Before training, verify:

### File existence

Every required RGB and thermal file should exist.

### Pairing

Every RGB frame should have its intended thermal counterpart.

### Image readability

Representative files should be opened successfully.

### Resolution

Expected RGB and thermal dimensions should be checked.

### Thermal bit depth

Raw thermal files should not accidentally be converted to 8-bit before intended preprocessing.

### Annotation integrity

Check that:

- Image IDs exist.
- Category IDs are valid.
- Bounding boxes refer to valid images.
- Bounding boxes have valid dimensions.
- Annotation JSON files can be parsed.

### Dataset split

Training and validation data should remain separated.

## 20. Git and Dataset Storage

The complete FLIR dataset is too large to store directly in the Git repository.

The dataset therefore remains local and large files are excluded using `.gitignore`.

The following should remain outside Git:

```text
images_rgb_train/
images_rgb_val/
images_thermal_train/
images_thermal_val/

video_rgb_test/data/
video_rgb_test/analyticsData/

video_thermal_test/data/
video_thermal_test/analyticsData/

video_rgb_test/coco.json
video_rgb_test/index.json

video_thermal_test/coco.json
video_thermal_test/index.json

*.zip
*.zip.*
```

Small reproducibility files can remain tracked:

```text
dataset.md
rgb_to_thermal_vid_map.json
```

The mapping file is kept because it defines the RGB-to-thermal video correspondence used by the project.

## 21. Recommended Repository Contents

### Keep in Git

```text
dataset.md
rgb_to_thermal_vid_map.json
```

along with source code, configuration files, README files, and other lightweight project documentation.

### Keep locally but exclude from Git

```text
images_rgb_train/
images_rgb_val/
images_thermal_train/
images_thermal_val/

video_rgb_test/data/
video_rgb_test/analyticsData/

video_thermal_test/data/
video_thermal_test/analyticsData/

video_rgb_test/coco.json
video_rgb_test/index.json

video_thermal_test/coco.json
video_thermal_test/index.json
```

This keeps the repository lightweight while preserving the local dataset required for experimentation.

## 22. Reproducibility Notes

For reproducibility, record:

- Dataset version: **FLIR ADAS Dataset v2**
- Dataset source
- Downloaded archive/version information
- Dataset directory structure
- RGB-to-thermal mapping file
- Preprocessing method
- Image resizing dimensions
- RGB normalization
- Thermal normalization
- Data split
- Model architecture
- Fusion strategy
- Training configuration
- Random seed
- Evaluation metrics

Original dataset files should not be modified unless the modification is explicitly part of the preprocessing pipeline.

## 23. Limitations and Important Notes

### Official counts vs. local files

Official statistics describe the complete released dataset. Local verification describes the files currently present in this project.

### Different resolutions

RGB and thermal cameras have different resolutions and fields of view. A fusion system must account for this difference.

### Pairing

RGB and thermal frames should be paired using the mapping information rather than filename order.

### Raw thermal preprocessing

Thermal intensity values should not automatically be normalized exactly like RGB pixels. The thermal representation and AGC status should be considered.

### Licensing

The dataset must be used according to the license and terms included with the downloaded FLIR ADAS dataset. Consult the included `LICENSE` file before redistribution.

## 24. Summary

The Teledyne FLIR ADAS Dataset v2 provides paired visible and thermal data for automotive perception research.

Official dataset statistics:

```text
26,442 fully annotated frames
520,000 bounding-box annotations
15 object categories
9,233 RGB training/validation images
9,711 thermal training/validation images
7,498 video frames
24 Hz video
1:1 RGB-thermal video correspondence
```

Project-specific verification:

```text
3,749 RGB-to-thermal mappings
3,749 RGB files found
3,749 thermal files found
3,749 valid RGB-thermal pairs
```

The project uses the RGB and thermal image sets for development/validation and the paired video data for video evaluation. RGB-thermal correspondence is established using `rgb_to_thermal_vid_map.json`.

The dataset is suitable for implementing and evaluating RGB-thermal fusion methods for multi-task scene understanding, provided that pairing, preprocessing, annotations, and data splits are handled correctly.

## 25. Official Source

Teledyne FLIR — FLIR ADAS Dataset:

https://oem.flir.com/solutions/automotive/adas-dataset-form/
