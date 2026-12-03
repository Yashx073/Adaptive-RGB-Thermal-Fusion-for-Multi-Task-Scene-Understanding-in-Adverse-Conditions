# AGENTS.md — Unified project plan (README.md + docs/RGB_Thermal_Fusion_Project_Complete_Guide.md reconciled)

This file is the single source of truth for implementation. It reconciles minor structural and experiment-numbering differences between README.md and docs/RGB_Thermal_Fusion_Project_Complete_Guide.md. When they conflict, this file wins.

## 1. Dataset strategy (unified)

- Primary dataset: FLIR ADAS v2. Pairing is established only via rgb_to_thermal_vid_map.json (root of repo). Never pair by sorting filenames or assuming directory order. Splits are sequence-aware (adjacent frames of the same video do not leak across train/val/test).
- External benchmarks — separate evaluation only, never merged into FLIR training:
  - LLVIP (E8): low-light pedestrian generalization; explicit class mapping required.
  - M3FD (E9): multi-class RGB–IR generalization; explicit overlapping class mapping required.
  - KAIST and CVC-14: literature references only. Excluded from implementation.
- Report external results separately; never present metrics from different datasets as directly comparable without documenting preprocessing and class-mapping differences.
- Dataset files, archives, weights, and outputs stay out of Git (see .gitignore).

## 2. Unified experiment IDs

| ID | Method | Purpose |
|----|--------|---------|
| E1 | RGB-only detector | Visible baseline |
| E2 | Thermal-only detector | Thermal baseline |
| E3 | RGB + thermal feature concatenation | Simple fusion baseline |
| E4 | Fixed-weight fusion | Weighted-fusion baseline |
| E5 | Feature-only adaptive fusion | Gate uses features only |
| E6 | Quality-guided adaptive fusion | Gate uses features + quality descriptors (core novelty vs E5) |
| E7 | Controlled RGB/thermal degradation, calibration (ECE), ablations | Robustness |
| E8 | External eval on LLVIP | Low-light pedestrian generalization |
| E9 | External eval on M3FD | Multi-class RGB–IR generalization |
| E10 | Sequential paired video inference (scripts/evaluate_video.py) | Video-level robustness and latency |

Optional scene-condition head only if audited labels are verified later; otherwise detection-only. E5 versus E6 is the key comparison isolating the value of explicit quality information.

## 3. Repository structure (modular)

src/data/flir_dataset.py        # FLIR ADAS v2 loader (used now)
src/data/llvip_dataset.py       # placeholder interface (LLVIP, E8)
src/data/m3fd_dataset.py        # placeholder interface (M3FD, E9)
configs/dataset.yaml            # configurable paths; same scripts locally and on Kaggle
scripts/evaluate_video.py       # E10 paired-video inference
scripts/train.py, scripts/evaluate.py, scripts/run_ablation.py, ...
tests/                          # pytest tests
outputs/                        # checkpoints, logs, predictions, figures (git-ignored)

configs/dataset.yaml must support both local runs (RTX 3050, 4 GB VRAM) and Kaggle GPU T4 x2 (inputs under /kaggle/input/...) by changing paths only — no script changes between environments.

## 4. Hardware targets

- Local: RTX 3050 Laptop GPU, 4 GB VRAM, Ryzen 7 4800H, 16 GB RAM — small model, lower resolution, small batches, mixed precision if stable, gradient accumulation, no full-data-in-RAM.
- Kaggle: GPU T4 x2, /kaggle/input/... dataset mounts.
- Record actual hardware/software versions; do not claim GPU training without logs confirming it.

## 5. Current phase

Phase 0 & Phase 1 on FLIR ADAS v2 first (see roadmap in docs/RGB_Thermal_Fusion_Project_Complete_Guide.md section 21). External datasets, quality estimator, and condition head come later. Do not start E5+ before Phase 1 deliverables (manifest + integrity report) exist.

## 6. Ground rules

- Implement incrementally; a diagram entry is not proof of implementation.
- Verify every pair: both files exist, openable, dimensions/channels sane, annotations parse, class IDs valid, positive box size, no duplicates, split membership clean.
- Preserve 16-bit thermal TIFF values; document any conversion.
- Use rgb_to_thermal_vid_map.json as the authoritative pairing source.
- Train/val/test separate; tune on validation only.
- Keep implementation status honest: mark planned vs implemented.
