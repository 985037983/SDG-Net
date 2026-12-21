# SDG-Net

Official repository for **SDG-Net: Selective Decoupling Guidance Network for Steel Surface Defect Detection**.

SDG-Net combines selective feature fusion and structural guidance for steel surface defect detection. This repository provides the two core modules and dataset annotations organized by training, validation, and test splits.

## Core Modules

- **DSFM** (`Modules/DSFM.py`): Decoupled Selective Fusion Module, combining response-based channel partitioning, mean-centered modulation, and shallow–deep feature fusion.
- **MFSG** (`Modules/MFSG.py`): Multi-Frequency Structural Guidance, combining multiscale pooled context with edge-aware spatial guidance.

Both modules are implemented in PyTorch and can be integrated into a compatible detection framework. These standalone files do not constitute the complete training pipeline.

## Dataset Annotations

`Data/NEU/` and `Data/GC10/` contain annotations for NEU-DET and GC10-DET, respectively, organized into `train`, `val`, and `test` directories using an approximately **80% / 10% / 10%** split.

Annotations use YOLO format: `class_id x_center y_center width height`, with coordinates normalized by image dimensions. Please obtain the corresponding images from the original dataset providers and match them by filename.

## Dependencies

The standalone modules require Python and PyTorch.
