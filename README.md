# MambaShip

**MambaShip: Cross-Spatial and Cross-Temporal State Space Interaction with Poly Kernel Inception for Infrared Ship Detection**

Pu Yu and Yuheng Li*

## Overview

MambaShip is an end-to-end infrared ship detection framework that employs state space models (SSMs) for both spatial and cross-scale feature enhancement. The framework introduces three key modules:

- **CSIM** (Cross-Spatial Interaction Module): Combines cross spatial attention with 2D Selective Scan (SS2D) for long-range spatial reasoning at linear cost.
- **CTIM** (Cross-Temporal Interaction Module): Treats multi-scale features as a temporal sequence and applies Bidirectional Temporal State Space (BTSS) scanning for cross-scale interaction.
- **PKINet-augmented Encoder Neck**: Integrates Poly Kernel Inception modules with Context Anchor Attention (CAA) and Coordinate Attention (CoorATT) for multi-granularity feature capture.

## Architecture

<p align="center">
  <img src="figures/architecture.jpg" width="100%">
</p>

## Results on E-Sea Dataset

| Method | mAP50 | mAP50-95 | FPS |
|--------|-------|----------|-----|
| RT-DETR-L | 88.7 | 60.5 | 108 |
| YOLOv13 | 89.8 | 61.6 | 118 |
| **MambaShip (Ours)** | **92.3** | **64.8** | **82** |

## Installation

```bash
pip install -r requirements.txt
```

## Dataset

Download the E-Sea Infrared Ship Detection Dataset from [Raytron Technology](https://openai.raytrontek.com/apply/E_Sea_shipping.html/) and organize as:

```
datasets/
└── esea/
    ├── images/
    │   ├── train/
    │   ├── val/
    │   └── test/
    └── labels/
        ├── train/
        ├── val/
        └── test/
```

## Training

```bash
python train.py --cfg configs/mambaship.yaml --data datasets/esea/data.yaml --epochs 300 --batch-size 128 --img-size 640
```

## Inference

```bash
python detect.py --weights runs/train/best.pt --source path/to/images --img-size 640
```

## Citation

```bibtex
@article{yu2026mambaship,
  title={MambaShip: Cross-Spatial and Cross-Temporal State Space Interaction with Poly Kernel Inception for Infrared Ship Detection},
  author={Yu, Pu and Li, Yuheng},
  year={2026}
}
```

## Acknowledgements

This project builds upon [Ultralytics](https://github.com/ultralytics/ultralytics) and [RT-DETR](https://github.com/lyuwenyu/RT-DETR).
