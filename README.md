# CILP Assessment – Multi-Modal Fusion Learning

A comprehensive deep learning project exploring **RGB–LiDAR fusion architectures** for multi-modal classification tasks using **intermediate** and **late fusion** strategies.

---

## Project Overview

This project implements and compares multiple fusion architectures for combining RGB images and LiDAR depth data to classify objects (**cubes vs. spheres**). The work includes:

- **Dataset Management**: RGB–LiDAR paired data loading and preprocessing
- **Fusion Architectures**: Intermediate and Late fusion with multiple fusion operators (concat, add, Hadamard product)
- **Contrastive Learning**: Cross-modal representation learning using temperature-scaled contrastive loss
- **Cross-Modal Projection**: RGB-to-LiDAR space projection for knowledge transfer
- **Experiment Tracking**: Weights & Biases integration for comprehensive logging

---

## Installation

### Prerequisites

- Python **3.10+**
- **CUDA 11.8+** (for GPU support)
- `pip` package

### Setup

Clone the repository:

```bash
git clone <https://github.com/biraripc/Multimodal-Fusion-Classification>
```

Install dependencies:

```bash
pip install -r requirements.txt
```

---

## Requirements

Core dependencies include:

### Deep Learning & Computer Vision

- `torch>=2.0.0` – PyTorch framework
- `torchvision>=0.15.0` – Computer vision utilities
- `numpy>=1.24.0` – Numerical computing

### Data Processing

- `Pillow>=9.0.0` – Image processing
- `scipy>=1.10.0` – Scientific computing

### Experiment Tracking

- `wandb>=0.15.0` – Weights & Biases integration

### Development & Visualization

- `matplotlib>=3.7.0` – Visualization
- `tqdm>=4.65.0` – Progress bars
- `fiftyone>=1.10.0` – Dataset visualization and management

Refer to `requirements.txt` for pinned versions.

---


## Key Features

### Dataset Utilities (`src/datasets.py`)

- `AssessmentDataset`: Loads paired RGB–LiDAR data with angle information
- Train/validation data loaders with configurable batch sizes
- **XYZA conversion**: Converts LiDAR depth maps to 3D coordinates using spherical transforms

```python
from src.datasets import AssessmentDataset, getassessmentdataloaders10pct

# Load 10% subset for fast iteration
train_data, train_loader, val_data, val_loader = getassessmentdataloaders10pct(
    rootdir='path/to/data',
    device=torch.device('cuda'),
    imgtransforms=transforms,
    batchsize=32,
    valfrac=0.2
)
```

---

### Model Architectures (`src/models.py`)

**Fusion Classifiers**
- `IntermediateFusionClassifier`
- `LateFusionClassifier`

**Core Components**
- Strided encoders for efficient multi-scale processing
- Configurable fusion operators
- Cross-modal projection networks

---

### Training Utilities (`src/training.py`)

- Temperature-scaled contrastive loss
- Modular training loops with checkpoint management
- Integrated Weights & Biases logging

---

### Reproducibility (`src/reproducibility.py`)

- Random seed control (Python, NumPy, PyTorch, CUDA)
- Deterministic training configuration
- Environment and system information logging

---

## Experiment Tracking

All experiments are logged using **Weights & Biases**.

Initialize tracking with your API key:

```python
import wandb

wandb.login()
wandb.init(project='cilp-extended-assessment', config=config)
```

Monitor training curves, compare fusion strategies, and download model checkpoints directly from the W&B dashboard.

### My WANDB Tracking 

[Weights & Biases Project – CILP Extended Assessment](https://wandb.ai/pranav-birari-university-of-potsdam/clip-extended-assessment)

---

## License
This project is licensed under the Apache License, Version 2.0.

