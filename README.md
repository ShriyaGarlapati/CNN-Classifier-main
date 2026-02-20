# CNN Classifier for CIFAR-10

A PyTorch-based image classification pipeline featuring a custom CNN, ResNet-20 benchmarking, computational cost analysis, and feature map visualization.

Developed as part of **CSCI 8000: Special Topics in Efficient Deep Learning** at the University of Georgia.

---

## Overview

This project implements a custom Convolutional Neural Network (CNN) to classify images from the [CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html) dataset (10 classes, 32x32 RGB images). The pipeline includes:

- Training a custom CNN with data augmentation and batch normalization
- Evaluating against a pretrained ResNet-20 baseline
- Visualizing first-layer convolutional feature maps
- Profiling computational cost (MACs, parameters) and inference speed

## Model Architecture

### Custom CNN

```
Input (3x32x32)
  -> Conv2d(3->32, 5x5) -> BatchNorm -> ReLU -> MaxPool(2x2)    [32x14x14]
  -> Conv2d(32->64, 3x3) -> BatchNorm -> ReLU -> MaxPool(2x2)   [64x6x6]
  -> Flatten (2304)
  -> FC(2304->512) -> ReLU -> Dropout(0.5)
  -> FC(512->128) -> ReLU
  -> FC(128->10)
```

### ResNet-20 (Benchmark)

Standard ResNet-20 for CIFAR-10 with 3 residual layers (16/32/64 channels), skip connections, and average pooling.

## Project Structure

```
CNN-Classifier-main/
├── CNNclassify.py          # Training, testing, inference, and benchmarking
├── resnet20_cifar.py       # ResNet-20 model definition
├── HORSE.png               # Sample test image
├── Report.pdf              # Detailed project report
├── TECHNICAL_REPORT.md     # Technical documentation
├── Model/
│   └── cnn_model.pth       # Trained model weights
└── data/
    └── cifar-10-batches-py/ # CIFAR-10 dataset (auto-downloaded)
```

## Prerequisites

- Python 3.11.9 (recommended)
- CUDA-capable GPU (optional, falls back to CPU)

### macOS Users — Fix for `_lzma` Module Error

```bash
brew install xz

# If the error persists after installing xz:
pyenv uninstall 3.11.9
export LDFLAGS="-L/opt/homebrew/opt/xz/lib"
export CPPFLAGS="-I/opt/homebrew/opt/xz/include"
pyenv install 3.11.9
```

## Installation

```bash
git clone https://github.com/ShriyaGarlapati/CNN-Classifier.git
cd CNN-Classifier-main

pip install torch torchvision opencv-python matplotlib thop numpy sympy networkx jinja2 filelock fsspec
```

## Usage

```bash
python CNNclassify.py <command> [image_path]
```

### Train the CNN

Trains the custom CNN on CIFAR-10 with three random seeds (189, 173, 200) for reproducibility. Saves the model and plots training vs. test accuracy.

```bash
python CNNclassify.py train
```

**Output:**
- Trained model saved to `./Model/cnn_model.pth`
- Accuracy plot displayed (train vs. test across 12 epochs)

### Test on a Single Image

Loads the trained model, predicts the class of an input image, and visualizes the first convolutional layer's feature maps.

```bash
python CNNclassify.py test HORSE.png
```

**Output:**
- Predicted class printed to console
- Feature map visualization saved to `CONV_rslt.png`

### Evaluate ResNet-20

Loads a pretrained ResNet-20 model and evaluates it on the CIFAR-10 test set.

```bash
python CNNclassify.py resnet20
```

## Training Configuration

| Parameter | Value |
|---|---|
| Epochs | 12 |
| Batch Size | 128 |
| Optimizer | SGD (lr=0.01, momentum=0.9, weight_decay=5e-4) |
| LR Schedule | StepLR (step=10, gamma=0.1) |
| Loss Function | CrossEntropyLoss |
| Data Augmentation | RandomHorizontalFlip, RandomCrop(32, padding=4) |
| Normalization | Mean=(0.5, 0.5, 0.5), Std=(0.5, 0.5, 0.5) |

## CIFAR-10 Classes

| ID | Class |
|---|---|
| 0 | Airplane |
| 1 | Automobile |
| 2 | Bird |
| 3 | Cat |
| 4 | Deer |
| 5 | Dog |
| 6 | Frog |
| 7 | Horse |
| 8 | Ship |
| 9 | Truck |

## Key Features

- **Batch Normalization** after convolutional layers for training stability
- **Dropout (0.5)** in the fully connected section to prevent overfitting
- **Data Augmentation** (random flips and crops) to improve generalization
- **Multi-seed Training** (3 seeds) for reproducibility and robustness analysis
- **Feature Map Visualization** of the first convolutional layer
- **Computational Profiling** using THOP (MACs and parameter counts)
- **Inference Speed Benchmarking** with warmup iterations for accurate timing

## Technologies

- [PyTorch](https://pytorch.org/) — Deep learning framework
- [TorchVision](https://pytorch.org/vision/) — Datasets and transforms
- [THOP](https://github.com/Lyken17/pytorch-OpCounter) — FLOPs/MACs profiler
- [OpenCV](https://opencv.org/) — Image I/O and resizing
- [Matplotlib](https://matplotlib.org/) — Plotting and visualization
- [NumPy](https://numpy.org/) — Numerical computing

## License

This project was developed for academic purposes as part of coursework at the University of Georgia.
