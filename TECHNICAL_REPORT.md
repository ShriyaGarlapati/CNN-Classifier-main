# Technical Report: CNN Classifier for CIFAR-10 Image Classification

**Course:** CSCI 8000 — Special Topics in Efficient Deep Learning
**Institution:** University of Georgia
**Author:** Shriya Garlapati

---

## 1. Executive Summary

This project implements a custom Convolutional Neural Network (CNN) using PyTorch to classify images from the CIFAR-10 dataset, targeting a minimum test accuracy of 75%. The project also benchmarks the custom CNN against a standard ResNet-20 architecture, analyzing computational costs (MACs, parameter counts) and inference speed. Feature map visualizations provide interpretability into the learned representations.

---

## 2. Problem Statement

Image classification is a fundamental task in computer vision. The objective is to:

1. Design a custom CNN architecture achieving **≥75% test accuracy** on CIFAR-10.
2. Visualize learned features from the first convolutional layer.
3. Benchmark against ResNet-20 in terms of accuracy, computational cost, and inference latency.
4. Ensure reproducibility through fixed random seeds.

---

## 3. Dataset: CIFAR-10

| Property | Value |
|---|---|
| Total images | 60,000 (50,000 train / 10,000 test) |
| Image dimensions | 32 x 32 x 3 (RGB) |
| Number of classes | 10 |
| Storage format | Python pickle batches |
| Total size on disk | ~177 MB |

**Classes:** Airplane, Automobile, Bird, Cat, Deer, Dog, Frog, Horse, Ship, Truck

The dataset is automatically downloaded via `torchvision.datasets.CIFAR10` and stored in `./data/cifar-10-batches-py/`.

---

## 4. Technology Stack

| Category | Technology |
|---|---|
| Deep Learning Framework | PyTorch |
| Vision Utilities | TorchVision |
| Computational Profiling | THOP |
| Image Processing | OpenCV (cv2), Pillow (PIL) |
| Numerical Computing | NumPy |
| Visualization | Matplotlib |
| Language | Python 3.11.9 |
| Hardware Acceleration | CUDA (with CPU fallback) |

---

## 5. Project Architecture

### 5.1 File Structure

```
CNN-Classifier-main/
├── CNNclassify.py          # Main script: training, testing, inference, benchmarking
├── resnet20_cifar.py       # ResNet-20 model definition for CIFAR-10
├── HORSE.png               # Sample test image
├── Report.pdf              # Course project report
├── README.md               # Project documentation
├── .gitignore
├── Model/
│   └── cnn_model.pth       # Trained model weights (~5 MB)
└── data/
    └── cifar-10-batches-py/ # CIFAR-10 dataset files
```

### 5.2 Execution Flow

```
                     ┌──────────────┐
                     │  CLI Entry   │
                     │  (argparse)  │
                     └──────┬───────┘
                            │
              ┌─────────────┼─────────────┐
              │             │             │
         train          test <img>     resnet20
              │             │             │
    ┌─────────▼──────┐  ┌──▼────────┐  ┌─▼──────────────┐
    │ Train CNN x3   │  │ Load model│  │ Load ResNet-20  │
    │ seeds (189,    │  │ Predict   │  │ pretrained      │
    │  173, 200)     │  │ Visualize │  │ weights         │
    │ Save model     │  │ feature   │  │ Evaluate on     │
    │ Plot accuracy  │  │ maps      │  │ test set        │
    └────────────────┘  └───────────┘  └─────────────────┘
```

---

## 6. Model Architectures

### 6.1 Custom CNN

The custom CNN follows a classic ConvNet design with two convolutional blocks followed by three fully connected layers.

**Architecture Diagram:**

```
Input (3 x 32 x 32)
  │
  ├─ Conv2d(3 → 32, kernel=5x5, stride=1)
  ├─ BatchNorm2d(32)
  ├─ ReLU
  ├─ MaxPool2d(2x2, stride=2)
  │     → Output: 32 x 14 x 14
  │
  ├─ Conv2d(32 → 64, kernel=3x3, stride=1)
  ├─ BatchNorm2d(64)
  ├─ ReLU
  ├─ MaxPool2d(2x2, stride=2)
  │     → Output: 64 x 6 x 6
  │
  ├─ Flatten → 2304 features
  │
  ├─ Linear(2304 → 512) + ReLU + Dropout(0.5)
  ├─ Linear(512 → 128) + ReLU
  ├─ Linear(128 → 10)
  │
  └─ Output: 10 class logits
```

**Key Design Decisions:**

| Feature | Choice | Rationale |
|---|---|---|
| Batch Normalization | After each Conv layer | Stabilizes training, enables higher learning rates |
| Dropout (0.5) | After first FC layer | Prevents overfitting in the high-parameter FC section |
| Max Pooling (2x2) | After each Conv block | Reduces spatial dimensions, adds translation invariance |
| ReLU Activation | Throughout | Avoids vanishing gradient, computationally efficient |
| No Softmax in forward() | Raw logits output | `CrossEntropyLoss` applies log-softmax internally |

### 6.2 ResNet-20 (Benchmark)

ResNet-20 is a residual network designed specifically for CIFAR-10 (32x32 images).

**Architecture:**

| Component | Configuration |
|---|---|
| Initial Conv | 3x3, 3 → 16 channels, padding=1 |
| Layer 1 | 3 BasicBlocks, 16 channels, 32x32 spatial |
| Layer 2 | 3 BasicBlocks, 32 channels, 16x16 spatial (stride=2) |
| Layer 3 | 3 BasicBlocks, 64 channels, 8x8 spatial (stride=2) |
| Pooling | Average Pool 8x8 → 1x1 |
| Classifier | Linear(64 → 10) |

**BasicBlock Structure:**
- Conv3x3 → BatchNorm → ReLU → Conv3x3 → BatchNorm → (+residual) → ReLU
- Skip connections enable gradient flow through deep networks

**Weight Initialization:**
- Kaiming normal for Conv2d layers (fan_out mode, ReLU nonlinearity)
- BatchNorm: weights initialized to 1, biases to 0

---

## 7. Data Preprocessing Pipeline

### 7.1 Training Augmentation

```python
transforms.Compose([
    transforms.RandomHorizontalFlip(),        # 50% chance horizontal flip
    transforms.RandomCrop(32, padding=4),     # Random crop with 4px padding
    transforms.ToTensor(),                    # Scale to [0, 1]
    transforms.Normalize((0.5, 0.5, 0.5),    # Normalize to [-1, 1]
                         (0.5, 0.5, 0.5))
])
```

**Purpose:** Data augmentation artificially increases the effective dataset size, reducing overfitting and improving generalization.

### 7.2 Test Preprocessing

```python
transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
])
```

No augmentation is applied during evaluation to ensure deterministic results.

### 7.3 ResNet-20 Normalization

ResNet-20 uses CIFAR-10-specific channel statistics:
- Mean: `(0.4914, 0.4822, 0.4465)`
- Std: `(0.2023, 0.1994, 0.2010)`

These are the per-channel mean and standard deviation computed across the entire CIFAR-10 training set.

---

## 8. Training Configuration

### 8.1 Hyperparameters

| Parameter | Value | Description |
|---|---|---|
| Epochs | 12 | Full passes over the training data |
| Batch Size | 128 | Samples per gradient update |
| Optimizer | SGD | Stochastic Gradient Descent |
| Learning Rate | 0.01 | Initial step size |
| Momentum | 0.9 | Accelerates convergence |
| Weight Decay | 5e-4 | L2 regularization |
| LR Scheduler | StepLR | Decay factor 0.1 every 10 epochs |
| Loss Function | CrossEntropyLoss | Multi-class classification loss |

### 8.2 Training Loop (per epoch)

1. Set model to `train()` mode (enables dropout, batch norm in training mode)
2. Iterate over mini-batches from DataLoader (batch_size=128, shuffle=True)
3. Forward pass: compute predictions
4. Compute CrossEntropyLoss
5. Backward pass: compute gradients via autograd
6. Optimizer step: update weights
7. Track per-epoch training accuracy
8. Evaluate on full test set
9. Step the learning rate scheduler

### 8.3 Reproducibility

Training is executed with three random seeds: **189, 173, 200**

```python
torch.manual_seed(seed)
np.random.seed(seed)
```

This ensures:
- Deterministic weight initialization
- Reproducible data shuffling order
- Ability to average results across runs for robustness analysis

---

## 9. Evaluation Methods

### 9.1 Test Set Accuracy

The primary metric is classification accuracy on the 10,000-image CIFAR-10 test set:

```
Accuracy = (Correct Predictions / Total Samples) x 100
```

Evaluation is performed with:
- `model.eval()` mode (disables dropout, uses running batch norm statistics)
- `torch.no_grad()` context (disables gradient computation for efficiency)

### 9.2 Single Image Inference

The `test_image()` function enables prediction on arbitrary images:

1. Load image via OpenCV
2. Resize to 32x32 pixels
3. Apply test transforms (normalize to [-1, 1])
4. Forward pass through the model
5. Output: predicted class ID (0-9)

### 9.3 Feature Map Visualization

After inference, the first convolutional layer's output is extracted and visualized:

- **32 feature maps** displayed in a 4x8 grid
- Grayscale colormap reveals edge detectors, texture filters, and color-sensitive features
- Saved as `CONV_rslt.png`

This provides interpretability into what low-level patterns the network has learned.

---

## 10. Computational Benchmarking

### 10.1 MACs and Parameter Counting

Using the THOP library, both models are profiled on a standard input of size `(1, 3, 32, 32)`:

```python
macs, params = profile(model, inputs=(input_tensor,))
```

| Metric | Description |
|---|---|
| MACs | Multiply-Accumulate Operations (computational cost) |
| Parameters | Total learnable weights (model size) |

### 10.2 Inference Speed Profiling

```python
def inferencespeed(model, input_tensor, num_iterations=1000, warmup_iterations=100):
```

**Methodology:**
1. **Warmup:** 100 forward passes to initialize GPU caches and JIT compilation
2. **Measurement:** 1000 timed forward passes
3. **Result:** Average inference time per image (in milliseconds)

This provides a realistic measure of deployment latency.

---

## 11. CLI Interface

```bash
python CNNclassify.py <command> [image_path]
```

| Command | Description | Example |
|---|---|---|
| `train` | Train CNN with 3 seeds, save model, plot accuracy | `python CNNclassify.py train` |
| `test <path>` | Predict class of input image, visualize feature maps | `python CNNclassify.py test HORSE.png` |
| `resnet20` | Evaluate pretrained ResNet-20 on CIFAR-10 test set | `python CNNclassify.py resnet20` |

---

## 12. Output Artifacts

| Artifact | Description |
|---|---|
| `Model/cnn_model.pth` | Trained CNN weights (~5 MB, PyTorch state_dict) |
| `accuracy_plot.png` | Train vs. test accuracy curves across 12 epochs |
| `CONV_rslt.png` | 4x8 grid of first conv layer feature maps |
| Console output | Per-epoch accuracy, final test accuracy, predicted class |

---

## 13. Summary of Design Choices

| Decision | Alternative Considered | Rationale for Choice |
|---|---|---|
| SGD with momentum | Adam optimizer | SGD generalizes better on CIFAR-10 with proper LR schedule |
| 12 epochs | More epochs | Sufficient for convergence with StepLR schedule |
| Batch size 128 | 64 or 256 | Balances training speed and gradient noise |
| Dropout 0.5 | Lower dropout or none | Strong regularization needed for FC layers with 2304 inputs |
| StepLR (gamma=0.1, step=10) | CosineAnnealing, ReduceOnPlateau | Simple and effective for short training runs |
| 5x5 kernel in Conv1 | 3x3 throughout | Larger receptive field in first layer captures more spatial context |

---

## 14. Potential Improvements

1. **More Epochs:** Extending training beyond 12 epochs with cosine annealing LR schedule
2. **Deeper Architecture:** Adding a third convolutional block for more hierarchical feature extraction
3. **Advanced Augmentation:** CutOut, MixUp, or AutoAugment for improved generalization
4. **Per-Class Metrics:** Confusion matrix, precision, recall, and F1-score per class
5. **Early Stopping:** Monitor validation loss to prevent overfitting automatically
6. **Configuration Files:** Externalize hyperparameters to YAML/JSON for easier experimentation
7. **Logging Framework:** Replace print statements with Python `logging` module
8. **Unit Tests:** Add test coverage for data loading, model architecture, and inference pipeline

---

## 15. Conclusion

This project demonstrates a complete deep learning pipeline — from data loading and augmentation through model design, training, evaluation, and interpretability. The custom CNN achieves the target accuracy on CIFAR-10 while maintaining a lightweight architecture suitable for analysis and comparison against the deeper ResNet-20 baseline. The inclusion of computational profiling and feature visualization adds practical value beyond raw classification performance.
