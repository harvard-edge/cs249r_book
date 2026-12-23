# Milestone 04: The CNN Revolution (1998)

## Historical Context

After backpropagation revived neural networks (1986), researchers still struggled with image recognition. MLPs treated pixels independently, requiring millions of parameters and ignoring spatial structure.

Then in 1998, **Yann LeCun's LeNet-5** revolutionized computer vision with **Convolutional Neural Networks (CNNs)**. By using:
- **Shared weights** (convolution) → parameter count set by filter size, not image size
- **Local connectivity** → preserves spatial structure
- **Pooling** → translation invariance

LeNet achieved 99%+ accuracy on handwritten digits, launching the deep learning revolution that led to ImageNet (2012), object detection, and modern computer vision.

## What You're Building

CNNs that exploit spatial structure in images:
1. **TinyDigits** - Prove convolution works on 8×8 digits
2. **CIFAR-10** - Scale to natural color images (32×32)

## Required Modules

**Run after Module 09** (Convolutions: Conv2d + Pooling)

<table width="100%">
  <thead>
<tr>
<th width="25%"><b>Module</b></th>
<th width="25%">Component</th>
<th width="50%">What It Provides</th>
</tr>
</thead>
<tbody>
<tr><td><b>Module 01</b></td><td>Tensor</td><td>YOUR data structure</td></tr>
<tr><td><b>Module 02</b></td><td>Activations</td><td>YOUR ReLU activation</td></tr>
<tr><td><b>Module 03</b></td><td>Layers</td><td>YOUR Linear layers</td></tr>
<tr><td><b>Module 04</b></td><td>Losses</td><td>YOUR CrossEntropyLoss</td></tr>
<tr><td><b>Module 05</b></td><td>DataLoader</td><td>YOUR data batching</td></tr>
<tr><td><b>Module 06</b></td><td>Autograd</td><td>YOUR automatic differentiation</td></tr>
<tr><td><b>Module 07</b></td><td>Optimizers</td><td>YOUR SGD/Adam optimizers</td></tr>
<tr><td><b>Module 09</b></td><td>Convolutions</td><td>YOUR Conv2d + MaxPool2d</td></tr>
</tbody>
</table>

## Milestone Structure

This milestone has **two parts** that progressively showcase your TinyTorch modules:

### Part 1: TinyDigits (works offline, default)

**Script:** `01_lecun_tinydigits.py`

**Purpose:** Compare a CNN with the Milestone 03 MLP on the same digits

- **Dataset:** TinyDigits (8x8 handwritten digits, ships with repo)
- **Architecture:** Conv(1->8, 3×3) -> ReLU -> MaxPool(2) -> Linear(72->10), 810 parameters
- **Comparison:** at a matched training budget the Milestone 03 MLP (2,410 parameters) is as accurate or slightly better, about 90% at 100 epochs for both; the CNN's gain on 8×8 images is parameter count, and it trains about 87× slower per epoch because Module 09's convolution runs in Python loops
- **Key Learning:** "Convolution preserves spatial structure!"

**Why This Comparison Matters:**
- Same dataset, different architecture
- Similar accuracy with 3× fewer parameters, from sharing weights across positions

### Part 2: CIFAR-10 (optional scale-up, requires download)

**Script:** `02_lecun_cifar10.py`

**Purpose:** Scale to natural color images + showcase YOUR DataLoader!

- **Dataset:** CIFAR-10 (60K images, 32x32 RGB, 10 classes)
- **Architecture:** Deeper CNN with BatchNorm + data augmentation
- **Expected:** 37% in one recorded `--quick-test` run (chance is 10%)
- **Key Learning:** "YOUR DataLoader + CNN scale to realistic vision!"

**What Part 2 Showcases:**
- **YOUR DataLoader (Module 05)** batches 50,000 images efficiently
- **YOUR Dataset abstraction** handles real image data
- Shuffling prevents memorization, improves generalization
- First-run prompts for download (~170 MB) with space check

**Historical Note:** CIFAR-10 (2009) became the benchmark for evaluating CNN architectures before ImageNet.

## Expected Results

<table width="100%">
  <thead>
<tr>
<th width="18%"><b>Script</b></th>
<th width="12%">Dataset</th>
<th width="12%">Image Size</th>
<th width="15%">Architecture</th>
<th width="12%">Accuracy</th>
<th width="15%">Training Time</th>
<th width="18%">vs MLP</th>
</tr>
</thead>
<tbody>
<tr><td><b>01 (TinyDigits)</b></td><td>1K train</td><td>8×8 gray</td><td>Simple CNN</td><td>86-87% (50 epochs)</td><td>~2 min</td><td>3× fewer parameters, not higher accuracy</td></tr>
<tr><td><b>02 (CIFAR-10)</b></td><td>50K train</td><td>32×32 RGB</td><td>Deeper CNN</td><td>37% (one <code>--quick-test</code> run, 1K training images)</td><td>about 1.5 hours</td><td>MLPs struggle here</td></tr>
</tbody>
</table>

## How the Milestone Is Graded

**Part 1** first checks YOUR `CrossEntropyLoss` on one batch against a NumPy computation and exits 1 if they disagree: training can still converge while every printed loss is wrong, because the gradient comes from Module 06's backward. After training, it exits 0 only when all of these hold, and exits 1 otherwise:

- Test accuracy is at least 75%.
- YOUR `Conv2d` received a non-zero filter gradient during training.
- The filters moved at least 25% (relative norm) from their random start.

Accuracy alone is not enough here. With the filter gradients zeroed, the Linear head still reaches about 81% on random filters. A correct run moves the filters about 76%.

**Part 2** exits 0 only when every conv and linear weight moved from its initial value and test accuracy is at least 25% (20% with `--quick-test`; chance is 10%). These floors are not yet calibrated on the full dataset. `--test-only` is a smoke check: one forward pass on synthetic data, no training, and no milestone result.

## Key Learning: Why Convolution Dominates Vision

CNNs exploit three key principles:

### 1. Local Connectivity
**MLP:** Every pixel connects to every neuron (millions of parameters)
**CNN:** Only local regions connect (shared filters, so parameters do not grow with image size)

### 2. Translation Invariance
**MLP:** "Cat in top-left" ≠ "Cat in bottom-right" (different weights!)
**CNN:** Same filter detects features anywhere (shared weights)

### 3. Hierarchical Features
**Layer 1:** Edge detectors (vertical, horizontal, diagonal)
**Layer 2:** Texture patterns (combinations of edges)
**Layer 3:** Object parts (wheels, faces, legs)
**Output:** Full objects (cars, cats, planes)

This is why CNNs remained state-of-the-art for vision until Vision Transformers (2020)!

## Running the Milestone

```bash
# Default milestone path from the TinyTorch project root
tito milestone run 04

# Or run the default script directly
cd milestones/04_1998_cnn
python 01_lecun_tinydigits.py

# Optional scale-up to natural images
python 02_lecun_cifar10.py
```

## Further Reading

- **LeNet-5 Paper**: LeCun et al. (1998). "Gradient-based learning applied to document recognition"
- **CIFAR-10**: Krizhevsky (2009). "Learning Multiple Layers of Features from Tiny Images"
- **ImageNet Moment**: Krizhevsky et al. (2012). "ImageNet Classification with Deep CNNs" (AlexNet)
- **Modern Survey**: [A guide to convolution arithmetic](https://arxiv.org/abs/1603.07285)

## Achievement Unlocked

After completing this milestone, you'll understand:
- Why convolution works better than dense layers for images
- How local connectivity + weight sharing reduce parameters
- What CNNs learn at each layer (edges → textures → parts → objects)
- Why spatial operations dominated vision until transformers

**You've recreated the architecture that launched modern computer vision!**

---

**Note for Next Milestone:** CNNs excel at vision, but what about sequences (text, audio, time series)? Milestone 05 introduces **Transformers** - the architecture that unified vision AND language!
