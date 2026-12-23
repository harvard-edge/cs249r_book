#!/usr/bin/env python3
"""
CIFAR-10 CNN (Modern) - Convolutional Revolution
===============================================

📚 HISTORICAL CONTEXT:
Convolutional Neural Networks revolutionized computer vision by exploiting spatial
structure in images. Unlike MLPs that flatten images (losing spatial relationships),
CNNs preserve spatial hierarchies through local connectivity and weight sharing,
enabling recognition of complex patterns in natural images.

🎯 WHAT YOU'RE BUILDING:
Using YOUR Tiny🔥Torch implementations, you'll build a CNN that learns to classify
CIFAR-10 natural images - proving YOUR spatial modules can extract hierarchical
features from real-world photographs!

✅ REQUIRED MODULES (Run after Module 09):
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  Module 01 (Tensor)        : YOUR data structure with autodiff
  Module 02 (Activations)   : YOUR ReLU for feature extraction
  Module 03 (Layers)        : YOUR Linear layers for classification
  Module 04 (Losses)        : YOUR CrossEntropy loss
  Module 05 (DataLoader)    : YOUR Dataset/DataLoader for batching!  <-- SHOWCASED HERE
  Module 06 (Autograd)      : YOUR gradient computation
  Module 07 (Optimizers)    : YOUR Adam optimizer
  Module 08 (Training)      : YOUR training loops
  Module 09 (Convolutions)  : YOUR Conv2d, MaxPool2d, Flatten
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

🏗️ ARCHITECTURE (Modern Pattern with BatchNorm):
    ┌─────────────┐  ┌─────────────┐  ┌─────────────┐  ┌─────────────┐  ┌─────────────┐  ┌─────────────┐  ┌─────────────┐  ┌─────────────┐  ┌─────────────┐
    │ Input Image │  │   Conv2d    │  │ BatchNorm2d │  │   MaxPool   │  │   Conv2d    │  │ BatchNorm2d │  │   MaxPool   │  │   Linear    │  │   Linear    │
    │ 32×32×3 RGB │─▶│    3→32     │─▶│  Normalize  │─▶│     2×2     │─▶│    32→64    │─▶│  Normalize  │─▶│     2×2     │─▶│  2304→256   │─▶│   256→10    │
    │   Pixels    │  │   YOUR M9   │  │   YOUR M9   │  │   YOUR M9   │  │   YOUR M9   │  │   YOUR M9   │  │   YOUR M9   │  │   YOUR M3   │  │   YOUR M3   │
    └─────────────┘  └─────────────┘  └─────────────┘  └─────────────┘  └─────────────┘  └─────────────┘  └─────────────┘  └─────────────┘  └─────────────┘
                      Edge Detection   Stabilize Train     Downsample      Shape Detect.   Stabilize Train    Downsample      Hidden Layer    Classification
                           ↓                                                                                                                       ↓
                    Low-level features                                   High-level features                                                 10 Class Probs

    🆕 DATA AUGMENTATION (Training only):
    RandomHorizontalFlip (50%) + RandomCrop with padding - prevents overfitting!

🔍 CIFAR-10 DATASET - REAL NATURAL IMAGES:

CIFAR-10 contains 60,000 32×32 color images in 10 classes:

    Sample Images:                    Feature Hierarchy YOUR CNN Learns:

    ┌──────────┐                     Layer 1 (Conv 3→32):
    │ ✈️ Plane │                     • Edge detectors
    │[Sky blue │                     • Color gradients
    │[White    │                     • Simple textures
    │[Wings    │
    └──────────┘                     Layer 2 (Conv 32→64):
                                      • Object parts
    ┌──────────┐                     • Complex patterns
    │ 🚗 Car    │                     • Spatial relationships
    │[Red body]│
    │[Wheels]  │                     Output Layer:
    │[Windows] │                     • Complete objects
    └──────────┘                     • Class probabilities

    Classes: plane, car, bird, cat, deer, dog, frog, horse, ship, truck

    Why CNNs Excel at Natural Images:
    • LOCAL CONNECTIVITY: Pixels near each other are related
    • WEIGHT SHARING: Same filter detects patterns everywhere
    • HIERARCHICAL LEARNING: Edges → Shapes → Objects
    • TRANSLATION INVARIANCE: Detects cat anywhere in image

📊 EXPECTED PERFORMANCE:
- Dataset: 50,000 training images, 10,000 test images
- Training time: about 1.5 hours with --quick-test, several hours by default (laptop CPU)
- Accuracy: 37% in one recorded --quick-test run (chance is 10%). Full training has not
  been measured. The default demo run (3 epochs of at most 100 batches) is
  graded against a much lower floor: see MIN_TEST_ACCURACY below.
- Parameters: ~612K (97% in the fully connected layers)
- 🆕 BatchNorm: Stabilizes training, faster convergence
- 🆕 Augmentation: Reduces overfitting, better generalization
"""

import sys
import os
import numpy as np
rng = np.random.default_rng(7)
import argparse
import time

# Add project root to path
# The package and milestone utilities live in separate parent directories.
milestones_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(milestones_root))
sys.path.append(milestones_root)

# Import TinyTorch components YOU BUILT!
from tinytorch.core.tensor import Tensor              # Module 01: YOU built this!
from tinytorch.core.layers import Linear             # Module 03: YOU built this!
from tinytorch.core.activations import ReLU         # Module 02: YOU built this!
from tinytorch.core.spatial import Conv2d, MaxPool2d, BatchNorm2d  # Module 09: YOU built this!
from tinytorch.core.losses import CrossEntropyLoss    # Module 04: YOU built this!
from tinytorch.core.optimizers import Adam            # Module 07: YOUR optimizer!
from tinytorch.core.dataloader import DataLoader, Dataset  # Module 05: YOU built this!
from tinytorch.core.dataloader import RandomHorizontalFlip, RandomCrop, Compose  # Module 05: Data Augmentation!

# Import dataset manager
from data_manager import DatasetManager

# =============================================================================
# 🎯 YOUR TINYTORCH MODULES IN ACTION
# =============================================================================
#
# This milestone showcases the modules YOU built. Here's what powers this CNN:
#
# ┌─────────────────────┬────────────────────────────────┬─────────────────────────────┐
# │ What You Built      │ How It's Used Here             │ Systems Impact              │
# ├─────────────────────┼────────────────────────────────┼─────────────────────────────┤
# │ Module 01: Tensor   │ Every computation flows        │ Automatic gradient tracking │
# │                     │ through YOUR Tensor            │ enables backpropagation     │
# │                     │                                │                             │
# │ Module 02: ReLU     │ After each conv/linear layer   │ Non-linearity lets CNN      │
# │                     │ for feature activation         │ learn complex patterns      │
# │                     │                                │                             │
# │ Module 03: Linear   │ Classification head            │ Maps 2304 spatial features  │
# │                     │ (2304→256→10)                  │ to 10 class probabilities   │
# │                     │                                │                             │
# │ Module 05: DataLoader│ Batches 50,000 images into    │ Memory: 0.4MB/batch vs      │
# │ ★ SHOWCASED HERE ★  │ digestible chunks + shuffle    │ 614MB loading all at once   │
# │                     │                                │                             │
# │ Module 06: Autograd │ .backward() computes all       │ Chain rule through conv,    │
# │                     │ gradients automatically        │ pool, linear layers         │
# │                     │                                │                             │
# │ Module 07: Adam     │ Updates 600K+ parameters       │ Adaptive learning rates     │
# │                     │ with momentum and scaling      │ per parameter               │
# │                     │                                │                             │
# │ Module 09: Conv2d   │ Extracts spatial features      │ Local connectivity +        │
# │            MaxPool2d│ with 3×3 kernels, reduces      │ weight sharing = 100×       │
# │            BatchNorm│ dimensions, stabilizes train   │ fewer params than MLP       │
# └─────────────────────┴────────────────────────────────┴─────────────────────────────┘
#
# =============================================================================

# =============================================================================
# 🆕 WHAT'S NEW SINCE MODULE 08 (Training)
# =============================================================================
#
# You've built training loops before. This milestone adds significant new capabilities:
#
# ┌──────────────────┬─────────────────────┬────────────────────────────┐
# │ Module 08        │ This Milestone      │ Why It Matters             │
# ├──────────────────┼─────────────────────┼────────────────────────────┤
# │ Linear layers    │ + Conv2d layers     │ Spatial structure preserved│
# │ Simple batching  │ + DataLoader class  │ Shuffling + memory control │
# │ Grayscale 28×28  │ + Color 32×32×3     │ Real images are complex!   │
# │ No augmentation  │ + Flip & Crop       │ Prevents overfitting       │
# │ No normalization │ + BatchNorm2d       │ Stabilizes deep training   │
# │ ~50K params      │ + ~600K params      │ More capacity for patterns │
# └──────────────────┴─────────────────────┴────────────────────────────┘
#
# This is the progression from "ML basics" to "ML systems engineering"!
#
# =============================================================================


# =============================================================================
# 🎓 ZONE 1: STUDENT LEGO BRICKS (CIFAR-10 CNN Architecture)
# =============================================================================
# CNNs revolutionized vision by exploiting spatial structure. YOUR Conv2d uses
# local connectivity + weight sharing to detect patterns with 100x fewer params.

def flatten(x):
    """Flatten spatial features for dense layers - YOUR implementation!

    Uses Tensor.reshape, not Tensor(x.data.reshape(...)). Reading .data and
    re-wrapping it builds a brand new leaf tensor, which cuts everything before
    this point out of the graph: the forward pass looks identical, but no
    gradient ever reaches conv1, bn1, conv2 or bn2 and those layers never learn.
    """
    batch_size = x.data.shape[0]
    return x.reshape(batch_size, -1)


class CIFARCNN:
    """
    Convolutional Neural Network for CIFAR-10 using YOUR Tiny🔥Torch!

    This architecture demonstrates how spatial feature extraction enables
    recognition of complex patterns in natural images.

    Architecture: Conv → BatchNorm → ReLU → Pool (modern pattern)
    This is more stable and trains faster than without BatchNorm!
    """

    def __init__(self):
        print("🧠 Building CIFAR-10 CNN with YOUR Tiny🔥Torch modules...")

        # Convolutional feature extractors - YOUR spatial modules!
        self.conv1 = Conv2d(in_channels=3, out_channels=32, kernel_size=(3, 3))   # Module 09!
        self.bn1 = BatchNorm2d(32)  # Module 09: YOUR BatchNorm! Stabilizes training
        self.conv2 = Conv2d(in_channels=32, out_channels=64, kernel_size=(3, 3))  # Module 09!
        self.bn2 = BatchNorm2d(64)  # Module 09: YOUR BatchNorm!
        self.pool = MaxPool2d(kernel_size=2, stride=2)  # Module 09: YOUR pooling!

        # Activation functions
        self.relu = ReLU()  # Module 02: YOUR activation!

        # Dense classification head
        # After conv1(32→30)→pool(15)→conv2(13)→pool(6): 64*6*6 = 2304 features
        self.fc1 = Linear(64 * 6 * 6, 256)  # Module 03: YOUR Linear!
        self.fc2 = Linear(256, 10)          # Module 03: YOUR Linear!

        # Training mode flag
        self._training = True

        # Calculate total parameters (including BatchNorm gamma/beta)
        conv1_params = 3 * 3 * 3 * 32 + 32     # 3×3 kernels, 3→32 channels
        bn1_params = 32 * 2                    # gamma + beta
        conv2_params = 3 * 3 * 32 * 64 + 64    # 3×3 kernels, 32→64 channels
        bn2_params = 64 * 2                    # gamma + beta
        fc1_params = 64 * 6 * 6 * 256 + 256    # Flattened→256
        fc2_params = 256 * 10 + 10             # 256→10 classes
        self.total_params = conv1_params + bn1_params + conv2_params + bn2_params + fc1_params + fc2_params

        print(f"   Conv1: 3→32 channels + BatchNorm (YOUR modules!)")
        print(f"   Conv2: 32→64 channels + BatchNorm (YOUR modules!)")
        print(f"   Dense: 2304→256→10 (YOUR Linear classification)")
        print(f"   Total parameters: {self.total_params:,}")

    def train(self):
        """Set model to training mode."""
        self._training = True
        self.bn1.train()
        self.bn2.train()
        return self

    def eval(self):
        """Set model to evaluation mode."""
        self._training = False
        self.bn1.eval()
        self.bn2.eval()
        return self

    def forward(self, x):
        """Forward pass through YOUR CNN architecture."""
        # First conv block: Conv → BatchNorm → ReLU → Pool (modern pattern)
        x = self.conv1(x)           # Module 09: YOUR Conv2d!
        x = self.bn1(x)             # Module 09: YOUR BatchNorm! Normalizes activations
        x = self.relu(x)            # Module 02: YOUR ReLU!
        x = self.pool(x)            # Module 09: YOUR MaxPool2d!

        # Second conv block: Same modern pattern
        x = self.conv2(x)           # Module 09: YOUR Conv2d!
        x = self.bn2(x)             # Module 09: YOUR BatchNorm!
        x = self.relu(x)            # Module 02: YOUR ReLU!
        x = self.pool(x)            # Module 09: YOUR MaxPool2d!

        # Flatten and classify
        x = flatten(x)              # Module 09: YOUR spatial→dense bridge!
        x = self.fc1(x)             # Module 03: YOUR Linear!
        x = self.relu(x)            # Module 02: YOUR ReLU!
        x = self.fc2(x)             # Module 03: YOUR classification!

        return x

    def __call__(self, x):
        """Enable model(x) syntax."""
        return self.forward(x)

    def parameters(self):
        """Get all trainable parameters from YOUR layers."""
        return [
            self.conv1.weight, self.conv1.bias,
            self.bn1.gamma, self.bn1.beta,
            self.conv2.weight, self.conv2.bias,
            self.bn2.gamma, self.bn2.beta,
            self.fc1.weight, self.fc1.bias,
            self.fc2.weight, self.fc2.bias
        ]


# =============================================================================
# 📊 ZONE 2: MILESTONE HARNESS & DATASET PIPELINE
# =============================================================================
# The Dataset abstraction YOU built defines a contract: __len__() and __getitem__().
# This simple interface lets YOUR DataLoader handle any data source uniformly.

class CIFARDataset(Dataset):
    """Custom CIFAR-10 Dataset using YOUR Dataset interface from Module 05!

    Now with data augmentation support using YOUR transforms from Module 05!
    """

    def __init__(self, data, labels, transform=None):
        """Initialize with data, labels, and optional transforms."""
        self.data = data
        self.labels = labels
        self.transform = transform  # Module 05: YOUR augmentation transforms!

    def __getitem__(self, idx):
        """Get a single sample - YOUR Dataset interface!"""
        img = self.data[idx]

        # Apply augmentation if provided (training only!)
        if self.transform is not None:
            img = self.transform(img)
            # Convert back to numpy if it became a Tensor
            if isinstance(img, Tensor):
                img = img.data

        return Tensor(img), Tensor([self.labels[idx]])

    def __len__(self):
        """Return dataset size - YOUR Dataset interface!"""
        return len(self.data)

    def get_num_classes(self):
        """Return number of classes."""
        return 10


# Training augmentation using YOUR transforms from Module 05!
train_transforms = Compose([
    RandomHorizontalFlip(p=0.5),   # 50% chance to flip - cars/animals look similar flipped!
    RandomCrop(32, padding=4),      # Random crop with 4px padding - simulates translation
])

# =============================================================================
# VISUALIZATIONS - Teaching Aids for Understanding
# =============================================================================
# These ASCII diagrams make the invisible visible - showing how YOUR DataLoader
# batches data and how YOUR CNN extracts hierarchical features from images.

def visualize_dataloader(train_size, test_size, batch_size):
    """Show how YOUR DataLoader processes data - making the invisible visible!"""
    batches_per_epoch = (train_size + batch_size - 1) // batch_size
    last_batch_size = train_size % batch_size
    if last_batch_size == 0:
        last_batch_size = batch_size

    print("\n" + "=" * 70)
    print("📦 YOUR DataLoader in Action (Module 05)")
    print("=" * 70)
    print()
    print("  Dataset Configuration:")
    print("  +" + "-" * 20 + "+" + "-" * 44 + "+")
    print(f"  | {'Training Images':<18} | {train_size:<42} |")
    print(f"  | {'Test Images':<18} | {test_size:<42} |")
    print(f"  | {'Batch Size':<18} | {batch_size:<42} |")
    print(f"  | {'Batches/Epoch':<18} | {batches_per_epoch:<42} |")
    print(f"  | {'Shuffle':<18} | {'Enabled (training only)':<42} |")
    print("  +" + "-" * 20 + "+" + "-" * 44 + "+")
    print()
    print("  How YOUR DataLoader Processes Data:")
    print()
    print(f"  Raw Dataset ({train_size:,} images):")
    print("  +-----------------------------------------------+")
    print("  | img_0 | img_1 | img_2 | ... | img_49999       |")
    print("  +-----------------------------------------------+")
    print("              |")
    print("              v YOUR DataLoader shuffles indices")
    print("              |")
    print("  Shuffled Order: [23451, 8923, 45021, 102, ...]")
    print("              |")
    print("              v YOUR DataLoader creates batches")
    print("              |")
    print(f"  +--------------+  +--------------+       +--------------+")
    print(f"  | Batch 1      |  | Batch 2      |  ...  | Batch {batches_per_epoch:<5} |")
    print(f"  | {batch_size} images   |  | {batch_size} images   |       | {last_batch_size:<2} images   |")
    print(f"  | shuffled!    |  | shuffled!    |       | (remainder)  |")
    print(f"  +--------------+  +--------------+       +--------------+")
    print("              |")
    print("              v Fed to YOUR CNN one batch at a time")
    print("              |")
    print(f"  Compute: Process {batch_size} images at a time; the dataset stays in memory.")
    print()
    print("  Why This Matters:")
    mem_all = train_size * 32 * 32 * 3 * 4 / 1_000_000
    mem_batch = batch_size * 32 * 32 * 3 * 4 / 1_000_000
    print(f"    * Resident float32 dataset: {mem_all:.1f} MB ({train_size:,} images)")
    print(f"    * Additional float32 batch: {mem_batch:.2f} MB ({batch_size} images)")
    print(f"    * Shuffling: Prevents model from memorizing order")
    print("=" * 70)


def visualize_cifar_cnn():
    """Show how CNNs process natural images."""
    print("\n" + "="*70)
    print("🖼️  VISUALIZING CNN FEATURE EXTRACTION:")
    print("="*70)

    print("""
    How YOUR CNN Sees Images:           Feature Maps at Each Layer:

    Original Image (32×32×3):           After Conv1 (30×30×32):
    ┌────────────────┐                 ┌─┬─┬─┬─┬─┬─┬─┬─┬─┐
    │ [Cat in grass] │                 │Edge detectors...│ 32 filters
    │ Complex scene  │ → Conv+ReLU →   │Texture maps...  │ detect
    │ Many patterns  │                 │Color gradients. │ features
    └────────────────┘                 └─┴─┴─┴─┴─┴─┴─┴─┴─┘

    After Pool1 (15×15×32):            After Conv2 (13×13×64):
    ┌─────────┐                        ┌─┬─┬─┬─┬─┬─┬─┬─┬─┐
    │Reduced  │                        │Cat ears...      │ 64 filters
    │spatial  │ → Conv+ReLU →          │Cat eyes...      │ combine
    │dimension│                        │Grass texture... │ features
    └─────────┘                        └─┴─┴─┴─┴─┴─┴─┴─┴─┘

    After Pool2 + Flatten:             Classification:
    [6×6×64 = 2304 features] → Dense → [plane|car|bird|CAT|...]
                                              Highest probability

    Key CNN Advantages YOUR Implementation Provides:
    ✓ SPATIAL HIERARCHY: Low → High level features
    ✓ PARAMETER SHARING: 3×3 kernel used everywhere
    ✓ TRANSLATION INVARIANCE: Detects patterns anywhere
    ✓ AUTOMATIC FEATURE LEARNING: No manual engineering!
    """)
    print("="*70)

# =============================================================================
# TRAINING LOOP - Your Modules Working Together
# =============================================================================
# Watch YOUR complete ML system in action: DataLoader batches images, CNN extracts
# features, Autograd computes gradients, Adam updates 600K+ parameters each step.

def train_cifar_cnn(model, train_loader, epochs=3, learning_rate=0.001):
    """Train CNN using YOUR complete training system with DataLoader!"""
    print("\n🚀 Training CIFAR-10 CNN with YOUR Tiny🔥Torch!")
    print(f"   Dataset: {len(train_loader.dataset)} color images")
    print(f"   Batch size: {train_loader.batch_size}")
    print(f"   YOUR DataLoader (Module 05) handles batching!")
    print(f"   YOUR BatchNorm (Module 09) uses batch statistics!")
    print(f"   YOUR Adam optimizer (Module 07)!")
    print("   Demo limit: at most 100 training batches per epoch.")

    # Set model to training mode - BatchNorm uses batch statistics
    model.train()

    # YOUR optimizer
    optimizer = Adam(model.parameters(), lr=learning_rate)
    criterion = CrossEntropyLoss()  # Module 04

    for epoch in range(epochs):
        print(f"\n   Epoch {epoch+1}/{epochs}:")
        epoch_loss = 0
        correct = 0
        total = 0

        # Use YOUR DataLoader to iterate through batches!
        for batch_idx, (batch_data, batch_labels) in enumerate(train_loader):
            if batch_idx >= 100:  # Demo mode - limit batches
                break

            # Forward pass with YOUR CNN
            outputs = model(batch_data)  # YOUR spatial features!

            # YOUR loss from Module 04. It has to be this and not a NumPy
            # calculation: a number computed outside the graph and re-wrapped in a
            # fresh Tensor has no history, so backward() would reach nothing and
            # the model would never learn while still printing a loss.
            targets = Tensor(np.asarray(batch_labels.data, dtype=np.int64).flatten())
            loss = criterion(outputs, targets)
            loss_value = float(loss.data)

            # Backward pass with YOUR autograd
            optimizer.zero_grad()  # Module 07!
            loss.backward()        # Module 06: YOUR autodiff!
            optimizer.step()       # Module 07!

            outputs_np = np.asarray(outputs.data)

            # Track accuracy
            predictions = np.argmax(outputs_np, axis=1)
            correct += np.sum(predictions == batch_labels.data.flatten())
            total += len(batch_labels.data)

            epoch_loss += loss_value * batch_data.shape[0]

            # Progress
            if (batch_idx + 1) % 20 == 0:
                acc = 100 * correct / total
                print(f"   Batch {batch_idx+1}: "
                      f"Loss = {loss_value:.4f}, Accuracy = {acc:.1f}%")

        # Epoch summary
        epoch_acc = 100 * correct / total
        avg_loss = epoch_loss / total
        print(f"   → Epoch Complete: Loss = {avg_loss:.4f}, "
              f"Accuracy = {epoch_acc:.1f}% (YOUR CNN + DataLoader!)")

    return model

# =============================================================================
# TESTING - Evaluating Your CNN on Unseen Images
# =============================================================================
# True test of generalization: YOUR CNN must classify images it never saw during
# training. BatchNorm switches to running statistics, no augmentation applied.

def test_cifar_cnn(model, test_loader, class_names):
    """Test YOUR CNN on CIFAR-10 test set using DataLoader."""
    print("\n🧪 Testing YOUR CNN on Natural Images with YOUR DataLoader...")

    # Set model to evaluation mode - BatchNorm uses running statistics
    model.eval()
    print("   ℹ️  Model in eval mode: BatchNorm uses running statistics")

    correct = 0
    total = 0
    class_correct = np.zeros(10)
    class_total = np.zeros(10)

    # Test using YOUR DataLoader
    for batch_idx, (batch_data, batch_labels) in enumerate(test_loader):
        if batch_idx >= 20:  # Demo mode - limit batches
            break

        outputs = model(batch_data)

        outputs_np = np.asarray(outputs.data)
        predictions = np.argmax(outputs_np, axis=1)
        batch_y = batch_labels.data.flatten()
        correct += np.sum(predictions == batch_y)
        total += len(batch_y)

        # Per-class accuracy
        for j in range(len(batch_y)):
            label = int(batch_y[j])
            class_total[label] += 1
            if predictions[j] == label:
                class_correct[label] += 1

    # Results
    accuracy = 100 * correct / total
    print(f"\n   📊 Overall Test Accuracy: {accuracy:.2f}%")
    print(f"   Evaluated {total} examples (demo limit: 20 batches).")

    # Per-class performance
    print("\n   Per-Class Performance (YOUR CNN's understanding):")
    print("   " + "─"*50)
    print("   │ Class      │ Accuracy │ Visual               │")
    print("   ├────────────┼──────────┼──────────────────────┤")

    for i, class_name in enumerate(class_names):
        if class_total[i] > 0:
            class_acc = 100 * class_correct[i] / class_total[i]
            bar_length = int(class_acc / 5)
            bar = "█" * bar_length + "░" * (20 - bar_length)
            print(f"   │ {class_name:10} │  {class_acc:5.1f}%  │ {bar} │")

    print("   " + "─"*50)

    if accuracy >= 65:
        print("\n   🎉 EXCELLENT! YOUR CNN mastered natural image recognition!")
    elif accuracy >= 50:
        print("\n   ✅ Good progress! YOUR CNN is learning visual features!")
    elif accuracy >= MIN_TEST_ACCURACY:
        print("\n   🔄 YOUR CNN is learning, above chance (demo mode trains briefly)")
    else:
        print("\n   ⚠️  Close to chance (10%): see the pass check below")

    return accuracy

# =============================================================================
# SYSTEMS ANALYSIS - Understanding the Engineering Trade-offs
# =============================================================================
# ML systems is about understanding trade-offs: parameters vs. computation,
# memory vs. speed, accuracy vs. efficiency. YOUR CNN embodies these choices.

def analyze_cnn_systems(model, batch_size=32):
    """Analyze YOUR CNN from an ML systems perspective."""
    print("\n🔬 SYSTEMS ANALYSIS of YOUR CNN Implementation:")

    print(f"\n   Model Architecture:")
    print(f"   • Convolutional layers: 2 (3→32→64 channels)")
    print(f"   • Pooling layers: 2 (2×2 max pooling)")
    print(f"   • Dense layers: 2 (2304→256→10)")
    print(f"   • Total parameters: {model.total_params:,}")

    print(f"\n   Computational Complexity:")
    print(f"   • Conv1: 32×30×30×(3×3×3) = 777,600 MACs")
    print(f"   • Conv2: 64×13×13×(3×3×32) = 3,115,008 MACs")
    print(f"   • Dense: 2,304×256 + 256×10 = 592,384 MACs")
    print(f"   • Total: ~4.5M multiply-accumulates per image (~9M FLOPs)")

    # Count specific float32 buffers; this is not an allocator measurement.
    params_mem = sum(p.data.nbytes for p in model.parameters()) / 1000
    batch_mem = batch_size * 32 * 32 * 3 * 4 / 1000
    feature_mem = batch_size * 32 * 30 * 30 * 4 / 1000
    print("\n   MEMORY ESTIMATES (KB, float32):")
    print(f"   Parameters: {params_mem:.1f}")
    print(f"   Input batch: {batch_mem:.1f}")
    print(f"   One conv1 output: {feature_mem:.1f}")
    print("   These are individual buffers, not peak training memory.")
    print("   Training also keeps gradients, optimizer state, and saved activations.")
    print("   Activation storage grows with batch size; parameter storage does not.")

    print(f"\n   🏛️ CNN Evolution:")
    print(f"   • 1989: LeCun's CNN for handwritten digits")
    print(f"   • 2012: AlexNet revolutionizes ImageNet")
    print(f"   • 2015: ResNet enables 100+ layer networks")
    print(f"   • YOUR CNN: Core principles that power them all!")

    print(f"\n   💡 Why CNNs Dominate Vision:")
    print(f"   • Spatial hierarchy matches visual cortex")
    print(f"   • Parameter sharing: 3×3 kernel vs 32×32 dense")
    print(f"   • Translation invariance from weight sharing")
    print(f"   • YOUR implementation demonstrates all of these!")

# =============================================================================
# MAIN - Orchestrating Your Complete ML System
# =============================================================================
# The main function ties everything together: data loading, model creation,
# training, testing, and analysis. This is YOUR end-to-end ML pipeline.

# Exit codes (also listed in --help):
#   0  training run passed the gate below (or the --test-only smoke check ran;
#      that mode trains nothing and reports no milestone result)
#   1  training ran but did not pass the gate: a weight did not move, or test
#      accuracy stayed below the floor
#   2  CIFAR-10 is not available locally and was not downloaded. Every mode
#      except --test-only trains on real CIFAR-10 images, including
#      --quick-test, which subsets the data only after the ~170 MB download.
EXIT_GATE_FAILED = 1
EXIT_DATASET_UNAVAILABLE = 2

# ---------------------------------------------------------------------------
# Pass gate. 2026-09-29: this part used to print "SUCCESS" and exit 0 at any
# accuracy; the 65%/50% thresholds in test_cifar_cnn only changed the message.
#
# NOT YET CALIBRATED ON THE FULL DATASET (2026-09-29). The floors are set from
# first principles, not from measured runs:
#   * Chance on CIFAR-10 is 10% (ten balanced classes). A network whose conv
#     or backward pass is broken sits at 10-15%.
#   * The default run is a demo, not full training: 3
#     epochs capped at 100 batches of 32, so 300 Adam steps over 9,600
#     images, scored on the first 2,000 test images. That budget sits far
#     from the 70%+ a fully trained LeNet reaches, so the floor has to sit
#     far below it too.
#   * 25% is 2.5x chance: clearly above a model that has not learned, while
#     leaving wide room for a correct model on a short, unlucky run.
#   * --quick-test trains on 1,000 images (about 96 steps) and scores 500, so
#     it gets a lower floor: 20%, still 2x chance. The one recorded
#     --quick-test run (guide/milestones/04_cnn.qmd) reached 37%.
# Replace these with measured numbers once correct runs have been recorded.
MIN_TEST_ACCURACY = 25.0
MIN_TEST_ACCURACY_QUICK = 20.0

# Every conv and linear weight must move from its initial value by at least
# this fraction of its norm (||W_final - W_init|| / ||W_init||). Adam moves
# each element by up to about lr (1e-3) per step, so a weight that receives a
# gradient moves by several percent in even the ~96-step quick test; a weight
# the graph never reaches moves by exactly 0. Biases are not gated: the conv
# biases feed straight into BatchNorm, which subtracts the channel mean, so
# their true gradient is zero in a correct network.
MIN_WEIGHT_RELATIVE_CHANGE = 1e-3


def gated_weights(model):
    """(name, weight Tensor) for every conv and linear layer in CIFARCNN."""
    return [(name, getattr(model, name).weight)
            for name in ("conv1", "conv2", "fc1", "fc2")]


def relative_change(before, after):
    """||after - before|| / ||before||: how far a weight tensor moved."""
    before = np.asarray(before, dtype=np.float64)
    after = np.asarray(after, dtype=np.float64)
    scale = np.linalg.norm(before)
    if scale == 0:
        scale = 1.0
    return float(np.linalg.norm(after - before) / scale)


def cifar_gate_failures(accuracy, weight_changes, min_accuracy=MIN_TEST_ACCURACY,
                        min_relative_change=MIN_WEIGHT_RELATIVE_CHANGE):
    """Return the reasons this run fails the milestone (empty list = pass).

    accuracy: test accuracy in percent.
    weight_changes: {layer name: relative_change(init, final)}.
    """
    failures = []
    for name, rel in weight_changes.items():
        if not np.isfinite(rel):
            failures.append(f"{name}.weight became NaN/inf during training")
        elif rel < min_relative_change:
            failures.append(f"{name}.weight did not move ({rel:.2e} relative change): "
                            "no gradient reached it")
    if not np.isfinite(accuracy) or accuracy < min_accuracy:
        failures.append(f"test accuracy {accuracy:.1f}% is below the {min_accuracy:.0f}% "
                        "floor (chance is 10%)")
    return failures


def main():
    """Demonstrate CIFAR-10 CNN using YOUR Tiny🔥Torch!"""

    parser = argparse.ArgumentParser(
        description='CIFAR-10 CNN',
        epilog=('Exit codes: 0 = passed (weights moved and test accuracy cleared '
                f'{MIN_TEST_ACCURACY:.0f}%, or {MIN_TEST_ACCURACY_QUICK:.0f}% with '
                '--quick-test), or --test-only smoke check ran; 1 = trained but did not '
                'pass; 2 = CIFAR-10 not downloaded (needed by every mode except '
                '--test-only, including --quick-test). '
                'Set TINYTORCH_AUTO_DOWNLOAD=1 to download without a prompt.'),
    )
    parser.add_argument('--test-only', action='store_true',
                       help='Smoke check only: one forward pass on synthetic data, '
                            'no training, no milestone result')
    parser.add_argument('--epochs', type=int, default=3,
                       help='Training epochs (demo mode)')
    parser.add_argument('--batch-size', type=int, default=32,
                       help='Batch size')
    parser.add_argument('--visualize', action='store_true', default=True,
                       help='Show CNN visualization')
    parser.add_argument('--quick-test', action='store_true',
                       help='Train on a 1,000-image subset (still needs the full CIFAR-10 download)')
    args = parser.parse_args()

    print("🎯 CIFAR-10 CNN - Natural Image Recognition with YOUR Convolution Modules!")
    print("   Historical significance: CNNs revolutionized computer vision")
    print("   YOUR achievement: Spatial feature extraction on real photos")
    print("   Components used: YOUR Conv2d + MaxPool2d + complete system")

    # Visualization
    if args.visualize:
        visualize_cifar_cnn()

    # Class names
    class_names = ['plane', 'car', 'bird', 'cat', 'deer',
                   'dog', 'frog', 'horse', 'ship', 'truck']

    # Architecture checks use synthetic data and need no download.
    if args.test_only:
        model = CIFARCNN()
        print("\n🧪 ARCHITECTURE TEST MODE")
        # Create minimal test data for fast architecture validation
        print("   Using minimal dataset for optimization testing framework...")
        test_data_mini = rng.standard_normal((2, 3, 32, 32)).astype(np.float32)  # Just 2 samples
        test_labels_mini = np.array([0, 1], dtype=np.int64)  # 2 labels

        # Create minimal dataset and dataloader
        mini_dataset = CIFARDataset(test_data_mini, test_labels_mini)
        mini_loader = DataLoader(mini_dataset, batch_size=1, shuffle=False)  # Batch size 1

        # Test with single sample from minimal DataLoader
        for batch_data, batch_labels in mini_loader:
            test_output = model(batch_data)
            print(f"✅ Forward pass ran. Output shape: {test_output.data.shape}")
            break
        print("\n⚠️  SMOKE CHECK ONLY: shapes line up, nothing was trained.")
        print("   This does not complete the milestone and records no result.")
        print("   Run without --test-only to train on CIFAR-10 and be graded.")
        return 0

    # Step 1: Load CIFAR-10
    print("\n📥 Loading CIFAR-10 dataset...")
    data_manager = DatasetManager()

    try:
        (train_data, train_labels), (test_data, test_labels) = data_manager.get_cifar10()
    except (RuntimeError, OSError) as exc:
        # 2026-09-28: a non-interactive --quick-test used to die here with a
        # bare traceback, because the download prompt cannot be answered.
        print(f"\n❌ CIFAR-10 is not available: {exc}")
        print("   This part trains on real CIFAR-10 images (~170 MB download).")
        print("   --quick-test only subsets the data after it is downloaded.")
        print("   Options:")
        print("     • Run in a terminal and answer the download prompt")
        print("     • Set TINYTORCH_AUTO_DOWNLOAD=1 to download without asking")
        print("     • Use --test-only for a download-free architecture check")
        print("     • Run Part 1 (TinyDigits), which ships with TinyTorch")
        print(f"   Exiting with code {EXIT_DATASET_UNAVAILABLE} (dataset unavailable).")
        return EXIT_DATASET_UNAVAILABLE
    print(f"✅ Loaded {len(train_data)} training, {len(test_data)} test images")

    if args.quick_test:
        train_data = train_data[:1000]
        train_labels = train_labels[:1000]
        test_data = test_data[:500]
        test_labels = test_labels[:500]
        print("   (Using subset for quick testing)")

    # Step 2: Create Datasets and DataLoaders using YOUR Module 05!
    print("\n📦 Creating YOUR Dataset and DataLoader (Module 05)...")

    # Training with augmentation - YOUR transforms!
    train_dataset = CIFARDataset(train_data, train_labels, transform=train_transforms)
    # Testing without augmentation - we want consistent evaluation
    test_dataset = CIFARDataset(test_data, test_labels, transform=None)

    # YOUR DataLoader handles batching and shuffling!
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=100, shuffle=False)

    # Show DataLoader visualization - make YOUR implementation visible!
    visualize_dataloader(len(train_dataset), len(test_dataset), args.batch_size)

    print(f"\n   ✅ Data Augmentation: RandomFlip + RandomCrop (training only)")

    # Step 3: Build CNN
    model = CIFARCNN()

    # Step 4: Train using YOUR DataLoader
    initial_weights = {name: w.data.copy() for name, w in gated_weights(model)}
    start_time = time.time()
    model = train_cifar_cnn(model, train_loader, epochs=args.epochs)
    train_time = time.time() - start_time

    # Step 5: Test using YOUR DataLoader
    accuracy = test_cifar_cnn(model, test_loader, class_names)

    # Step 5: Analysis
    analyze_cnn_systems(model, batch_size=args.batch_size)

    print(f"\n⏱️  Training time: {train_time:.1f} seconds")
    processed_per_epoch = min(len(train_dataset), 100 * args.batch_size)
    print(f"   Images/sec: {processed_per_epoch * args.epochs / train_time:.0f}")

    # Step 6: The gate. Only a model whose weights moved and whose accuracy
    # clears the floor earns the success message.
    min_accuracy = MIN_TEST_ACCURACY_QUICK if args.quick_test else MIN_TEST_ACCURACY
    weight_changes = {name: relative_change(initial_weights[name], w.data)
                      for name, w in gated_weights(model)}
    print("\n🔎 Did YOUR CNN learn?")
    for name, rel in weight_changes.items():
        print(f"   {name}.weight moved {rel:.1%} from init")
    print(f"   Test accuracy {accuracy:.1f}% (floor {min_accuracy:.0f}%, chance 10%)")
    failures = cifar_gate_failures(accuracy, weight_changes, min_accuracy=min_accuracy)
    if failures:
        print("\n❌ MILESTONE 04 PART 2 NOT PASSED")
        for reason in failures:
            print(f"   • {reason}")
        print("\n   What to check:")
        print("   • A weight that did not move means backward() never reached it.")
        print("     Check YOUR Conv2dFunction / BatchNorm2d backward (Module 09) and")
        print("     that flatten uses Tensor.reshape so the graph stays connected.")
        print("   • Weights that moved but accuracy near 10% means the gradients are")
        print("     wrong, not missing. Re-run Module 09's unit tests, which compare")
        print("     YOUR conv gradients against numerical gradients.")
        print("   • If everything above checks out, try more training: --epochs 5.")
        return EXIT_GATE_FAILED

    print("\n✅ SUCCESS! CIFAR-10 CNN Milestone Complete!")
    print("\n🎓 What YOU Accomplished:")
    print("   • YOUR Conv2d extracts spatial features from natural images")
    print("   • YOUR MaxPool2d reduces dimensions while preserving information")
    print("   • YOUR DataLoader efficiently batches and shuffles data")
    print("   • YOUR CNN achieves real accuracy on complex photos")
    print("   • YOUR complete ML system works end-to-end!")

    print("\n🚀 Next Steps:")
    print("   • Continue to TinyGPT after Module 13 (Transformers)")
    print("   • YOUR spatial understanding scales to segmentation, detection, etc.")
    print(f"   • With {accuracy:.1f}% accuracy, YOUR computer vision works!")
    return 0

if __name__ == "__main__":
    sys.exit(main())
