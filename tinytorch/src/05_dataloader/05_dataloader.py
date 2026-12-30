# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.17.1
#   kernelspec:
#     display_name: Python 3 (ipykernel)
#     language: python
#     name: python3
# ---

# %% [markdown]
r"""
# Module 05: DataLoader - Efficient Data Pipeline for ML Training

Welcome to Module 05! You're about to build the data loading infrastructure that transforms how ML models consume data during training.

## 🔗 Prerequisites & Progress
- **You've Built**: Tensor operations, activations, layers, and losses
- **You'll Build**: Dataset abstraction, DataLoader with batching/shuffling, and real dataset support
- **You'll Enable**: Efficient data pipelines that feed neural networks with properly formatted batches

<div align="center">
  <img src="dataloader_blueprint.svg" width="360" alt="Framework Blueprint">
</div>

$$\underbrace{\text{Losses}}_{\text{Mod 04}} \longrightarrow \mathbf{\underbrace{\text{DataLoader}}_{\text{Mod 05 (Active)}}} \longrightarrow \underbrace{\text{Autograd}}_{\text{Mod 06}} \longrightarrow \underbrace{\text{Optimizers}}_{\text{Mod 07}} \longrightarrow \underbrace{\text{Training}}_{\text{Mod 08}}$$

## 🎯 Learning Objectives
By the end of this module, you will:
1. Understand the data pipeline: individual samples → batches → training
2. Implement Dataset abstraction and TensorDataset for tensor-based data
3. Build DataLoader with intelligent batching, shuffling, and memory-efficient iteration
4. Experience data pipeline performance characteristics firsthand
5. Apply augmentation transforms (flip, crop) inside the data pipeline

Let's transform scattered data into organized learning batches!

## 📦 Where This Code Lives in the Final Package

**Learning Side:** You work in `modules/05_dataloader/dataloader.ipynb`
**Building Side:** Code exports to `tinytorch.core.dataloader`

```python
# How to use this module:
from tinytorch.core.dataloader import Dataset, DataLoader, TensorDataset
# Real data: datasets/tinydigits/ ships with TinyTorch; milestones/data_manager.py
# downloads MNIST and CIFAR-10 for the milestones.
```

**Why this matters:**
- **Learning:** Complete data loading system in one focused module for deep understanding
- **Production:** Proper organization like PyTorch's `torch.utils.data` with all core data utilities
- **Efficiency:** Optimized data pipelines are crucial for training speed and memory usage
- **Integration:** Works seamlessly with training loops to create complete ML systems
"""

# %% [markdown]
r"""
## 📋 Module Dependencies

**Prerequisites**: Module 01 (Tensor) must be complete

**External Dependencies**:
- `numpy` (for array operations and numerical computing)
- `random` (for shuffling indices)
- `abc` (for abstract base class)
- `typing` (for type hints)
- `sys` and `time` (for the memory and timing measurements in the analysis cells)

**TinyTorch Dependencies**:
- `tinytorch.core.tensor.Tensor` (foundation from Module 01)

**Dependency Flow**:
$$\begin{array}{ccc}
\mathbf{\text{Module 01: Tensor}} & \longrightarrow & \mathbf{\text{Module 05: DataLoader}} \\
\downarrow & & \downarrow \\
\textit{Multi-dimensional array engine} & & \textit{Batched, shuffled iterator}
\end{array}$$

Students completing this module will have built the data loading
infrastructure that powers all training in TinyTorch.
"""

# %% nbgrader={"grade": false, "grade_id": "imports", "solution": false}
#| default_exp core.dataloader
#| export

# Essential imports for data loading
import random
import sys
import time
from abc import ABC, abstractmethod
from typing import Callable, Iterator, List, Optional, Tuple, Union

import numpy as np
rng = np.random.default_rng(7)

# Import real Tensor class from tinytorch package
from tinytorch.core.tensor import Tensor

# %% [markdown]
r"""
## 💡 Introduction: Understanding the Data Pipeline

Before we implement anything, let's understand what happens when neural networks "eat" data. The journey from raw data to trained models follows a specific pipeline that every ML engineer must master.

### The Data Pipeline Journey

Imagine you have 50,000 images of cats and dogs, and you want to train a neural network to classify them:

<p align="center">
  <img src="dataloader_pipeline.svg" width="680" alt="DataLoader Pipeline Flow">
</p>

| Stage | Component | Responsibility | Memory & I/O Characteristic |
| :--- | :--- | :--- | :--- |
| **1. Dataset Interface** | `Dataset` | Point-wise random access via `__getitem__(i)` | In-memory indexing (copies one sample) or on-demand file I/O |
| **2. Index Permutation** | `Sampler` | Generate index schedule $\pi = [\pi_0, \pi_1, \dots, \pi_{N-1}]$ | $O(N)$ integer pointer array in host RAM |
| **3. Batch Collation** | `DataLoader` | Slices $B$ samples and stacks into $(B, \dots)$ batch | Allocates contiguous batch tensor buffer |

### Why This Pipeline Matters

**Individual Access (Dataset)**: Neural networks can't process 50,000 files at once. We need a way to access one sample at a time: "Give me image #1,247".

**Batch Processing (DataLoader)**: GPUs are parallel machines, so they are much faster processing 32 images simultaneously than 1 image 32 times.

**Memory Efficiency**: A file-backed Dataset can read samples on demand. Our
TensorDataset instead holds all source tensors in memory; DataLoader adds one
batch at a time. Sample extraction and collation copy values, so batching does
not make the source dataset disappear or provide zero-copy access.

**Training Variety**: Shuffling changes sample order and batch composition each epoch. It reduces order effects but does not by itself prevent overfitting.
"""

# %% [markdown]
r"""
## 📐 Foundations: The Dataset Abstraction

The Dataset class provides a uniform interface for accessing data, regardless of whether it's stored as files, in memory, in databases, or generated on-the-fly:

| Method | Type Signature | Operational Semantics | Systems Contract |
| :--- | :--- | :--- | :--- |
| `__len__()` | `() -> int` | Total sample count $N$ | Enables batch partitioning $\lceil N / B \rceil$ |
| `__getitem__(idx)` | `(int) -> Any` | Retrieve sample at index $i$ | $O(1)$ random access slicing $0 \le i < N$ |

**Connection to systems**: This abstraction is crucial because it separates *how data is stored* from *how it's accessed*, enabling optimizations like caching, prefetching, and parallel loading.
"""

# %% [markdown]
r"""
### Dataset Base Class Implementation

First, we implement the abstract Dataset base class that defines the interface.
"""

# %% nbgrader={"grade": false, "grade_id": "dataset-implementation", "solution": true}
#| export
class Dataset(ABC):
    """
    Abstract base class for all datasets.

    Provides the fundamental interface that all datasets must implement:
    - __len__(): Returns the total number of samples
    - __getitem__(idx): Returns the sample at given index

    TODO: Implement the abstract Dataset base class

    APPROACH:
    1. Use ABC (Abstract Base Class) to define interface
    2. Mark methods as @abstractmethod to force implementation
    3. Provide clear docstrings for subclasses

    EXAMPLE:
    >>> class MyDataset(Dataset):
    ...     def __len__(self): return 100
    ...     def __getitem__(self, idx): return idx
    >>> dataset = MyDataset()
    >>> print(len(dataset))  # 100
    >>> print(dataset[42])   # 42

    HINT: Abstract methods force subclasses to implement core functionality
    """

    ### BEGIN SOLUTION role="scaffold"
    @abstractmethod
    def __len__(self) -> int:
        """
        Return the total number of samples in the dataset.

        This method must be implemented by all subclasses to enable
        len(dataset) calls and batch size calculations.
        """
        pass

    @abstractmethod
    def __getitem__(self, idx: int):
        """
        Return the sample at the given index.

        Args:
            idx: Index of the sample to retrieve (0 <= idx < len(dataset))

        Returns:
            The sample at index idx. Format depends on the dataset implementation.
            Could be (data, label) tuple, single tensor, etc.
        """
        pass
    ### END SOLUTION

# %% [markdown]
r"""
### 🧪 Unit Test: Dataset Abstract Base Class

This test validates our Dataset abstract base class is properly defined.

**What we're testing**: Abstract methods are enforced, concrete implementations work
**Why it matters**: Foundation interface for all dataset types
**Expected**: Cannot instantiate abstract Dataset, can instantiate concrete implementations
"""

# %% nbgrader={"grade": true, "grade_id": "test-dataset", "locked": true, "points": 0}
def test_unit_dataset():
    """🧪 Test Dataset abstract base class."""
    print("🧪 Unit Test: Dataset Abstract Base Class...")

    # Test that Dataset is properly abstract
    try:
        dataset = Dataset()
        assert False, "Should not be able to instantiate abstract Dataset"
    except TypeError:
        print("✅ Dataset is properly abstract")

    # Test concrete implementation
    class TestDataset(Dataset):
        def __init__(self, size):
            self.size = size

        def __len__(self):
            return self.size

        def __getitem__(self, idx):
            return f"item_{idx}"

    dataset = TestDataset(10)
    assert len(dataset) == 10
    assert dataset[0] == "item_0"
    assert dataset[9] == "item_9"

    print("✅ Dataset interface works correctly!")

if __name__ == "__main__":
    test_unit_dataset()


# %% [markdown]
r"""
## 🏗️ TensorDataset: When Data Lives in Memory

Now let's implement TensorDataset, the most common dataset type for when your data is already loaded into tensors. This is perfect for datasets like MNIST where you can fit everything in memory.

### Understanding TensorDataset Structure

TensorDataset takes multiple tensors and aligns them along axis 0 (the sample dimension):

| Sample Index $i$ | Features Tensor $\mathbf{X} \in \mathbb{R}^{N \times 3}$ | Labels Tensor $\mathbf{y} \in \mathbb{R}^{N}$ | Metadata Tensor $\mathbf{m}$ | Dataset Sample `dataset[i]` |
| :---: | :---: | :---: | :---: | :--- |
| **0** | $[1.2, 3.4, 5.6]$ | $0$ (cat) | $1001$ (image ID) | $(\mathbf{x}_0, y_0, m_0)$ |
| **1** | $[2.1, 4.3, 6.5]$ | $1$ (dog) | $1002$ | $(\mathbf{x}_1, y_1, m_1)$ |
| **2** | $[3.0, 5.2, 7.4]$ | $0$ (cat) | $1003$ | $(\mathbf{x}_2, y_2, m_2)$ |
| $\vdots$ | $\vdots$ | $\vdots$ | $\vdots$ | $\vdots$ |
| **$N-1$** | $\mathbf{x}_{N-1}$ | $y_{N-1}$ | $m_{N-1}$ | $(\mathbf{x}_{N-1}, y_{N-1}, m_{N-1})$ |

$$\text{dataset}[i] \longrightarrow \big(\mathbf{X}[i], \mathbf{y}[i], \mathbf{m}[i]\big)$$

### Why TensorDataset is Powerful

**Memory Locality**: All data is pre-loaded and stored contiguously in memory, enabling fast access patterns.

**Vectorized Operations**: Since everything is already tensors, no conversion overhead during training.

**Supervised Learning Perfect**: Naturally handles (features, labels) pairs, plus any additional metadata.

**Batch-Friendly**: When DataLoader needs a batch, it can slice multiple samples efficiently.

### Real-World Usage Patterns

```
# Computer Vision
images = Tensor(np.zeros((50000, 32, 32, 3), dtype=np.float32))  # CIFAR-10 images
labels = Tensor(np.zeros(50000))            # Class labels 0-9
dataset = TensorDataset(images, labels)

# Natural Language Processing
token_ids = Tensor(np.zeros((10000, 512)))     # Tokenized sentences
labels = Tensor(np.zeros(10000))            # Sentiment labels
dataset = TensorDataset(token_ids, labels)

# Time Series
sequences = Tensor(np.zeros((1000, 100, 5)))   # 100 timesteps, 5 features
targets = Tensor(np.zeros((1000, 10)))         # 10-step ahead prediction
dataset = TensorDataset(sequences, targets)
```

The key insight: TensorDataset transforms "arrays of data" into "a dataset that serves samples".
"""

# %% [markdown]
r"""
### TensorDataset Implementation

Now we implement TensorDataset for tensor-based data storage.
"""

# %% nbgrader={"grade": false, "grade_id": "tensordataset-implementation", "solution": true}
#| export
class TensorDataset(Dataset):
    """
    Dataset wrapping tensors for supervised learning.

    Each sample is a tuple of tensors from the same index across all input tensors.
    All tensors must have the same size in their first dimension.

    TODO: Implement TensorDataset for tensor-based data

    APPROACH:
    1. Store all input tensors
    2. Validate they have same first dimension (number of samples)
    3. Return tuple of tensor slices for each index

    EXAMPLE:
    >>> features = Tensor([[1, 2], [3, 4], [5, 6]])  # 3 samples, 2 features each
    >>> labels = Tensor([0, 1, 0])                    # 3 labels
    >>> dataset = TensorDataset(features, labels)
    >>> print(len(dataset))  # 3
    >>> print(dataset[1])    # (Tensor([3, 4]), Tensor(1))

    HINTS:
    - Use *tensors to accept variable number of tensor arguments
    - Check all tensors have same length in dimension 0
    - Return tuple of tensor[idx] for all tensors
    """

    def __init__(self, *tensors):
        """
        Create dataset from multiple tensors.

        Args:
            *tensors: Variable number of Tensor objects

        All tensors must have the same size in their first dimension.
        """
        ### BEGIN SOLUTION role="scaffold"
        if len(tensors) == 0:
            raise ValueError("TensorDataset needs at least one tensor")

        # Store all tensors
        self.tensors = tensors

        # Validate all tensors have same first dimension
        first_size = len(tensors[0].data)  # Size of first dimension
        for i, tensor in enumerate(tensors):
            if len(tensor.data) != first_size:
                raise ValueError(
                    f"Tensor size mismatch in TensorDataset\n"
                    f"  ❌ Tensor 0 has {first_size} samples, but Tensor {i} has {len(tensor.data)} samples\n"
                    f"  💡 All tensors must have the same size in their first dimension (the sample dimension)\n"
                    f"  🔧 Check your data: features.shape[0] should equal labels.shape[0]\n"
                    f"     Example fix: labels = labels[:{first_size}] or features = features[:{len(tensor.data)}]"
                )
        ### END SOLUTION

    def __len__(self) -> int:
        """
        Return number of samples (size of first dimension).

        TODO: Return the total number of samples in the dataset

        APPROACH:
        1. Access the first tensor from self.tensors
        2. Return length of its data (first dimension size)

        EXAMPLE:
        >>> features = Tensor([[1, 2], [3, 4], [5, 6]])  # 3 samples
        >>> labels = Tensor([0, 1, 0])
        >>> dataset = TensorDataset(features, labels)
        >>> print(len(dataset))  # 3

        HINT: All tensors have same first dimension (validated in __init__)
        """
        ### BEGIN SOLUTION role="scaffold"
        return len(self.tensors[0].data)
        ### END SOLUTION

    def __getitem__(self, idx: int) -> Tuple[Tensor, ...]:
        """
        Return tuple of tensor slices at given index.

        TODO: Return the sample at the given index

        APPROACH:
        1. Normalize a negative index by adding len(self), so dataset[-1]
           means the last sample, as it would for a list
        2. Validate the normalized index is within bounds
        3. Extract data at index from each tensor
        4. Wrap each slice in a Tensor and return as tuple

        Args:
            idx: Sample index

        Returns:
            Tuple containing tensor[idx] for each input tensor

        EXAMPLE:
        >>> features = Tensor([[1, 2], [3, 4], [5, 6]])
        >>> labels = Tensor([0, 1, 0])
        >>> dataset = TensorDataset(features, labels)
        >>> sample = dataset[1]
        >>> # Returns: (Tensor([3, 4]), Tensor(1))
        >>> last = dataset[-1]        # negative indices count from the end
        >>> # Returns: (Tensor([5, 6]), Tensor(0))

        HINTS:
        - Add len(self) to a negative idx first, then bounds-check the result
        - Check 0 <= idx < len(self) to prevent out-of-bounds access
        - Report the index the caller passed in the error, not the normalized one
        - Use generator expression with tuple() for clean syntax
        """
        ### BEGIN SOLUTION role="scaffold"
        original_idx = idx
        if idx < 0:
            idx += len(self)

        if idx >= len(self) or idx < 0:
            raise IndexError(f"Index {original_idx} out of range for dataset of size {len(self)}")

        # Return tuple of slices from all tensors
        return tuple(Tensor(tensor.data[idx]) for tensor in self.tensors)
        ### END SOLUTION

# %% [markdown]
r"""
### 🧪 Unit Test: TensorDataset

This test validates our TensorDataset implementation works correctly with tensor-based data.

**What we're testing**: Length calculation, indexing, tuple returns, error handling
**Why it matters**: Core dataset type for in-memory training data
**Expected**: Correct sample retrieval with proper tensor wrapping
"""

# %% nbgrader={"grade": true, "grade_id": "test-tensordataset", "locked": true, "points": 0}
def test_unit_tensordataset():
    """🧪 Test TensorDataset implementation."""
    print("🧪 Unit Test: TensorDataset...")

    # Test basic functionality
    features = Tensor([[1, 2], [3, 4], [5, 6]])  # 3 samples, 2 features
    labels = Tensor([0, 1, 0])                   # 3 labels

    dataset = TensorDataset(features, labels)

    # Test length
    assert len(dataset) == 3, f"Expected length 3, got {len(dataset)}"

    # Test indexing
    sample = dataset[0]
    assert len(sample) == 2, "Should return tuple with 2 tensors"
    assert np.array_equal(sample[0].data, [1, 2]), f"Wrong features: {sample[0].data}"
    assert sample[1].data == 0, f"Wrong label: {sample[1].data}"

    sample = dataset[1]
    assert np.array_equal(sample[1].data, 1), f"Wrong label at index 1: {sample[1].data}"

    # Test error handling
    try:
        dataset[10]  # Out of bounds
        assert False, "Should raise IndexError for out of bounds access"
    except IndexError:
        pass

    # Test mismatched tensor sizes
    try:
        bad_features = Tensor([[1, 2], [3, 4]])  # Only 2 samples
        bad_labels = Tensor([0, 1, 0])           # 3 labels - mismatch!
        TensorDataset(bad_features, bad_labels)
        assert False, "Should raise error for mismatched tensor sizes"
    except ValueError:
        pass

    print("✅ TensorDataset works correctly!")

if __name__ == "__main__":
    test_unit_tensordataset()


# %% [markdown]
r"""
## 🏗️ DataLoader: The Batch Factory

Now we build the DataLoader, the component that transforms individual dataset samples into the batches that neural networks crave. This is where data loading becomes a systems challenge.

### Understanding Batching: From Samples to Tensors

DataLoader performs a crucial transformation. It collects individual samples and stacks them into batch tensors:

$$\begin{aligned}
\text{Dataset Samples:} \quad & (\mathbf{x}_i, y_i) = \text{dataset}[i] \\
\text{Batch Tensors }(B=2): \quad & \mathbf{X}_{\text{batch}} = \begin{bmatrix} \mathbf{x}_0 \\ \mathbf{x}_1 \end{bmatrix} \in \mathbb{R}^{2 \times 3}, \quad \mathbf{y}_{\text{batch}} = \begin{bmatrix} y_0 \\ y_1 \end{bmatrix} \in \mathbb{R}^{2}
\end{aligned}$$

| Processing Step | Operation | Input Shape | Output Shape | Memory Layout |
| :--- | :--- | :--- | :--- | :--- |
| **1. Sample Retrieval** | `[dataset[i] for i in chunk]` | $B \times \text{scalar indices}$ | List of $B$ tuples | Fragmented sample allocations |
| **2. Collation / Stack** | `np.stack([s[j].data for s in b])` | $B \times (D_1, \dots, D_k)$ | $(B, D_1, \dots, D_k)$ | Contiguous row-major buffer |

### The Shuffling Process

Shuffling randomizes which samples appear in which batches, crucial for stochastic gradient descent:

<p align="center">
  <img src="dataloader_permutation.svg" width="340" alt="Shuffle Permutation Chunking">
</p>

| Training Mode | Epoch 1 Batch Sequence | Epoch 2 Batch Sequence | Gradient Variance & Bias |
| :--- | :--- | :--- | :--- |
| **Sequential** (`shuffle=False`) | $[s_0, s_1], [s_2, s_3], [s_4, s_5]$ | $[s_0, s_1], [s_2, s_3], [s_4, s_5]$ | Each sample stays in the same batch every epoch |
| **Permuted** (`shuffle=True`) | $[s_2, s_0], [s_3, s_1], [s_5, s_4]$ | $[s_1, s_4], [s_0, s_5], [s_2, s_3]$ | A new random grouping every epoch; each sample still appears exactly once |

### DataLoader as a Systems Component

**Memory Management**: DataLoader builds one batch at a time. The dataset decides where the samples live: `TensorDataset` keeps all of them in RAM, while a dataset that reads files keeps them on disk.

**Iteration Interface**: Provides Python iterator protocol so training loops can use `for batch in dataloader:`.

**Collation Strategy**: Automatically stacks tensors from individual samples into batch tensors.

**Performance Critical**: This is often the bottleneck in training pipelines, because loading and preparing data can be slower than the forward pass!

### The DataLoader Algorithm

1. **Initialize Permutation**: Allocate index buffer $\pi = [0, 1, \dots, N-1] \in \mathbb{Z}^N$.
2. **Epoch Shuffle**: If $\text{shuffle}=\text{True}$, shuffle $\pi$ in place with the Fisher-Yates algorithm, which walks the list once and swaps each position with a randomly chosen one that comes no later (it may pick itself). This is what `random.shuffle` does.
3. **Chunk Windows**: Partition $\pi$ into contiguous slices $\mathcal{B}_k = \{\pi_{k B}, \dots, \pi_{(k+1)B - 1}\}$.
4. **Collate & Yield**: For each batch chunk $\mathcal{B}_k$:
   - Gather sample records: $\{(\mathbf{x}_i, y_i) \mid i \in \mathcal{B}_k\}$
   - Collate along axis 0: $\mathbf{X}_k = \text{stack}(\mathbf{x}_i)$, $\mathbf{y}_k = \text{stack}(y_i)$
   - Yield $(\mathbf{X}_k, \mathbf{y}_k)$ as contiguous tensors.

This transforms the dataset from "access one sample" to "iterate through batches", exactly what training loops need.
"""

# %% [markdown]
r"""
### DataLoader Implementation

Now we implement the DataLoader class with batching and shuffling support.
"""

# %% nbgrader={"grade": false, "grade_id": "dataloader-implementation", "solution": true}
#| export
class DataLoader:
    """
    Data loader with batching and shuffling support.

    Wraps a dataset to provide batched iteration with optional shuffling.
    Essential for efficient training with mini-batch gradient descent.

    Only `__iter__` is left for you to write. The steps below show how the whole class works.

    APPROACH:
    1. Store dataset, batch_size, and shuffle settings
    2. Create iterator that groups samples into batches
    3. Handle shuffling by randomizing indices
    4. Collate individual samples into batch tensors

    EXAMPLE:
    >>> dataset = TensorDataset(Tensor([[1,2], [3,4], [5,6]]), Tensor([0,1,0]))
    >>> loader = DataLoader(dataset, batch_size=2, shuffle=True)
    >>> for batch in loader:
    ...     features_batch, labels_batch = batch
    ...     print(f"Features: {features_batch.shape}, Labels: {labels_batch.shape}")

    HINTS:
    - Use random.shuffle() for index shuffling
    - Group consecutive samples into batches
    - Stack individual tensors using np.stack()
    """

    def __init__(self, dataset: Dataset, batch_size: int, shuffle: bool = False):
        """
        Create DataLoader for batched iteration.

        Args:
            dataset: Dataset to load from
            batch_size: Number of samples per batch
            shuffle: Whether to shuffle data each epoch
        """
        ### BEGIN SOLUTION role="scaffold"
        if isinstance(batch_size, bool) or not isinstance(batch_size, (int, np.integer)) or batch_size < 1:
            raise ValueError("batch_size must be a positive integer")
        self.dataset = dataset
        self.batch_size = batch_size
        self.shuffle = shuffle
        ### END SOLUTION

    def __len__(self) -> int:
        """
        Return number of batches per epoch.

        TODO: Calculate the number of batches based on dataset size and batch_size

        APPROACH:
        1. Use ceiling division: (dataset_size + batch_size - 1) // batch_size
        2. This ensures we count the last partial batch

        EXAMPLE:
        >>> dataset = TensorDataset(Tensor([[1], [2], [3], [4], [5]]))
        >>> loader = DataLoader(dataset, batch_size=2)
        >>> print(len(loader))  # 3 (batches: [2, 2, 1])

        HINT: Ceiling division handles uneven splits correctly
        """
        ### BEGIN SOLUTION role="scaffold"
        # Round up, so a final partial batch counts too
        return (len(self.dataset) + self.batch_size - 1) // self.batch_size
        ### END SOLUTION

    def __iter__(self) -> Iterator[Tuple[Tensor, ...]]:
        """
        Return iterator over batches.

        TODO: Implement iteration that yields batches of data

        APPROACH:
        1. Create list of indices [0, 1, 2, ..., len(dataset)-1]
        2. Shuffle indices if self.shuffle is True
        3. Group indices into chunks of batch_size
        4. For each chunk, retrieve samples and collate into batch

        EXAMPLE:
        >>> dataset = TensorDataset(Tensor([[1], [2], [3], [4]]))
        >>> loader = DataLoader(dataset, batch_size=2)
        >>> for batch in loader:
        ...     print(batch[0].shape)  # (2, 1)

        HINTS:
        - Use random.shuffle() to randomize indices
        - Use range(0, len(indices), batch_size) to create chunks
        - Use `yield` instead of `return` to hand back each batch. A method that
          yields pauses after each batch and resumes when the for loop asks for
          the next one, so only one batch is built at a time
        - Call self._collate_batch() to convert list of samples to batch tensors
        """
        ### BEGIN SOLUTION
        # Create list of indices
        indices = list(range(len(self.dataset)))

        # Shuffle if requested
        if self.shuffle:
            random.shuffle(indices)

        # Yield batches
        for i in range(0, len(indices), self.batch_size):
            batch_indices = indices[i:i + self.batch_size]
            batch = [self.dataset[idx] for idx in batch_indices]

            # Collate batch - convert list of tuples to tuple of tensors
            yield self._collate_batch(batch)
        ### END SOLUTION

    def _collate_batch(self, batch: List[Tuple[Tensor, ...]]) -> Tuple[Tensor, ...]:
        """
        Collate individual samples into batch tensors.

        TODO: Stack individual sample tensors into batch tensors

        APPROACH:
        1. Handle empty batch edge case
        2. Determine how many tensors per sample (e.g., 2 for features + labels)
        3. For each tensor position, extract all samples at that position
        4. Stack them using np.stack() to create batch dimension
        5. Wrap result in Tensor and return tuple

        Args:
            batch: List of sample tuples from dataset

        Returns:
            Tuple of batched tensors

        EXAMPLE:
        >>> # batch = [(Tensor([1,2]), Tensor(0)),
        ...            (Tensor([3,4]), Tensor(1))]
        >>> # Returns: (Tensor([[1,2], [3,4]]), Tensor([0, 1]))

        HINTS:
        - Use len(batch[0]) to get number of tensors per sample
        - Extract .data from each tensor before stacking
        - np.stack() creates new axis at position 0 (batch dimension)
        """
        ### BEGIN SOLUTION role="scaffold"
        if len(batch) == 0:
            return ()

        # Determine number of tensors per sample
        num_tensors = len(batch[0])

        # Group tensors by position
        batched_tensors = []
        for tensor_idx in range(num_tensors):
            # Extract all tensors at this position
            tensor_list = [sample[tensor_idx].data for sample in batch]

            # Stack into batch tensor
            batched_data = np.stack(tensor_list, axis=0)
            batched_tensors.append(Tensor(batched_data))

        return tuple(batched_tensors)
        ### END SOLUTION

# %% [markdown]
r"""
### 🧪 Unit Test: DataLoader

This test validates our DataLoader implementation with batching and shuffling.

**What we're testing**: Batch creation, length calculation, shuffling, and features staying paired with their labels
**Why it matters**: Core component for feeding data to training loops
**Expected**: Correct batch sizes, proper shuffling, all data preserved
"""

# %% nbgrader={"grade": true, "grade_id": "test-dataloader", "locked": true, "points": 20}
def test_unit_dataloader():
    """🧪 Test DataLoader implementation."""
    print("🧪 Unit Test: DataLoader...")

    # Create test dataset
    features = Tensor([[1, 2], [3, 4], [5, 6], [7, 8], [9, 10]])  # 5 samples
    labels = Tensor([0, 1, 0, 1, 0])
    dataset = TensorDataset(features, labels)

    # Test basic batching (no shuffle)
    loader = DataLoader(dataset, batch_size=2, shuffle=False)

    # Test length calculation
    assert len(loader) == 3, f"Expected 3 batches, got {len(loader)}"  # ceil(5/2) = 3

    batches = list(loader)
    assert len(batches) == 3, f"Expected 3 batches, got {len(batches)}"
    in_order = np.concatenate([batch[0].data[:, 0] for batch in batches])
    assert np.array_equal(in_order, [1, 3, 5, 7, 9]), f"shuffle=False must keep the dataset order, got {in_order}"

    # Test first batch
    batch_features, batch_labels = batches[0]
    assert batch_features.data.shape == (2, 2), f"Wrong batch features shape: {batch_features.data.shape}"
    assert batch_labels.data.shape == (2,), f"Wrong batch labels shape: {batch_labels.data.shape}"

    # Test last batch (should have 1 sample)
    batch_features, batch_labels = batches[2]
    assert batch_features.data.shape == (1, 2), f"Wrong last batch features shape: {batch_features.data.shape}"
    assert batch_labels.data.shape == (1,), f"Wrong last batch labels shape: {batch_labels.data.shape}"

    # Test that data is preserved
    assert np.array_equal(batches[0][0].data[0], [1, 2]), "First sample should be [1,2]"
    assert batches[0][1].data[0] == 0, "First label should be 0"

    # Test that shuffling keeps every sample
    loader_shuffle = DataLoader(dataset, batch_size=5, shuffle=True)
    loader_no_shuffle = DataLoader(dataset, batch_size=5, shuffle=False)

    batch_shuffle = list(loader_shuffle)[0]
    batch_no_shuffle = list(loader_no_shuffle)[0]

    # The order is random, so compare the samples as sets
    shuffle_features = set(tuple(row) for row in batch_shuffle[0].data)
    no_shuffle_features = set(tuple(row) for row in batch_no_shuffle[0].data)
    expected_features = {(1, 2), (3, 4), (5, 6), (7, 8), (9, 10)}

    assert shuffle_features == expected_features, "Shuffle should preserve all data"
    assert no_shuffle_features == expected_features, "No shuffle should preserve all data"

    # Shuffling must move each label together with its features. Every label here
    # is 10x its feature, so a pair that came apart is visible.
    ids = np.arange(100)
    paired = TensorDataset(Tensor(ids.reshape(-1, 1)), Tensor(ids * 10))
    seen = []
    for xs, ys in DataLoader(paired, batch_size=8, shuffle=True):
        assert np.array_equal(xs.data[:, 0] * 10, ys.data), "Shuffling separated labels from their features"
        seen.extend(xs.data[:, 0])
    assert sorted(seen) == list(ids), "Every sample should appear exactly once per epoch"
    assert seen != list(ids), "shuffle=True should change the order"

    for invalid_size in (0, -1, 1.5, True):
        try:
            DataLoader(dataset, batch_size=invalid_size)
            assert False, "Invalid batch size must fail at construction"
        except ValueError:
            pass

    print("✅ DataLoader works correctly!")

if __name__ == "__main__":
    test_unit_dataloader()

# %% [markdown]
r"""
### 🧪 Unit Test: DataLoader Deterministic Shuffling

This test validates deterministic shuffling with fixed random seeds.

**What we're testing**: Same seed produces same shuffle, different seeds produce different shuffles
**Why it matters**: Reproducibility is crucial for debugging and research
**Expected**: Identical batches with same seed, different batches with different seeds
"""

# %% nbgrader={"grade": true, "grade_id": "test-dataloader-deterministic", "locked": true, "points": 5}
def test_unit_dataloader_deterministic():
    """🧪 Test DataLoader deterministic shuffling with fixed seed."""
    print("🧪 Unit Test: DataLoader Deterministic Shuffling...")

    # Create test dataset
    features = Tensor([[1, 2], [3, 4], [5, 6], [7, 8]])
    labels = Tensor([0, 1, 0, 1])
    dataset = TensorDataset(features, labels)

    # Test that same seed produces same shuffle
    random.seed(42)
    loader1 = DataLoader(dataset, batch_size=2, shuffle=True)
    batches1 = list(loader1)

    random.seed(42)
    loader2 = DataLoader(dataset, batch_size=2, shuffle=True)
    batches2 = list(loader2)

    # Should produce identical batches with same seed
    for i, (batch1, batch2) in enumerate(zip(batches1, batches2)):
        assert np.array_equal(batch1[0].data, batch2[0].data), \
            f"Batch {i} features should be identical with same seed"
        assert np.array_equal(batch1[1].data, batch2[1].data), \
            f"Batch {i} labels should be identical with same seed"

    # Test that different seeds produce different shuffles
    random.seed(42)
    loader3 = DataLoader(dataset, batch_size=2, shuffle=True)
    batches3 = list(loader3)

    random.seed(123)  # Different seed
    loader4 = DataLoader(dataset, batch_size=2, shuffle=True)
    batches4 = list(loader4)

    # Should produce different batches with different seeds (very likely)
    different = False
    for batch3, batch4 in zip(batches3, batches4):
        if not np.array_equal(batch3[0].data, batch4[0].data):
            different = True
            break

    assert different, "Different seeds should produce different shuffles"

    print("✅ Deterministic shuffling works correctly!")

if __name__ == "__main__":
    test_unit_dataloader_deterministic()

# %% [markdown]
r"""
## 🏗️ Data Augmentation: Preventing Overfitting Through Variety

Data augmentation is one of the most effective techniques for improving model generalization. By applying random transformations during training, we artificially expand the dataset and force the model to learn robust, invariant features.

### Why Augmentation Matters

| Training Regime | Input Sequence Across Epochs | Optimization Dynamic | Generalization Result |
| :--- | :--- | :--- | :--- |
| **No Augmentation** | Sample $i$ static across all epochs | Memorizes spatial pixel coordinates | High training accuracy, low validation accuracy |
| **With Augmentation** | Flipped, shifted, cropped variants of $i$ | Learns features that survive small shifts and flips | Robust generalization to unseen test samples |

### Common Augmentation Strategies

$$\begin{aligned}
\mathbf{\text{RandomHorizontalFlip:}} \quad & I_{\text{flipped}}[c, y, x] = I[c, y, W - 1 - x] \quad \text{with probability } p = 0.5 \\
\mathbf{\text{RandomCrop:}} \quad & I_{\text{padded}} = \text{pad}(I, p), \quad I_{\text{crop}} = I_{\text{padded}}[c, \text{top}:\text{top}+H, \text{left}:\text{left}+W]
\end{aligned}$$

| Transform | Coordinate Mapping | Spatial Dimension Effect | Invariant Semantics |
| :--- | :--- | :--- | :--- |
| **RandomHorizontalFlip** | $x \mapsto W - 1 - x$ | Unchanged $(C, H, W)$ | Reflection invariance (animals, vehicles, scenes) |
| **RandomCrop** | $(y, x) \mapsto (y + \delta_y, x + \delta_x)$ | $(C, H + 2p, W + 2p) \to (C, H, W)$ | Translation invariance (decentering objects) |

### Training vs Evaluation

> **Important:** Augmentation applies **only during training**. During evaluation and testing, transforms must be deterministic to provide reproducible benchmarks.

| Phase | Pipeline Configuration | Determinism & Systems Objective |
| :--- | :--- | :--- |
| **Training** | $\text{Image} \longrightarrow \text{RandomFlip} \longrightarrow \text{RandomCrop} \longrightarrow \text{Model}$ | Stochastic perturbation expands data coverage |
| **Evaluation / Inference** | $\text{Image} \longrightarrow \text{Model}$ | Deterministic, reproducible scoring without added noise |
"""

# %% nbgrader={"grade": false, "grade_id": "augmentation-transforms", "solution": true}
#| export

class RandomHorizontalFlip:
    """
    Randomly flip images horizontally with given probability.

    A simple but effective augmentation for most image datasets.
    Flipping is appropriate when horizontal orientation doesn't change class
    (cats, dogs, cars, but not digits or text!).

    Args:
        p: Probability of flipping (default: 0.5)
        layout: HW, CHW, or HWC. None retains legacy inference: a 3D input
            with first dimension <= 4 is CHW, otherwise HWC. Set explicitly
            for short HWC images or CHW images with more than four channels.
    """

    def __init__(self, p: float = 0.5, layout: Optional[str] = None) -> None:
        """
        Initialize RandomHorizontalFlip.

        TODO: Store flip probability

        APPROACH:
        1. Validate probability is in range [0, 1]
        2. Store p and optional explicit layout as instance variables

        EXAMPLE:
        >>> flip = RandomHorizontalFlip(p=0.5)  # 50% chance to flip

        HINT: Raise ValueError if p is outside valid range
        """
        ### BEGIN SOLUTION role="scaffold"
        if not 0.0 <= p <= 1.0:
            raise ValueError(
                f"Invalid flip probability: {p}\n"
                f"  ❌ p must be between 0.0 and 1.0\n"
                f"  💡 p is the probability of flipping the image horizontally (p=0.5 means 50% chance)\n"
                f"  🔧 Common values: p=0.0 (never flip), p=0.5 (standard), p=1.0 (always flip)"
            )
        if layout not in (None, "HW", "CHW", "HWC"):
            raise ValueError(
                f"Invalid image layout: {layout}\n"
                f"  ❌ layout must be HW, CHW, HWC, or None\n"
                f"  💡 HW is grayscale, CHW is channels-first, and HWC is channels-last\n"
                f"  🔧 Set layout='HWC' for channels-last images or layout='CHW' for channels-first images"
            )
        self.p = p
        self.layout = layout
        ### END SOLUTION

    def __call__(self, x: Union[Tensor, np.ndarray]) -> Union[Tensor, np.ndarray]:
        """
        Apply random horizontal flip to input.

        TODO: Implement random horizontal flip

        APPROACH:
        1. Generate random number in [0, 1)
        2. If random < p, flip horizontally
        3. Otherwise, return unchanged

        Args:
            x: Input array or Tensor in HW, CHW, or HWC layout.
               The width axis is selected using the layout argument.

        Returns:
            Flipped or unchanged array (same shape as input)

        EXAMPLE:
        >>> flip = RandomHorizontalFlip(0.5)
        >>> img = np.array([[1, 2, 3], [4, 5, 6]])  # 2x3 image
        >>> # 50% chance output is [[3, 2, 1], [6, 5, 4]]

        HINT: Find the width axis first; it differs for HW, CHW, and HWC layouts
        """
        ### BEGIN SOLUTION role="scaffold"
        is_tensor = isinstance(x, Tensor)
        data = x.data if is_tensor else x
        layout = self.layout
        if layout is None:
            if data.ndim == 2:
                layout = "HW"
            elif data.ndim == 3:
                layout = "CHW" if data.shape[0] <= 4 else "HWC"
        if layout is None or data.ndim != (2 if layout == "HW" else 3):
            raise ValueError(
                f"RandomHorizontalFlip input dimensions do not match image layout\n"
                f"  ❌ Got {data.ndim}D input with shape {data.shape} and layout={self.layout!r}\n"
                f"  💡 HW requires 2 dimensions; CHW and HWC require 3 dimensions\n"
                f"  🔧 Pass a single image and set layout='HW', 'CHW', or 'HWC' to match its axes"
            )
        if rng.random() < self.p:
            axis = -2 if layout == "HWC" else -1

            flipped = np.flip(data, axis=axis).copy()
            return Tensor(flipped) if is_tensor else flipped
        return x
        ### END SOLUTION

# %% [markdown]
r"""
### Padding an Image for Random Cropping

Before we can randomly crop an image, we need to pad it with zeros on all sides.
This creates extra space so that when we crop back to the original size, we get
a slightly shifted version of the image.

$$\begin{aligned}
\mathbf{\text{Original Spatial Plane:}} \quad & \mathbf{I} \in \mathbb{R}^{H \times W} \\
\mathbf{\text{Zero-Padded Plane:}} \quad & \mathbf{I}_{\text{pad}} \in \mathbb{R}^{(H + 2p) \times (W + 2p)}, \quad \mathbf{I}_{\text{pad}}[y, x] = \begin{cases} \mathbf{I}[y - p, x - p] & \text{if } p \le y < H+p \text{ and } p \le x < W+p \\ 0 & \text{otherwise} \end{cases}
\end{aligned}$$

| Image Layout | Raw Shape | Padded Shape ($p$) | Unmodified Axis |
| :--- | :--- | :--- | :--- |
| **Grayscale (`HW`)** | $(H, W)$ | $(H + 2p, W + 2p)$ | None |
| **Channels-First (`CHW`)** | $(C, H, W)$ | $(C, H + 2p, W + 2p)$ | Axis 0 ($C$) |
| **Channels-Last (`HWC`)** | $(H, W, C)$ | $(H + 2p, W + 2p, C)$ | Axis 2 ($C$) |

The tricky part is handling different image formats: $(H, W)$ for grayscale,
$(C, H, W)$ for channels-first color, and $(H, W, C)$ for channels-last color.
We must pad **only spatial dimensions**, never the channel dimension.
"""

# %% nbgrader={"grade": false, "grade_id": "dataloader-pad-image", "solution": true}
#| export
def _pad_image(data: np.ndarray, padding: int, layout: Optional[str] = None) -> np.ndarray:
    """
    Apply zero-padding to spatial dimensions only.

    layout: HW, CHW, or HWC. None uses the legacy first-dimension heuristic;
    pass HWC explicitly for images with height <= 4, or CHW for > 4 channels.

    TODO: Pad the image with zeros on all spatial sides

    APPROACH:
    1. Check dimensionality: 2D (H,W), 3D (C,H,W or H,W,C), else error
    2. For 2D: pad uniformly on all sides
    3. For 3D: use explicit layout, or legacy inference (first dim <= 4 → CHW)
    4. Pad only H and W dimensions, leave channels untouched

    EXAMPLE:
    >>> img = np.ones((3, 4, 4))  # (C, H, W) = (3, 4, 4)
    >>> padded = _pad_image(img, padding=2)
    >>> print(padded.shape)  # (3, 8, 8) — channels unchanged, spatial +4

    HINTS:
    - np.pad takes a pad_width per axis: ((before, after), (before, after), ...)
    - Use (0, 0) for axes you do NOT want to pad (channels)
    - Use (padding, padding) for axes you DO want to pad (H, W)
    """
    ### BEGIN SOLUTION role="scaffold"
    if layout not in (None, "HW", "CHW", "HWC"):
        raise ValueError(
            f"Invalid image layout: {layout}\n"
            f"  ❌ layout must be HW, CHW, HWC, or None\n"
            f"  💡 HW is grayscale, CHW is channels-first, and HWC is channels-last\n"
            f"  🔧 Set layout='HWC' for channels-last images or layout='CHW' for channels-first images"
        )
    if layout is not None and data.ndim != (2 if layout == "HW" else 3):
        raise ValueError(
            f"RandomCrop input dimensions do not match image layout\n"
            f"  ❌ Got {data.ndim}D input with shape {data.shape} and layout={layout!r}\n"
            f"  💡 HW requires 2 dimensions; CHW and HWC require 3 dimensions\n"
            f"  🔧 Pass a single image and set layout='HW', 'CHW', or 'HWC' to match its axes"
        )
    if data.ndim == 2:
        # (H, W) format — pad both axes
        return np.pad(data, padding, mode='constant', constant_values=0)
    elif data.ndim == 3:
        if layout == "CHW" or (layout is None and data.shape[0] <= 4):
            # Channels-first: (C, H, W) — pad only H and W
            return np.pad(data,
                          ((0, 0), (padding, padding), (padding, padding)),
                          mode='constant', constant_values=0)
        else:
            # Channels-last: (H, W, C) — pad only H and W
            return np.pad(data,
                          ((padding, padding), (padding, padding), (0, 0)),
                          mode='constant', constant_values=0)
    else:
        raise ValueError(
            f"RandomCrop requires 2D or 3D input\n"
            f"  ❌ Got {data.ndim}D input with shape {data.shape}\n"
            f"  💡 Expected formats: (H, W) for grayscale, (C, H, W) or (H, W, C) for color images\n"
            f"  🔧 Reshape your data:\n"
            f"     - For single grayscale image: x.reshape(height, width)\n"
            f"     - For single color image: x.reshape(channels, height, width)"
        )
    ### END SOLUTION


# %% [markdown]
r"""
### 🧪 Unit Test: _pad_image

**What we're testing**: Zero-padding applied correctly to spatial dimensions only
**Why it matters**: Incorrect padding (e.g., padding the channel axis) corrupts image data
**Expected**: Shape grows by 2*padding on H and W, channels unchanged
"""

# %% nbgrader={"grade": true, "grade_id": "test-pad-image", "locked": true, "points": 0}
def test_unit_pad_image():
    """🧪 Test _pad_image helper."""
    print("🧪 Unit Test: _pad_image...")

    # Test 2D (H, W) — grayscale
    img_hw = np.ones((8, 8))
    padded_hw = _pad_image(img_hw, padding=4)
    assert padded_hw.shape == (16, 16), f"2D pad shape wrong: {padded_hw.shape}"
    # Corners should be zero (padding), center should be ones
    assert padded_hw[0, 0] == 0.0, "Padding should be zero"
    assert padded_hw[4, 4] == 1.0, "Original data should be preserved"

    # Test 3D channels-first (C, H, W)
    img_chw = np.ones((3, 8, 8))
    padded_chw = _pad_image(img_chw, padding=4)
    assert padded_chw.shape == (3, 16, 16), f"CHW pad shape wrong: {padded_chw.shape}"
    assert padded_chw[0, 0, 0] == 0.0, "Spatial padding should be zero"
    assert padded_chw[0, 4, 4] == 1.0, "Original data should be preserved"

    # Test 3D channels-last (H, W, C) — shape[0] > 4 triggers this path
    img_hwc = np.ones((32, 32, 3))
    padded_hwc = _pad_image(img_hwc, padding=4)
    assert padded_hwc.shape == (40, 40, 3), f"HWC pad shape wrong: {padded_hwc.shape}"

    # Test error on 1D input
    try:
        _pad_image(np.ones((10,)), padding=4)
        assert False, "Should raise ValueError for 1D input"
    except ValueError:
        pass

    print("✅ _pad_image works correctly!")

if __name__ == "__main__":
    test_unit_pad_image()


# %% [markdown]
r"""
### Sampling a Random Crop Region

Once the image is padded, we need to pick a random top-left corner for the crop.
The valid range depends on the padded size minus the target crop size:

$$\begin{aligned}
\text{Valid vertical offset:} \quad & \text{top} \sim \mathcal{U}\{0, \, H_{\text{pad}} - H_{\text{target}}\} \\
\text{Valid horizontal offset:} \quad & \text{left} \sim \mathcal{U}\{0, \, W_{\text{pad}} - W_{\text{target}}\}
\end{aligned}$$

| Parameter | Calculation | Concrete Example ($40 \times 40 \to 32 \times 32$) |
| :--- | :--- | :--- |
| **Max Vertical Offset** | $H_{\text{pad}} - H_{\text{target}}$ | $32 + 2(4) - 32 = 8 \implies \text{top} \in \{0, \dots, 8\}$ |
| **Max Horizontal Offset** | $W_{\text{pad}} - W_{\text{target}}$ | $32 + 2(4) - 32 = 8 \implies \text{left} \in \{0, \dots, 8\}$ |
| **Target Slices** | $y \in [\text{top}, \text{top} + H_{\text{target}})$ | Slices exactly $32$ pixels along vertical axis |

This is a pure random sampling operation — no data manipulation, just
computing two random integers within valid bounds.
"""

# %% nbgrader={"grade": false, "grade_id": "dataloader-crop-region", "solution": true}
#| export
def _random_crop_region(padded_h: int, padded_w: int, target_h: int, target_w: int) -> Tuple[int, int]:
    """
    Sample a random (top, left) position for cropping.

    TODO: Generate random top-left corner within valid bounds

    APPROACH:
    1. Compute max valid top: padded_h - target_h
    2. Compute max valid left: padded_w - target_w
    3. Sample uniformly from [0, max_top] and [0, max_left]

    EXAMPLE:
    >>> top, left = _random_crop_region(40, 40, 32, 32)
    >>> # top in [0, 8], left in [0, 8]

    HINT: rng.integers(0, high+1) gives values in [0, high] inclusive
    """
    ### BEGIN SOLUTION role="scaffold"
    top = rng.integers(0, padded_h - target_h + 1)
    left = rng.integers(0, padded_w - target_w + 1)
    return top, left
    ### END SOLUTION


# %% [markdown]
r"""
### 🧪 Unit Test: _random_crop_region

**What we're testing**: Random positions fall within valid bounds for all cases
**Why it matters**: Out-of-bounds positions cause array indexing errors or silent data corruption
**Expected**: top in [0, padded_h - target_h], left in [0, padded_w - target_w]
"""

# %% nbgrader={"grade": true, "grade_id": "test-crop-region", "locked": true, "points": 0}
def test_unit_random_crop_region():
    """🧪 Test _random_crop_region helper."""
    print("🧪 Unit Test: _random_crop_region...")

    padded_h, padded_w = 40, 40
    target_h, target_w = 32, 32
    max_top = padded_h - target_h   # 8
    max_left = padded_w - target_w  # 8

    # Run many trials and verify bounds
    for _ in range(200):
        top, left = _random_crop_region(padded_h, padded_w, target_h, target_w)
        assert 0 <= top <= max_top, f"top={top} out of range [0, {max_top}]"
        assert 0 <= left <= max_left, f"left={left} out of range [0, {max_left}]"

    # Verify both endpoints are reachable (statistical test)
    tops = set()
    lefts = set()
    for _ in range(500):
        t, l = _random_crop_region(padded_h, padded_w, target_h, target_w)
        tops.add(t)
        lefts.add(l)

    assert 0 in tops, "Position 0 should be reachable"
    assert max_top in tops, f"Position {max_top} should be reachable"
    assert 0 in lefts, "Position 0 should be reachable"
    assert max_left in lefts, f"Position {max_left} should be reachable"

    # Edge case: when padded == target, only one valid position
    top, left = _random_crop_region(32, 32, 32, 32)
    assert top == 0 and left == 0, "Only valid position when padded == target"

    print("✅ _random_crop_region works correctly!")

if __name__ == "__main__":
    test_unit_random_crop_region()


# %% [markdown]
r"""
### RandomCrop: Composing Pad, Sample, and Extract

Now we combine our two helpers into the complete RandomCrop transform.
The `__call__` method simply orchestrates three clear steps:

$$\underbrace{\mathbf{I}}_{\mathbb{R}^{H \times W}} \xrightarrow{\text{\_pad\_image}} \underbrace{\mathbf{I}_{\text{pad}}}_{\mathbb{R}^{(H+2p) \times (W+2p)}} \xrightarrow{\text{\_random\_crop\_region}} \underbrace{(\text{top}, \text{left})}_{\text{Sampling}} \xrightarrow{\text{slice}} \underbrace{\mathbf{I}_{\text{crop}}}_{\mathbb{R}^{H \times W}}$$

Each step does ONE thing. The composition function wires them together.
"""

# %% nbgrader={"grade": false, "grade_id": "dataloader-random-crop", "solution": true}
#| export

class RandomCrop:
    """
    Randomly crop image after padding.

    This is the standard augmentation for CIFAR-10:
    1. Pad image by `padding` pixels on each side
    2. Randomly crop back to original size

    This simulates small translations in the image, forcing the model
    to recognize objects regardless of their exact position.

    Args:
        size: Output crop size (int for square, or tuple (H, W))
        padding: Pixels to pad on each side before cropping (default: 4)
        layout: HW, CHW, or HWC. None uses legacy inference (first dimension
            <= 4 means CHW). Specify HWC for short images or CHW for > 4 channels.
    """

    def __init__(self, size: Union[int, Tuple[int, int]], padding: int = 4,
                 layout: Optional[str] = None) -> None:
        """
        Initialize RandomCrop.

        TODO: Store crop parameters

        APPROACH:
        1. Convert size to tuple if it's an int (for square crops)
        2. Store size, padding, and optional explicit layout as instance variables

        EXAMPLE:
        >>> crop = RandomCrop(32, padding=4)  # CIFAR-10 standard
        >>> # Pads to 40x40, then crops back to 32x32

        HINT: Handle both int and tuple sizes for flexibility
        """
        ### BEGIN SOLUTION role="scaffold"
        if isinstance(size, (int, np.integer)):
            self.size = (int(size), int(size))
        else:
            self.size = size
        if layout not in (None, "HW", "CHW", "HWC"):
            raise ValueError(
                f"Invalid image layout: {layout}\n"
                f"  ❌ layout must be HW, CHW, HWC, or None\n"
                f"  💡 HW is grayscale, CHW is channels-first, and HWC is channels-last\n"
                f"  🔧 Set layout='HWC' for channels-last images or layout='CHW' for channels-first images"
            )
        self.layout = layout
        self.padding = padding
        ### END SOLUTION

    def __call__(self, x: Union[Tensor, np.ndarray]) -> Union[Tensor, np.ndarray]:
        """
        Apply random crop after padding.

        Composes _pad_image and _random_crop_region to perform:
        1. Pad the image with zeros on spatial dimensions
        2. Sample a random crop position
        3. Extract the crop and return

        TODO: Compose _pad_image → _random_crop_region → slice extraction

        APPROACH:
        1. Unwrap Tensor if needed, get raw numpy array
        2. Call _pad_image(data, self.padding) to pad spatial dims
        3. Determine padded spatial dimensions (H, W) based on format
        4. Call _random_crop_region(padded_h, padded_w, target_h, target_w)
        5. Slice the padded array at (top, left) for target size
        6. Re-wrap as Tensor if input was Tensor

        EXAMPLE:
        >>> crop = RandomCrop(32, padding=4)
        >>> img = rng.standard_normal((3, 32, 32))
        >>> out = crop(img)
        >>> print(out.shape)  # (3, 32, 32)

        HINT: The slicing pattern differs by format:
          2D:  padded[top:top+h, left:left+w]
          CHW: padded[:, top:top+h, left:left+w]
          HWC: padded[top:top+h, left:left+w, :]
        """
        ### BEGIN SOLUTION role="scaffold"
        is_tensor = isinstance(x, Tensor)
        data = x.data if is_tensor else x

        target_h, target_w = self.size

        # Step 1: Pad the image (handles format detection internally)
        padded = _pad_image(data, self.padding, self.layout)

        # Step 2: Determine padded spatial dims and sample crop position
        if data.ndim == 2:
            padded_h, padded_w = padded.shape
            top, left = _random_crop_region(padded_h, padded_w, target_h, target_w)
            cropped = padded[top:top + target_h, left:left + target_w]
        elif self.layout == "CHW" or (self.layout is None and data.shape[0] <= 4):
            # Channels-first: (C, H, W)
            padded_h, padded_w = padded.shape[1], padded.shape[2]
            top, left = _random_crop_region(padded_h, padded_w, target_h, target_w)
            cropped = padded[:, top:top + target_h, left:left + target_w]
        else:
            # Channels-last: (H, W, C)
            padded_h, padded_w = padded.shape[0], padded.shape[1]
            top, left = _random_crop_region(padded_h, padded_w, target_h, target_w)
            cropped = padded[top:top + target_h, left:left + target_w, :]

        return Tensor(cropped) if is_tensor else cropped
        ### END SOLUTION

# %% [markdown]
r"""
### Compose: Chaining Transforms

Augmentations are rarely used alone. `Compose` takes a list of transforms and
applies them in order, passing each output to the next, so a pipeline such as
"flip, then crop" becomes one callable a Dataset can apply in `__getitem__` each time it serves a sample.
"""

# %% nbgrader={"grade": false, "grade_id": "compose", "solution": false}
#| export
class Compose:
    """
    Compose multiple transforms into a pipeline.

    Applies transforms in sequence, passing output of each
    as input to the next.

    Args:
        transforms: List of transform callables
    """

    def __init__(self, transforms: List[Callable]) -> None:
        """
        Initialize Compose with list of transforms.

        EXAMPLE:
        >>> transforms = Compose([
        ...     RandomHorizontalFlip(0.5),
        ...     RandomCrop(32, padding=4)
        ... ])
        """
        self.transforms = transforms

    def __call__(self, x: Union[Tensor, np.ndarray]) -> Union[Tensor, np.ndarray]:
        """Apply all transforms in sequence."""
        for transform in self.transforms:
            x = transform(x)
        return x


# %% [markdown]
r"""
### 🧪 Unit Test: Data Augmentation Transforms

This test validates our augmentation implementations.

**What we're testing**: RandomHorizontalFlip, RandomCrop, Compose pipeline
**Why it matters**: Augmentation is critical for training models that generalize
**Expected**: Correct shapes, transforms applied in order, and crops that move
"""

# %% nbgrader={"grade": true, "grade_id": "test-augmentation", "locked": true, "points": 0}


def test_unit_augmentation():
    """🧪 Test data augmentation transforms."""
    print("🧪 Unit Test: Data Augmentation...")

    # Test 1: RandomHorizontalFlip
    print("  Testing RandomHorizontalFlip...")
    flip = RandomHorizontalFlip(p=1.0)  # Always flip for deterministic test

    img = np.array([[1, 2, 3], [4, 5, 6]])  # 2x3 image
    flipped = flip(img)
    expected = np.array([[3, 2, 1], [6, 5, 4]])
    assert np.array_equal(flipped, expected), f"Flip failed: {flipped} vs {expected}"

    # Test never flip
    no_flip = RandomHorizontalFlip(p=0.0)
    unchanged = no_flip(img)
    assert np.array_equal(unchanged, img), "p=0 should never flip"

    # Test 2: RandomCrop shape preservation
    print("  Testing RandomCrop...")
    crop = RandomCrop(32, padding=4)

    # Test with (C, H, W) format (CIFAR-10 style)
    img_chw = rng.standard_normal((3, 32, 32))
    cropped = crop(img_chw)
    assert cropped.shape == (3, 32, 32), f"CHW crop shape wrong: {cropped.shape}"

    # Test with (H, W) format
    img_hw = rng.standard_normal((28, 28))
    crop_hw = RandomCrop(28, padding=4)
    cropped_hw = crop_hw(img_hw)
    assert cropped_hw.shape == (28, 28), f"HW crop shape wrong: {cropped_hw.shape}"

    # Test 3: Compose pipeline
    print("  Testing Compose...")
    transforms = Compose([
        RandomHorizontalFlip(p=0.5),
        RandomCrop(32, padding=4)
    ])

    img = rng.standard_normal((3, 32, 32))
    augmented = transforms(img)
    assert augmented.shape == (3, 32, 32), f"Compose output shape wrong: {augmented.shape}"

    # Compose must apply its transforms in order: (3 + 1) * 2, not 3 * 2 + 1
    in_order = Compose([lambda v: v + 1, lambda v: v * 2])(np.array([3]))
    assert in_order[0] == 8, f"Compose should apply transforms left to right, got {in_order[0]}"

    # A crop must be a window of the padded image, and the window must move
    small = np.arange(1, 17).reshape(4, 4)
    padded = np.pad(small, 2)
    windows = {padded[t:t + 4, l:l + 4].tobytes() for t in range(5) for l in range(5)}
    crops = {np.asarray(RandomCrop(4, padding=2)(small)).astype(padded.dtype).tobytes() for _ in range(50)}
    assert crops <= windows, "Every crop should be a contiguous window of the padded image"
    assert len(crops) > 1, "Repeated crops should land on different windows"

    # Test 4: Transforms work with Tensor
    print("  Testing Tensor compatibility...")
    tensor_img = Tensor(rng.standard_normal((3, 32, 32)))

    flip_result = RandomHorizontalFlip(p=1.0)(tensor_img)
    assert isinstance(flip_result, Tensor), "Flip should return Tensor when given Tensor"

    crop_result = RandomCrop(32, padding=4)(tensor_img)
    assert isinstance(crop_result, Tensor), "Crop should return Tensor when given Tensor"

    # Test 5: Randomness verification
    print("  Testing randomness...")
    flip_random = RandomHorizontalFlip(p=0.5)

    # Run many times and check we get both outcomes
    flips = 0
    no_flips = 0
    test_img = np.array([[1, 2]])

    for _ in range(100):
        result = flip_random(test_img)
        if np.array_equal(result, np.array([[2, 1]])):
            flips += 1
        else:
            no_flips += 1

    # With p=0.5, we should get roughly 50/50 (allow for randomness)
    assert flips > 20 and no_flips > 20, f"Flip randomness seems broken: {flips} flips, {no_flips} no-flips"

    print("✅ Data Augmentation works correctly!")

if __name__ == "__main__":
    test_unit_augmentation()

# %% [markdown]
r"""
## 🔧 Integration: Working with Real Datasets

Now that you've built the DataLoader abstraction, you're ready to use it with real data!

### Using Real Datasets: The TinyTorch Approach

TinyTorch separates **mechanics** (this module) from **application** (examples/milestones):

| Layer | Scope | Key Abstractions & Datasets | Systems Purpose |
| :--- | :--- | :--- | :--- |
| **Mechanics** | `tinytorch.core.dataloader` | `Dataset`, `TensorDataset`, `DataLoader` | Core iteration, chunking, and memory layout |
| **Application** | `milestones/` & `datasets/` | `TinyDigits` ($8 \times 8$), MNIST ($28 \times 28$), CIFAR-10 ($32 \times 32 \times 3$) | End-to-end model training workflows |

### Understanding Image Data

**What does image data actually look like?**

Images are 2D arrays of numbers (pixel intensities). Here are actual $8 \times 8$ grayscale handwritten digits:

$$\begin{array}{ccc}
\mathbf{\text{Digit 5}} & \mathbf{\text{Digit 3}} & \mathbf{\text{Digit 8}} \\
\begin{bmatrix}
0 & 0 & 12 & 13 & 5 & 0 & 0 & 0 \\
0 & 0 & 13 & 15 & 10 & 0 & 0 & 0 \\
0 & 3 & 15 & 13 & 16 & 7 & 0 & 0 \\
0 & 8 & 13 & 6 & 15 & 4 & 0 & 0 \\
0 & 0 & 0 & 6 & 16 & 5 & 0 & 0 \\
0 & 0 & 5 & 15 & 16 & 9 & 0 & 0 \\
0 & 0 & 9 & 16 & 9 & 0 & 0 & 0 \\
0 & 0 & 0 & 0 & 0 & 0 & 0 & 0
\end{bmatrix} &
\begin{bmatrix}
0 & 0 & 11 & 12 & 0 & 0 & 0 & 0 \\
0 & 2 & 16 & 16 & 16 & 7 & 0 & 0 \\
0 & 0 & 8 & 16 & 8 & 0 & 0 & 0 \\
0 & 0 & 0 & 12 & 13 & 0 & 0 & 0 \\
0 & 0 & 1 & 16 & 15 & 9 & 0 & 0 \\
0 & 0 & 14 & 16 & 16 & 16 & 7 & 0 \\
0 & 5 & 16 & 8 & 8 & 16 & 0 & 0 \\
0 & 3 & 16 & 16 & 16 & 12 & 0 & 0
\end{bmatrix} &
\begin{bmatrix}
0 & 0 & 10 & 14 & 8 & 1 & 0 & 0 \\
0 & 0 & 16 & 15 & 15 & 9 & 0 & 0 \\
0 & 0 & 15 & 5 & 5 & 13 & 0 & 0 \\
0 & 1 & 16 & 5 & 5 & 13 & 0 & 0 \\
0 & 6 & 16 & 16 & 16 & 16 & 1 & 0 \\
1 & 16 & 3 & 1 & 1 & 15 & 1 & 0 \\
0 & 9 & 16 & 16 & 16 & 15 & 0 & 0 \\
0 & 0 & 0 & 0 & 0 & 0 & 0 & 0
\end{bmatrix}
\end{array}$$

**Shape transformations in DataLoader:**

$$\begin{aligned}
\mathbf{\text{Individual Sample (from Dataset):}} \quad & \mathbf{x}_i \in \mathbb{R}^{8 \times 8}, \quad y_i \in \{0, \dots, 9\} \\
\mathbf{\text{Collated Batch (batch size } B = 32\text{):}} \quad & \mathbf{X}_{\text{batch}} \in \mathbb{R}^{32 \times 8 \times 8}, \quad \mathbf{y}_{\text{batch}} \in \mathbb{R}^{32}
\end{aligned}$$

This is what your model sees during training!

### Quick Start with Real Data

**Tiny Datasets (ships with TinyTorch):**
```python
# 8×8 handwritten digits, ships with TinyTorch, no download
import pickle
from pathlib import Path

# You work in modules/05_dataloader/, so resolve the dataset from the project
# root rather than the current directory (the same approach
# milestones/04_1998_cnn/01_lecun_tinydigits.py takes).
project_root = next(p for p in [Path.cwd(), *Path.cwd().parents]
                    if (p / "datasets" / "tinydigits").is_dir())

with open(project_root / "datasets" / "tinydigits" / "train.pkl", 'rb') as f:
    data = pickle.load(f)
images = Tensor(data['images'])  # (1000, 8, 8) float32
labels = Tensor(data['labels'])  # (1000,) float32

dataset = TensorDataset(images, labels)
loader = DataLoader(dataset, batch_size=32, shuffle=True)

# Each batch contains real digit images!
for batch_images, batch_labels in loader:
    # batch_images: (32, 8, 8) - 32 digit images
    # batch_labels: (32,) - their labels (0-9)
    break
```

**Full Datasets (for serious training):**
```python
# milestones/data_manager.py: DatasetManager.get_mnist() and
# DatasetManager.get_cifar10() download the full sets
# milestones/04_1998_cnn/02_lecun_cifar10.py shows them feeding a DataLoader
```

### What You've Accomplished

You've built the **data loading infrastructure** that powers all modern ML:
- ✅ Dataset abstraction (universal interface)
- ✅ TensorDataset (in-memory efficiency)
- ✅ DataLoader (batching, shuffling, iteration)
- ✅ Data Augmentation (RandomHorizontalFlip, RandomCrop, Compose)

**Next steps:** Apply your DataLoader and augmentation to real datasets in the milestones!

**Real-world connection:** You've implemented the same patterns as:
- PyTorch's `torch.utils.data.DataLoader`
- PyTorch's `torchvision.transforms`
- TensorFlow's `tf.data.Dataset`
- Production ML pipelines everywhere
"""


# %% [markdown]
r"""
### Common Pitfalls and Best Practices

Before we move to integration testing, let's cover common mistakes students and practitioners make with data loading:

### Common Mistakes to Avoid

**1. Forgetting to Shuffle Training Data**
```python
# ❌ WRONG - No shuffling means same batches every epoch
train_loader = DataLoader(train_dataset, batch_size=32, shuffle=False)

# ✅ CORRECT - Shuffle for training, but not for validation
train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)
```
**Why it matters:** Without shuffling, your model sees the same batch combinations every epoch, which can introduce ordering effects. Shuffling does not by itself prevent overfitting.

**2. Batch Size Too Large (Out of Memory)**
```python
# ❌ WRONG - Batch size might exceed GPU memory
loader = DataLoader(dataset, batch_size=1024)  # Might cause OOM!

# ✅ CORRECT - Start small and increase gradually
loader = DataLoader(dataset, batch_size=32)    # Safe starting point
# Monitor GPU memory, then try 64, 128, etc.
```
**Why it matters:** Batch size directly determines peak memory usage. Too large = crash. Too small = slow training.

**3. Improper Train/Validation Split**
```python
# ❌ WRONG - Validation data leaking into training
all_data = dataset
train_loader = DataLoader(all_data, batch_size=32, shuffle=True)  # No split!

# ✅ CORRECT - Separate train and validation
train_size = int(0.8 * len(dataset))
train_data = TensorDataset(images[:train_size], labels[:train_size])
val_data = TensorDataset(images[train_size:], labels[train_size:])
train_loader = DataLoader(train_data, batch_size=32, shuffle=True)
val_loader = DataLoader(val_data, batch_size=32, shuffle=False)
```
**Why it matters:** Using the same data for training and validation gives falsely optimistic performance metrics.

**4. Not Handling Uneven Batches**
```python
# Dataset with 1000 samples, batch_size=128
# Creates: [128, 128, 128, 128, 128, 128, 128, 104] samples per batch
# Your model must handle variable batch sizes!

# Example: Don't assume batch_size in forward pass
def forward(self, x):
    batch_size = x.shape[0]  # ✅ Get actual batch size
    # Don't hardcode: batch_size = 128  # ❌ Breaks on last batch
```

### Best Practices for Production

**1. Batch Size Selection Strategy**

| Step | Action | Decision Criterion | Target Outcome |
| :---: | :--- | :--- | :--- |
| **1** | **Initialize Baseline** | Start at $B = 32$ | Safe baseline for modern accelerators |
| **2** | **Profile Resident Memory** | Measure peak allocator footprint | Determine device memory headroom |
| **3** | **Scale Batch Dimension** | Memory $< 75\% \implies B \leftarrow 2B$<br>Memory $> 85\% \implies$ keep or reduce | Maximize compute density while avoiding OOM |
| **4** | **Convergence Tuning** | Adjust learning rate proportionally ($\eta \propto \sqrt{B}$ or $B$) | Maintain optimization stability |

**2. Data Augmentation Placement**
- **Option A:** In Dataset's `__getitem__` (random crop, flip, etc.)
- **Option B:** After DataLoader in training loop (batch-level operations)
- **Rule:** Image-level augmentation in Dataset, batch-level in loop

**3. Shuffling Strategy**
- **Training:** Always shuffle (`shuffle=True`)
- **Validation:** Never shuffle (`shuffle=False`)
- **Testing:** Never shuffle (`shuffle=False`)
- **Reason:** Validation/test need reproducible metrics

**4. Memory-Constrained Scenarios**

With larger batch sizes, you process more data per step, but large batches may not fit in memory. When that happens, techniques like gradient accumulation can simulate larger batches using smaller ones that fit. For now, just choose a batch size that fits comfortably in your available memory.

These patterns will save you hours of debugging and help you build robust data pipelines!
"""

# %% [markdown]
r"""
### Bringing It Together

Let's test how our DataLoader integrates with a complete training workflow, simulating real ML pipeline usage.
"""

# %% [markdown]
r"""
### 🧪 Unit Test: Training Workflow

**What we're testing**: Batches from a train/val split, as a training loop would consume them
**Why it matters**: DataLoader must work seamlessly in real training pipelines
**Expected**: All samples processed correctly with proper batch shapes
"""

# %% nbgrader={"grade": true, "grade_id": "integration-test", "locked": true, "points": 0}
def test_unit_training_integration():
    """🧪 Test DataLoader integration with training workflow."""
    print("🧪 Unit Test: Training Workflow...")

    # Create a realistic dataset
    num_samples = 1000
    num_features = 20
    num_classes = 5

    # Synthetic classification data
    features = Tensor(rng.standard_normal((num_samples, num_features)))
    labels = Tensor(rng.integers(0, num_classes, num_samples))

    dataset = TensorDataset(features, labels)

    # Create train/val splits
    train_size = int(0.8 * len(dataset))

    # Manual split (in production, you'd use proper splitting utilities)
    train_indices = list(range(train_size))
    val_indices = list(range(train_size, len(dataset)))

    # Create subset datasets
    train_samples = [dataset[i] for i in train_indices]
    val_samples = [dataset[i] for i in val_indices]

    # Convert back to tensors for TensorDataset
    train_features = Tensor(np.stack([sample[0].data for sample in train_samples]))
    train_labels = Tensor(np.stack([sample[1].data for sample in train_samples]))
    val_features = Tensor(np.stack([sample[0].data for sample in val_samples]))
    val_labels = Tensor(np.stack([sample[1].data for sample in val_samples]))

    train_dataset = TensorDataset(train_features, train_labels)
    val_dataset = TensorDataset(val_features, val_labels)

    # Create DataLoaders
    batch_size = 32
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    print("📊 Dataset splits:")
    print(f"  Training: {len(train_dataset)} samples, {len(train_loader)} batches")
    print(f"  Validation: {len(val_dataset)} samples, {len(val_loader)} batches")

    # Simulate training loop
    print("\n🏃 Simulated Training Loop:")

    epoch_samples = 0
    batch_count = 0

    for batch_idx, (batch_features, batch_labels) in enumerate(train_loader):
        batch_count += 1
        epoch_samples += len(batch_features.data)

        # Simulate forward pass (just check shapes)
        assert batch_features.data.shape[0] <= batch_size, "Batch size exceeded"
        assert batch_features.data.shape[1] == num_features, "Wrong feature count"
        assert len(batch_labels.data) == len(batch_features.data), "Mismatched batch sizes"

        if batch_idx < 3:  # Show first few batches
            print(f"  Batch {batch_idx + 1}: {batch_features.data.shape[0]} samples")

    print(f"  Total: {batch_count} batches, {epoch_samples} samples processed")

    # Validate that all samples were seen
    assert epoch_samples == len(train_dataset), f"Expected {len(train_dataset)}, processed {epoch_samples}"

    # The validation loader never shuffles, so it returns the split unchanged
    val_seen = np.concatenate([batch[0].data for batch in val_loader])
    assert np.array_equal(val_seen, val_features.data), "Validation batches should cover the split in order"

    print("✅ Training integration works correctly!")

if __name__ == "__main__":
    test_unit_training_integration()

# %% [markdown]
r"""
## 📊 Systems Analysis: Data Pipeline Performance

Now let's understand data pipeline performance like production ML engineers. Understanding where time and memory go is crucial for building systems that scale.

<p align="center">
  <img src="dataloader_copies_pipeline.svg" width="680" alt="Host Memory Copies vs Pinned DMA Double-Buffering">
</p>

### The Performance Question: Where Does Time Go?

In a typical training step, time is split between host data preparation and accelerator computation:

$$T_{\text{step}} = T_{\text{load}} + T_{\text{compute}}$$

| Pipeline Regime | Latency Relation | System Bottleneck | Mitigation Strategy |
| :--- | :--- | :--- | :--- |
| **Data-Starved (I/O Bound)** | $T_{\text{load}} > T_{\text{compute}}$ | Host CPU / Disk I/O | Prefetching, background workers, and page-locked host buffers the accelerator can copy from without the CPU staging it first |
| **Compute-Bound** | $T_{\text{compute}} > T_{\text{load}}$ | Accelerator arithmetic units | Mixed-precision (FP16/BF16), and merging several small operations into one pass over the data so it is read once instead of repeatedly |
| **Balanced Pipeline** | $T_{\text{load}} \approx T_{\text{compute}}$ | Overlapped Execution | Full saturation of both CPU pipeline and GPU compute |

### Memory Scaling: The Batch Size Trade-off

Batch size creates a fundamental trade-off in resident memory versus hardware execution efficiency:

$$\text{Batch Memory Footprint} = B \times H \times W \times C \times 4\text{ bytes (float32)}$$

Sizes below are for a 28×28 grayscale image ($3{,}136\text{ B}$) and are decimal, so $1\text{ KB} = 10^3$ bytes and $1\text{ MB} = 10^6$ bytes. Every table and analysis cell in this module uses that convention.

| Batch Size $B$ | Memory Footprint | Bytes per Batch | Host Loop Overhead | Accelerator Utilization |
| :---: | :---: | :---: | :--- | :--- |
| **$B = 8$** | $25.1\text{ KB}$ | $8 \times 3{,}136\text{ B}$ | High (many tiny host iterations) | Low (most arithmetic units sit idle) |
| **$B = 64$** | $200.7\text{ KB}$ | $64 \times 3{,}136\text{ B}$ | Moderate (balanced loop overhead) | High (enough parallel work to keep the accelerator's compute units busy) |
| **$B = 512$** | $1.61\text{ MB}$ | $512 \times 3{,}136\text{ B}$ | Minimal (few large matrix multiplications) | Maximum (saturates peak memory bandwidth) |

### Shuffling Overhead Analysis

Shuffling seems simple, but let's measure its real systems cost:

| Operation | Complexity | Memory Allocation | Implementation Mechanism |
| :--- | :---: | :---: | :--- |
| **1. Index Generation** | $O(N)$ | $\approx 36 N\text{ bytes}$ | Allocates `list(range(N))` in CPython |
| **2. Fisher-Yates Shuffle** | $O(N)$ | $0\text{ bytes}$ | In-place random pointer swapping |
| **3. Sample Access** | $O(D)$ | $4D\text{ bytes}$ | Copies one row into a new Tensor |
| **4. Collation Buffer** | $O(B \times D)$ | $4 B D\text{ bytes}$ | Contiguous float32 array allocated per batch |

For $50,000$ samples: approximately $36 \times 50,000 \approx 1.8\text{ MB}$ for indices, which is negligible compared to model parameters and feature tensors.

### Pipeline Bottleneck Identification

We'll measure three critical metrics:

1. **Throughput**: Samples processed per second
2. **Memory Usage**: The size of the batches the loader hands over
3. **Overhead**: Time spent collating samples into batches

The loop does no model work, so these numbers describe the loader alone. Set them against the time of one training step to learn which of the two limits you.
"""

# %%
def analyze_dataloader_performance():
    """📊 Analyze DataLoader performance characteristics."""
    print("📊 Analyzing DataLoader Performance...")

    # Create test dataset of varying sizes
    sizes = [1000, 5000, 10000]
    batch_sizes = [16, 64, 256]

    print("\n🔍 Batch Size vs Loading Time:")

    for size in sizes:
        # Create synthetic dataset
        features = Tensor(rng.standard_normal((size, 100)))  # 100 features
        labels = Tensor(rng.integers(0, 10, size))
        dataset = TensorDataset(features, labels)

        print(f"\nDataset size: {size} samples")

        for batch_size in batch_sizes:
            # Time data loading
            loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)

            start_time = time.perf_counter()
            batch_count = 0
            for batch in loader:
                batch_count += 1
            end_time = time.perf_counter()

            elapsed = end_time - start_time
            throughput = f"{size / elapsed:,.0f} samples/sec" if elapsed > 0 else "throughput unmeasurable"

            print(f"  Batch size {batch_size:3d}: {elapsed:.3f}s ({throughput})")

    # Analyze shuffle overhead
    print("\n🔄 Shuffle Overhead Analysis:")

    dataset_size = 10000
    features = Tensor(rng.standard_normal((dataset_size, 50)))
    labels = Tensor(rng.integers(0, 5, dataset_size))
    dataset = TensorDataset(features, labels)

    batch_size = 64

    # Time each case five times and keep the fastest, so that other work on the
    # machine does not decide the comparison
    def fastest_pass(loader):
        times = []
        for _ in range(5):
            start_time = time.perf_counter()
            list(loader)
            times.append(time.perf_counter() - start_time)
        return min(times)

    time_no_shuffle = fastest_pass(DataLoader(dataset, batch_size=batch_size, shuffle=False))
    time_shuffle = fastest_pass(DataLoader(dataset, batch_size=batch_size, shuffle=True))

    print(f"  No shuffle: {time_no_shuffle:.3f}s")
    print(f"  With shuffle: {time_shuffle:.3f}s")
    if time_no_shuffle > 0 and time_shuffle > 0:
        shuffle_overhead = ((time_shuffle - time_no_shuffle) / time_no_shuffle) * 100
        print(f"  Shuffle overhead: {shuffle_overhead:.1f}%")
    else:
        print("  Shuffle overhead: unmeasurable (nonpositive clock interval)")

    print("\n💡 Key Insights:")
    print("• Larger batch sizes reduce per-sample overhead")
    print("• Shuffle adds minimal overhead for reasonable dataset sizes")
    print("• Memory usage scales linearly with batch size")
    print("🚀 Production tip: Balance batch size with GPU memory limits")


def analyze_memory_usage():
    """📊 Analyze memory usage patterns in data loading."""
    print("\n📊 Analyzing Memory Usage Patterns...")

    # Memory usage estimation
    def estimate_memory_mb(batch_size, feature_size, dtype_bytes=4):
        """Estimate memory usage for a batch, in decimal MB (1 MB = 10^6 bytes)."""
        return (batch_size * feature_size * dtype_bytes) / 1_000_000

    # Units: this module reports decimal KB/MB (10^3 / 10^6 bytes) everywhere,
    # matching the batch-memory table in the systems section above.
    print("\n💾 Memory Usage by Batch Configuration (decimal MB, 1 MB = 10^6 B):")

    feature_sizes = [784, 3072, 150528]  # MNIST, CIFAR-10, ImageNet-like
    feature_names = ["MNIST (28×28)", "CIFAR-10 (32×32×3)", "ImageNet (224×224×3)"]
    batch_sizes = [1, 32, 128, 512]

    for feature_size, name in zip(feature_sizes, feature_names):
        print(f"\n{name}:")
        for batch_size in batch_sizes:
            memory_mb = estimate_memory_mb(batch_size, feature_size)
            print(f"  Batch {batch_size:3d}: {memory_mb:6.1f} MB")

    print("\n🎯 Memory Trade-offs:")
    print("• Larger batches: More memory, better GPU utilization")
    print("• Smaller batches: Less memory, more noisy gradients")
    print("• Sweet spot: Usually 32-128 depending on model size")

    # Demonstrate actual memory usage with our tensors
    print("\n📊 Actual Tensor Memory Usage:")

    # Create different sized tensors
    tensor_small = Tensor(rng.standard_normal((32, 784)))    # Small batch
    tensor_large = Tensor(rng.standard_normal((512, 784)))   # Large batch

    # Measure actual memory (data array + object overhead)
    small_bytes = tensor_small.data.nbytes
    large_bytes = tensor_large.data.nbytes

    # Also measure Python object overhead
    small_total = sys.getsizeof(tensor_small.data) + sys.getsizeof(tensor_small)
    large_total = sys.getsizeof(tensor_large.data) + sys.getsizeof(tensor_large)

    print("  Small batch (32×784):")
    print(f"    - Data only: {small_bytes / 1000:.1f} KB")
    print(f"    - With object overhead: {small_total / 1000:.1f} KB")
    print("  Large batch (512×784):")
    print(f"    - Data only: {large_bytes / 1000:.1f} KB")
    print(f"    - With object overhead: {large_total / 1000:.1f} KB")
    print(f"  Ratio: {large_bytes / small_bytes:.1f}× (data scales linearly)")

    print("\n🎯 Memory Optimization Tips:")
    print("• Object overhead becomes negligible with larger batches")
    print("• Use float32 instead of float64 to halve memory usage")
    print("• Consider gradient accumulation for effective larger batches")


def analyze_collation_overhead():
    """📊 Analyze the cost of collating samples into batches."""
    print("\n📊 Analyzing Collation Overhead...")

    # Test different batch sizes to see collation cost
    dataset_size = 1000
    feature_size = 100
    features = Tensor(rng.standard_normal((dataset_size, feature_size)))
    labels = Tensor(rng.integers(0, 10, dataset_size))
    dataset = TensorDataset(features, labels)

    print("\n⚡ Collation Time by Batch Size:")

    # _collate_batch calls np.stack once per tensor position, so the number of
    # calls per batch is fixed by the sample shape, not by the batch size.
    stacks_per_batch = len(dataset[0])

    for batch_size in [8, 32, 128, 512]:
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)

        start_time = time.perf_counter()
        for batch in loader:
            pass  # Just iterate, measuring collation overhead
        total_time = time.perf_counter() - start_time

        batches = len(loader)
        time_per_batch = (total_time / batches) * 1000  # Convert to ms
        stack_calls = stacks_per_batch * batches
        bytes_per_stack = batch_size * feature_size * 4

        print(f"  Batch size {batch_size:3d}: {time_per_batch:.2f}ms per batch "
              f"({batches} batches, {stack_calls} np.stack calls, "
              f"{bytes_per_stack:,}B per feature stack)")

    print("\n💡 Collation Insights:")
    print(f"• np.stack runs once per tensor position ({stacks_per_batch} calls per batch) at every batch size")
    print("• Larger batches therefore make FEWER total stack calls, not more")
    print("• Per-batch time still rises, because each stack copies proportionally more bytes")
    print("• Optimal: Balance between batch size and iteration overhead")



if __name__ == "__main__":
    analyze_dataloader_performance()
    analyze_memory_usage()
    analyze_collation_overhead()

# %% [markdown]
r"""
## 🧪 Module Integration Test

Final validation that everything works together correctly before module completion.
"""

# %% nbgrader={"grade": true, "grade_id": "module-integration", "locked": true, "points": 20}
def test_module():
    """🧪 Module Test: Complete Integration

    Comprehensive test of entire module functionality.

    This final test runs before module summary to ensure:
    - All unit tests pass
    - Functions work together correctly
    - Module is ready for integration with TinyTorch
    """
    print("🧪 RUNNING MODULE INTEGRATION TEST")
    print("=" * 50)

    # Run all unit tests
    print("Running unit tests...")
    test_unit_dataset()
    test_unit_tensordataset()
    test_unit_dataloader()
    test_unit_dataloader_deterministic()
    test_unit_pad_image()
    test_unit_random_crop_region()
    test_unit_augmentation()

    print("\nRunning integration scenarios...")

    # Test complete workflow
    test_unit_training_integration()

    # Test augmentation with DataLoader
    print("🧪 Integration Test: Augmentation with DataLoader...")

    # Create dataset with augmentation
    train_transforms = Compose([
        RandomHorizontalFlip(0.5),
        RandomCrop(8, padding=2)  # Small images for test
    ])

    # Simulate CIFAR-style images (C, H, W)
    images = rng.standard_normal((100, 3, 8, 8))
    labels = rng.integers(0, 10, 100)

    # Transform on every access, so each epoch can see fresh random views.
    class AugmentedDataset(Dataset):
        def __len__(self):
            return len(images)

        def __getitem__(self, idx):
            return Tensor(train_transforms(images[idx])), Tensor(labels[idx])

    dataset = AugmentedDataset()
    loader = DataLoader(dataset, batch_size=16, shuffle=True)

    batch_count = 0
    for batch_x, batch_y in loader:
        assert batch_x.shape[1:] == (3, 8, 8), f"Augmented batch shape wrong: {batch_x.shape}"
        batch_count += 1

    assert batch_count > 0, "DataLoader should produce batches"
    print("✅ Augmentation + DataLoader integration works!")

    print("\n" + "=" * 50)
    print("🎉 ALL TESTS PASSED! Module ready for export.")
    print("Run: tito module complete 05")

# %% [markdown]
r"""
## 🤔 ML Systems Reflection Questions

Answer these to deepen your understanding of data loading and its systems implications:

### Question 1: The Batch Memory Budget
**Question**: You're loading a large image dataset. Each image is a tensor of shape (3, 224, 224) stored as float32 (4 bytes per value). Your batch size is 256.

- How much memory does one image require? _____
- How much memory does one batch of 256 images require? _____
- If your machine has 16GB of RAM and you need room for the model and other data, what's a reasonable maximum batch size? _____
- If your disk reads at 500 MB/s, how long does it take to load one batch from disk (assuming raw uncompressed data)? _____

**Work it out:**
- One image: 3 x 224 x 224 x 4 bytes = _____ bytes (~_____ KB)
- One batch: 256 x _____ KB = _____ MB
- Disk load time: _____ MB / 500 MB/s = _____ seconds

**Systems insight**: Batch size directly determines your memory footprint and data loading time. Choosing the right batch size is fundamentally a memory budgeting problem -- how much of your available RAM can you dedicate to data?

---

### Question 2: To Shuffle or Not to Shuffle?
**Question**: You're training on a medical dataset where samples are ordered by patient (first 1000 samples = Patient A, next 1000 = Patient B, etc.). Consider these scenarios:

| Scenario | Epoch 1 Batch Composition | Epoch 2 Batch Composition | Empirical Risk |
| :--- | :--- | :--- | :--- |
| **Scenario 1: `shuffle=True`** | $[\text{Pt B}, \text{Pt C}, \text{Pt A}, \dots]$ | $[\text{Pt D}, \text{Pt A}, \text{Pt C}, \dots]$ | Uniform patient distribution per gradient step |
| **Scenario 2: `shuffle=False`** | $[\text{Pt A}, \text{Pt A}, \text{Pt A}, \dots]$ | $[\text{Pt A}, \text{Pt A}, \text{Pt A}, \dots]$ | High ordering bias; late batches can overwrite what early ones taught |

**What happens in Scenario 2?**
- The model sees 30+ batches of only Patient A's data first
- It might overfit to Patient A's specific characteristics
- Early batches update weights strongly toward Patient A's patterns
- This is ordering bias, and in the extreme the last patient's batches overwrite what the first patient's batches taught, a failure mode known as catastrophic forgetting

**Your DataLoader's shuffle makes this unlikely by mixing patients across batches!**

**Systems insight**: Shuffling isn't just about randomness. It's about making each batch a random sample of the whole dataset, so the order of the files stops steering the updates.

---

### Question 3: Data Loading Bottlenecks
**Question**: Your program reports these timings per batch:

| Component | Measured Latency | Fractional Time | Primary System Source |
| :--- | :---: | :---: | :--- |
| **Data Loading** | $45\text{ ms}$ | $37.5\%$ | Disk I/O, image decoding, augmentation, collation |
| **Model Computation** | $75\text{ ms}$ | $62.5\%$ | Matrix multiplication forward and backward pass |
| **Total Step** | $120\text{ ms}$ | $100.0\%$ | End-to-end iteration latency |

**Where's the bottleneck?** Apply the pipeline-regime table from the systems section above. Here $T_{\text{compute}} = 75\text{ ms} > T_{\text{load}} = 45\text{ ms}$, so this step is **compute-bound**, not data-starved. Data loading is not the bottleneck.

**So how much is the data pipeline worth?** It owns 37.5% of every step, and that fraction is the ceiling on what any data-loading optimization can return. Overlap the load perfectly with compute and the step falls from 120 ms to 75 ms, a 1.6x speedup. No amount of prefetching beats that, because the 75 ms of compute never goes away.

**What makes up that 37.5%?**
- Disk I/O: Reading images from storage
- Decompression: JPEG/PNG decoding
- Augmentation: Random crops, flips, color jitter
- Collation: Stacking individual samples into batches

**How to fix it:**

**Option 1: Prefetch next batch during computation**
```python
# While the current batch is being processed, load the next batch
DataLoader(..., num_workers=4)  # PyTorch feature
```
Result: Data loading and compute overlap, so the step approaches 75 ms, the 1.6x ceiling

**Option 2: Cache decoded images in memory**
```python
# Decode once, reuse across epochs
cached_dataset = [decode_image(path) for path in paths]
```
Result: Eliminate repeated decode overhead

**Option 3: Skip decoding entirely**
- Pre-convert images to NumPy .npy files, which load straight into an array with no decode step

**In your implementation:** You used TensorDataset with pre-loaded tensors, avoiding I/O entirely! This is why research code often loads MNIST/CIFAR-10 fully into memory.

**Systems insight**: Data loading is often the hidden bottleneck. Profile first, optimize second.

---

### Question 4: Memory Explosion with Large Datasets
**Question**: You're training on 100GB of high-resolution medical scans. Your DataLoader code:

```python
# ❌ This tries to load ALL data into memory!
all_images = Tensor(np.load('100gb_scans.npy'))
dataset = TensorDataset(all_images, labels)
loader = DataLoader(dataset, batch_size=32)
```

**Problem:** This crashes immediately (OOM) because you're loading 100GB into RAM before training even starts!

**Solution: Lazy Loading Dataset**
```python
class LazyImageDataset(Dataset):
    def __init__(self, image_paths, labels):
        self.image_paths = image_paths  # Just store paths (tiny memory)
        self.labels = labels

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        # Load image ONLY when requested (lazy)
        image = load_image(self.image_paths[idx])
        return Tensor(image), Tensor(self.labels[idx])

# Memory usage: only one batch of images (32 here) is loaded at a time!
dataset = LazyImageDataset(paths, labels)
loader = DataLoader(dataset, batch_size=32)
```

**Memory comparison:**
- TensorDataset: 100GB (all data loaded upfront)
- LazyImageDataset: ~500MB (only current batch + buffer)

**Your TensorDataset is perfect for small datasets (MNIST, CIFAR) but won't scale to ImageNet!**

**Systems insight**: For large datasets, load data on-demand rather than upfront. Your Dataset's `__getitem__` is called only when needed, enabling lazy loading patterns.

---

### Question 5: The Shuffle Memory Trap
**Question**: You implement shuffling like this:

```python
def __iter__(self):
    # ❌ This loads ALL data into memory for shuffling!
    all_samples = [self.dataset[i] for i in range(len(self.dataset))]
    random.shuffle(all_samples)

    for i in range(0, len(all_samples), self.batch_size):
        yield self._collate_batch(all_samples[i:i + self.batch_size])
```

**For a 50GB dataset, this requires 50GB RAM just to shuffle!**

**Your implementation is smarter:** it never shuffles the data at all. It
shuffles a list of *integer indices*, then walks that list a batch at a time,
fetching only the samples in the current batch from the dataset. The 50 GB
never has to be resident; only `batch_size` samples are, plus a list of
integers whose size is independent of how large each sample is.

**Memory usage:** At 1 KB per sample, 50 GB is 50 million samples.

- Bad shuffle: 50GB (all samples in memory)
- Your shuffle: approximately 1.8GB (50M Python list entries × ~36 bytes each)

**Why this matters:** Indices are smaller than images, but not free: 100 million
Python list entries require approximately 3.6GB on typical 64-bit CPython.
A NumPy int64 index array would use 800MB; our implementation uses a Python list.
The list is allocated even when `shuffle=False`.

**Systems insight**: Shuffle indices, not data. This is a classic systems pattern, operating on lightweight proxies (indices) rather than expensive objects (actual data).

---

### Bonus Question: Data Pipeline Design Patterns

Your DataLoader implements three fundamental patterns:

**1. Iterator Protocol** (memory efficiency)
```python
for batch in loader:  # Loads one batch at a time, not all batches
    train_step(batch)  # Previous batch memory is freed
```

**2. Lazy Evaluation** (on-demand computation)
```python
dataset[42]  # Computed only when requested, not upfront
```

**3. Separation of Concerns** (modularity)
```python
Dataset:    HOW to access individual samples
DataLoader: HOW to group samples into batches
Training:   WHAT to do with batches
```

These patterns are why the same DataLoader API works whether the dataset holds a thousand samples or far more than fits in memory. Nothing in the interface depends on the dataset's size, because `Dataset` only ever promises one sample at a time.
"""

# %% [markdown]
r"""
## ⭐ Aha Moment: DataLoader Batches Your Data

**What you built:** A complete data loading pipeline with Dataset abstraction, TensorDataset for tensor-based data, and DataLoader with batching and shuffling.

**Why it matters:** Your DataLoader transforms scattered data into organized learning batches.
Every neural network training loop uses this exact pattern to feed data efficiently to the model.
Its batching and iteration interface follows the same pattern used by production frameworks.

Your DataLoader is ready to power neural network training!
"""

# %%
def demo_dataloader():
    """🎯 See your DataLoader batch data correctly."""
    print("🎯 AHA MOMENT: DataLoader Batches Your Data")
    print("=" * 45)

    # Create a dataset
    X = Tensor(rng.standard_normal((100, 64)))
    y = Tensor(np.arange(100))
    dataset = TensorDataset(X, y)

    # Create DataLoader with batching
    loader = DataLoader(dataset, batch_size=32, shuffle=True)

    print(f"Dataset: {len(dataset)} samples")
    print("Batch size: 32")
    print(f"Number of batches: {len(loader)}")

    print("\nBatches:")
    for i, (batch_x, batch_y) in enumerate(loader):
        print(f"  Batch {i+1}: {batch_x.shape[0]} samples, shape {batch_x.shape}")

    print("\n✨ Your DataLoader organizes data for efficient training!")

# %%
if __name__ == "__main__":
    test_module()
    print("\n")
    demo_dataloader()

# %% [markdown]
r"""
## 🚀 MODULE SUMMARY: DataLoader

Congratulations! You've built a complete data loading pipeline for ML training!

### Key Accomplishments
- Built Dataset abstraction and TensorDataset implementation with proper tensor alignment
- Created DataLoader with batching, shuffling, and memory-efficient iteration
- Analyzed data pipeline performance and discovered memory/speed trade-offs
- Learned how to apply DataLoader to real datasets (see examples/milestones)
- All tests pass ✅ (validated by `test_module()`)

### Systems Insights Discovered
- **Batch size directly impacts memory usage and training throughput**
- **Shuffling changes batch composition and reduces ordering effects**
- **Data loading can become a bottleneck without proper optimization**
- **Memory usage scales linearly with batch size and feature dimensions**

The same patterns appear in:
- **PyTorch's DataLoader**: Same interface design for batching and shuffling
- **TensorFlow's Dataset API**: Similar abstraction for data pipeline optimization
- **Production ML**: Essential for handling large-scale training efficiently
- **Research**: Standard foundation for all deep learning experiments

### Ready for Next Steps
Your DataLoader implementation enables efficient training of CNNs and larger models with proper data pipeline management.
Your data pipeline is the input side of every training loop you will write.

Apply your knowledge:
- Milestone 03: Train MLP on TinyDigits
- Milestone 04: Train CNN on CIFAR-10 images

Export with: `tito module complete 05`

**Next**: Module 06 will add autograd, so the batches you just built can actually drive learning!
"""
