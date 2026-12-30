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
# Module 17: Acceleration - Hardware-Aware Optimization

Welcome to Module 17! In this module, we transition from pure mathematical abstractions to silicon-level efficiency: vectorizing operations via BLAS GEMM kernels, analyzing memory traffic savings from operator fusion, implementing cache-aware matrix tiling, and lowering multi-loop 2D convolutions into single matrix multiplies via `im2col` and its backward dual `col2im`.

<div align="center">
  <div align="center">
  <img src="acceleration_blueprint.svg" alt="Acceleration Framework Blueprint" width="380px">
</div>
</div>

## 🔗 Prerequisites & Progress

**You've Built**: Complete neural network foundation with autograd (`06_autograd`), training pipelines (`08_training`), spatial CNNs (`09_convolutions`), profiling diagnostics (`14_profiling`), and model compression (`15_quantization`, `16_compression`).
**You'll Build**: Vectorized BLAS matrix multiplications, intermediate allocation analysis, cache-aware blocked matmul, and a fully differentiable `im2col`/`col2im` convolution engine.
**You'll Enable**: Peak hardware FLOP/s utilization and minimal memory bus stalls for high-throughput edge and server inference.

### Architectural Roadmap

| Tier | Subsystem | Primitives & Capabilities | Status |
| :--- | :--- | :--- | :--- |
| **Modules 01–08** | Foundation Tier | `Tensor`, `Function`, `Linear`, `GELU`, `SGD`, `Adam`, `Trainer` | Completed |
| **Modules 09–13** | Architecture Tier | `Conv2d`, `BPETokenizer`, `EmbeddingLayer`, `MultiHeadAttention`, `GPT` | Completed |
| **Modules 14–16** | Optimization Diagnostics | `Profiler`, `count_flops`, `quantize_int8`, `magnitude_prune`, `KnowledgeDistillation` | Completed |
| **Module 17** | **Hardware Acceleration** | `vectorized_matmul`, `fused_gelu`, `tiled_matmul`, `im2col`, `col2im`, `Im2colConv2dFunction` | **Active Subsystem** |
| **Modules 18–20** | Serving & Capstone | `KVCache`, `CachedAttention`, `BenchmarkSuite`, `BenchmarkReport` | Downstream Consumers |

## 🎯 Learning Objectives

By the end of this module, you will:
1. **Vectorize Matrix Computations**: Leverage underlying BLAS (Basic Linear Algebra Subprograms) GEMM routines for hardware SIMD execution.
2. **Audit Operator Memory Traffic**: Reason about the memory bus footprint of multi-step element-wise pipelines from a byte model, and measure the allocation peaks those pipelines actually produce.
3. **Block a Matrix Multiply for Cache**: Implement tiled matrix multiplication, then measure it against one BLAS call to see what the tiling in a library already does for you.
4. **Lower Convolutions via im2col**: Transform seven nested spatial loops into a single contiguous GEMM, quantifying memory-versus-latency trade-offs.
5. **Differentiate im2col via col2im**: Implement the transpose scatter-add backward pass to train convolutional networks at GEMM speed.

## 📦 Where This Code Lives in the Final Package

**Learning Side:** You work in `modules/17_acceleration/acceleration.ipynb`
**Building Side:** Code exports to `tinytorch.perf.acceleration`

```python
# How to use this module:
from tinytorch.perf.acceleration import (
    vectorized_matmul,     # BLAS GEMM behind a Tensor
    fused_gelu,            # GELU as one compact expression
    unfused_gelu,          # GELU with every intermediate retained
    tiled_matmul,          # cache-blocked matmul
    im2col,                # patch matrix for a convolution
    im2col_conv2d,         # convolution as one matmul (inference)
    col2im,                # scatter-add dual of im2col
    Im2colConv2dFunction,  # the differentiable version
)
```

## 📋 Module Dependencies

**Prerequisites**: Modules 01 (Tensor), 06 (Autograd), 09 (Convolutions), and 14 (Profiling) must be complete

**External Dependencies**:
- `numpy` (vectorized kernels and array operations)
- `time` and `typing` (for timing loops and type hints)
- `tracemalloc` (used only inside an analysis cell)

**TinyTorch Dependencies**:

| Dependency Component | Source Module | Systems Capability Exploited | Integration Role |
| :--- | :--- | :--- | :--- |
| **`Tensor` & `Function`** | Module 01 (`01_tensor`) | Multidimensional data container & computational graph node | Base tensor representations & custom autograd mechanics |
| **`autograd` Engine** | Module 06 (`06_autograd`), loaded with the `tinytorch` package rather than imported by name | Reverse-mode automatic differentiation graph traversal | Backpropagates through `Im2colConv2dFunction` |
| **`Conv2d` Reference** | Module 09 (`09_convolutions`) | Seven-loop explicit spatial convolution kernel | Golden mathematical reference for im2col verification |
| **`Profiler`** | Module 14 (`14_profiling`) | High-resolution microsecond latency and memory benchmarking | Validates acceleration speedup & memory savings |

**Dependency Flow**:
```
Module 01 (Tensor, Function) ──┐
Module 06 (autograd)         ──┤
Module 09 (Conv2d reference) ──┼──→ Module 17 (Acceleration)
Module 14 (Profiler)         ──┘
```
"""

# %% nbgrader={"grade": false, "grade_id": "imports", "solution": false}
#| default_exp perf.acceleration
#| export

import numpy as np
rng = np.random.default_rng(7)
import time
from typing import Optional, Tuple

# Import from TinyTorch package (previous modules must be completed and exported)
from tinytorch.core.tensor import Tensor, Function

# Constants for performance measurement
DEFAULT_WARMUP_ITERATIONS = 2  # Default warmup iterations for timing
DEFAULT_TIMING_ITERATIONS = 5  # Default timing iterations for measurement
BYTES_PER_FLOAT32 = 4  # Standard float32 size in bytes

# %% [markdown]
r"""
## 💡 Introduction: The Performance Challenge & The Roofline Model

Modern deep learning workloads are constrained not only by theoretical FLOP capacity, but by the physical movement of bytes across silicon memory hierarchies. Understanding whether a workload is compute-bound or memory-bound dictates whether optimization requires algorithmic restructuring or memory traffic elimination.

<div align="center">
  <div align="center">
  <img src="roofline_model_performance.svg" alt="Roofline Model Performance Bounds" width="340px">
</div>
</div>

### The Two Fundamental Execution Bottlenecks

| Characteristic | Compute-Bound Regime | Memory-Bound Regime |
| :--- | :--- | :--- |
| **Silicon Limiter** | ALU / Vector / Tensor Core throughput | DRAM / High-Bandwidth Memory (HBM) bus |
| **Typical Operations** | Large GEMMs ($M, N, K \ge 512$), 2D Convolutions, Multi-Head Attention projections | Element-wise activations (GELU, ReLU), LayerNorm, Softmax, Batch Size 1 inference |
| **Hardware State** | Execution units saturated ($100\%$ compute); memory bus partially idle | Compute units stalled waiting for operands; memory bus saturated ($100\%$ bandwidth) |
| **Optimization Strategy** | Vectorization (SIMD/BLAS), systolic tiling, algorithmic lowering (im2col, Winograd) | Operator fusion (Triton/CUDA), buffer elimination, memory coalescing, quantization |

### The Roofline Model Formulation

The Williams et al. Roofline Model establishes the upper bound on attainable execution throughput $P$ as a function of operational arithmetic intensity $\mathcal{I}$:

$$\mathcal{I} = \frac{\text{Work (FLOPs)}}{\text{Memory Traffic (Bytes)}} \quad \left[\frac{\text{FLOP}}{\text{Byte}}\right]$$

$$P_{\text{attainable}} = \min\left( P_{\text{peak}}, \; \beta \times \mathcal{I} \right)$$

where:
- $P_{\text{peak}}$ is the processor's theoretical peak floating-point throughput ($\text{GFLOP/s}$ or $\text{TFLOP/s}$).
- $\beta$ is the processor's sustainable peak memory bandwidth ($\text{GB/s}$).
- The **Ridge Point** $\mathcal{I}^* = \frac{P_{\text{peak}}}{\beta}$ is the lowest arithmetic intensity at which bandwidth no longer caps throughput:
  - If $\mathcal{I} < \mathcal{I}^*$: The kernel is **memory-bound**; adding faster ALUs yields zero speedup.
  - If $\mathcal{I} \ge \mathcal{I}^*$: The kernel is **compute-bound**; peak arithmetic throughput is the ceiling. Real kernels still land below it.

### Arithmetic Intensity Across Core Deep Learning Primitives

| Operation | Arithmetic Formula | FLOP Count | Bytes Transferred (FP32) | Arithmetic Intensity $\mathcal{I}$ | Operational Regime |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Vector Add** | $z = x + y$ ($N$ elements) | $N$ | $3 \times 4N = 12N$ | $\frac{1}{12} \approx 0.083\text{ FLOP/B}$ | Severely Memory-Bound |
| **GELU Activation** | $y = \text{GELU}(x)$ | $\sim 8N$ | $2 \times 4N = 8N$ | $\sim 1.0\text{ FLOP/B}$ | Memory-Bound |
| **LayerNorm** | $\hat{x} = \frac{x - \mu}{\sigma} \gamma + \beta$ | $\sim 7N$ | $2 \times 4N = 8N$ | $\sim 0.88\text{ FLOP/B}$ | Memory-Bound |
| **Matrix Multiply (GEMM)** | $C = A B$ ($N \times N$) | $2 N^3$ | $3 \times 4N^2 = 12 N^2$ | $\frac{N}{6}\text{ FLOP/B}$ | Compute-bound once $\frac{N}{6} \ge \mathcal{I}^*$ |
| **2D Convolution** | $N \times C_{\text{out}} \times H \times W$ | $2 N C_{\text{out}} H W C_{\text{in}} K^2$ | Input bytes only, $4 N C_{\text{in}} H W$ (an upper bound on $\mathcal{I}$) | $\frac{C_{\text{out}} K^2}{2}\text{ FLOP/B}$ | Usually compute-bound |

The convolution row counts only the input read, which is why its intensity is a clean $C_{\text{out}} K^2 / 2$. Counting the output and kernel bytes as well lowers it: for $N = 4$, $C_{\text{in}} = 32$, $C_{\text{out}} = 64$, $32 \times 32$, $K = 3$, the input-only figure is $288\text{ FLOP/B}$ while input $+$ kernel $+$ output gives $91.7\text{ FLOP/B}$. Both are far above any ridge point worth worrying about, so the conclusion survives, but they are not the same number and a byte model has to say which bytes it counts.

<div align="center">
  <div align="center">
  <img src="acceleration_techniques_overview.svg" alt="Acceleration Techniques Overview" width="680px">
</div>
</div>
"""

# %% [markdown]
r"""
## 📐 Foundations: Vectorization, From Loops to Lightning

Hardware vectorization transforms sequential, scalar instruction streams into wide parallel data-path executions across processor ALUs.

### Vector Execution Paradigms

| Execution Model | Hardware Primitive | Vector Width | Operational Mechanism |
| :--- | :--- | :--- | :--- |
| **Scalar (SISD)** | Standard CPU core ALU | 1 element ($32\text{-bit}$) | Single scalar register operand per clock cycle; high branch and loop counter overhead |
| **SIMD Vectorization** | Intel AVX-512 / ARM NEON | 4–16 elements ($128\text{--}512\text{ bits}$) | Single instruction broadcasts across multiple parallel ALU lanes in lockstep |
| **GPU Warp (SIMT)** | NVIDIA Streaming Multiprocessor | 32 threads ($1024\text{ bits}$) | 32 parallel execution threads execute the same instruction over independent data lanes |
| **Tensor Cores** | Systolic Array Matrix Units | $16 \times 16$ tile per instruction | Hardware $4 \times 4 \times 4$ matrix multiply-accumulate ($D = A \cdot B + C$) per clock; a $16 \times 16 \times 16$ warp-level `mma` issues as one instruction and decomposes over several cycles |

### Memory Access Patterns: Cache-Line Utilization

Modern DRAM controllers fetch data in discrete 64-byte burst lines (16 contiguous FP32 floats):

| Access Pattern | Memory Layout | Cache Line Efficiency | Hardware Behavior |
| :--- | :--- | :--- | :--- |
| **Contiguous Sequential** | `[A0, A1, A2, A3, ...]` | $100\%$ ($16 / 16$ elements used) | Hardware prefetcher anticipates reads; near-zero memory stall cycles |
| **Strided Access** | `[A0, _, _, _, A4, ...]` | $25\%$ ($4 / 16$ elements used) | Cache polluted with unreferenced elements; memory bandwidth throttled |
| **Random / Indirect** | `[A_idx[0], A_idx[1], ...]` | $\le 6.25\%$ ($1 / 16$ elements used) | Constant cache misses; memory bus stalls; TLB thrashing |
"""

# %% [markdown]
r"""
## 🏗️ Implementation: Vectorized GEMM

The first component turns a matrix multiply into a single BLAS call.

### Matrix Multiplication: The Pinnacle of Vectorized Arithmetic

General Matrix Multiply (GEMM) is the fundamental computational engine of deep learning:

$$C_{i, j} = \sum_{k=1}^K A_{i, k} B_{k, j}, \quad A \in \mathbb{R}^{M \times K}, \quad B \in \mathbb{R}^{K \times N}, \quad C \in \mathbb{R}^{M \times N}$$

$$\text{Total Floating-Point Operations (FLOPs)} = 2 \cdot M \cdot N \cdot K$$

$$\text{Data Volume Transferred} = (M \cdot K + K \cdot N + M \cdot N) \times 4\text{ bytes (FP32)}$$

For square matrices where $M = N = K$:

$$\mathcal{I}_{\text{GEMM}} = \frac{2 N^3}{12 N^2} = \frac{N}{6} \quad \left[\frac{\text{FLOP}}{\text{Byte}}\right]$$

When $N = 1024$, arithmetic intensity is $\mathcal{I} \approx 170.7\text{ FLOP/Byte}$. Because the operational work scales with $\mathcal{O}(N^3)$ while data volume scales with $\mathcal{O}(N^2)$, GEMMs heavily reuse cached data and saturate modern processor compute roofs.
"""

# %% nbgrader={"grade": false, "grade_id": "vectorized-matmul", "solution": true}
#| export

def vectorized_matmul(a: Tensor, b: Tensor) -> Tensor:
    """
    High-performance matrix multiplication using vectorized operations.

    This implementation leverages optimized BLAS libraries that use:
    - SIMD instructions for parallel computation
    - Cache-blocking for memory efficiency
    - Multi-threading for CPU parallelization

    TODO: Implement vectorized inference matrix multiplication

    APPROACH:
    1. Validate shapes are compatible for matrix multiplication
    2. Use NumPy's optimized dot product (calls BLAS GEMM)
    3. Return result wrapped in Tensor

    Args:
        a: First tensor for multiplication (M×K or batch×M×K)
        b: Second tensor for multiplication (K×N or batch×K×N)

    Returns:
        Result tensor of shape (M×N or batch×M×N)

    EXAMPLE:
    Matrix multiplication visualization:
    >>> a = Tensor([[1, 2], [3, 4]])  # 2×2
    >>> b = Tensor([[5, 6], [7, 8]])  # 2×2
    >>> result = vectorized_matmul(a, b)
    >>> print(result.data)
    [[19. 22.]    # [1×5+2×7, 1×6+2×8] = [19, 22]
     [43. 50.]]   # [3×5+4×7, 3×6+4×8] = [43, 50]

    PERFORMANCE CHARACTERISTICS:
    - Time Complexity: O(N³) but highly optimized
    - Space Complexity: O(N²) for result
    - Arithmetic Intensity: 2N³ FLOPs / (3N² × 4) bytes = N/6 (good for large N)

    HINTS:
    - Check a.shape[-1] == b.shape[-2] for inner dimension match
    - Use np.matmul() for batch support and optimization
    - Trust BLAS to handle the vectorization magic
    """
    ### BEGIN SOLUTION role="scaffold"
    # Input validation for matrix multiplication
    if len(a.shape) < 2 or len(b.shape) < 2:
        raise ValueError(
            f"Matrix multiplication requires 2D+ tensors\n"
            f"  ❌ Got shapes {a.shape} and {b.shape} ({len(a.shape)}D and {len(b.shape)}D tensors)\n"
            f"  💡 Matrix multiplication computes dot products between rows and columns, which requires at least 2D tensors\n"
            f"  🔧 Add dimensions with reshape: a.reshape(1, {a.shape[-1] if len(a.shape) >= 1 else 'n'}) for a row vector"
        )

    if a.shape[-1] != b.shape[-2]:
        raise ValueError(
            f"Matrix multiplication shape mismatch: {a.shape} @ {b.shape}\n"
            f"  ❌ Inner dimensions don't match: a.shape[-1]={a.shape[-1]} vs b.shape[-2]={b.shape[-2]}\n"
            f"  💡 For A @ B, each row of A (length {a.shape[-1]}) must match each column of B (length {b.shape[-2]})\n"
            f"  🔧 Try: b.reshape({a.shape[-1]}, -1) or a.reshape(-1, {b.shape[-2]})"
        )

    # Use NumPy's highly optimized matrix multiplication
    # This calls BLAS GEMM (General Matrix Multiply), which uses:
    # - SIMD vectorization for parallel arithmetic
    # - Cache blocking for memory efficiency
    # - Multi-threading on multicore systems
    result_data = np.matmul(a.data, b.data)

    return Tensor(result_data)
    ### END SOLUTION

# %% [markdown]
r"""
### 🧪 Unit Test: Vectorized Matrix Multiplication

This test validates that replacing explicit loops with a single vectorized call
produces identical results.

**What we're testing**: Correctness of batched matmul and its shape validation
**Why it matters**: Vectorization is only a win if the answer is unchanged. A
faster wrong answer is worthless
**Expected**: Matches hand-computed products, rejects mismatched inner dimensions
"""

# %% nbgrader={"grade": true, "grade_id": "test-vectorized-matmul", "locked": true, "points": 0}
def test_unit_vectorized_matmul():
    """🧪 Test vectorized matrix multiplication implementation."""
    print("🧪 Unit Test: Vectorized Matrix Multiplication...")

    # Test basic 2D multiplication
    a = Tensor([[1, 2], [3, 4]])
    b = Tensor([[5, 6], [7, 8]])
    result = vectorized_matmul(a, b)

    expected = np.array([[19, 22], [43, 50]])
    assert np.allclose(result.data, expected), f"Basic matmul failed: expected {expected}, got {result.data}"

    # Test batch multiplication (3D tensors)
    batch_size, m, k, n = 2, 3, 4, 5
    a_batch = Tensor(rng.standard_normal((batch_size, m, k)))
    b_batch = Tensor(rng.standard_normal((batch_size, k, n)))
    result_batch = vectorized_matmul(a_batch, b_batch)

    assert result_batch.shape == (batch_size, m, n), f"Wrong batch shape: {result_batch.shape}"
    for i in range(batch_size):  # each batch element is its own 2D product
        assert np.allclose(result_batch.data[i], a_batch.data[i] @ b_batch.data[i], atol=1e-5), \
            f"Wrong values in batch element {i}"

    # Test broadcasting (different batch dimensions)
    a_single = Tensor(rng.standard_normal((m, k)))
    b_batch = Tensor(rng.standard_normal((batch_size, k, n)))
    result_broadcast = vectorized_matmul(a_single, b_batch)

    assert result_broadcast.shape == (batch_size, m, n), f"Broadcasting failed: {result_broadcast.shape}"
    for i in range(batch_size):  # the single matrix is reused for every element
        assert np.allclose(result_broadcast.data[i], a_single.data @ b_batch.data[i], atol=1e-5), \
            f"Wrong broadcast values in batch element {i}"

    # Test error cases
    try:
        vectorized_matmul(Tensor([1, 2, 3]), Tensor([4, 5]))  # 1D tensors
        assert False, "Should reject 1D tensors"
    except ValueError as e:
        assert "2D+" in str(e)

    try:
        vectorized_matmul(Tensor([[1, 2]]), Tensor([[1], [2], [3]]))  # Shape mismatch
        assert False, "Should reject incompatible shapes"
    except ValueError as e:
        assert "shape mismatch" in str(e).lower()

    print("✅ vectorized_matmul works correctly!")

if __name__ == "__main__":
    test_unit_vectorized_matmul()

# %% [markdown]
r"""
## 🏗️ Implementation: Kernel Fusion & Memory Traffic Elimination

In modern transformer architectures, memory-bound activation layers (GELU, SwiGLU, LayerNorm) create severe memory bus saturation when executed as separate unfused kernels.

<div align="center">
  <div align="center">
  <img src="kernel_fusion_traffic.svg" alt="Kernel Fusion Memory Traffic Comparison" width="680px">
</div>
</div>

### The Memory Bandwidth Crisis: Unfused vs. Fused Execution

Consider the linear-activation pipeline $y = \text{GELU}(x \cdot W + b)$. Take the activation batch $x$ and the weight matrix $W$ to be $4\text{ GB}$ buffers, with the product and every intermediate the same $4\text{ GB}$ size. The bias $b$ is a single length-$C_{\text{out}}$ vector, kilobytes at most, and it is broadcast across every row, so its read is negligible against the others and we can set it aside in the byte count.

| Execution Paradigm | Operational Sequence | DRAM Reads | DRAM Writes | Total Memory Traffic | Speedup Driver |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Unfused (PyTorch/NumPy Default)** | 1. $t_1 = x \cdot W$<br>2. $t_2 = t_1 + b$<br>3. $y = \text{GELU}(t_2)$ | Read $x$ ($4\text{ GB}$), $W$ ($4\text{ GB}$)<br>Read $t_1$ ($4\text{ GB}$), $b$ ($\approx 0$)<br>Read $t_2$ ($4\text{ GB}$) | Write $t_1$ ($4\text{ GB}$)<br>Write $t_2$ ($4\text{ GB}$)<br>Write $y$ ($4\text{ GB}$) | **$28\text{ GB}$** DRAM Traffic | Baseline ($1.0\times$) |
| **Fused Kernel (Triton / CUDA / C++)** | Single composite kernel:<br>$y = \text{GELU}(x \cdot W + b)$ in registers | Read $x$ ($4\text{ GB}$), $W$ ($4\text{ GB}$), $b$ ($\approx 0$) | Write $y$ ($4\text{ GB}$) directly | **$12\text{ GB}$** DRAM Traffic | **$57\%$ reduction** in DRAM traffic; eliminates 2 intermediate round-trips ($16\text{ GB}$) |

### Understanding GELU: The Smooth Non-Linearity

GELU (Gaussian Error Linear Unit) scales inputs by their probability under a standard Gaussian distribution:

$$\text{GELU}(x) = x \cdot \Phi(x) = x \cdot P(X \le x), \quad X \sim \mathcal{N}(0, 1)$$

Module 02 used a sigmoid approximation. This one uses tanh and is closer to the exact GELU, so the values differ slightly:

$$\text{Fast Approximation: } \quad \text{GELU}(x) \approx 0.5 x \left( 1 + \tanh\left( \sqrt{\frac{2}{\pi}} \left( x + 0.044715 x^3 \right) \right) \right)$$

### Activation Functions Comparison

| Function | Formulation | Derivative Properties | Zero-Crossing Behavior | Hardware Implementation |
| :--- | :--- | :--- | :--- | :--- |
| **ReLU** | $\max(0, x)$ | Piecewise constant: $f'(x) \in \{0, 1\}$ | Non-differentiable kink at $x = 0$; dying neuron vulnerability | Single compare-and-select instruction (`vmaxps`) |
| **GELU** | $x \cdot \Phi(x)$ | Smooth everywhere; non-monotonic, with a minimum of $-0.17$ near $x = -0.75$ | Smooth curvature around origin; allows negative gradient flow | High transcendental cost; requires polynomial or tanh approximation |
| **Sigmoid** | $\frac{1}{1 + e^{-x}}$ | $f'(x) = f(x)(1 - f(x))$ | Inflection point at $x = 0$; flat saturation for $\lvert x \rvert > 4$ | Exponential lookup / Taylor expansion |
| **Swish / SiLU** | $x \cdot \sigma(\beta x)$ | $f'(x) = \sigma(x) + x \sigma(x)(1 - \sigma(x))$ | Self-gated smooth activation; widely adopted in LLaMA | Highly fusible with linear gate projections (SwiGLU) |

### Kernel Fusion Strategy: Array Allocations vs. Register Stacking

When executing `fused_gelu` in pure NumPy, Python evaluates sub-expressions sequentially, allocating temporary memory buffers for $x^3$, $x^3 \times 0.044715$, etc. In production compilers (such as OpenAI Triton or TorchInductor), all 8 operations are fused into a single loop body where elements remain inside fast CPU vector registers or GPU thread registers ($R_0 \dots R_7$), writing only the final tensor to DRAM.
"""

# %% nbgrader={"grade": false, "grade_id": "fused-gelu", "solution": true}
#| export

def fused_gelu(x: Tensor) -> Tensor:
    """
    Compact GELU expression that avoids retaining intermediate Tensor copies.

    GELU combines the benefits of ReLU and sigmoid:
    - Smooth everywhere (ReLU is continuous but not differentiable at 0)
    - Non-saturating for positive values (unlike sigmoid)
    - Probabilistic interpretation: x * P(X ≤ x) where X ~ N(0,1)

    Mathematical Definition:
    GELU(x) = x * Φ(x) where Φ(x) is the standard normal CDF

    Fast Approximation (used here):
    GELU(x) ≈ 0.5 * x * (1 + tanh(√(2/π) * (x + 0.044715 * x³)))

    TODO: Compute GELU without retaining intermediate Tensor objects

    APPROACH:
    1. Compute all intermediate values in a single expression
    2. Avoid retaining intermediate Tensor wrappers (NumPy still allocates arrays)
    3. Let NumPy's broadcasting handle vectorization

    Args:
        x: Input tensor to apply GELU activation

    Returns:
        GELU-activated tensor (same shape as input)

    EXAMPLE:
    >>> x = Tensor([-2, -1, 0, 1, 2])
    >>> result = fused_gelu(x)
    >>> print(result.data)
    [-0.04540231 -0.15880801  0.          0.84119199  1.95459769]
    # Notice: smooth transition through 0, small negative outputs for negative inputs

    MEMORY EFFICIENCY:
    - Unfused: 7 temporary arrays × input_size × 4 bytes, each kept alive as a Tensor
    - Compact: one NumPy expression, which still creates temporary arrays
    - A compiled fused kernel can read the input once and write the output once

    HINTS:
    - Use np.sqrt(2.0 / np.pi) for the constant
    - NumPy evaluates each array operation separately; it does not fuse this expression
    - These raw NumPy helpers are inference examples and do not record autograd
    """
    ### BEGIN SOLUTION
    # Mathematical constant for GELU approximation
    sqrt_2_over_pi = np.sqrt(2.0 / np.pi)

    # Fused GELU computation - all operations in single expression
    # By computing the full expression in a single line, we avoid creating intermediate
    # Tensor objects. NumPy still allocates temporary arrays internally, so real
    # kernel fusion requires compiled frameworks like XLA or torch.compile.
    result_data = 0.5 * x.data * (
        1.0 + np.tanh(sqrt_2_over_pi * (x.data + 0.044715 * x.data**3))
    )

    return Tensor(result_data)
    ### END SOLUTION

# %% [markdown]
r"""
### 🧪 Unit Test: Fused GELU

This test validates the fused GELU activation against the mathematical
properties GELU must satisfy.

**What we're testing**: GELU(0) = 0, increasing nonnegative outputs, and the negative dip
**Why it matters**: Reducing retained Tensor copies must preserve the activation;
our NumPy expression still executes multiple array operations
**Expected**: Exact zero at the origin, a nonmonotonic negative region, correct tails
"""

# %% nbgrader={"grade": true, "grade_id": "test-fused-gelu", "locked": true, "points": 10}
def test_unit_fused_gelu():
    """🧪 Test fused GELU activation implementation."""
    print("🧪 Unit Test: Fused GELU...")

    # Test basic properties
    x = Tensor([-3, -1, 0, 1, 3])
    result = fused_gelu(x)

    # GELU(0) = 0 (exact property)
    assert abs(result.data[2]) < 1e-6, f"GELU(0) should be 0, got {result.data[2]}"

    # GELU increases for nonnegative inputs, but dips on the negative side.
    assert result.data[4] > result.data[3] > result.data[2], \
        "GELU should increase for nonnegative inputs"
    assert result.data[0] > result.data[1] < result.data[2], \
        "GELU should retain its nonmonotonic negative dip"

    # Known values: GELU(1) is about 0.841, and GELU(-1) is slightly negative (unlike ReLU)
    assert np.isclose(result.data[3], 0.841, atol=1e-3), \
        f"GELU(1) should be about 0.841, got {result.data[3]}. Use the tanh formula in the docstring."
    assert result.data[1] > -0.2, "GELU(-1) should be slightly negative"

    # Test numerical stability with extreme values
    x_extreme = Tensor([-10, -5, 0, 5, 10])
    result_extreme = fused_gelu(x_extreme)

    assert not np.any(np.isnan(result_extreme.data)), "No NaN values allowed"
    assert not np.any(np.isinf(result_extreme.data)), "No infinite values allowed"

    # Test large tensor processing
    x_large = Tensor(rng.standard_normal((1000, 1000)).astype(np.float32))
    result_large = fused_gelu(x_large)

    assert result_large.shape == x_large.shape, "Shape preservation failed"
    assert result_large.data.dtype == np.float32, "Data type preservation failed"

    # Test that positive inputs are mostly preserved (GELU ≈ x for large positive x)
    x_positive = Tensor([5.0])
    result_positive = fused_gelu(x_positive)
    assert result_positive.data[0] > 4.9, "Large positive values should be nearly preserved"

    print("✅ fused_gelu works correctly!")

if __name__ == "__main__":
    test_unit_fused_gelu()

# %% [markdown]
r"""
### Unfused GELU: One Tensor per Step

The next function is the deliberately unfused counterpart. It writes the same GELU as eight
separate steps, wrapping each intermediate in its own `Tensor` so every stage
stays alive until the function returns. That gives us something to compare the
compact expression against, both for allocation peak and for wall-clock time.
"""

# %% nbgrader={"grade": false, "grade_id": "unfused-gelu", "solution": true}
#| export
def unfused_gelu(x: Tensor) -> Tensor:
    """
    Deliberately unfused GELU implementation for performance comparison.

    This version creates multiple intermediate tensors to simulate
    the memory bandwidth overhead of unfused operations.

    TODO: Implement GELU with explicit intermediate steps

    APPROACH:
    1. Break computation into individual steps
    2. Create temporary Tensor objects for each step
    3. This simulates real memory allocation overhead

    Args:
        x: Input tensor

    Returns:
        GELU-activated tensor (same shape as input)

    EXAMPLE:
    >>> x = Tensor([0.5, 1.0, -0.5])
    >>> result = unfused_gelu(x)
    >>> print(result.shape)
    (3,)  # Same as input

    ALLOCATION IMPACT:
    - Holds 7 temporary arrays alive at once, each wrapped in a Tensor
    - The compact expression lets each temporary be freed as soon as the next
      operation consumes it, so its allocation peak is lower
    - Measured peak at 1000x1000 float32 with tracemalloc: 36 MB retained here
      versus 20 MB for the compact expression (the 📊 cell below reproduces it)
    - This is an allocation-peak difference, not a DRAM-traffic difference. Both
      versions execute the same eight NumPy array operations, so the wall clock
      is close either way and the direction is not guaranteed. On the machine
      this was written on, the compact version is about 15% SLOWER at 2000x2000,
      which is why the test below reports the direction it measures

    HINTS:
    - Create each step as: temp = Tensor(operation)
    - This forces memory allocation for educational comparison
    """
    ### BEGIN SOLUTION role="scaffold"
    # Unfused version - creates many intermediate arrays
    sqrt_2_over_pi = np.sqrt(2.0 / np.pi)

    # Each operation creates a temporary array (simulating kernel launches)
    temp1 = Tensor(x.data**3)  # x³
    temp2 = Tensor(0.044715 * temp1.data)  # 0.044715 * x³
    temp3 = Tensor(x.data + temp2.data)  # x + 0.044715 * x³
    temp4 = Tensor(sqrt_2_over_pi * temp3.data)  # √(2/π) * (...)
    temp5 = Tensor(np.tanh(temp4.data))  # tanh(...)
    temp6 = Tensor(1.0 + temp5.data)  # 1 + tanh(...)
    temp7 = Tensor(x.data * temp6.data)  # x * (1 + tanh(...))
    result = Tensor(0.5 * temp7.data)  # 0.5 * x * (...)

    return result
    ### END SOLUTION

# %% [markdown]
r"""
### 🧪 Unit Test: Kernel Fusion Performance Impact

This test compares the compact NumPy expression with retained Tensor intermediates.

**What we're testing**: That both implementations produce equivalent values, plus
a timed comparison after warmup
**Why it matters**: An optimization has to preserve the answer before its timing
matters. Fewer retained Tensor copies lower the allocation peak, but NumPy does
not compile this expression into one kernel, so the wall clock can go either way
**Expected**: Numerically equivalent results; the timing direction is reported as
measured, never assumed, and never graded
"""

# %% nbgrader={"grade": true, "grade_id": "test-fusion-speedup", "locked": true, "points": 10}
def test_unit_fusion_speedup():
    """🧪 Measure the performance impact of kernel fusion."""
    print("🧪 Unit Test: Kernel Fusion Performance Impact...")

    # Create moderately large tensor for meaningful timing
    size = 2000
    x = Tensor(rng.standard_normal((size, size)).astype(np.float32))
    warmup_iterations = DEFAULT_WARMUP_ITERATIONS
    timing_iterations = DEFAULT_TIMING_ITERATIONS

    # Warmup both implementations
    for _ in range(warmup_iterations):
        _ = unfused_gelu(x)
        _ = fused_gelu(x)

    # A single average over one burst is dominated by allocator state and by
    # whatever else the machine is doing; it can report either path as the winner
    # on the same hardware. Take the BEST of several bursts instead, which is the
    # standard way to time something this short, and alternate the order so
    # neither implementation always runs on a freshly warmed allocator.
    repeats = 3
    unfused_time = float("inf")
    fused_time = float("inf")
    for repeat in range(repeats):
        def burst(fn):
            start = time.perf_counter()
            for _ in range(timing_iterations):
                out = fn(x)
            return time.perf_counter() - start, out

        if repeat % 2 == 0:
            unfused_burst, result_unfused = burst(unfused_gelu)
            fused_burst, result_fused = burst(fused_gelu)
        else:
            fused_burst, result_fused = burst(fused_gelu)
            unfused_burst, result_unfused = burst(unfused_gelu)

        unfused_time = min(unfused_time, unfused_burst)
        fused_time = min(fused_time, fused_burst)

    # Verify numerical correctness
    assert np.allclose(result_unfused.data, result_fused.data, atol=1e-6), \
        "Fused and unfused implementations must be numerically equivalent"

    # Calculate performance metrics. The ratio can land on either side of 1.0,
    # so report the direction the measurement actually shows.
    ratio = unfused_time / fused_time if fused_time > 0 else 1.0
    unfused_per_elem = (unfused_time / timing_iterations) / (size * size) * 1e9  # ns per element
    fused_per_elem = (fused_time / timing_iterations) / (size * size) * 1e9

    print(f"📊 Kernel Fusion Performance Analysis:")
    print(f"   Tensor size: {size}×{size} = {size*size:,} elements")
    print(f"   Unfused time: {unfused_time/timing_iterations*1000:.2f} ms")
    print(f"   Fused time:   {fused_time/timing_iterations*1000:.2f} ms")
    if ratio >= 1.0:
        print(f"   Compact expression is {ratio:.2f}× FASTER than the retained version")
    else:
        print(f"   Compact expression is {1.0/ratio:.2f}× SLOWER than the retained version")
    print(f"   Per-element: {unfused_per_elem:.1f} ns → {fused_per_elem:.1f} ns")

    # Timing does not measure memory traffic. A one-read/one-write model applies
    # to a compiled fused kernel, not to this sequence of NumPy operations.
    print("   NumPy still creates temporary arrays; bandwidth is not measured here.")

    # Interpret results. Both paths run the same eight NumPy array operations, so
    # a large difference in either direction would be the surprising outcome.
    if ratio > 1.1:
        print("📈 Dropping the retained Tensor wrappers helped on this machine")
    elif ratio >= 0.9:
        print("📊 Times are within noise; the same eight array operations run either way")
    else:
        print("📉 The compact expression is slower here; NumPy does not fuse it, so")
        print("   the win to look for is the allocation peak, not the wall clock")

    print("✅ Fusion performance analysis completed!")

if __name__ == "__main__":
    test_unit_fusion_speedup()

# %% [markdown]
r"""
## 🏗️ Cache-Aware Matrix Multiplication: Tiling & Locality

When matrices exceed the capacity of fast CPU on-chip caches (L1/L2), naive matrix multiplication causes continuous cache evictions, repeatedly fetching the same rows and columns from high-latency main memory (DRAM). Tiling (loop blocking) reorganizes nested loops to operate on sub-matrices sized to remain resident in SRAM cache.

<div align="center">
  <div align="center">
  <img src="tiled_matmul_accumulation.svg" alt="Tiled Matrix Multiplication Accumulation" width="560px">
</div>
</div>

### Silicon Memory Hierarchy Latency & Bandwidth

| Memory Level | Typical Size | Access Latency | Bandwidth | Systems Function |
| :--- | :--- | :--- | :--- | :--- |
| **Registers** | $1\text{--}2\text{ KB}$ | 1 cycle ($< 0.5\text{ ns}$) | $> 20{,}000\text{ GB/s}$ | Immediate operands for ALU / Tensor Cores |
| **L1 Cache / Shared Memory** | $32\text{--}128\text{ KB}$ | 3–4 cycles ($\sim 1\text{ ns}$) | $> 10{,}000\text{ GB/s}$ | Holds active tile blocks ($A_{\text{tile}}, B_{\text{tile}}, C_{\text{tile}}$) |
| **L2 Cache** | $1\text{--}16\text{ MB}$ | 10–20 cycles ($\sim 4\text{ ns}$) | $\sim 3{,}000\text{ GB/s}$ | Cross-core shared working set cache |
| **L3 Cache (LLC)** | $32\text{--}256\text{ MB}$ | 40–75 cycles ($\sim 15\text{ ns}$) | $\sim 1{,}000\text{ GB/s}$ | Last-level cache before off-chip bus |
| **Main DRAM / HBM** | $16\text{--}128\text{ GB}$ | 100–300 cycles ($\sim 60\text{ ns}$) | $50\text{--}2{,}000\text{ GB/s}$ | Bulk storage for full network parameter weights and activations |

### Derivation: Optimal Tile Dimension for L1 SRAM Residency

Evaluating an output tile of size $(t \times t)$ involves simultaneously keeping three sub-matrices in cache:
1. Active block of $A$: $t \times t \times 4\text{ bytes}$
2. Active block of $B$: $t \times t \times 4\text{ bytes}$
3. Accumulation block of $C$: $t \times t \times 4\text{ bytes}$

The total working set footprint satisfies the cache boundary constraint:

$$3 \cdot t^2 \times 4\text{ bytes} \le C_{\text{L1}}$$

For a canonical $32\text{ KB} = 32{,}768\text{ bytes}$ L1 data cache:

$$12 \cdot t^2 \le 32{,}768 \implies t^2 \le 2{,}730 \implies t \le 52.25$$

Powers of two such as $t = 32$ or $t = 64$ (using L2 cache) maximize register tiling and cache-line alignment.

Note the seam you are about to hit. `tiled_matmul` below defaults to $t = 64$, not to the $t = 32$ this derivation endorses, and the 📊 tile sweep later in the module shows why. For a tile loop written in Python, larger tiles win monotonically, because the cost that dominates is the number of interpreted iterations rather than L1 residency. The derivation is the right model for a compiled micro-kernel. It is the wrong model for this implementation, and measuring is how you find that out.

### Systems Reality: Python Tiling vs. Tuned Hardware BLAS

| Dimension | Native Python / NumPy Tiling | Production BLAS (OpenBLAS, MKL, cuBLAS) |
| :--- | :--- | :--- |
| **Outer Loop Mechanics** | Interpreted Python `for i0, j0, k0` loop overhead | Multi-threaded assembly dispatch with branch prediction |
| **Micro-Kernel Tiling** | Invokes separate NumPy sub-array slices | Register-level unrolling ($8 \times 8$ or $16 \times 16$ accumulator registers) |
| **Prefetching** | None of its own; each block product relies on the BLAS call inside NumPy | Software and hardware asynchronous prefetch (`prefetcht0`) |
| **Educational Value** | Directly exposes block-accumulation order $C_{\text{tile}} += A_{\text{tile}} @ B_{\text{tile}}$ | High peak performance, but the block order is hidden inside the library |
"""

# %% nbgrader={"grade": false, "grade_id": "tiled-matmul", "solution": true}
#| export

def tiled_matmul(a: Tensor, b: Tensor, tile_size: int = 64) -> Tensor:
    """
    Cache-aware matrix multiplication using tiling (also called blocking).

    Splits the output into tile_size x tile_size blocks and computes each block
    from matching strips of A and B, so the working set stays small enough to
    live in cache while it is being reused.

    TODO: Implement blocked matrix multiplication.

    APPROACH:
    1. Validate that both inputs are 2D and that their inner dimensions agree
    2. Allocate the output C as an (M, N) array of zeros
    3. Loop over tiles of i (rows of C), then tiles of j (columns of C)
    4. For each output tile, loop over tiles of k and ACCUMULATE the block
       products into that tile: C[i, j] += A[i, k] @ B[k, j]
    5. Wrap the finished array in a Tensor

    Args:
        a: First matrix (M x K)
        b: Second matrix (K x N)
        tile_size: Block edge length; the working set is three tile_size x
            tile_size blocks. The default is 64 rather than the 32 the L1
            derivation points at, because a Python tile loop is bound by its
            iteration count, not by L1 capacity (default: 64)

    Returns:
        Result matrix (M x N)

    EXAMPLE:
    >>> a = Tensor([[1, 2], [3, 4]])
    >>> b = Tensor([[5, 6], [7, 8]])
    >>> print(tiled_matmul(a, b, tile_size=1).data)
    [[19. 22.]
     [43. 50.]]

    PERFORMANCE CHARACTERISTICS:
    - Same FLOP count as the naive order; only the memory access pattern changes
    - Three blocks of tile_size^2 floats must fit in cache together, so a good
      tile_size satisfies 3 * tile_size^2 * 4 bytes < L1/L2 size
    - This exposes block reuse, but Python tile loops may be slower than one
      BLAS call, whose implementation already tiles internally

    HINTS:
    - Use min(start + tile_size, limit) so the last tile can be a partial one
    - Accumulate with += into a slice of C; each output tile is touched once
      per k-tile
    - The innermost block product is still NumPy's `@`. The lesson here is the
      LOOP ORDER, not scalar arithmetic. Python-level scalar loops would be
      thousands of times slower and teach nothing about cache behavior
    """
    ### BEGIN SOLUTION
    # Input validation
    if len(a.shape) != 2 or len(b.shape) != 2:
        raise ValueError(
            f"Tiled matrix multiplication requires 2D tensors\n"
            f"  ❌ Got shapes {a.shape} and {b.shape} ({len(a.shape)}D and {len(b.shape)}D tensors)\n"
            f"  💡 Tiling partitions a matrix into 2D blocks, so there must be exactly two axes\n"
            f"  🔧 Add dimensions with reshape: tensor.reshape(1, -1) for a row vector or tensor.reshape(-1, 1) for a column"
        )

    if a.shape[-1] != b.shape[-2]:
        raise ValueError(
            f"Tiled matrix multiplication shape mismatch: {a.shape} @ {b.shape}\n"
            f"  ❌ Inner dimensions don't match: a.shape[-1]={a.shape[-1]} vs b.shape[-2]={b.shape[-2]}\n"
            f"  💡 Each tile of A's columns must align with tiles of B's rows for block multiplication\n"
            f"  🔧 Reshape to align: b.reshape({a.shape[-1]}, -1) or transpose if dimensions are swapped"
        )

    if not isinstance(tile_size, (int, np.integer)) or tile_size < 1:
        raise ValueError(
            f"Tile size must be at least 1, got {tile_size}\n"
            f"  💡 The tile is the block edge length, so it has to be a positive number of rows/columns"
        )

    A, B = a.data, b.data
    M, K = A.shape
    N = B.shape[1]
    C = np.zeros((M, N), dtype=A.dtype)

    # Three loops over TILES. The inner block product is one NumPy matmul on
    # data small enough to stay in cache for the whole (i, j) tile.
    for i0 in range(0, M, tile_size):
        i1 = min(i0 + tile_size, M)
        for j0 in range(0, N, tile_size):
            j1 = min(j0 + tile_size, N)
            for k0 in range(0, K, tile_size):
                k1 = min(k0 + tile_size, K)
                C[i0:i1, j0:j1] += A[i0:i1, k0:k1] @ B[k0:k1, j0:j1]

    return Tensor(C)
    ### END SOLUTION

# %% [markdown]
r"""
### 🧪 Unit Test: Tiled Matrix Multiplication

This test validates that blocking the loops preserves the result.

**What we're testing**: Tiled output matches the vectorized reference across
several tile sizes, plus shape validation
**Why it matters**: Tiling reorders the accumulation, and float addition is not
associative, so "close enough" has to be defined rather than assumed
**Expected**: Agreement within float32 reassociation tolerance at every tile size
"""

# %% nbgrader={"grade": true, "grade_id": "test-tiled-matmul", "locked": true, "points": 10}
def test_unit_tiled_matmul():
    """🧪 Test cache-aware tiled matrix multiplication."""
    print("🧪 Unit Test: Tiled Matrix Multiplication...")

    # Test correctness against vectorized version
    a = Tensor(rng.standard_normal((128, 128)).astype(np.float32))
    b = Tensor(rng.standard_normal((128, 128)).astype(np.float32))

    result_tiled = tiled_matmul(a, b, tile_size=32)
    result_reference = vectorized_matmul(a, b)

    assert np.allclose(result_tiled.data, result_reference.data, atol=1e-5), \
        "Tiled and vectorized results should match"

    # Test different tile sizes
    for tile_size in [16, 32, 64]:
        result = tiled_matmul(a, b, tile_size=tile_size)
        assert result.shape == (128, 128), f"Wrong shape for tile_size={tile_size}"
        assert np.allclose(result.data, result_reference.data, atol=1e-5), f"Wrong values for tile_size={tile_size}"

    # Three different sizes, none a multiple of the tile: M=5, K=7, N=3
    a_odd = Tensor(np.arange(35, dtype=np.float32).reshape(5, 7))
    b_odd = Tensor(np.arange(21, dtype=np.float32).reshape(7, 3))
    result = tiled_matmul(a_odd, b_odd, tile_size=2)
    assert result.shape == (5, 3), f"(5, 7) @ (7, 3) must give (5, 3), got {result.shape}"
    assert np.allclose(result.data, a_odd.data @ b_odd.data), \
        "Wrong product: i runs over M=5, j over N=3, k over K=7, and the last tile of each is partial"

    # Test shape validation
    try:
        wrong_a = Tensor(rng.standard_normal((128, 64)).astype(np.float32))
        wrong_b = Tensor(rng.standard_normal((128, 64)).astype(np.float32))
        tiled_matmul(wrong_a, wrong_b)
        assert False, "Should have raised ValueError for shape mismatch"
    except ValueError as e:
        assert "shape mismatch" in str(e).lower(), f"Say 'shape mismatch' in the ValueError, got: {e}"

    print("✅ tiled_matmul works correctly!")

if __name__ == "__main__":
    test_unit_tiled_matmul()

# %% [markdown]
r"""
## 🏗️ Convolution as Matrix Multiplication: Lowering via im2col

In Module 09 (`09_convolutions`), `Conv2d` implemented spatial feature extraction via seven nested Python loops (iterating across batch, channels, rows, columns, and filter dimensions). While mathematically transparent, executing millions of individual scalar operations inside the Python virtual machine incurs catastrophic interpreter overhead.

`im2col` ("image to columns") algorithmically lowers a multi-channel 2D convolution into a single contiguous General Matrix Multiply (GEMM), allowing the entire workload to execute on SIMD vector units, multi-threaded BLAS libraries, and systolic Tensor Cores.

<div align="center">
  <div align="center">
  <img src="im2col_lowering_gemm.svg" alt="im2col Lowering to GEMM" width="680px">
</div>
</div>

### Workload Audit: Python Loops vs. Single GEMM

Consider a standard intermediate convolutional layer processing a batch of 4 CIFAR images:
- Input shape: $(N=4, C_{\text{in}}=32, H=32, W=32)$
- Filter weights: $(C_{\text{out}}=64, C_{\text{in}}=32, K_h=3, K_w=3)$ with stride $1$ and padding $1$

$$\text{Total Multiply-Accumulate Operations (MACs)} = N \times C_{\text{out}} \times H_{\text{out}} \times W_{\text{out}} \times C_{\text{in}} \times K_h \times K_w$$

$$\text{MACs} = 4 \times 64 \times 32 \times 32 \times 32 \times 3 \times 3 = \mathbf{75{,}497{,}472\text{ operations}} \quad (\approx 151\text{ MFLOPs})$$

Executing 75 million loop iterations in CPython takes seconds; inside an optimized BLAS GEMM kernel, it completes in a few milliseconds.

### The im2col Lowering Schema

Every output pixel $y[n, c_{\text{out}}, h, w]$ is the inner product of the flattened filter with the corresponding spatial receptive field patch $x[n, :, h:h+K, w:w+K]$. By unrolling each patch into a matrix row and flattening filters into matrix columns:

$$X_{\text{col}} \in \mathbb{R}^{(N \cdot H_{\text{out}} \cdot W_{\text{out}}) \times (C_{\text{in}} \cdot K_h \cdot K_w)}$$

$$W_{\text{matrix}} \in \mathbb{R}^{(C_{\text{in}} \cdot K_h \cdot K_w) \times C_{\text{out}}}$$

$$Y_{\text{col}} = X_{\text{col}} @ W_{\text{matrix}} \in \mathbb{R}^{(N \cdot H_{\text{out}} \cdot W_{\text{out}}) \times C_{\text{out}}}$$

Reshaping $Y_{\text{col}}$ from $(N \cdot H_{\text{out}} \cdot W_{\text{out}}, C_{\text{out}})$ to $(N, H_{\text{out}}, W_{\text{out}}, C_{\text{out}})$, and then moving the channel axis forward with `transpose(0, 3, 1, 2)`, yields the convolution output in $(N, C_{\text{out}}, H_{\text{out}}, W_{\text{out}})$ order. Reshaping straight to that final shape would scramble the channels.

### Concrete Patch Unrolling (1 Channel, $3 \times 3$ Input, $2 \times 2$ Kernel, Stride 1)

For input $X = \begin{bmatrix} 1 & 2 & 3 \\ 4 & 5 & 6 \\ 7 & 8 & 9 \end{bmatrix}$, there are 4 valid $2 \times 2$ receptive fields:

| Output Position | Receptive Field Coordinates | Flattened Patch (Row in $X_{\text{col}}$) | Shared Input Elements |
| :--- | :--- | :--- | :--- |
| **Position $(0, 0)$** | Rows $0..1$, Cols $0..1$ | $[1, 2, 4, 5]$ | Pixel 5 shared with all 4 patches |
| **Position $(0, 1)$** | Rows $0..1$, Cols $1..2$ | $[2, 3, 5, 6]$ | Pixels 2, 5 shared with $(0, 0)$ |
| **Position $(1, 0)$** | Rows $1..2$, Cols $0..1$ | $[4, 5, 7, 8]$ | Pixels 4, 5 shared with $(0, 0)$ |
| **Position $(1, 1)$** | Rows $1..2$, Cols $1..2$ | $[5, 6, 8, 9]$ | Pixels 5, 6 shared with $(0, 1)$ |

### The Space-Time Trade-Off: Memory Footprint Expansion

The speed of im2col comes at the cost of duplicate memory allocation. Because overlapping receptive fields replicate pixels up to $K_h \times K_w$ times:

$$\text{Memory Expansion Ratio} = \frac{\text{Bytes}(X_{\text{col}})}{\text{Bytes}(X)} \approx K_h \times K_w = 3 \times 3 = \mathbf{9\times}$$

| Representation | Dimensions / Elements | FP32 Memory Footprint | Systems Characteristics |
| :--- | :--- | :--- | :--- |
| **Original Input Tensor** | $(4, 32, 32, 32) = 131{,}072$ elements | $524{,}288\text{ bytes} \approx \mathbf{0.524\text{ MB}}$ | Compact, non-redundant storage |
| **Unrolled Patch Matrix $X_{\text{col}}$** | $(4096, 288) = 1{,}179{,}648$ elements | $4{,}718{,}592\text{ bytes} \approx \mathbf{4.72\text{ MB}}$ | $9\times$ memory bloat; enables single BLAS GEMM call |

### Vectorized Patch Construction via Strided Slices

Rather than looping over all $N \times H_{\text{out}} \times W_{\text{out}}$ output coordinates (which would reintroduce Python loop latency), we invert the iteration and loop only over the $K_h \times K_w$ **kernel offsets** $(i, j)$:

$$\text{padded}[:, :, i : i + \text{stride} \cdot H_{\text{out}} : \text{stride}, \; j : j + \text{stride} \cdot W_{\text{out}} : \text{stride}]$$

A $3 \times 3$ convolution requires exactly $9$ strided slice copies across the entire batch simultaneously, independent of spatial image resolution.

### What You Are and Are Not Building

Like the other helpers in this module, `im2col_conv2d` provides an accelerated forward inference path. In the following section, we derive its mathematical dual, **`col2im`**, to build a fully differentiable `Im2colConv2dFunction` that trains seamlessly within TinyTorch's autograd engine.
"""

# %% nbgrader={"grade": false, "grade_id": "im2col", "solution": true}
#| export

def im2col(x: Tensor, kernel_size: int, stride: int = 1, padding: int = 0) -> Tensor:
    """
    Unroll every convolution patch of a batch of images into one row of a matrix.

    Row r of the result is the input patch for output position r, with positions
    ordered (image, output row, output column). Each row is flattened in
    (channel, kernel row, kernel column) order, the same order in which
    weight.reshape(out_channels, -1) flattens a Conv2d filter.

    TODO: Build the patch matrix by looping over kernel offsets, not output pixels

    APPROACH:
    1. Validate that x is 4D (batch, channels, height, width) and that the kernel
       fits inside the padded input
    2. Zero-pad the two spatial dimensions, exactly as Conv2d._apply_padding does
    3. Compute out_h = (H + 2*padding - kernel_size) // stride + 1, and out_w likewise
    4. Allocate cols with shape (N, C, kernel_size, kernel_size, out_h, out_w)
    5. For each kernel offset (i, j), copy the strided slice
       padded[:, :, i : i + stride*out_h : stride, j : j + stride*out_w : stride]
       into cols[:, :, i, j, :, :]
    6. Move the position axes to the front with transpose(0, 4, 5, 1, 2, 3) and
       reshape to (N * out_h * out_w, C * kernel_size * kernel_size)

    Args:
        x: Input images, shape (N, C, H, W)
        kernel_size: Edge length of the square kernel
        stride: Step between neighboring patches (default: 1)
        padding: Zeros added on each side of both spatial dimensions (default: 0)

    Returns:
        Patch matrix of shape (N * out_h * out_w, C * kernel_size * kernel_size)

    EXAMPLE:
    >>> x = Tensor(np.arange(1, 10, dtype=np.float32).reshape(1, 1, 3, 3))
    >>> print(im2col(x, kernel_size=2).data)
    [[1. 2. 4. 5.]
     [2. 3. 5. 6.]
     [4. 5. 7. 8.]
     [5. 6. 8. 9.]]

    MEMORY CHARACTERISTICS:
    - The patch matrix holds N * out_h * out_w * C * kernel_size^2 values
    - With stride 1 and "same" padding that is about kernel_size^2 times the input
    - The loop runs kernel_size^2 times, independent of the image size

    HINTS:
    - np.pad with ((0, 0), (0, 0), (padding, padding), (padding, padding)) pads
      only height and width
    - A slice with a step, a[start:stop:step], selects every stride-th position
    - Check your column order with the 3x3 example above before moving on
    """
    ### BEGIN SOLUTION
    if len(x.shape) != 4:
        raise ValueError(
            f"im2col requires a 4D tensor (batch, channels, height, width)\n"
            f"  ❌ Got shape {x.shape} ({len(x.shape)}D)\n"
            f"  💡 Convolution slides over the last two axes of every channel of every image, so all four axes must be present\n"
            f"  🔧 Add a batch axis for a single image: x.reshape(1, *x.shape)"
        )

    N, C, H, W = x.shape
    if kernel_size < 1 or stride < 1 or padding < 0:
        raise ValueError(
            f"Invalid im2col parameters: kernel_size={kernel_size}, stride={stride}, padding={padding}\n"
            f"  💡 kernel_size and stride must be at least 1, and padding cannot be negative"
        )
    if kernel_size > H + 2 * padding or kernel_size > W + 2 * padding:
        raise ValueError(
            f"Kernel does not fit the padded input\n"
            f"  ❌ kernel_size={kernel_size} but the padded input is {H + 2 * padding}×{W + 2 * padding}\n"
            f"  💡 Every patch must lie inside the padded image, so the kernel can be no larger than it\n"
            f"  🔧 Use a smaller kernel or more padding"
        )

    padded = np.pad(x.data, ((0, 0), (0, 0), (padding, padding), (padding, padding)),
                    mode='constant', constant_values=0)
    out_h = (H + 2 * padding - kernel_size) // stride + 1
    out_w = (W + 2 * padding - kernel_size) // stride + 1

    # One strided slice per kernel offset: slice (i, j) holds, for every output
    # position at once, the input value that kernel element (i, j) multiplies.
    cols = np.empty((N, C, kernel_size, kernel_size, out_h, out_w), dtype=padded.dtype)
    for i in range(kernel_size):
        for j in range(kernel_size):
            cols[:, :, i, j, :, :] = padded[:, :,
                                            i:i + stride * out_h:stride,
                                            j:j + stride * out_w:stride]

    # Positions first (n, oh, ow), then the patch in (c, ki, kj) order to match
    # weight.reshape(out_channels, -1).
    cols = cols.transpose(0, 4, 5, 1, 2, 3).reshape(N * out_h * out_w, C * kernel_size * kernel_size)
    return Tensor(cols)
    ### END SOLUTION

# %% [markdown]
r"""
### 🧪 Unit Test: im2col

This test validates the patch matrix against patches written out by hand.

**What we're testing**: Row contents and order, column order, output shape with
stride and padding, and rejection of non-image input
**Why it matters**: A patch matrix with its columns in the wrong order still
multiplies without error; it just pairs the wrong pixels with the wrong weights
**Expected**: The four hand-written patches of the 3×3 example, and shapes that
follow the convolution output formula
"""

# %% nbgrader={"grade": true, "grade_id": "test-im2col", "locked": true, "points": 10}
def test_unit_im2col():
    """🧪 Test the im2col patch matrix."""
    print("🧪 Unit Test: im2col...")

    # The worked example: one 3×3 image, 2×2 kernel, stride 1, no padding
    x = Tensor(np.arange(1, 10, dtype=np.float32).reshape(1, 1, 3, 3))
    cols = im2col(x, kernel_size=2)
    expected = np.array([[1, 2, 4, 5],
                         [2, 3, 5, 6],
                         [4, 5, 7, 8],
                         [5, 6, 8, 9]], dtype=np.float32)
    assert cols.shape == (4, 4), f"Expected a 4×4 patch matrix, got {cols.shape}"
    assert np.array_equal(cols.data, expected), f"Patches are wrong:\n{cols.data}"

    # Column order must be (channel, kernel row, kernel column): with two channels,
    # the first four columns come from channel 0 and the next four from channel 1
    two_channel = Tensor(np.stack([np.arange(9), 100 + np.arange(9)]).reshape(1, 2, 3, 3).astype(np.float32))
    first_patch = im2col(two_channel, kernel_size=2).data[0]
    assert np.array_equal(first_patch, [0, 1, 3, 4, 100, 101, 103, 104]), \
        f"Columns must be ordered (channel, kernel row, kernel column), got {first_patch}"

    # Shape follows the convolution output formula with stride and padding
    # (height and width differ, so out_h and out_w cannot be confused)
    batch = Tensor(rng.standard_normal((2, 3, 8, 6)).astype(np.float32))
    padded_cols = im2col(batch, kernel_size=3, stride=1, padding=1)
    assert padded_cols.shape == (2 * 8 * 6, 3 * 3 * 3), f"Wrong shape with padding: {padded_cols.shape}"
    strided_cols = im2col(batch, kernel_size=3, stride=2, padding=1)
    assert strided_cols.shape == (2 * 4 * 3, 3 * 3 * 3), f"Wrong shape with stride 2: {strided_cols.shape}"

    # Padding supplies zeros: the first patch of a padded image has a zero border
    corner = im2col(Tensor(np.ones((1, 1, 3, 3), dtype=np.float32)), kernel_size=3, padding=1).data[0]
    assert np.array_equal(corner, [0, 0, 0, 0, 1, 1, 0, 1, 1]), f"Padding is wrong: {corner}"

    # Non-image input is rejected
    try:
        im2col(Tensor(np.ones((3, 8, 8))), kernel_size=3)
        assert False, "Should reject a 3D tensor"
    except ValueError as e:
        assert "4D" in str(e), f"Say '4D' in the ValueError, got: {e}"

    # A kernel larger than the padded input is rejected
    try:
        im2col(Tensor(np.ones((1, 1, 2, 2))), kernel_size=3)
        assert False, "Raise ValueError when the kernel does not fit the padded input (step 1)"
    except ValueError:
        pass

    print("✅ im2col works correctly!")

if __name__ == "__main__":
    test_unit_im2col()

# %% [markdown]
r"""
### Convolution Through One Matrix Multiply

The forward spatial convolution reduces to four sequential algebraic steps, starting with the patch matrix:

| Step | Operation | Tensor Transformation | Output Shape |
| :--- | :--- | :--- | :--- |
| **1. Unroll Patches** | $X_{\text{col}} = \text{im2col}(X, K, s, p)$ | Receptive fields $\to$ rows | $(N \cdot H_{\text{out}} \cdot W_{\text{out}}, \; C_{\text{in}} \cdot K_h \cdot K_w)$ |
| **2. Flatten Filters** | $W_{\text{matrix}} = W.\text{reshape}(C_{\text{out}}, -1)^T$ | Spatial filters $\to$ columns | $(C_{\text{in}} \cdot K_h \cdot K_w, \; C_{\text{out}})$ |
| **3. Vectorized GEMM** | $Y_{\text{col}} = X_{\text{col}} @ W_{\text{matrix}} + b$ | BLAS matrix multiplication | $(N \cdot H_{\text{out}} \cdot W_{\text{out}}, \; C_{\text{out}})$ |
| **4. Spatial Layout** | $Y = Y_{\text{col}}.\text{reshape}(N, H_{\text{out}}, W_{\text{out}}, C_{\text{out}})^T$ | Channel permutation $(0, 3, 1, 2)$ | $(N, C_{\text{out}}, H_{\text{out}}, W_{\text{out}})$ |

The matrix multiply invokes `vectorized_matmul`, directly inheriting the cache efficiency and multi-core parallelism of underlying BLAS GEMM kernels.
"""

# %% nbgrader={"grade": false, "grade_id": "im2col-conv2d", "solution": true}
#| export

def im2col_conv2d(x: Tensor, weight: Tensor, bias: Optional[Tensor] = None,
                  stride: int = 1, padding: int = 0) -> Tensor:
    """
    2D convolution computed as one matrix multiply over an im2col patch matrix.

    Computes the same forward pass as Module 09's Conv2d with the same weight,
    bias, stride, and padding, but replaces its seven nested loops with one
    vectorized_matmul. Inference only: the result does not record autograd.

    TODO: Compute the convolution with im2col and vectorized_matmul

    APPROACH:
    1. Validate that weight is 4D (out_ch, in_ch, k, k) with a square kernel and
       that in_ch matches x's channel count
    2. Build the patch matrix with im2col(x, k, stride, padding)
    3. Reshape the weight to (out_ch, in_ch * k * k) and transpose it
    4. Multiply with vectorized_matmul; add the bias to every row if one is given
    5. Reshape to (N, out_h, out_w, out_ch) and transpose to (N, out_ch, out_h, out_w)

    Args:
        x: Input images, shape (N, C, H, W)
        weight: Filters, shape (out_ch, C, k, k), as in Conv2d.weight
        bias: Optional per-filter bias, shape (out_ch,), as in Conv2d.bias
        stride: Step between neighboring patches (default: 1)
        padding: Zeros added on each side of both spatial dimensions (default: 0)

    Returns:
        Feature map of shape (N, out_ch, out_h, out_w)

    EXAMPLE:
    >>> conv = Conv2d(3, 16, kernel_size=3, padding=1)
    >>> x = Tensor(np.random.randn(2, 3, 8, 8))
    >>> fast = im2col_conv2d(x, conv.weight, conv.bias, padding=1)
    >>> print(fast.shape)
    (2, 16, 8, 8)
    >>> np.allclose(fast.data, conv(x).data)
    True

    PERFORMANCE CHARACTERISTICS:
    - Same multiply-add count as the loop version
    - All of them run inside one BLAS call instead of the Python interpreter
    - Extra memory: the patch matrix, about k^2 times the input

    HINTS:
    - N, H_out, and W_out can be recovered from x.shape and the patch count, or
      recomputed with the output-size formula
    - Adding a (out_ch,) bias to an (rows, out_ch) array broadcasts across rows
    - Compare against Conv2d on a small input before timing anything
    """
    ### BEGIN SOLUTION
    if len(weight.shape) != 4 or weight.shape[2] != weight.shape[3]:
        raise ValueError(
            f"im2col_conv2d requires a 4D weight with a square kernel\n"
            f"  ❌ Got weight shape {weight.shape}\n"
            f"  💡 Conv2d stores its filters as (out_channels, in_channels, k, k)\n"
            f"  🔧 Pass conv.weight from a Conv2d layer"
        )
    if len(x.shape) != 4 or x.shape[1] != weight.shape[1]:
        raise ValueError(
            f"Input channels do not match the filters\n"
            f"  ❌ Input shape {x.shape}, weight shape {weight.shape}\n"
            f"  💡 Each filter has one slice per input channel, so x.shape[1] must equal weight.shape[1]\n"
            f"  🔧 Check that the input is (N, C, H, W) with C = {weight.shape[1]}"
        )

    N, _, H, W = x.shape
    out_ch, _, k, _ = weight.shape
    out_h = (H + 2 * padding - k) // stride + 1
    out_w = (W + 2 * padding - k) // stride + 1

    cols = im2col(x, kernel_size=k, stride=stride, padding=padding)
    w_matrix = Tensor(weight.data.reshape(out_ch, -1).T)

    out = vectorized_matmul(cols, w_matrix).data          # (N*out_h*out_w, out_ch)
    if bias is not None:
        out = out + bias.data

    return Tensor(out.reshape(N, out_h, out_w, out_ch).transpose(0, 3, 1, 2))
    ### END SOLUTION

# %% [markdown]
r"""
### 🧪 Unit Test: im2col Convolution

This test validates the matrix-multiply convolution against Module 09's loops.

**What we're testing**: Agreement with `Conv2d` for padding, stride, and no-bias
cases, output layout, and channel validation
**Why it matters**: An optimization is only correct if it computes the same
function as the reference; Module 09's `Conv2d` is that reference
**Expected**: Outputs match `Conv2d` within float tolerance in every case
"""

# %% nbgrader={"grade": true, "grade_id": "test-im2col-conv2d", "locked": true, "points": 10}
def test_unit_im2col_conv2d():
    """🧪 Test im2col convolution against Module 09's Conv2d."""
    print("🧪 Unit Test: im2col Convolution...")

    from tinytorch.core.spatial import Conv2d

    # Height and width differ, so a swapped out_h and out_w shows
    x = Tensor(rng.standard_normal((2, 3, 8, 6)).astype(np.float32))

    # Same padding, stride 1, with bias
    conv = Conv2d(3, 4, kernel_size=3, padding=1)
    conv.bias.data[:] = rng.standard_normal(4)
    fast = im2col_conv2d(x, conv.weight, conv.bias, stride=1, padding=1)
    reference = conv(x)
    assert fast.shape == reference.shape == (2, 4, 8, 6), f"Wrong output shape: {fast.shape}"
    assert np.allclose(fast.data, reference.data, atol=1e-5), \
        f"Differs from Conv2d by up to {np.abs(fast.data - reference.data).max():.2e}"

    # Stride 2, no padding, no bias
    conv_strided = Conv2d(3, 5, kernel_size=3, stride=2, bias=False)
    fast_strided = im2col_conv2d(x, conv_strided.weight, None, stride=2, padding=0)
    reference_strided = conv_strided(x)
    assert fast_strided.shape == reference_strided.shape == (2, 5, 3, 2), \
        f"Wrong strided shape: {fast_strided.shape}"
    assert np.allclose(fast_strided.data, reference_strided.data, atol=1e-5), \
        "Strided im2col convolution differs from Conv2d"

    # Channel layout: the output channel axis is second, as in Conv2d
    one_filter = Tensor(np.zeros((2, 3, 3, 3)))
    one_filter.data[1, 0, 1, 1] = 1.0  # filter 1 copies channel 0 unchanged
    copied = im2col_conv2d(x, one_filter, padding=1)
    assert np.allclose(copied.data[:, 1], x.data[:, 0]), "Output channels are in the wrong axis"
    assert np.allclose(copied.data[:, 0], 0.0), "Filter 0 is all zeros, so its channel must be zero"

    # Mismatched channels are rejected
    try:
        im2col_conv2d(Tensor(np.ones((1, 2, 8, 8))), conv.weight, padding=1)
        assert False, "Should reject input with the wrong number of channels"
    except ValueError as e:
        assert "channels" in str(e).lower(), f"Say 'channels' in the ValueError, got: {e}"

    print("✅ im2col_conv2d works correctly!")

if __name__ == "__main__":
    test_unit_im2col_conv2d()

# %% [markdown]
r"""
## 🏗️ Training Through im2col: col2im and the Backward Pass

While `im2col_conv2d` accelerates forward inference by eliminating interpreter loop overhead, training convolutional models requires propagating loss gradients backward to update weights and upstream feature maps.

### Three Gradients From One Matrix Multiply

In matrix form, the forward pass computes:

$$Y_{\text{row}} = X_{\text{col}} W + b \quad \in \mathbb{R}^{R \times C_{\text{out}}}, \quad R = N \cdot H_{\text{out}} \cdot W_{\text{out}}$$

Let $G = \frac{\partial \mathcal{L}}{\partial Y_{\text{row}}} \in \mathbb{R}^{R \times C_{\text{out}}}$ denote the incoming upstream gradient tensor. Applying reverse-mode automatic differentiation yields three exact gradient tensors:

$$\begin{aligned}
\frac{\partial \mathcal{L}}{\partial W} &= X_{\text{col}}^T G \quad \in \mathbb{R}^{(C_{\text{in}} \cdot K_h \cdot K_w) \times C_{\text{out}}} \quad &(\text{GEMM: Matmul with Patch Transpose}) \\
\frac{\partial \mathcal{L}}{\partial b} &= \sum_{r=1}^R G_{r, :} \quad \in \mathbb{R}^{C_{\text{out}}} \quad &(\text{Column Sum Reduction}) \\
\frac{\partial \mathcal{L}}{\partial X_{\text{col}}} &= G W^T \quad \in \mathbb{R}^{R \times (C_{\text{in}} \cdot K_h \cdot K_w)} \quad &(\text{GEMM: Matmul with Weight Transpose})
\end{aligned}$$

Notice that weight and patch gradients are standard dense GEMMs, so they execute at the same high FLOP/s as the forward pass.

### col2im: Dual Scatter-Accumulation Back to Spatial Layout

$\frac{\partial \mathcal{L}}{\partial X_{\text{col}}}$ represents gradients with respect to the *unrolled patches*. Because overlapping receptive fields replicate individual spatial pixels across multiple rows of $X_{\text{col}}$, the true spatial gradient $\frac{\partial \mathcal{L}}{\partial X}$ is the **sum** of all patch gradients touching each pixel:

$$\text{im2col (Forward Gathering):} \quad X_{\text{col}}[\dots, i, j, \dots] = X_{\text{padded}}[\text{slice}(i, j)]$$

$$\text{col2im (Backward Scatter-Add):} \quad \frac{\partial \mathcal{L}}{\partial X_{\text{padded}}}[\text{slice}(i, j)] \mathrel{+}= \frac{\partial \mathcal{L}}{\partial X_{\text{col}}}[\dots, i, j, \dots]$$

The in-place accumulation operator ($\mathrel{+}=$) is mathematically essential. Simple assignment ($=$) would overwrite previous contributions, retaining only the final patch's gradient.

### Receptive Field Gradient Overlap (3×3 Image with 2×2 Kernel, Stride 1)

Transmitting a unit gradient ($1.0$) from each patch back through `col2im` reveals the physical accumulation pattern across spatial coordinates:

| Image Region | Pixel Coordinates | Overlapping Receptive Fields | Accumulated Gradient Weight |
| :--- | :--- | :--- | :--- |
| **Corner Pixels** | $(0, 0), (0, 2), (2, 0), (2, 2)$ | Covered by exactly 1 patch | $1.0\times$ |
| **Edge Pixels** | $(0, 1), (1, 0), (1, 2), (2, 1)$ | Covered by 2 overlapping patches | $2.0\times$ |
| **Center Pixel** | $(1, 1)$ | Covered by all 4 overlapping patches | $4.0\times$ |

### Memory Footprint of the Backward Pass

Computing $\frac{\partial \mathcal{L}}{\partial W} = X_{\text{col}}^T G$ requires keeping the unrolled patch matrix $X_{\text{col}}$ resident in memory throughout the forward pass until the backward pass runs. For deep networks, retaining $K^2 \times$ expanded buffers across all layers can exhaust GPU VRAM.

In production memory-constrained training, frameworks employ **Activation Checkpointing**, which discards $X_{\text{col}}$ during forward and re-runs `im2col` on the fly during backward. That trades a second `im2col` per layer for a saved buffer about $K^2$ times smaller at stride 1.
"""

# %% nbgrader={"grade": false, "grade_id": "col2im", "solution": true}
#| export

def col2im(cols: Tensor, x_shape: Tuple[int, int, int, int], kernel_size: int,
           stride: int = 1, padding: int = 0) -> Tensor:
    """
    Add every row of a patch-gradient matrix back into the image it came from.

    The reverse of im2col: where im2col copied each input value into every
    patch that covers it, col2im sums the gradients of those copies into one
    gradient per input value. Overlapping patches therefore accumulate.

    TODO: Scatter-add the patch gradients back into image layout

    APPROACH:
    1. Recover N, C, H, W from x_shape and compute out_h and out_w with the
       same formula as im2col. Raise ValueError if cols.shape does not match
       (N * out_h * out_w, C * k * k), and say "does not match" in the message
    2. Undo im2col's final reshape and transpose: reshape cols to
       (N, out_h, out_w, C, k, k), then transpose(0, 3, 4, 5, 1, 2) to
       (N, C, k, k, out_h, out_w)
    3. Allocate a zero array for the padded image, (N, C, H + 2p, W + 2p)
    4. For each kernel offset (i, j), ADD cols6[:, :, i, j, :, :] into the
       strided slice padded[:, :, i : i + stride*out_h : stride,
       j : j + stride*out_w : stride]
    5. Crop the padding off and wrap the result in a Tensor

    Args:
        cols: Patch gradients, shape (N * out_h * out_w, C * k * k)
        x_shape: Shape of the original input, (N, C, H, W)
        kernel_size: Edge length of the square kernel
        stride: Step between neighboring patches (default: 1)
        padding: Zeros that im2col added on each side (default: 0)

    Returns:
        Image-shaped gradient, shape x_shape

    EXAMPLE:
    >>> ones = Tensor(np.ones((4, 4), dtype=np.float32))
    >>> print(col2im(ones, (1, 1, 3, 3), kernel_size=2).data[0, 0])
    [[1. 2. 1.]
     [2. 4. 2.]
     [1. 2. 1.]]

    HINTS:
    - Use += in the loop; = keeps only the last patch's contribution
    - Within one offset (i, j) the slice touches each pixel at most once, so
      the in-place add over the slice is safe
    - If padding is 0, the crop is the whole array
    """
    ### BEGIN SOLUTION
    N, C, H, W = x_shape
    out_h = (H + 2 * padding - kernel_size) // stride + 1
    out_w = (W + 2 * padding - kernel_size) // stride + 1
    expected = (N * out_h * out_w, C * kernel_size * kernel_size)
    if tuple(cols.shape) != expected:
        raise ValueError(
            f"Patch matrix does not match the image it should come from\n"
            f"  ❌ Got cols shape {cols.shape}, expected {expected} for x_shape={x_shape}, "
            f"kernel_size={kernel_size}, stride={stride}, padding={padding}\n"
            f"  💡 col2im must use the same x_shape, kernel_size, stride, and padding as the im2col it reverses\n"
            f"  🔧 Pass the parameters the forward pass used"
        )

    # Undo im2col's layout: rows back to (n, oh, ow), columns back to (c, i, j)
    cols6 = cols.data.reshape(N, out_h, out_w, C, kernel_size, kernel_size).transpose(0, 3, 4, 5, 1, 2)

    padded = np.zeros((N, C, H + 2 * padding, W + 2 * padding), dtype=cols6.dtype)
    for i in range(kernel_size):
        for j in range(kernel_size):
            # Accumulate: a pixel covered by several patches collects all their gradients
            padded[:, :,
                   i:i + stride * out_h:stride,
                   j:j + stride * out_w:stride] += cols6[:, :, i, j, :, :]

    return Tensor(padded[:, :, padding:padding + H, padding:padding + W])
    ### END SOLUTION

# %% [markdown]
r"""
### 🧪 Unit Test: col2im

This test validates col2im as the exact reverse of im2col.

**What we're testing**: Patch-count accumulation on the 3×3 example, the
adjoint identity `<im2col(x), c> = <x, col2im(c)>`, and padding removal
**Why it matters**: A col2im that copies instead of adds produces gradients of
the right shape and the wrong size, and training silently goes wrong
**Expected**: The 1-2-1 / 2-4-2 coverage counts, equal inner products, and an
output with the input's shape
"""

# %% nbgrader={"grade": true, "grade_id": "test-col2im", "locked": true, "points": 10}
def test_unit_col2im():
    """🧪 Test col2im as the reverse of im2col."""
    print("🧪 Unit Test: col2im...")

    # Coverage counts: a gradient of 1 from every patch entry
    counts = col2im(Tensor(np.ones((4, 4), dtype=np.float32)), (1, 1, 3, 3), kernel_size=2)
    expected = np.array([[1, 2, 1], [2, 4, 2], [1, 2, 1]], dtype=np.float32)
    assert counts.shape == (1, 1, 3, 3), f"Wrong output shape: {counts.shape}"
    assert np.array_equal(counts.data[0, 0], expected), \
        f"Overlapping patches must add up, got:\n{counts.data[0, 0]}"

    # Adjoint identity: col2im is the transpose of im2col, so for any x and c,
    # sum(im2col(x) * c) == sum(x * col2im(c)). Checked with stride and padding.
    for stride, padding in ((1, 0), (1, 1), (2, 1)):
        x = Tensor(rng.standard_normal((2, 3, 5, 8)))  # height and width differ on purpose
        cols = im2col(x, kernel_size=3, stride=stride, padding=padding)
        c = Tensor(rng.standard_normal(cols.shape))
        back = col2im(c, x.shape, kernel_size=3, stride=stride, padding=padding)
        assert back.shape == x.shape, f"col2im must return the input shape, got {back.shape}"
        lhs = float(np.sum(cols.data * c.data))
        rhs = float(np.sum(x.data * back.data))
        assert np.isclose(lhs, rhs, rtol=1e-4), \
            f"col2im is not the reverse of im2col at stride={stride}, padding={padding}: {lhs:.4f} vs {rhs:.4f}"

    # Mismatched parameters are rejected
    try:
        col2im(Tensor(np.ones((4, 4))), (1, 1, 3, 3), kernel_size=3)
        assert False, "Should reject a patch matrix that does not match the parameters"
    except ValueError as e:
        assert "does not match" in str(e), f"Check cols.shape first and say it 'does not match', got: {e}"

    print("✅ col2im works correctly!")

if __name__ == "__main__":
    test_unit_col2im()

# %% [markdown]
r"""
### A Differentiable im2col Convolutional Graph

Combining `im2col` (forward gathering) and `col2im` (backward scatter-accumulation) encapsulates spatial convolution into a standard autograd `Function` node:

| Execution Phase | Operational Step | Mathematical Transformation | Saved State | Output Shape |
| :--- | :--- | :--- | :--- | :--- |
| **Forward Pass** | 1. Patch Unroll | $X_{\text{col}} = \text{im2col}(X, K, s, p)$ | Saved on `self` for backward | $(R, C_{\text{in}} K^2)$ |
| | 2. Filter Reshape | $W_{\text{matrix}} = W.\text{reshape}(C_{\text{out}}, -1)^T$ | Saved on `self` for backward | $(C_{\text{in}} K^2, C_{\text{out}})$ |
| | 3. Dense GEMM | $Y_{\text{col}} = X_{\text{col}} W_{\text{matrix}} + b$ | — | $(R, C_{\text{out}})$ |
| | 4. Spatial Reshape | $Y = Y_{\text{col}}.\text{reshape}(N, H_{\text{out}}, W_{\text{out}}, C_{\text{out}})^T$ | Returned tensor | $(N, C_{\text{out}}, H_{\text{out}}, W_{\text{out}})$ |
| **Backward Pass** | 1. Gradient Reshape | $G = \text{grad\_output}.\text{transpose}.\text{reshape}(R, C_{\text{out}})$ | — | $(R, C_{\text{out}})$ |
| | 2. Filter Gradient | $\nabla_W = X_{\text{col}}^T G$ | Returned gradient | $(C_{\text{out}}, C_{\text{in}}, K, K)$ |
| | 3. Bias Gradient | $\nabla_b = \sum_{r} G_r$ | Returned gradient | $(C_{\text{out}},)$ |
| | 4. Input Gradient | $\nabla_X = \text{col2im}(G W_{\text{matrix}}^T, \text{shape}(X), K, s, p)$ | Returned gradient | $(N, C_{\text{in}}, H, W)$ |

`stride` and `padding` arrive as keyword arguments during `apply`. The gradient semantics match Module 09's `Conv2dFunction` exactly, and the unit test below checks that against it. The call signature does not match. Module 09's version is `Conv2dFunction.apply(x, weight, bias, layer=self)`, whose only keyword is `layer`, and it reads its stride and padding off that layer object rather than taking them as keywords of its own.
"""

# %% nbgrader={"grade": false, "grade_id": "im2col-conv2d-function", "solution": true}
#| export

class Im2colConv2dFunction(Function):
    """
    2D convolution as a differentiable operation: im2col + one matmul forward,
    two matmuls + col2im backward.

    Usage:
        out = Im2colConv2dFunction.apply(x, weight, bias, stride=1, padding=1)
        out = Im2colConv2dFunction.apply(x, weight, stride=1, padding=1)   # no bias
    """

    def forward(self, x: np.ndarray, weight: np.ndarray,
                bias: Optional[np.ndarray] = None) -> np.ndarray:
        """
        Convolve with one matrix multiply and save what backward needs.

        TODO: Compute the convolution and save the patch matrix and flattened filters

        APPROACH:
        1. Read out_ch and k from weight.shape; compute out_h and out_w
        2. Build the patch matrix: im2col(Tensor(x), k, self.stride, self.padding).data
        3. Flatten the filters: weight.reshape(out_ch, -1).T
        4. Save both on self (self.cols, self.w_matrix) with the output shape
        5. Multiply, add the bias if given, and return the array in
           (N, out_ch, out_h, out_w) layout

        EXAMPLE:
        >>> conv = Conv2d(3, 8, kernel_size=3, padding=1)
        >>> x = Tensor(rng.standard_normal((2, 3, 16, 16)))
        >>> out = Im2colConv2dFunction.apply(x, conv.weight, conv.bias, stride=1, padding=1)
        >>> out.shape
        (2, 8, 16, 16)

        HINT: The arrays arriving here are NumPy arrays, not Tensors.
        """
        ### BEGIN SOLUTION
        N, _, H, W = x.shape
        out_ch, _, k, _ = weight.shape
        out_h = (H + 2 * self.padding - k) // self.stride + 1
        out_w = (W + 2 * self.padding - k) // self.stride + 1

        self.cols = im2col(Tensor(x), k, self.stride, self.padding).data
        self.w_matrix = weight.reshape(out_ch, -1).T
        self.out_shape = (N, out_h, out_w, out_ch)

        out = self.cols @ self.w_matrix
        if bias is not None:
            out = out + bias
        return out.reshape(self.out_shape).transpose(0, 3, 1, 2)
        ### END SOLUTION

    def backward(self, grad_output: np.ndarray) -> Tuple[np.ndarray, ...]:
        """
        Turn the output gradient into gradients for the input, weight, and bias.

        TODO: Compute grad_x, grad_weight, and (if there is a bias) grad_bias

        APPROACH:
        1. Move grad_output from (N, out_ch, out_h, out_w) to (R, out_ch):
           transpose(0, 2, 3, 1), then reshape(-1, out_ch)
        2. grad_W = self.cols.T @ G, then transpose and reshape to weight's shape
        3. grad_cols = G @ self.w_matrix.T, then col2im it back to x's shape
        4. grad_b = G.sum(axis=0)
        5. Return one gradient per input: (grad_x, grad_weight) or
           (grad_x, grad_weight, grad_b)

        EXAMPLE:
        >>> out = Im2colConv2dFunction.apply(x, conv.weight, conv.bias, stride=1, padding=1)
        >>> out.sum().backward()
        >>> conv.weight.grad.shape
        (8, 3, 3, 3)

        HINTS:
        - self.inputs holds the input Tensors: (x, weight) or (x, weight, bias)
        - The transpose in step 1 undoes the one at the end of forward
        """
        ### BEGIN SOLUTION
        x, weight = self.inputs[0], self.inputs[1]
        out_ch, _, k, _ = weight.shape

        G = np.asarray(grad_output).transpose(0, 2, 3, 1).reshape(-1, out_ch)

        grad_weight = (self.cols.T @ G).T.reshape(weight.shape)
        grad_cols = G @ self.w_matrix.T
        grad_x = col2im(Tensor(grad_cols), x.shape, k, self.stride, self.padding).data

        if len(self.inputs) > 2:
            return grad_x, grad_weight, G.sum(axis=0)
        return grad_x, grad_weight
        ### END SOLUTION

# %% [markdown]
r"""
### 🧪 Unit Test: im2col Convolution Gradients

This test validates the im2col backward pass against Module 09's loops.

**What we're testing**: Output, input gradient, weight gradient, and bias
gradient all match `Conv2d` on the same weights, with and without stride
**Why it matters**: A convolution that computes the right output with the wrong
gradients trains a different model; only a gradient check catches it
**Expected**: Every gradient agrees with Conv2d's backward within float tolerance
"""

# %% nbgrader={"grade": true, "grade_id": "test-im2col-conv2d-function", "locked": true, "points": 15}
def test_unit_im2col_conv2d_function():
    """🧪 Test im2col convolution gradients against Module 09's Conv2d."""
    print("🧪 Unit Test: im2col Convolution Gradients...")

    from tinytorch.core.spatial import Conv2d

    def grads_of(output, tensors):
        # A fixed random projection makes every output element matter differently
        projection = Tensor(np.random.default_rng(11).standard_normal(output.shape))
        (output * projection).sum().backward()
        return [np.asarray(getattr(t.grad, "data", t.grad)) for t in tensors]

    for stride, padding in ((1, 1), (2, 0)):
        conv = Conv2d(3, 4, kernel_size=3, stride=stride, padding=padding)
        conv.bias.data[:] = rng.standard_normal(4)
        x_data = rng.standard_normal((2, 3, 5, 8)).astype(np.float32)  # height and width differ on purpose

        # Reference: Module 09's loops
        x_ref = Tensor(x_data, requires_grad=True)
        out_ref = conv(x_ref)
        ref = grads_of(out_ref, [x_ref, conv.weight, conv.bias])

        # im2col path on copies of the same parameters
        x = Tensor(x_data, requires_grad=True)
        w = Tensor(conv.weight.data.copy(), requires_grad=True)
        b = Tensor(conv.bias.data.copy(), requires_grad=True)
        out = Im2colConv2dFunction.apply(x, w, b, stride=stride, padding=padding)
        assert out._grad_fn is not None, \
            "Output has no _grad_fn: backward() would never reach this convolution"
        assert np.allclose(out.data, out_ref.data, atol=1e-5), \
            f"Forward pass differs from Conv2d at stride={stride}, padding={padding}"
        got = grads_of(out, [x, w, b])

        for name, g, r in zip(("input", "weight", "bias"), got, ref):
            assert g.shape == r.shape, f"{name} gradient shape {g.shape}, expected {r.shape}"
            assert np.allclose(g, r, atol=1e-4), \
                f"{name} gradient differs from Conv2d by up to {np.abs(g - r).max():.2e} " \
                f"at stride={stride}, padding={padding}"

    # Without a bias there are exactly two gradients
    x = Tensor(rng.standard_normal((1, 2, 5, 5)), requires_grad=True)
    w = Tensor(rng.standard_normal((3, 2, 3, 3)), requires_grad=True)
    out = Im2colConv2dFunction.apply(x, w, stride=1, padding=0)
    out.sum().backward()
    assert x.grad is not None and w.grad is not None, "Gradients must reach input and weight without a bias"

    print("✅ Im2colConv2dFunction works correctly!")

if __name__ == "__main__":
    test_unit_im2col_conv2d_function()

# %% [markdown]
r"""
## 🔧 Integration: Measuring Acceleration Gains with Profiler

Now let's use the **Profiler** tool you built in Module 14 to measure the actual performance improvements from vectorization. This demonstrates the full workflow: build profiling tools (M14), apply optimizations (M15-M17), measure gains.

This is how professional ML engineers work: profile → optimize → measure → repeat.
"""

# %% nbgrader={"grade": false, "grade_id": "demo-profiler-acceleration", "solution": false}
# Import Profiler from Module 14 (Module 17 comes after Module 14)
from tinytorch.perf.profiling import Profiler

def explore_acceleration_with_profiler():
    """📊 Demonstrate acceleration gains using Profiler from Module 14."""

    print("📊 Measuring Acceleration Gains with Profiler")
    print("=" * 70)

    profiler = Profiler()

    # Create two simple models: one slow (loop-based), one fast (vectorized)
    class SlowLinear:
        """Linear layer using explicit loops (slow)."""
        def __init__(self, in_features, out_features):
            self.weight = Tensor(rng.standard_normal((in_features, out_features)).astype(np.float32) * 0.01)

        def forward(self, x):
            # Explicit loop implementation (for demonstration)
            batch_size = x.shape[0]
            out_features = self.weight.shape[1]
            result = np.zeros((batch_size, out_features), dtype=np.float32)

            for i in range(batch_size):
                for j in range(out_features):
                    for k in range(x.shape[1]):
                        result[i, j] += x.data[i, k] * self.weight.data[k, j]

            return Tensor(result)

    class BroadcastLinear:
        """Linear layer vectorized with broadcasting, but NOT a BLAS GEMM.

        One broadcast multiply plus one sum reduction. Every multiply-add happens
        inside compiled NumPy, exactly as in FastLinear, but the work is spread
        over a materialized (batch, in, out) temporary instead of being handed to
        a blocked, SIMD, multi-threaded GEMM kernel. This is the baseline that
        separates "left the interpreter" from "reached BLAS".
        """
        def __init__(self, in_features, out_features):
            self.weight = Tensor(rng.standard_normal((in_features, out_features)).astype(np.float32) * 0.01)

        def forward(self, x):
            products = x.data[:, :, None] * self.weight.data[None, :, :]
            return Tensor(products.sum(axis=1))

    class FastLinear:
        """Linear layer using vectorized matmul (fast)."""
        def __init__(self, in_features, out_features):
            self.weight = Tensor(rng.standard_normal((in_features, out_features)).astype(np.float32) * 0.01)

        def forward(self, x):
            # Vectorized implementation
            return vectorized_matmul(x, self.weight)

    in_features, out_features = 128, 64
    batch_size = 32

    # Create models
    slow_model = SlowLinear(in_features, out_features)
    broadcast_model = BroadcastLinear(in_features, out_features)
    fast_model = FastLinear(in_features, out_features)
    broadcast_model.weight.data[:] = slow_model.weight.data
    fast_model.weight.data[:] = slow_model.weight.data

    # Create input
    input_tensor = Tensor(rng.standard_normal((batch_size, in_features)).astype(np.float32))

    np.testing.assert_allclose(fast_model.forward(input_tensor).data,
                               slow_model.forward(input_tensor).data, rtol=1e-4, atol=1e-6)
    np.testing.assert_allclose(broadcast_model.forward(input_tensor).data,
                               slow_model.forward(input_tensor).data, rtol=1e-4, atol=1e-6)
    print("\n🐢 BEFORE: Loop-based implementation")
    print("-" * 70)

    # Both models do exactly the same arithmetic: one multiply and one add per
    # (batch, in, out) triple. We count it here rather than calling
    # profiler.count_flops, because that dispatches on the class name and these
    # local classes are neither 'Linear' nor 'Sequential'. It would silently fall
    # through to prod(input_shape) and report 4,096 instead of 524,288.
    total_flops = 2 * batch_size * in_features * out_features

    # Measure slow model
    slow_latency = profiler.measure_latency(slow_model, input_tensor, warmup=3, iterations=10)

    # Latencies here span four orders of magnitude, so report microseconds. At
    # millisecond resolution the vectorized paths both round to 0.00 and every
    # ratio derived from them is meaningless.
    print(f"   Latency: {slow_latency * 1000:,.1f} µs")
    print(f"   FLOPs: {total_flops:,}")
    print(f"   Throughput: {total_flops / (slow_latency / 1000) / 1e9:.2f} GFLOP/s")

    print("\n🏃 MIDDLE: Vectorized with broadcasting, no GEMM kernel")
    print("-" * 70)

    # Same arithmetic again, still no Python-level loop, but the reduction runs as
    # a generic broadcast-and-sum rather than a tuned GEMM.
    broadcast_latency = profiler.measure_latency(broadcast_model, input_tensor, warmup=3, iterations=10)

    print(f"   Latency: {broadcast_latency * 1000:,.1f} µs")
    print(f"   FLOPs: {total_flops:,}")
    print(f"   Throughput: {total_flops / (broadcast_latency / 1000) / 1e9:.2f} GFLOP/s")

    print("\n🚀 AFTER: Vectorized implementation (np.matmul → BLAS GEMM)")
    print("-" * 70)

    # Measure fast model. Same FLOP count: the arithmetic is identical, only the
    # execution differs. That is the whole point of the comparison.
    fast_latency = profiler.measure_latency(fast_model, input_tensor, warmup=3, iterations=10)

    print(f"   Latency: {fast_latency * 1000:,.1f} µs")
    print(f"   FLOPs: {total_flops:,}")
    print(f"   Throughput: {total_flops / (fast_latency / 1000) / 1e9:.2f} GFLOP/s")

    print("\n📈 ACCELERATION GAINS, SPLIT BY CAUSE")
    print("=" * 70)
    speedup = slow_latency / fast_latency
    interpreter_factor = slow_latency / broadcast_latency
    blas_factor = broadcast_latency / fast_latency
    print(f"   Total speedup, loops → np.matmul: {speedup:,.0f}x")
    print(f"   Time saved: {(slow_latency - fast_latency) * 1000:,.1f} µs per inference")
    print(f"   ├─ Leaving the CPython interpreter: {interpreter_factor:,.0f}x")
    print(f"   └─ Reaching the BLAS GEMM kernel:   {blas_factor:,.0f}x")

    print("\n💡 Key Insight:")
    print(f"   The headline {speedup:,.0f}x is two different wins multiplied together, and the")
    print(f"   larger one is not the interesting one. About {interpreter_factor:,.0f}x comes from moving")
    print(f"   {batch_size * in_features * out_features:,} scalar multiply-adds out of Python bytecode into")
    print(f"   compiled array code; the broadcast version already collects that, and it")
    print(f"   never calls a GEMM. Only the remaining {blas_factor:,.0f}x is what SIMD, cache blocking,")
    print(f"   and multi-threaded BLAS actually buy on top of being vectorized at all.")
    print(f"   Quoting {speedup:,.0f}x as evidence for BLAS credits it with the interpreter's bill.")
    print("\n✅ Same math, three different execution substrates!")

if __name__ == "__main__":
    explore_acceleration_with_profiler()

# %% [markdown]
r"""
## 📊 Systems Analysis: Performance Scaling Patterns

Let's analyze how our acceleration techniques perform across different scenarios and understand their scaling characteristics.
"""

# %% nbgrader={"grade": false, "grade_id": "analyze-vectorization", "solution": false}
def analyze_vectorization_scaling():
    """📊 Analyze vectorization performance across different tensor sizes."""
    print("📊 Analyzing vectorization scaling behavior...")
    print("AI and GB/s use idealized byte counts, not measured memory traffic.")

    # Test sizes spanning different cache regimes
    sizes = [64, 128, 256, 512, 1024, 2048]

    print("\n🔍 Vectorization Scaling Analysis:")
    print("┌─────────┬─────────────┬─────────────┬─────────────┬─────────────┐")
    print("│  Size   │ Time (ms)   │ GFLOPS      │ Bandwidth   │ Arith. Int. │")
    print("│         │             │             │ (GB/s)      │ (FLOP/byte) │")
    print("├─────────┼─────────────┼─────────────┼─────────────┼─────────────┤")

    for size in sizes:
        # Create test matrices
        a = Tensor(rng.standard_normal((size, size)).astype(np.float32))
        b = Tensor(rng.standard_normal((size, size)).astype(np.float32))

        # Warm up
        for _ in range(2):
            _ = vectorized_matmul(a, b)

        # Time vectorized implementation
        iterations = max(1, 100 // (size // 64))  # Fewer iterations for larger sizes
        start = time.perf_counter()
        for _ in range(iterations):
            result = vectorized_matmul(a, b)
        elapsed = (time.perf_counter() - start) / iterations

        # Calculate performance metrics
        flops = 2 * size**3  # 2N³ FLOPs for matrix multiplication
        gflops = flops / (elapsed * 1e9)

        bytes_accessed = 3 * size * size * 4  # 3 matrices × size² × 4 bytes
        bandwidth = bytes_accessed / (elapsed * 1e9)

        # Arithmetic intensity grows with N (2N³ FLOPs over 12N² bytes = N/6):
        # bigger matmuls do more work per byte moved, so they become compute-bound
        intensity = flops / bytes_accessed

        print(f"│ {size:6d}  │ {elapsed*1000:9.2f}   │ {gflops:9.1f}   │ {bandwidth:9.1f}   │ {intensity:9.1f}   │")

    print("└─────────┴─────────────┴─────────────┴─────────────┴─────────────┘")

    print(f"\n💡 Vectorization insights:")
    print(f"   • Small matrices: Limited by overhead and cache effects")
    print(f"   • Medium matrices: Sweet spot for cache reuse")
    print(f"   • Large matrices: Cache reuse and compute throughput both matter")
    print(f"   • BLAS libraries automatically optimize for each size regime")
    print("🚀 Vectorization effectiveness depends on problem size and hardware")

if __name__ == "__main__":
    analyze_vectorization_scaling()

# %% [markdown]
r"""
### Does Our Tiling Actually Help?

The L1 residency derivation earlier in this module said three `t × t` float32
blocks fit a 32 KB L1 when `t ≤ 52`, which points at `t = 32`, and `tiled_matmul`
nonetheless defaults to 64.
Rather than trust either number, sweep the tile size against one `np.matmul`
call on the same matrices and read the answer off the table.
"""

# %% nbgrader={"grade": false, "grade_id": "analyze-tiling", "solution": false}
def analyze_tiling_effectiveness():
    """📊 Sweep tile size for tiled_matmul and compare against one BLAS call."""
    print("📊 Analyzing tile size against a single BLAS call...")

    sizes = [256, 512, 1024]
    tile_sizes = [32, 64, 128, 256]

    print("\n🔍 tiled_matmul vs np.matmul (time, and slowdown versus BLAS):")
    cell = "─" * 18
    print("┌───────┬───────────┬" + "┬".join(cell for _ in tile_sizes) + "┐")
    print("│   N   │ BLAS (ms) │" + "│".join(f"{f'tile={t} (ms)':^18}" for t in tile_sizes) + "│")
    print("├───────┼───────────┼" + "┼".join(cell for _ in tile_sizes) + "┤")

    for size in sizes:
        a = Tensor(rng.standard_normal((size, size)).astype(np.float32))
        b = Tensor(rng.standard_normal((size, size)).astype(np.float32))

        for _ in range(DEFAULT_WARMUP_ITERATIONS):
            _ = vectorized_matmul(a, b)
        start = time.perf_counter()
        for _ in range(DEFAULT_TIMING_ITERATIONS):
            _ = vectorized_matmul(a, b)
        blas_time = (time.perf_counter() - start) / DEFAULT_TIMING_ITERATIONS

        cells = []
        for tile in tile_sizes:
            _ = tiled_matmul(a, b, tile_size=tile)  # warmup
            start = time.perf_counter()
            tiled = tiled_matmul(a, b, tile_size=tile)
            tile_time = time.perf_counter() - start
            assert np.allclose(tiled.data, (ref := vectorized_matmul(a, b).data), rtol=1e-5, atol=1e-5 * np.abs(ref).max()), \
                f"Tiled result diverged at tile_size={tile}"
            cells.append(f" {tile_time*1000:8.2f} ({tile_time/blas_time:5.1f}×)")

        print(f"│ {size:5d} │ {blas_time*1000:9.3f} │" + "│".join(cells) + "│")

    print("└───────┴───────────┴" + "┴".join(cell for _ in tile_sizes) + "┘")

    print("\n💡 What the sweep shows (the parenthesized factor is slowdown vs BLAS):")
    print("   • Small tiles lose to one np.matmul call; the factors above say by how much.")
    print("     The gap closes as the tile approaches N, where the loop becomes one call.")
    print("     The BLAS library already blocks for L1 and L2, in assembly, and our tile")
    print("     loop pays Python overhead on top of that")
    print("   • Time falls as the tile GROWS, the opposite of what the 32 KB L1")
    print("     derivation predicts, because fewer, larger block products mean")
    print("     fewer Python iterations and more work per BLAS call")
    print("   • So t ≤ 52 answers the wrong question for this implementation. The")
    print("     binding constraint is interpreter overhead, not L1 capacity, which")
    print("     is also why the function defaults to 64 rather than to 32")
    print("🚀 Tiling is how a GEMM kernel is built, not how you beat one from Python")

if __name__ == "__main__":
    analyze_tiling_effectiveness()

# %% [markdown]
r"""
### Arithmetic Intensity: Placing Three Operations on the Roofline

The roofline model predicts that operations doing more arithmetic per byte reach higher throughput. The next cell times three operations from low to high intensity. The byte counts are idealized, so compare the order and the trend, not the exact position.
"""

# %% nbgrader={"grade": false, "grade_id": "analyze-arithmetic-intensity", "solution": false}
def analyze_arithmetic_intensity():
    """📊 Demonstrate the roofline model with different operations."""
    print("📊 Analyzing arithmetic intensity patterns...")
    print("AI and GB/s below use idealized byte counts, not measured memory traffic.")
    print("GELU assumes a compiled fused kernel; our NumPy version allocates temporaries.")

    size = 1024
    iterations = 10

    operations = []

    # Create test data
    x = Tensor(rng.standard_normal((size, size)).astype(np.float32))
    y = Tensor(rng.standard_normal((size, size)).astype(np.float32))

    print("\n🎯 Arithmetic Intensity Analysis:")
    print("┌─────────────────────┬─────────┬─────────────┬─────────────┬─────────────┐")
    print("│ Operation           │ AI      │ Time (ms)   │ GFLOPS      │ GB/s        │")
    print("│                     │(FLOPs/B)│             │             │             │")
    print("├─────────────────────┼─────────┼─────────────┼─────────────┼─────────────┤")

    # 1. Element-wise addition (very low arithmetic intensity)
    start = time.perf_counter()
    for _ in range(iterations):
        _ = Tensor(x.data + y.data)
    add_time = (time.perf_counter() - start) / iterations

    add_flops = size * size  # One addition per element
    add_bytes = 3 * size * size * 4  # Read x, read y, write result
    add_ai = add_flops / add_bytes
    add_gflops = add_flops / (add_time * 1e9)
    add_bandwidth = add_bytes / (add_time * 1e9)

    print(f"│ Element-wise Add    │ {add_ai:7.3f} │ {add_time*1000:9.2f}   │ {add_gflops:9.1f}   │ {add_bandwidth:9.1f}   │")

    # 2. Element-wise multiply (still low, but slightly higher)
    start = time.perf_counter()
    for _ in range(iterations):
        _ = Tensor(x.data * y.data)
    mul_time = (time.perf_counter() - start) / iterations

    mul_flops = size * size
    mul_bytes = 3 * size * size * 4
    mul_ai = mul_flops / mul_bytes
    mul_gflops = mul_flops / (mul_time * 1e9)
    mul_bandwidth = mul_bytes / (mul_time * 1e9)

    print(f"│ Element-wise Mult   │ {mul_ai:7.3f} │ {mul_time*1000:9.2f}   │ {mul_gflops:9.1f}   │ {mul_bandwidth:9.1f}   │")

    # 3. GELU (medium arithmetic intensity)
    start = time.perf_counter()
    for _ in range(iterations):
        _ = fused_gelu(x)
    gelu_time = (time.perf_counter() - start) / iterations

    gelu_flops = size * size * 8  # Approximate: x³, add, mul, tanh, etc.
    gelu_bytes = 2 * size * size * 4  # Read x, write result
    gelu_ai = gelu_flops / gelu_bytes
    gelu_gflops = gelu_flops / (gelu_time * 1e9)
    gelu_bandwidth = gelu_bytes / (gelu_time * 1e9)

    print(f"│ Fused GELU          │ {gelu_ai:7.3f} │ {gelu_time*1000:9.2f}   │ {gelu_gflops:9.1f}   │ {gelu_bandwidth:9.1f}   │")

    # 4. Matrix multiplication (high arithmetic intensity)
    start = time.perf_counter()
    for _ in range(iterations):
        _ = vectorized_matmul(x, y)
    matmul_time = (time.perf_counter() - start) / iterations

    matmul_flops = 2 * size**3  # 2N³ FLOPs
    matmul_bytes = 3 * size * size * 4  # 3 matrices
    matmul_ai = matmul_flops / matmul_bytes
    matmul_gflops = matmul_flops / (matmul_time * 1e9)
    matmul_bandwidth = matmul_bytes / (matmul_time * 1e9)

    print(f"│ Matrix Multiply     │ {matmul_ai:7.3f} │ {matmul_time*1000:9.2f}   │ {matmul_gflops:9.1f}   │ {matmul_bandwidth:9.1f}   │")

    print("└─────────────────────┴─────────┴─────────────┴─────────────┴─────────────┘")

    print(f"\n💡 Roofline Model Insights:")
    print("   📊 Ridge point = peak FLOP/s / memory bandwidth in bytes/s")
    print("   📊 Below the ridge: the roofline is limited by memory bandwidth")
    print("   📊 Above the ridge: the roofline is limited by compute throughput")
    print("   📊 The ridge depends on hardware, precision, and the memory level")
    print("   Example: 10 TFLOP/s / 100 GB/s gives a ridge of 100 FLOPs/byte")
    print("   At 20 FLOPs/byte, that example is memory-bandwidth limited")
    print("   Actual performance can fall below either roof due to other overheads")
    print(f"   🎯 Matrix multiplication ({matmul_ai:.1f} AI) is ideal for GPUs/TPUs")
    print(f"   ⚡ Element-wise ops ({add_ai:.3f} AI) need memory optimization")
    print("🚀 Design algorithms with high arithmetic intensity for performance")

if __name__ == "__main__":
    analyze_arithmetic_intensity()

# %% [markdown]
r"""
### Memory Efficiency Analysis

Understanding memory allocation patterns is crucial for performance.
Let's measure how different implementations use memory.
"""

# %% nbgrader={"grade": false, "grade_id": "analyze-memory", "solution": false}
def analyze_memory_efficiency():
    """📊 Analyze memory allocation patterns for different operations."""
    print("📊 Analyzing memory efficiency patterns...")

    import tracemalloc

    sizes = [100, 500, 1000]

    print("\n🔍 Memory Allocation Analysis:")
    print("┌─────────┬──────────────┬──────────────┬──────────────┐")
    print("│  Size   │ Vectorized   │ Unfused GELU │ Fused GELU   │")
    print("│         │ Matmul (MB)  │ (MB)         │ (MB)         │")
    print("├─────────┼──────────────┼──────────────┼──────────────┤")

    for size in sizes:
        x = Tensor(rng.standard_normal((size, size)).astype(np.float32))
        y = Tensor(rng.standard_normal((size, size)).astype(np.float32))

        # Measure vectorized matmul
        tracemalloc.start()
        _ = vectorized_matmul(x, y)
        _, matmul_peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        # Measure unfused GELU
        tracemalloc.start()
        _ = unfused_gelu(x)
        _, unfused_peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        # Measure fused GELU
        tracemalloc.start()
        _ = fused_gelu(x)
        _, fused_peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        print(f"│ {size:6d}  │ {matmul_peak/1e6:10.2f}   │ {unfused_peak/1e6:10.2f}   │ {fused_peak/1e6:10.2f}   │")

    print("└─────────┴──────────────┴──────────────┴──────────────┘")

    print("\n💡 Key insights:")
    print("   • Inputs were allocated before tracing and are excluded from these peaks")
    print("   • Unfused GELU retains intermediate Tensor copies")
    print("   • Compact GELU still allocates NumPy temporaries")
    print("   • Allocation peaks are not memory bandwidth measurements")
    print("🚀 Memory efficiency critical for large batch sizes and limited GPU memory")

if __name__ == "__main__":
    analyze_memory_efficiency()

# %% [markdown]
r"""
### Convolution Lowering Analysis

im2col makes two claims: the matrix multiply is much faster than Module 09's
loops, and the patch matrix costs about `k × k` times the input's memory. Measure
both on layers shaped like the CNN milestones, kept small enough that the loop
version finishes in a few seconds, first for the forward pass alone and then for
a full training step through `Im2colConv2dFunction`.
"""

# %% nbgrader={"grade": false, "grade_id": "analyze-im2col", "solution": false}
def analyze_im2col_tradeoff():
    """📊 Measure the speed and memory trade-off of im2col convolution."""
    print("📊 Analyzing im2col convolution against Module 09's loops...")

    from tinytorch.core.spatial import Conv2d

    # (batch, in_ch, out_ch, size): a first layer on RGB input, then a deeper one
    layers = [(2, 3, 16, 16), (2, 16, 32, 16)]
    kernel_size, padding = 3, 1

    print("\n🔍 Loops vs im2col + one matmul (3×3 kernel, same padding):")
    print("┌──────────────────────┬────────────┬────────────┬──────────┬──────────────┐")
    print("│ Layer                │ Loops (ms) │ im2col (ms)│ Speedup  │ Patch memory │")
    print("├──────────────────────┼────────────┼────────────┼──────────┼──────────────┤")

    for batch, in_ch, out_ch, size in layers:
        conv = Conv2d(in_ch, out_ch, kernel_size=kernel_size, padding=padding)
        x = Tensor(rng.standard_normal((batch, in_ch, size, size)).astype(np.float32))

        # Both paths get the same treatment: warm up, then average. The loop
        # version is slow enough that it gets fewer iterations, but a cold
        # single-shot baseline against a warmed average is not a comparison.
        loop_iterations = 2
        reference = conv(x)  # warmup
        start = time.perf_counter()
        for _ in range(loop_iterations):
            reference = conv(x)
        loop_time = (time.perf_counter() - start) / loop_iterations

        _ = im2col_conv2d(x, conv.weight, conv.bias, padding=padding)  # warmup
        start = time.perf_counter()
        for _ in range(DEFAULT_TIMING_ITERATIONS):
            fast = im2col_conv2d(x, conv.weight, conv.bias, padding=padding)
        im2col_time = (time.perf_counter() - start) / DEFAULT_TIMING_ITERATIONS

        assert np.allclose(fast.data, reference.data, atol=1e-5), "im2col must match the loops"

        patch_bytes = im2col(x, kernel_size, padding=padding).data.size * BYTES_PER_FLOAT32
        input_bytes = x.data.size * BYTES_PER_FLOAT32
        label = f"{batch}×{in_ch}→{out_ch} @ {size}×{size}"
        print(f"│ {label:20s} │ {loop_time*1000:10.1f} │ {im2col_time*1000:10.3f} │ "
              f"{loop_time/im2col_time:7.0f}× │ {patch_bytes/input_bytes:5.1f}× input │")

    print("└──────────────────────┴────────────┴────────────┴──────────┴──────────────┘")

    # Training needs forward AND backward. Time one full step on each path.
    print("\n🔍 One training step (forward + backward):")
    print("┌──────────────────────┬────────────┬────────────┬──────────┐")
    print("│ Layer                │ Loops (ms) │ im2col (ms)│ Speedup  │")
    print("├──────────────────────┼────────────┼────────────┼──────────┤")
    for batch, in_ch, out_ch, size in layers:
        conv = Conv2d(in_ch, out_ch, kernel_size=kernel_size, padding=padding)
        x_data = rng.standard_normal((batch, in_ch, size, size)).astype(np.float32)

        # Gradients accumulate into the same parameter Tensors on every backward
        # call, so clear them between timed steps. Otherwise later iterations time
        # a growing gradient rather than one training step.
        def clear_grads(*tensors):
            for t in tensors:
                t.grad = None

        loop_iterations = 2
        conv(Tensor(x_data, requires_grad=True)).sum().backward()  # warmup
        clear_grads(conv.weight, conv.bias)
        start = time.perf_counter()
        for _ in range(loop_iterations):
            conv(Tensor(x_data, requires_grad=True)).sum().backward()
            clear_grads(conv.weight, conv.bias)
        loop_step = (time.perf_counter() - start) / loop_iterations

        w = Tensor(conv.weight.data.copy(), requires_grad=True)
        b = Tensor(conv.bias.data.copy(), requires_grad=True)
        Im2colConv2dFunction.apply(Tensor(x_data, requires_grad=True), w, b,
                                   stride=1, padding=padding).sum().backward()  # warmup
        clear_grads(w, b)
        start = time.perf_counter()
        for _ in range(DEFAULT_TIMING_ITERATIONS):
            Im2colConv2dFunction.apply(Tensor(x_data, requires_grad=True), w, b,
                                       stride=1, padding=padding).sum().backward()
            clear_grads(w, b)
        im2col_step = (time.perf_counter() - start) / DEFAULT_TIMING_ITERATIONS

        label = f"{batch}×{in_ch}→{out_ch} @ {size}×{size}"
        print(f"│ {label:20s} │ {loop_step*1000:10.1f} │ {im2col_step*1000:10.3f} │ {loop_step/im2col_step:7.0f}× │")
    print("└──────────────────────┴────────────┴────────────┴──────────┘")

    print("\n💡 Key insights:")
    print("   • Both versions do the same multiply-adds; the loops run them one at a time in Python")
    print("   • The patch matrix repeats each interior pixel up to k×k = 9 times")
    print("   • Speedups depend on the machine; the memory ratio depends only on the shapes")
    print("🚀 im2col trades memory for one large, fast matrix multiply")

if __name__ == "__main__":
    analyze_im2col_tradeoff()

# %% [markdown]
r"""
### Optimization Insights: Production Acceleration Strategy

The measurements above cover what this module built. Choosing between techniques
on a real project is a judgment call rather than a measurement, so it belongs in
prose, and the table below is engineering opinion, not output.

| Workload | Vectorize | Fuse kernels | Graph optimization |
| :--- | :--- | :--- | :--- |
| **Research training** | ✅ Always | ⚡ If activations dominate memory | ❌ Compile times cost more than they save |
| **Production training** | ✅ Always | ✅ Memory pressure is the binding constraint | ⚡ Worth it once the model stops changing |
| **Real-time inference** | ✅ Always | ✅ Removes per-layer launch and traffic overhead | ✅ Latency is the product |
| **Edge deployment** | ✅ Always | ✅ Smaller peak memory on a shared bus | ❌ Too tied to one target's silicon |
| **Batch inference** | ✅ Always | ⚡ Throughput hides some latency | ⚡ Only for a stable, high-volume model |

Two things that table does not capture. First, kernel fusion means a *compiled*
fused kernel; rewriting a NumPy expression more compactly, as this module's 📊
measurement shows, buys allocation peak and not time. Second, "graph
optimization" is the one column whose value swings hardest on hardware, which is
exactly why it is the wrong first move on a device you do not control.

### Implementation Priority Framework

- **Phase 1, always: vectorization.** Low risk, large reward, works on any
  hardware, and the foundation every later optimization assumes.
- **Phase 2, when memory constrained: kernel fusion.** Targets memory-bound
  element-wise chains. Moderate complexity, and the wins are real once a compiler
  is doing the fusing.
- **Phase 3, at scale: mixed precision and batching.** Essential for large model
  training, needs careful numerical validation, and the benefit depends on whether
  the hardware has a faster roof at the lower precision.
- **Phase 4, in production: graph optimization.** Maximum performance extraction,
  highest implementation cost, tuned per deployment target.

The ordering is the point. Start simple, add complexity only when a measurement
says the simple thing has run out, and profile before and after every step.
"""

# %% [markdown]
r"""
## 🧪 Module Integration Test

Final validation that all acceleration components work together correctly.
"""

# %% nbgrader={"grade": true, "grade_id": "test-module", "locked": true, "points": 20}
def test_module():
    """🧪 Module Test: Complete Integration

    Comprehensive test of entire acceleration module functionality.

    This final test ensures:
    - All acceleration techniques work correctly
    - Performance improvements are measurable
    - Components integrate seamlessly
    - Module is ready for production use
    """
    print("🧪 RUNNING MODULE INTEGRATION TEST")
    print("=" * 50)

    # Run all unit tests
    print("Running unit tests...")
    test_unit_vectorized_matmul()
    test_unit_fused_gelu()
    test_unit_fusion_speedup()
    test_unit_tiled_matmul()
    test_unit_im2col()
    test_unit_im2col_conv2d()
    test_unit_col2im()
    test_unit_im2col_conv2d_function()

    print("\nRunning integration scenarios...")

    # Test realistic acceleration pipeline
    print("🧪 Integration Test: Complete acceleration pipeline...")

    # Create realistic model scenario
    batch_size, seq_len, hidden_dim = 16, 64, 256
    print(f"   Model config: batch={batch_size}, seq_len={seq_len}, hidden={hidden_dim}")

    # Test data
    x = Tensor(rng.standard_normal((batch_size, seq_len, hidden_dim)).astype(np.float32))
    weight = Tensor(rng.standard_normal((hidden_dim, hidden_dim)).astype(np.float32))
    print(f"   Input tensor: {x.shape}, Weight tensor: {weight.shape}")

    # Test complete pipeline: reshape → matmul → activation
    print("   Testing vectorized operations...")

    # Reshape for matrix multiplication (flatten batch and sequence)
    x_reshaped = Tensor(x.data.reshape(-1, hidden_dim))
    assert x_reshaped.shape == (batch_size * seq_len, hidden_dim)

    # Vectorized matrix multiplication
    linear_output = vectorized_matmul(x_reshaped, weight)
    assert linear_output.shape == (batch_size * seq_len, hidden_dim)
    print(f"   ✅ Matrix multiplication: {x_reshaped.shape} @ {weight.shape} → {linear_output.shape}")

    # Fused activation
    activated = fused_gelu(linear_output)
    assert activated.shape == linear_output.shape
    print(f"   ✅ Fused GELU activation: {linear_output.shape} → {activated.shape}")

    # Reshape back to original structure
    final_output = Tensor(activated.data.reshape(batch_size, seq_len, hidden_dim))
    assert final_output.shape == x.shape
    print(f"   ✅ Output reshape: {activated.shape} → {final_output.shape}")

    class AcceleratedMLP:
        def __init__(self, hidden_dim):
            self.hidden_dim = hidden_dim
            self.weight1 = Tensor(rng.standard_normal((hidden_dim, hidden_dim)).astype(np.float32))
            self.weight2 = Tensor(rng.standard_normal((hidden_dim, hidden_dim)).astype(np.float32))

        def __call__(self, x):
            # Simulate transformer block: linear → activation → linear
            batch_size, seq_len, hidden_dim = x.shape
            x_flat = Tensor(x.data.reshape(-1, hidden_dim))

            # First linear layer
            h1 = vectorized_matmul(x_flat, self.weight1)
            h1_activated = fused_gelu(h1)

            # Second linear layer
            h2 = vectorized_matmul(h1_activated, self.weight2)

            # Reshape back
            output = Tensor(h2.data.reshape(batch_size, seq_len, hidden_dim))
            return output

        def parameters(self):
            return [self.weight1, self.weight2]

    # Initialize model and test forward pass
    model = AcceleratedMLP(hidden_dim)
    print(f"   Model parameters: {len(model.parameters())}")

    # Test model forward pass with accelerated operations
    print("   Testing model forward pass with accelerated operations...")
    output = model(x)
    assert output.shape == x.shape
    print(f"   ✅ Model forward pass: {x.shape} → {output.shape}")

    # Verify accelerated operations provide correct results
    print("   Validating numerical correctness...")
    # Check output is finite and has reasonable values
    assert np.all(np.isfinite(output.data)), "Model output contains NaN or Inf"
    output_mean = np.mean(np.abs(output.data))
    # Random initialization can produce larger values - verify reasonable range
    assert output_mean < 1000.0, f"Output values unreasonably large: {output_mean}"
    print(f"   ✅ Numerical validation passed (mean magnitude: {output_mean:.4f})")

    print("   Testing performance characteristics...")

    # Verify acceleration provides measurable benefits
    test_sizes = [128, 256]
    for size in test_sizes:
        test_x = Tensor(rng.standard_normal((size, size)).astype(np.float32))
        test_y = Tensor(rng.standard_normal((size, size)).astype(np.float32))

        # Time operations and verify reasonable performance
        start = time.perf_counter()
        _ = vectorized_matmul(test_x, test_y)
        matmul_time = time.perf_counter() - start

        start = time.perf_counter()
        _ = fused_gelu(test_x)
        gelu_time = time.perf_counter() - start

        # Verify operations complete in reasonable time
        # Wall-clock thresholds would grade the machine, not the implementation.

        print(f"   ✅ Size {size}: matmul={matmul_time*1000:.1f}ms, gelu={gelu_time*1000:.1f}ms")

    print("✅ End-to-end acceleration pipeline works!")

    # Convolution lowered to a matmul feeds the same accelerated pipeline
    print("🧪 Integration Test: im2col convolution in a CNN forward pass...")
    from tinytorch.core.spatial import Conv2d

    images = Tensor(rng.standard_normal((4, 3, 8, 8)).astype(np.float32))
    conv = Conv2d(3, 8, kernel_size=3, padding=1)
    features = im2col_conv2d(images, conv.weight, conv.bias, padding=1)
    assert np.allclose(features.data, conv(images).data, atol=1e-5), \
        "im2col convolution must match Conv2d inside a pipeline"
    print(f"   ✅ Convolution: {images.shape} → {features.shape} (matches Conv2d)")

    # Flatten the feature map, then classify with the vectorized ops from above
    flat = Tensor(features.data.reshape(images.shape[0], -1))
    classifier = Tensor(rng.standard_normal((flat.shape[1], 10)).astype(np.float32) * 0.01)
    logits = fused_gelu(vectorized_matmul(flat, classifier))
    assert logits.shape == (4, 10), f"Wrong classifier output shape: {logits.shape}"
    assert np.all(np.isfinite(logits.data)), "CNN pipeline produced NaN or Inf"
    print(f"   ✅ Classifier head: {flat.shape} → {logits.shape}")
    print("✅ im2col convolution composes with the rest of the pipeline!")

    # One training step: the im2col Function must update weights exactly as Conv2d does
    print("🧪 Integration Test: one SGD step through im2col matches Conv2d...")
    learning_rate = 0.1
    x_data = rng.standard_normal((2, 3, 6, 6)).astype(np.float32)
    target = rng.standard_normal((2, 4, 6, 6)).astype(np.float32)

    reference_conv = Conv2d(3, 4, kernel_size=3, padding=1)
    w = Tensor(reference_conv.weight.data.copy(), requires_grad=True)
    b = Tensor(reference_conv.bias.data.copy(), requires_grad=True)

    def squared_error(out):
        diff = out - Tensor(target)
        return (diff * diff).sum()

    squared_error(reference_conv(Tensor(x_data))).backward()
    squared_error(Im2colConv2dFunction.apply(Tensor(x_data), w, b, stride=1, padding=1)).backward()

    grad_of = lambda t: np.asarray(getattr(t.grad, "data", t.grad))
    updated_reference = reference_conv.weight.data - learning_rate * grad_of(reference_conv.weight)
    updated_im2col = w.data - learning_rate * grad_of(w)
    assert np.allclose(updated_im2col, updated_reference, atol=1e-3), \
        "One SGD step through im2col must move the weights exactly as Conv2d does"
    print(f"   ✅ Weight update matches Conv2d (max difference {np.abs(updated_im2col - updated_reference).max():.1e})")
    print("✅ im2col convolution trains like Conv2d!")

    print("\n" + "=" * 50)
    print("🎉 ALL TESTS PASSED! Module ready for export.")
    print("Run: tito module complete 17")

# %% [markdown]
r"""
## 🤔 ML Systems Reflection Questions

### Question 1: Arithmetic Intensity Analysis

You implemented vectorized matrix multiplication and fused GELU:
- Matrix multiplication ($1024 \times 1024$): Performs $\approx 2.147$ billion FLOPs ($2 \cdot 1024^3 = 2{,}147{,}483{,}648\text{ FLOPs}$), reading and writing $\approx 12.58\text{ MB}$ data ($3 \times 1024^2 \times 4\text{ bytes} = 12{,}582{,}912\text{ bytes}$).
- **Arithmetic Intensity**:
  $$\mathcal{I}_{\text{GEMM}} = \frac{2 \cdot 1024^3\text{ FLOPs}}{12 \cdot 1024^2\text{ bytes}} = \frac{1024}{6} \approx \mathbf{170.67\text{ FLOPs/byte}}$$
- **Comparison to Element-Wise Addition ($0.0833\text{ FLOPs/byte}$)**:
  $$\frac{170.67}{0.0833} \approx \mathbf{2{,}048\times}\text{ higher intensity}$$
- **Why Matrix Multiplication Suits GPUs, and Against Which Roof**:
  A roofline claim means nothing until you name one device and one precision, because a single chip has one bandwidth and several compute roofs. Take the NVIDIA H100 SXM, with $3.35\text{ TB/s}$ of HBM3 bandwidth:
  - Against its **FP32 vector** roof of $67\text{ TFLOP/s}$, the ridge is $\mathcal{I}^* = \frac{67 \times 10^{12}}{3.35 \times 10^{12}} \approx 20\text{ FLOPs/byte}$. Our FP32 GEMM at $170.67$ sits well above that, so it is **compute-bound** and the ALUs are the limit.
  - Against its **FP16 dense Tensor Core** roof of $989\text{ TFLOP/s}$, the ridge is $\mathcal{I}^* = \frac{989 \times 10^{12}}{3.35 \times 10^{12}} \approx 295\text{ FLOPs/byte}$. If the matrices stay in FP32 in memory and are converted to FP16 as they load, the traffic is unchanged, so the same $170.67$ now sits **below** the ridge. The identical GEMM is **memory-bound** and Tensor Cores would sit partly idle waiting on HBM.
  - Storing the matrices in FP16 instead halves the traffic to $3 \times 1024^2 \times 2\text{ bytes}$ and doubles the intensity to $\frac{1024}{3} \approx 341.33\text{ FLOPs/byte}$, just above the $295$ ridge, so the GEMM is compute-bound again with little margin.

  The kernel did not change; the roof did. Switching precision multiplies the compute roof by about $15\times$ while leaving bandwidth untouched, and halving the bytes per element only doubles the intensity, which is why FP16 and FP8 kernels have to raise arithmetic intensity as well (larger tiles, fused epilogues, operands held in shared memory and registers) before the extra FLOP/s is reachable. Quoting a ridge point without its precision is how a memory-bound kernel gets described as saturated.

---

### Question 2: Kernel Fusion Memory Benefits

Your `fused_gelu` writes the computation as one compact NumPy expression:
- **Why Intermediate Arrays Are Still Allocated in NumPy**:
  In standard CPython, operator expressions (`x**3`, `* 0.044715`, `+ x`, `np.tanh(...)`) execute sequentially through operator overloading. Each binary operation instantiates a temporary intermediate NumPy array buffer on the heap, traversing DRAM back and forth.
- **Extra Copies Retained by `unfused_gelu`**:
  `unfused_gelu` wraps every single intermediate NumPy array in a `Tensor`, which copies the array and keeps it alive until the function returns. No autograd graph is recorded.
- **Requirements for a True Compiled Fused Kernel**:
  A dedicated JIT compiler (such as OpenAI Triton, CUDA C++, or PyTorch Inductor) compiles the entire mathematical expression into a single compiled GPU thread kernel. It loads each scalar input $x[i]$ into a processor register, evaluates the entire polynomial and hyperbolic tangent within hardware registers, and writes directly to the destination array $y[i]$ in a single memory pass.
- **Why Reduced Memory Traffic Is Critical for Transformer Inference**:
  During autoregressive transformer token generation (the decode phase), batch size is small (often 1 token per user). The workload is severely memory-bandwidth bound. Eliminating memory round-trips for element-wise activations directly frees memory bus bandwidth, boosting tokens-per-second generation throughput.

---

### Question 3: Production Optimization Strategy

Based on systems decision framework analysis for edge deployment (memory critical, stability required, diverse silicon):
- **Priority 1 Technique**: **Vectorized BLAS Execution** (Calls standard system BLAS like Apple Accelerate, ARM Compute Library, or OpenBLAS; zero numerical divergence risk, immediate multi-core acceleration).
- **Priority 2 Technique**: **Post-Training Quantization & Operator Fusion** (Reduces memory traffic by $4\times$ via INT8 weights and folds activations directly into linear projections, preventing thermal throttling).
- **Technique to Skip**: **Custom Python Tiling** (Interpreted Python nested loops introduce massive interpreter overhead; tuned BLAS libraries already execute multi-level cache-blocked assembly internally).
- **Primary Operational Constraint**: **Memory Bandwidth & SRAM Capacity** (Edge SoCs share memory between CPU, GPU, and NPU across a modest $30\text{--}60\text{ GB/s}$ bus, making memory access the primary latency and energy bottleneck).

---

### Question 4: What Training Through im2col Costs

Your `Im2colConv2dFunction` saves the unrolled patch matrix in forward and consumes it in backward:
- **Patch Matrix vs. Input Buffer Footprint**:
  - Saved patch matrix $X_{\text{col}}$: $(N \cdot H_{\text{out}} \cdot W_{\text{out}}) \times (C_{\text{in}} \cdot K_h \cdot K_w) \times 4\text{ bytes} = (4 \times 32 \times 32) \times (32 \times 3 \times 3) \times 4 = 4096 \times 288 \times 4 = \mathbf{4{,}718{,}592\text{ bytes}} \approx \mathbf{4.72\text{ MB}}$.
  - Raw input image buffer $X$: $4 \times 32 \times 32 \times 32 \times 4 = \mathbf{524{,}288\text{ bytes}} \approx \mathbf{0.524\text{ MB}}$ ($9\times$ smaller).
- **20-Layer CNN Storage Comparison**:
  Holding patch matrices across 20 identical convolutional layers requires $\approx 20 \times 4.72\text{ MB} \approx \mathbf{94.4\text{ MB}}$, compared to only $\approx 10.5\text{ MB}$ if retaining only the input feature maps.
- **Recomputing `cols` on Backward (Activation Checkpointing)**:
  Recomputing `cols` during backward runs `im2col` a second time. In this NumPy implementation that copy can be most of the forward pass, so measure it before choosing. Recomputation is chosen in large-scale training (or on microcontrollers with $\le 1\text{ MB}$ SRAM) when GPU VRAM capacity is exhausted by batch size or high image resolution.
- **Why `col2im` Cannot Be a Single Matrix Multiply**:
  Overlapping convolutional receptive fields cause entries from several patch rows to map to the *exact same physical pixel coordinate*. Accumulating their gradients requires a spatial **scatter-add** reduction (in-place accumulation $\mathrel{+}=$), which cannot be expressed as a standard linear matrix transformation without creating an impractically large, sparse 0/1 matrix.
"""

# %% [markdown]
r"""
## ⭐ Aha Moment: Leaving the Interpreter Is the Whole Speedup

**What you built:** Vectorized operations, blocked matrix multiplication, a
GELU comparison that exposes the cost of retaining intermediate Tensor objects,
and a convolution that runs as one matrix multiply.

**Why it matters:** The speedups in this module are not evenly distributed. Moving
a convolution out of Python loops into a single BLAS call makes it hundreds to
thousands of times faster, because the multiply-adds stop being interpreted. Rewriting a
NumPy expression more compactly is worth nothing on the clock, because both spellings
already run the same compiled array operations; what it buys is a lower allocation
peak. And a Python tile loop is slower than the library call it wraps, because that
library already tiles in assembly. The demo below times the case where the win is
real, against Module 09's loops.
"""

# %%
def demo_acceleration():
    """🎯 Time a convolution lowered to one matrix multiply against Module 09's loops."""
    print("🎯 AHA MOMENT: One Matrix Multiply vs Seven Nested Loops")
    print("=" * 56)

    from tinytorch.core.spatial import Conv2d

    conv = Conv2d(3, 8, kernel_size=3, padding=1)
    x = Tensor(rng.standard_normal((2, 3, 8, 8)).astype(np.float32))
    print(f"Layer: {x.shape} → 8 channels, 3×3 kernel, same padding")

    # Warm up both paths, then time both the same way
    reference = conv(x)
    fast = im2col_conv2d(x, conv.weight, conv.bias, padding=1)

    start = time.perf_counter()
    for _ in range(DEFAULT_TIMING_ITERATIONS):
        reference = conv(x)
    loop_time = (time.perf_counter() - start) / DEFAULT_TIMING_ITERATIONS

    start = time.perf_counter()
    for _ in range(DEFAULT_TIMING_ITERATIONS):
        fast = im2col_conv2d(x, conv.weight, conv.bias, padding=1)
    im2col_time = (time.perf_counter() - start) / DEFAULT_TIMING_ITERATIONS

    print(f"Module 09 loops:      {loop_time*1000:8.2f} ms")
    print(f"im2col + one matmul:  {im2col_time*1000:8.4f} ms")
    print(f"Speedup:              {loop_time/im2col_time:8.0f}×")

    max_diff = np.abs(fast.data - reference.data).max()
    print(f"\nLargest disagreement with Conv2d: {max_diff:.2e}")

    print("\n✨ Same multiply-adds, executed outside the interpreter!")

# %%
if __name__ == "__main__":
    test_module()
    print("\n")
    demo_acceleration()

# %% [markdown]
r"""
## 🚀 MODULE SUMMARY: Acceleration

Congratulations! You've mastered the fundamental techniques for accelerating neural networks!

### Key Accomplishments
- Built **vectorized operations** using optimized BLAS and measured their timing
- Compared **GELU implementations** with different intermediate Tensor allocation costs; actual kernel fusion remains a production bridge
- Built **cache-aware tiling**, then measured it against one BLAS call and found that small tiles lose badly to the library's own blocking
- Lowered **convolution to one matrix multiply** with im2col and checked it against Module 09's Conv2d
- Wrote its **backward pass** with col2im, so a convolution can train through two matmuls and a scatter-add instead of seven nested loops
- Analyzed **arithmetic intensity patterns** and their impact on the roofline model
- Measured **memory efficiency** across different operation types
- Worked through a **production priority ordering** for applying these techniques, and where each one's benefit is real
- All tests pass ✅ (validated by `test_module()`)

### Systems Insights Discovered
- **Roofline Model**: Operations with high arithmetic intensity (FLOPs/byte) scale better
- **Memory Bandwidth**: Often the limiting factor for modern accelerators
- **Cache Awareness**: Tiling is how a GEMM kernel is built. Written from Python it loses to the library, and larger tiles beat the L1-sized ones the capacity derivation points at, because interpreter overhead binds before cache capacity does
- **Lowering**: im2col turns a convolution into a GEMM by copying each pixel up to k×k times; the same multiply-adds run hundreds to thousands of times faster once they leave the Python interpreter
- **Kernel Fusion**: A compiled fused kernel can eliminate intermediate arrays. Rewriting a NumPy expression more compactly does not fuse anything, so it lowers the allocation peak (36 MB to 20 MB here) without making the wall clock faster
- **Optimization Strategy**: Start simple (vectorization), add complexity as needed

In production, these techniques enable:
- **Training larger models** within memory constraints
- **Faster iteration cycles** during research and development
- **Better hardware utilization** across different deployment targets
- **Cost reduction** through improved efficiency

### Ready for Next Steps
Your acceleration implementations provide the foundation for advanced optimization modules.
The performance analysis skills transfer directly to production optimization workflows.

`Linear` and `Conv2d` still use their original loops. To use the fast versions, call
`vectorized_matmul` or `Im2colConv2dFunction.apply` yourself.

Export with: `tito module complete 17`

**Next**: Module 18 will add memoization techniques including KV caching for efficient transformer inference!
"""
