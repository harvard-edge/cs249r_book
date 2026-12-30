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
# Module 06: Autograd - The Gradient Engine

Welcome to Module 06! Today you'll awaken the gradient engine and unlock automatic differentiation.

## 🔗 Prerequisites & Progress
- **You've Built**: Tensor operations, activations, layers, losses, and DataLoader
- **You'll Build**: The autograd system that computes gradients automatically via reverse-mode AD
- **You'll Enable**: Learning! Training! The ability to optimize neural networks!

<div align="center">
  <img src="autograd_blueprint.svg" width="360" alt="Framework Blueprint">
</div>

$$\underbrace{\text{Modules 01--05}}_{\text{Forward Computation}} \longrightarrow \mathbf{\underbrace{\text{Autograd}}_{\text{Mod 06 (Active)}}} \longrightarrow \underbrace{\text{Optimizers}}_{\text{Mod 07}} \longrightarrow \underbrace{\text{Training}}_{\text{Mod 08}}$$

## 🎯 Learning Objectives
By the end of this module, you will:
1. **Enhance Tensor** with automatic differentiation capabilities
2. **Build computation graphs** that track operations for gradient flow
3. **Implement backward()** method for reverse-mode differentiation
4. **Complete the Function classes** from Module 01 with their backward() rules
5. **Test gradient correctness** with mathematical validation

> **Important:** This module enhances the existing `Tensor` class, with no new wrapper classes needed!

## 📦 Where This Code Lives in the Final Package

**Learning Side:** You work in `modules/06_autograd/autograd.ipynb`
**Building Side:** Code exports to `tinytorch.core.autograd`

```python
# How to use this module:
from tinytorch.core.autograd import method_of, no_grad
```

**Why this matters:**
- **Learning:** Complete autograd system enabling automatic differentiation
- **Production:** PyTorch-style computational graph and backward pass
- **Consistency:** All gradient operations in `core.autograd`
- **Integration:** Enhances existing Tensor without breaking anything

Let's get started!
"""

# %% [markdown]
r"""
## 📋 Module Dependencies

**Prerequisites**: Modules 01, 02, and 04 must be complete
- Module 01: `Tensor` and the operation classes (their forward halves)
- Module 02: the activation operations
- Module 04: the loss operations

This module imports those operation classes and completes each one with its
backward half. Nothing else is imported: the gradient engine stays independent
of any particular layer.

**External Dependencies**:
- `numpy` (for array operations and numerical computing)

**TinyTorch Dependencies**:
- `tinytorch.core.tensor` (Module 01): `Tensor`, the `Function` base class, and the operation classes `Add`, `Sub`, `Mul`, `Div`, `MatMul`, `Reshape`, `Permute`, `Copy`, `Slice`, `MaskedFill`, `Sum`, `Mean`, `Max`
- `tinytorch.core.activations` (Module 02): `SigmoidFunction`, `ReLUFunction`, `TanhFunction`, `GELUFunction`, `SoftmaxFunction`
- `tinytorch.core.losses` (Module 04): `LogSoftmax`, `MSEFunction`, `BinaryCrossEntropyFunction`, `CrossEntropyFunction`

**Dependency Flow**:
$$\begin{array}{ccccc}
\mathbf{\text{Module 01: Tensor}} & \longrightarrow & \mathbf{\text{Module 06: Autograd}} & \longrightarrow & \mathbf{\text{Module 07: Optimizers}} \\
\downarrow & & \downarrow & & \downarrow \\
\textit{Core data structure} & & \textit{Dynamic tape \& backward AD} & & \textit{Gradient parameter updates}
\end{array}$$

This module completes the operation classes built in Modules 01, 02, and 04
with their `backward()` halves and gives the Tensor class its `backward()` method. Everything downstream that trains -- optimizers,
training loops, transformers -- depends on the graph this module builds.
"""

# %% nbgrader={"grade": false, "grade_id": "imports", "solution": false}
#| default_exp core.autograd
#| export

import numpy as np
rng = np.random.default_rng(7)

from tinytorch.core.tensor import (
    Tensor, Function,
    Add, Sub, Mul, Div, MatMul,
    Reshape, Permute, Copy, Slice, MaskedFill,
    Sum, Mean, Max,
)
from tinytorch.core.activations import SigmoidFunction, ReLUFunction, TanhFunction, GELUFunction, SoftmaxFunction
from tinytorch.core.losses import LogSoftmax, MSEFunction, BinaryCrossEntropyFunction, CrossEntropyFunction

# Numerical guards
EPSILON = 1e-7  # Clipping bound that keeps the BCE backward's 1/(p(1-p)) finite

# %% [markdown]
r"""
## 💡 Introduction: What is Automatic Differentiation?

Automatic differentiation (autograd) is the computational engine that makes neural networks learn. Instead of manually computing analytical gradients for every parameter, autograd tracks operations during the forward pass and automatically evaluates gradients via reverse-mode accumulation.

### The Challenge

In previous modules, you implemented layers and loss functions. To optimize deep architectures, we evaluate:

$$\mathcal{L} = f_3\big(\mathbf{W}_3, f_2(\mathbf{W}_2, f_1(\mathbf{W}_1, \mathbf{x}))\big)$$

$$\frac{\partial \mathcal{L}}{\partial \mathbf{W}_1} = ?, \quad \frac{\partial \mathcal{L}}{\partial \mathbf{W}_2} = ?, \quad \frac{\partial \mathcal{L}}{\partial \mathbf{W}_3} = ?$$

Manual gradient calculation becomes impossible for multi-layer models with millions of parameters.

### The Solution: Computational Graphs

$$\begin{aligned}
\text{Forward Pass:} \quad & \mathbf{x} \longrightarrow \text{Linear}_1 \longrightarrow \text{ReLU} \longrightarrow \text{Linear}_2 \longrightarrow \mathcal{L} \\
\text{Backward Pass:} \quad & \nabla_{\mathbf{x}} \longleftarrow \nabla_{\text{Linear}_1} \longleftarrow \nabla_{\text{ReLU}} \longleftarrow \nabla_{\text{Linear}_2} \longleftarrow \nabla_{\mathcal{L}}
\end{aligned}$$

The figure traces $y = x \cdot x$ and $\mathcal{L} = y + x$ at $x = 3$. Because $x$ is used by both operations, its gradient is the sum of two contributions, $1 + 6 = 7$.

<div align="center">
  <img src="autograd_forward_backward.svg" width="680" alt="Autograd Forward and Backward Sweep">
</div>

| Phase | Primary Function | State Stored | Gradient Action |
| :--- | :--- | :--- | :--- |
| **Forward Pass** | Evaluates outputs $\mathbf{y} = f(\mathbf{x})$ | Inputs / activations required for backward | Records operation tape & builds pointer DAG |
| **Backward Pass** | Applies chain rule $\nabla_{\mathbf{x}} = \nabla_{\mathbf{y}} J_f$ | Reads saved forward tensors | Accumulates $\nabla \mathbf{x} \mathrel{+}= \text{VJP}$ in reverse topological order |

Each operation records how to compute its backward pass. The chain rule connects them all.
"""

# %% [markdown]
r"""
## 📐 Foundations: The Chain Rule in Action

### Two Ways to Differentiate

The chain rule multiplies a chain of Jacobians together. (A Jacobian is the table
of partial derivatives of every output of an operation with respect to every
input.) A `backward()` method never builds that table. It takes the gradient of
the loss with respect to the output and returns the gradient with respect to each
input, and that result is called a vector-Jacobian product, or VJP.

A product can be evaluated from either end. **Forward mode** starts at an input and pushes
derivatives along with the values, carrying $\partial (\cdot) / \partial w_i$
beside every intermediate, so by the time it arrives at the loss it holds
$\partial \mathcal{L} / \partial w_i$ for the one parameter $w_i$ it set out
from. **Reverse mode** starts at the loss and pulls derivatives back toward the
inputs, carrying $\partial \mathcal{L} / \partial (\cdot)$ beside every
intermediate, so by the time it reaches the leaves it holds
$\partial \mathcal{L} / \partial w_i$ for *every* parameter at once.

Training has exactly the shape that makes those two costs diverge, with many
inputs and one output. A model with $N$ parameters produces a single scalar
loss, so forward mode needs $N$ sweeps to fill in the gradient vector while
reverse mode needs one. At $N = 1{,}000{,}000$ and one millisecond per sweep,
forward mode spends about 17 minutes differentiating a single training step,
where reverse mode spends about 2 milliseconds. Reverse mode is not a cleverer
chain rule. It is
the same chain rule, associated in the direction that fits the problem. (Flip
the shape to one input and many outputs, say the sensitivity of a whole
trajectory to one initial condition, and forward mode wins by the same
argument.)

Nothing is free. Forward mode needs no history, because values and derivatives
travel together and neither has to wait. Reverse mode cannot begin until the
forward pass finishes, so every intermediate its gradient rules will read has
to stay alive in the meantime. That stored history is the tape this module
builds, and what it costs is what 📊 Systems Analysis measures at the end.

### Mathematical Foundation

For composite functions $f\big(g(x)\big)$, the chain rule states:

$$\frac{df}{dx} = \frac{df}{dg} \cdot \frac{dg}{dx}$$

### Computational Graph Example

Consider the composite scalar function $\mathcal{L} = (x \cdot y + 5)^2$ evaluated at $x = 2, \, y = 3$:

$$\begin{aligned}
\mathbf{\text{Forward Pass:}} \quad & z = x \cdot y = 2 \cdot 3 = 6 \\
& w = z + 5 = 6 + 5 = 11 \\
& \mathcal{L} = w^2 = 11^2 = 121 \\[0.5em]
\mathbf{\text{Backward Pass:}} \quad & \frac{\partial \mathcal{L}}{\partial \mathcal{L}} = 1.0 \\
& \frac{\partial \mathcal{L}}{\partial w} = 2w = 2(11) = 22 \\
& \frac{\partial \mathcal{L}}{\partial z} = \frac{\partial \mathcal{L}}{\partial w} \frac{\partial w}{\partial z} = 22 \cdot 1 = 22 \\
& \frac{\partial \mathcal{L}}{\partial x} = \frac{\partial \mathcal{L}}{\partial z} \frac{\partial z}{\partial x} = 22 \cdot y = 22 \cdot 3 = 66 \\
& \frac{\partial \mathcal{L}}{\partial y} = \frac{\partial \mathcal{L}}{\partial z} \frac{\partial z}{\partial y} = 22 \cdot x = 22 \cdot 2 = 44
\end{aligned}$$

The next figure shows the same bookkeeping for the graph of $y = x \cdot x$, $\mathcal{L} = y + x$.

<div align="center">
  <img src="autograd_pointer_dag.svg" width="680" alt="Autograd Dynamic Tape Pointer Graph">
</div>

### Memory Layout During Backpropagation

| Node ID | Expression | Op | Saved Data | Inputs | Gradient Accumulation |
| :---: | :--- | :---: | :--- | :---: | :--- |
| `0x10` | $x = 2$ | Leaf | None | None | $\nabla_x = 66$ |
| `0x20` | $y = 3$ | Leaf | None | None | $\nabla_y = 44$ |
| `0x30` | $z = x \cdot y$ | `Mul` | $x=2, y=3$ | $[x, y]$ | $\nabla_z = 22$ |
| `0x40` | $w = z + 5$ | `Add` | None | $[z]$ | $\nabla_w = 22$ |
| `0x50` | $\mathcal{L} = w^2$ | `Mul` | $w=11$ | $[w]$ | $\nabla_{\mathcal{L}} = 1.0$ (seed) |

$$\text{Memory} \approx 2 \times \text{parameters (values} + \text{gradients)} + \text{the tensors saved for backward, roughly one per operation}$$
"""

# %% [markdown]
r"""
## 🏗️ Implementation: Building the Autograd Engine

Let's implement the autograd system step by step. We'll enhance the existing Tensor class and create supporting infrastructure.

### The Function Architecture

Every differentiable operation requires a dual execution contract:
1. **Forward pass**: Compute the output tensor and stash required inputs/outputs on the node
2. **Backward pass**: Receive the upstream gradient and compute vector-Jacobian products for inputs

| Component | Scope | Role | Implementation |
| :--- | :--- | :--- | :--- |
| **`Function` (Base)** | Framework Core | Saves input context & anchors computation graph node | `tinytorch.core.tensor` |
| **`Add`, `Mul`, `MatMul`** | Arithmetic Ops | Pairwise forward tensor arithmetic & dual VJP | Implemented below |
| **`Sum`, `Mean`** | Reductions | Axis projection forward & broadcast VJP | Implemented below |
| **`Reshape`, `Permute`** | Shape Ops | Shape changes (copied in TinyTorch, views where possible in NumPy) & inverse VJP | Implemented below |

Each operation inherits from `Function` and implements specific vector-Jacobian product rules.
"""

# %% [markdown]
r"""
### Function Base Class: The Foundation of Autograd

The `Function` class is the foundation that makes autograd possible. Every differentiable operation inherits from this class.

**Why Functions Matter:**
- **Context Storage**: Remember inputs and intermediate activations needed for the backward pass
- **Gradient VJPs**: Implement reverse-mode automatic differentiation via `backward()`
- **Graph Topology**: Connect producing nodes to form directed acyclic computation graphs
- **Chain Rule Dispatch**: Enable reverse gradient propagation across arbitrarily deep networks

$$\begin{aligned}
\text{Forward Pass:} \quad & \mathbf{y} = f(\mathbf{x}_1, \dots, \mathbf{x}_k) \quad \implies \quad \text{cache } \{\mathbf{x}_1, \dots, \mathbf{x}_k\} \text{ on node} \\
\text{Backward Pass:} \quad & \frac{\partial \mathcal{L}}{\partial \mathbf{x}_i} = \frac{\partial \mathcal{L}}{\partial \mathbf{y}} \cdot \frac{\partial \mathbf{y}}{\partial \mathbf{x}_i} \quad \implies \quad \text{return tuple } (\nabla_{\mathbf{x}_1} \mathcal{L}, \dots, \nabla_{\mathbf{x}_k} \mathcal{L})
\end{aligned}$$

The `Function` class itself was built in Module 01 (`tinytorch.core.tensor`), where every operation received its `forward()`. This module fills in the `backward()` of those same classes. The `method_of` helper below attaches each one to its class, so the exported file reads as a list of completions with the class named on the line above each.
"""

# %% nbgrader={"grade": false, "grade_id": "function-base", "solution": false}
#| export
def method_of(cls):
    """
    Attach the decorated function to `cls` under the function's own name.

    Module 01 defined every operation with a forward() and left backward()
    raising NotImplementedError. This module writes those backward() halves:

    ```python
    @method_of(Add)
    def backward(self, grad_output):
        ...
    ```

    is the same as writing backward() inside `class Add` in Module 01, without
    editing that module. The attachment happens when this module is imported,
    which is a teaching convenience: PyTorch defines both halves in one place.
    The same helper gives Function.apply() its recording lines and Tensor its
    backward() method further down.
    """
    def attach(fn):
        raw = fn.__func__ if isinstance(fn, (classmethod, staticmethod)) else fn
        raw.__qualname__ = f"{cls.__name__}.{raw.__name__}"   # so tracebacks read Add.backward
        setattr(cls, raw.__name__, fn)
        return fn
    return attach

# %% [markdown]
r"""
### Operation Functions: Implementing Gradient Rules

Now we will implement specific operations that compute vector-Jacobian products (VJPs) correctly. Each primitive operation applies local derivative rules to push gradients backward through the graph:

| Primitive Operation | Forward Mapping | Stashed Tensors | Upstream Gradient | Input Gradient VJP Rule |
| :--- | :--- | :--- | :--- | :--- |
| **Addition (`Add`)** | $z = a + b$ | None | $\bar{z} \in \mathbb{R}^{M \times N}$ | $\bar{a} = \bar{z}, \quad \bar{b} = \bar{z}$ |
| **Multiplication (`Mul`)** | $z = a \odot b$ | $a, b$ | $\bar{z} \in \mathbb{R}^{M \times N}$ | $\bar{a} = \bar{z} \odot b, \quad \bar{b} = \bar{z} \odot a$ |
| **Matrix Multiply (`MatMul`)** | $Z = A B$ | $A, B$ | $\bar{Z} \in \mathbb{R}^{M \times P}$ | $\bar{A} = \bar{Z} B^T, \quad \bar{B} = A^T \bar{Z}$ |

Each operation preserves the tensors needed to compute its local Jacobian during the backward pass.
"""

# %% [markdown]
r"""
### Understanding Broadcasting in Gradients

Before implementing gradient operations, we need to address a fundamental architectural challenge:
**Broadcasting in Forward Pass vs. Gradient Reduction in Backward Pass**

#### The Broadcasting Duality

When NumPy broadcasts tensors of different shapes during forward operations, a small tensor is virtually replicated along new or singleton dimensions without copying memory. In reverse-mode autograd, the chain rule dictates that the gradient w.r.t. that broadcasted tensor must be **summed** across every replicated dimension:

- **Forward Pass**: $x \in \mathbb{R}^{32 \times 128}$ and bias $b \in \mathbb{R}^{128}$ evaluate to $y_{ij} = x_{ij} + b_j$. NumPy applies virtual stride-0 expansion with zero memory duplication.
- **Backward Pass**: Upstream gradient $\bar{y} \in \mathbb{R}^{32 \times 128}$ branches to $\bar{x} = \bar{y}$, while bias gradient reduces via $\bar{b}_j = \sum_{i=0}^{31} \bar{y}_{ij}$ to restore the original shape $(128,)$.

#### Why Gradient Reduction is Necessary: Multivariable Chain Rule

When bias $b$ broadcasts to multiple samples, each entry $b_j$ contributes to every sample's prediction $y_{ij}$. By the multivariable chain rule, the total derivative of the scalar loss $\mathcal{L}$ with respect to $b_j$ is the sum of contributions across all samples:

$$\frac{\partial \mathcal{L}}{\partial b_j} = \sum_{i=0}^{B-1} \frac{\partial \mathcal{L}}{\partial y_{ij}} \frac{\partial y_{ij}}{\partial b_j} = \sum_{i=0}^{B-1} \frac{\partial \mathcal{L}}{\partial y_{ij}} \cdot 1 = \sum_{i=0}^{B-1} \bar{y}_{ij}$$

$$\begin{bmatrix} y_{0,0} & y_{0,1} \\ y_{1,0} & y_{1,1} \end{bmatrix} = \begin{bmatrix} x_{0,0} & x_{0,1} \\ x_{1,0} & x_{1,1} \end{bmatrix} + \begin{bmatrix} b_0 & b_1 \end{bmatrix} \quad \implies \quad \nabla_b \mathcal{L} = \begin{bmatrix} \bar{y}_{0,0} + \bar{y}_{1,0} & \bar{y}_{0,1} + \bar{y}_{1,1} \end{bmatrix}$$

#### Generalized Shape Reduction Algorithm

Any arbitrary broadcasting pattern decomposes into two structural operations:

| Dimension Pattern | Trigger Condition | Backward Shape Reduction Action |
| :--- | :--- | :--- |
| **Leading Axes** | `grad.ndim > len(orig_shape)` | Sum axis 0 until rank matches: `grad.sum(axis=0)` |
| **Singleton Axes** | `orig_shape[i] == 1 and grad.shape[i] > 1` | Sum singleton dimension with kept rank: `grad.sum(axis=i, keepdims=True)` |

This guarantees that every backward pass restores exact gradient shapes matching their input tensors, regardless of broadcasting depth.
"""

# %% nbgrader={"grade": false, "grade_id": "broadcast-grad-helper", "solution": true}
#| export
def _reduce_broadcast_grad(grad, original_shape):
    """
    Reduce gradient to match original tensor shape after broadcasting.

    TODO: Implement gradient shape reduction for broadcast operations.

    APPROACH:
    1. Remove leading dimensions: while grad has more dims than original, sum axis=0
    2. Collapse singleton dimensions: where original had size 1, sum with keepdims=True

    EXAMPLE:
    >>> # Bias case: (32, 128) → (128,)
    >>> grad = np.ones((32, 128))
    >>> reduced = _reduce_broadcast_grad(grad, (128,))
    >>> reduced.shape  # (128,)

    >>> # Singleton case: (32, 10, 5) → (10, 1)
    >>> grad = np.ones((32, 10, 5))
    >>> reduced = _reduce_broadcast_grad(grad, (10, 1))
    >>> reduced.shape  # (10, 1)

    HINT: Two separate loops, one for leading dims and one for singleton dims.
    """
    ### BEGIN SOLUTION role="scaffold"
    # Step 1: Remove leading dimensions that weren't in original tensor
    # Example: grad (32, 128) with original (128,) → sum over axis 0
    while grad.ndim > len(original_shape):
        grad = grad.sum(axis=0)
    
    # Step 2: Collapse dimensions where original had size 1
    # Example: grad (10, 5) with original (10, 1) → sum over axis 1 with keepdims
    for i in range(len(original_shape)):
        if i < grad.ndim and original_shape[i] == 1 and grad.shape[i] > 1:
            grad = grad.sum(axis=i, keepdims=True)
    
    return grad
    ### END SOLUTION

# %% [markdown]
r"""
### 🧪 Unit Test: Broadcast Gradient Reduction

This test validates our gradient reduction helper handles all broadcasting scenarios.

**What we're testing**: Correct shape reduction for gradients after broadcasting
**Why it matters**: Wrong gradient shapes cause crashes or silent bugs in training
**Expected**: Reduced gradients match original tensor shapes for all broadcasting patterns
"""

# %% nbgrader={"grade": true, "grade_id": "test-reduce-broadcast-grad", "locked": true, "points": 0}
def test_unit_reduce_broadcast_grad():
    """🧪 Test _reduce_broadcast_grad helper function."""
    print("🧪 Unit Test: _reduce_broadcast_grad...")
    
    # Test 1: Remove leading dimension
    grad = np.ones((32, 128))
    original_shape = (128,)
    reduced = _reduce_broadcast_grad(grad, original_shape)
    assert reduced.shape == (128,), f"Expected (128,), got {reduced.shape}"
    assert np.allclose(reduced, np.ones(128) * 32), "Should sum over batch dimension"
    print("  ✓ Leading dimension reduction works")
    
    # Test 2: Collapse singleton dimension
    grad = np.ones((10, 5))
    original_shape = (10, 1)
    reduced = _reduce_broadcast_grad(grad, original_shape)
    assert reduced.shape == (10, 1), f"Expected (10, 1), got {reduced.shape}"
    assert np.allclose(reduced, np.ones((10, 1)) * 5), "Should sum over singleton axis"
    print("  ✓ Singleton dimension reduction works")
    
    # Test 3: Both operations
    grad = np.ones((32, 10, 5))
    original_shape = (10, 1)
    reduced = _reduce_broadcast_grad(grad, original_shape)
    assert reduced.shape == (10, 1), f"Expected (10, 1), got {reduced.shape}"
    expected = np.ones((10, 1)) * 32 * 5  # Sum over batch and last dim
    assert np.allclose(reduced, expected), "Should handle multiple reductions"
    print("  ✓ Multiple dimension reduction works")
    
    # Test 4: No broadcasting (should return unchanged)
    grad = np.ones((10, 5))
    original_shape = (10, 5)
    reduced = _reduce_broadcast_grad(grad, original_shape)
    assert reduced.shape == (10, 5), f"Expected (10, 5), got {reduced.shape}"
    assert np.allclose(reduced, grad), "Should return unchanged when shapes match"
    print("  ✓ No-op case works")
    
    # Test 5: Scalar case (reduce to scalar)
    grad = np.ones((32, 128))
    original_shape = ()
    reduced = _reduce_broadcast_grad(grad, original_shape)
    assert reduced.shape == (), f"Expected scalar, got {reduced.shape}"
    assert np.allclose(reduced, 32 * 128), "Should sum to scalar"
    print("  ✓ Scalar reduction works")
    
    print("✅ _reduce_broadcast_grad works correctly!")

if __name__ == "__main__":
    test_unit_reduce_broadcast_grad()

# %% [markdown]
r"""
### Add.backward: Gradient Rules for Addition

Addition is the simplest gradient operation: gradients flow unchanged to both inputs.

**Mathematical Principle:**
```
If z = a + b, then:
∂z/∂a = 1  (gradient of z w.r.t. a)
∂z/∂b = 1  (gradient of z w.r.t. b)

By chain rule:
∂Loss/∂a = ∂Loss/∂z × ∂z/∂a = grad_output × 1 = grad_output
∂Loss/∂b = ∂Loss/∂z × ∂z/∂b = grad_output × 1 = grad_output
```

**Broadcasting Challenge:**
When tensors have different shapes, NumPy broadcasts automatically in forward pass,
but we must "unbroadcast" gradients in backward pass to match original shapes.
"""

# %% nbgrader={"grade": false, "grade_id": "add-backward", "solution": true}
#| exporti
@method_of(Add)
def backward(self, grad_output):
    """
    Gradient computation for tensor addition.

    **Mathematical Rule:** If z = a + b, then ∂z/∂a = 1 and ∂z/∂b = 1

    **Key Insight:** Addition distributes gradients equally to both inputs.
    The gradient flowing backward is passed unchanged to each input.

    **Broadcasting Handling:** When input shapes differ due to broadcasting,
    we sum gradients appropriately to match original tensor shapes.

    Compute gradients for addition.

    Args:
        grad_output: Gradient flowing backward from output

    Returns:
        Tuple of (grad_a, grad_b) for the two inputs

    **Mathematical Foundation:**
    - ∂(a+b)/∂a = 1 → grad_a = grad_output
    - ∂(a+b)/∂b = 1 → grad_b = grad_output

    TODO: Implement gradient computation for addition operation.

    APPROACH:
    1. Extract input tensors from self.inputs
    2. Initialize grad_a and grad_b to None
    3. For first input (a): if it requires gradients:
       - Set grad_a = grad_output
       - Use _reduce_broadcast_grad() to handle shape mismatch if needed
    4. For second input (b): if it requires gradients:
       - Set grad_b = grad_output
       - Use _reduce_broadcast_grad() to handle shape mismatch if needed
    5. Return (grad_a, grad_b), each reduced to its input shape.

    EXAMPLE (Same Shape):
    >>> a = Tensor([1, 2, 3], requires_grad=True)
    >>> b = Tensor([4, 5, 6], requires_grad=True)
    >>> z = a + b  # z = [5, 7, 9]
    >>> # During backward: grad_output = [1, 1, 1]
    >>> # Result: grad_a = [1, 1, 1], grad_b = [1, 1, 1]

    EXAMPLE (Broadcasting):
    >>> x = Tensor(np.ones((32, 128)), requires_grad=True)
    >>> bias = Tensor(np.zeros(128), requires_grad=True)
    >>> y = x + bias  # bias broadcasts to (32, 128)
    >>> # During backward: grad_output shape (32, 128)
    >>> # grad_bias must be reduced to (128,) by summing over batch
    >>> # Result: grad_x shape (32, 128), grad_bias shape (128,)

    HINTS:
    - Addition distributes gradients equally (derivative of a+b w.r.t. both is 1)
    - Use _reduce_broadcast_grad(grad, tensor.data.shape) to handle broadcasting
    - Check isinstance(tensor, Tensor) and tensor.requires_grad before computing
    - Return None for inputs that don't require gradients
    """
    ### BEGIN SOLUTION role="scaffold"
    a, b = self.inputs
    grad_a = grad_b = None

    # Gradient for first input
    if isinstance(a, Tensor) and a.requires_grad:
        grad_a = grad_output
        # Handle broadcasting: reduce gradient to match original shape
        grad_a = _reduce_broadcast_grad(grad_a, a.data.shape)

    # Gradient for second input
    if isinstance(b, Tensor) and b.requires_grad:
        grad_b = grad_output
        # Handle broadcasting: reduce gradient to match original shape
        grad_b = _reduce_broadcast_grad(grad_b, b.data.shape)

    return grad_a, grad_b
    ### END SOLUTION

# %% [markdown]
r"""
### Mul.backward: Gradient Rules for Element-wise Multiplication

Element-wise multiplication follows the product rule of calculus.

**Mathematical Principle:**
```
If z = a * b (element-wise), then:
∂z/∂a = b  (gradient w.r.t. a equals the other input)
∂z/∂b = a  (gradient w.r.t. b equals the other input)

By chain rule:
∂Loss/∂a = grad_output * b
∂Loss/∂b = grad_output * a
```

**Visual Example:**
```
Forward:  a=[2,3] * b=[4,5] = z=[8,15]
Backward: grad_z=[1,1]
          grad_a = grad_z * b = [1,1] * [4,5] = [4,5]
          grad_b = grad_z * a = [1,1] * [2,3] = [2,3]
```
"""

# %% nbgrader={"grade": false, "grade_id": "mul-backward", "solution": true}
#| exporti
@method_of(Mul)
def backward(self, grad_output):
    """
    Gradient computation for tensor multiplication.

    **Mathematical Rule:** If z = a * b, then ∂z/∂a = b and ∂z/∂b = a

    **Key Insight:** Each input's gradient equals the gradient output
    multiplied by the OTHER input's value (product rule).

    **Applications:** Used in weight scaling, binary masking,
    and anywhere element-wise multiplication occurs.

    Compute gradients for multiplication.

    Args:
        grad_output: Gradient flowing backward from output

    Returns:
        Tuple of (grad_a, grad_b) for the two inputs

    **Mathematical Foundation:**
    - ∂(a*b)/∂a = b → grad_a = grad_output * b
    - ∂(a*b)/∂b = a → grad_b = grad_output * a

    TODO: Implement gradient computation for element-wise multiplication.

    APPROACH:
    1. Extract input tensors a, b from self.inputs
    2. Initialize grad_a and grad_b to None
    3. For first input (a): if requires_grad:
       - Compute grad_a = grad_output * b
       - Use _reduce_broadcast_grad() to handle shape mismatch
    4. For second input (b): if requires_grad:
       - Compute grad_b = grad_output * a
       - Use _reduce_broadcast_grad() to handle shape mismatch
    5. Return tuple (grad_a, grad_b)

    EXAMPLE:
    >>> a = Tensor([2, 3], requires_grad=True)
    >>> b = Tensor([4, 5], requires_grad=True)
    >>> z = a * b  # z = [8, 15]
    >>> # During backward: grad_output = [1, 1]
    >>> # grad_a = [1, 1] * [4, 5] = [4, 5]
    >>> # grad_b = [1, 1] * [2, 3] = [2, 3]

    HINTS:
    - Product rule: each input's gradient equals grad_output times the OTHER input
    - Use _reduce_broadcast_grad() to handle broadcasting correctly
    - b is always a Tensor here (Tensor.__mul__ wrapped any scalar), so b.data is safe
    """
    ### BEGIN SOLUTION role="scaffold"
    a, b = self.inputs
    grad_a = grad_b = None

    # Gradient for first input: grad_output * b
    if isinstance(a, Tensor) and a.requires_grad:
        grad_a = grad_output * b.data
        # Handle broadcasting: reduce gradient to match original shape
        grad_a = _reduce_broadcast_grad(grad_a, a.data.shape)

    # Gradient for second input: grad_output * a
    if isinstance(b, Tensor) and b.requires_grad:
        grad_b = grad_output * a.data
        # Handle broadcasting: reduce gradient to match original shape
        grad_b = _reduce_broadcast_grad(grad_b, b.data.shape)

    return grad_a, grad_b
    ### END SOLUTION

# %% [markdown]
r"""
### Sub.backward: Gradient Rules for Subtraction

Subtraction is mathematically simple but important for operations like normalization.

**Mathematical Principle:**
```
If z = a - b, then:
∂z/∂a = 1
∂z/∂b = -1
```

**Key Insight:** The gradient passes unchanged to the first operand, but **negated** to the second.
This is crucial for operations like centering data (`x - mean`).
"""

# %% nbgrader={"grade": false, "grade_id": "sub-backward", "solution": true}
#| exporti
@method_of(Sub)
def backward(self, grad_output):
    """
    Gradient computation for tensor subtraction.

    **Mathematical Rule:** If z = a - b, then ∂z/∂a = 1 and ∂z/∂b = -1

    Compute gradients for subtraction.

    Returns:
        Tuple of (grad_a, grad_b) where grad_b is negated

    TODO: Implement gradient computation for subtraction operation.

    APPROACH:
    1. Extract input tensors from self.inputs
    2. Initialize grad_a and grad_b to None
    3. For first input (a): if requires_grad:
       - Set grad_a = grad_output
       - Use _reduce_broadcast_grad() to handle shape mismatch
    4. For second input (b): if requires_grad:
       - Set grad_b = -grad_output (note the negative!)
       - Use _reduce_broadcast_grad() to handle shape mismatch
    5. Return tuple (grad_a, grad_b)

    EXAMPLE:
    >>> a = Tensor([5, 7], requires_grad=True)
    >>> b = Tensor([2, 3], requires_grad=True)
    >>> z = a - b  # z = [3, 4]
    >>> # During backward: grad_output = [1, 1]
    >>> # grad_a = [1, 1], grad_b = -[1, 1] = [-1, -1]

    HINTS:
    - ∂(a-b)/∂a = 1 (gradient flows unchanged to first operand)
    - ∂(a-b)/∂b = -1 (gradient is negated for second operand)
    - Use _reduce_broadcast_grad() to handle broadcasting correctly
    - The negative sign is crucial for correct gradient flow
    """
    ### BEGIN SOLUTION role="scaffold"
    a, b = self.inputs
    grad_a = grad_b = None

    if isinstance(a, Tensor) and a.requires_grad:
        grad_a = grad_output  # ∂(a-b)/∂a = 1
        # Handle broadcasting: reduce gradient to match original shape
        grad_a = _reduce_broadcast_grad(grad_a, a.data.shape)

    if isinstance(b, Tensor) and b.requires_grad:
        grad_b = -grad_output  # ∂(a-b)/∂b = -1 (note the negative!)
        # Handle broadcasting: reduce gradient to match original shape
        grad_b = _reduce_broadcast_grad(grad_b, b.data.shape)

    return grad_a, grad_b
    ### END SOLUTION

# %% [markdown]
r"""
### Div.backward: Gradient Rules for Division

Division requires the quotient rule from calculus.

**Mathematical Principle:**
```
If z = a / b, then:
∂z/∂a = 1/b
∂z/∂b = -a/b²
```

**Quotient Rule:** For z = f/g, dz = (g·df - f·dg)/g²
"""

# %% nbgrader={"grade": false, "grade_id": "div-backward", "solution": true}
#| exporti
@method_of(Div)
def backward(self, grad_output):
    """
    Gradient computation for tensor division.

    **Mathematical Rule:** If z = a / b, then:
    - ∂z/∂a = 1/b
    - ∂z/∂b = -a/b²

    Compute gradients for division using quotient rule.

    Returns:
        Tuple of (grad_a, grad_b)

    TODO: Implement gradient computation for division operation.

    APPROACH:
    1. Extract input tensors from self.inputs
    2. Initialize grad_a and grad_b to None
    3. For first input (a): if requires_grad:
       - Compute grad_a = grad_output / b
       - Use _reduce_broadcast_grad() to handle shape mismatch
    4. For second input (b): if requires_grad:
       - Compute grad_b = -grad_output * a / (b²)
       - Use _reduce_broadcast_grad() to handle shape mismatch
    5. Return tuple (grad_a, grad_b)

    EXAMPLE:
    >>> a = Tensor([8.0, 12.0], requires_grad=True)
    >>> b = Tensor([2.0, 3.0], requires_grad=True)
    >>> z = a / b  # z = [4.0, 4.0]
    >>> # During backward: grad_output = [1, 1]
    >>> # grad_a = [1, 1] / [2, 3] = [0.5, 0.333...]
    >>> # grad_b = -[1, 1] * [8, 12] / ([2, 3]²) = [-2, -1.333...]

    HINTS:
    - Quotient rule: ∂(a/b)/∂a = 1/b, ∂(a/b)/∂b = -a/b²
    - Use _reduce_broadcast_grad() to handle broadcasting correctly
    - b is always a Tensor here (Tensor.__truediv__ wrapped any scalar), so b.data is safe
    - b² means b.data ** 2
    """
    ### BEGIN SOLUTION role="scaffold"
    a, b = self.inputs
    grad_a = grad_b = None

    if isinstance(a, Tensor) and a.requires_grad:
        # ∂(a/b)/∂a = 1/b
        grad_a = grad_output / b.data
        # Handle broadcasting: reduce gradient to match original shape
        grad_a = _reduce_broadcast_grad(grad_a, a.data.shape)

    if isinstance(b, Tensor) and b.requires_grad:
        # ∂(a/b)/∂b = -a/b²
        grad_b = -grad_output * a.data / (b.data ** 2)
        # Handle broadcasting: reduce gradient to match original shape
        grad_b = _reduce_broadcast_grad(grad_b, b.data.shape)

    return grad_a, grad_b
    ### END SOLUTION

# %% [markdown]
r"""
### MatMul.backward: Gradient Rules for Matrix Multiplication

Matrix multiplication has more complex gradient rules based on matrix calculus.

**Mathematical Principle:**
```
If Z = A @ B (matrix multiplication), then:
∂Loss/∂A = grad_Z @ B.T
∂Loss/∂B = A.T @ grad_Z
```

**Why These Rules Work:**
```
For element Z[i,j] = Σ_k A[i,k] * B[k,j]
∂Z[i,j]/∂A[i,k] = B[k,j]
∂Z[i,j]/∂B[k,j] = A[i,k]

Sum over every output that each entry reaches:
∂Loss/∂A[i,k] = Σ_j grad_Z[i,j] * B[k,j] = (grad_Z @ B.T)[i,k]
∂Loss/∂B[k,j] = Σ_i A[i,k] * grad_Z[i,j] = (A.T @ grad_Z)[k,j]
```

**Dimension Analysis:**
```
Forward:  A(m×k) @ B(k×n) = Z(m×n)
Backward: grad_Z(m×n) @ B.T(n×k) = grad_A(m×k) ✓
          A.T(k×m) @ grad_Z(m×n) = grad_B(k×n) ✓
```
"""

# %% nbgrader={"grade": false, "grade_id": "matmul-backward", "solution": true}
#| exporti
@method_of(MatMul)
def backward(self, grad_output):
    """
    Gradient computation for matrix multiplication.

    **Mathematical Rule:** If Z = A @ B, then:
    - ∂Loss/∂A = grad_Z @ B.T
    - ∂Loss/∂B = A.T @ grad_Z

    **Key Insight:** Matrix multiplication gradients involve transposing
    one input and multiplying with the gradient output.

    **Applications:** Core operation in neural networks for computing outputs
    in linear layers and combining feature representations.

    Compute gradients for matrix multiplication.

    Args:
        grad_output: Gradient flowing backward from output

    Returns:
        Tuple of (grad_a, grad_b) for the two matrix inputs

    **Mathematical Foundation:**
    - ∂L/∂A = grad_output @ B.T
    - ∂L/∂B = A.T @ grad_output

    **Batched Operation:** For 3D+ tensors, we transpose only the last two
    dimensions using np.swapaxes, preserving batch dimensions.

    TODO: Implement gradient computation for matrix multiplication.

    APPROACH:
    1. Extract input tensors a, b from self.inputs
    2. Initialize gradients to None; promote a left vector to a row and a right
       vector to a column, restoring these axes on grad_output as well
    3. For first input (a):
       - Transpose b: use np.swapaxes(b_matrix, -2, -1) for batched tensors
       - Compute grad_a = grad_output @ b_T using np.matmul
    4. For second input (b):
       - Transpose a: use np.swapaxes(a_matrix, -2, -1) for batched tensors
       - Compute grad_b = a_T @ grad_output using np.matmul
    5. Remove any promoted vector axes and return (grad_a, grad_b). The engine
       sums broadcast batch dimensions back to each input shape.

    EXAMPLE:
    >>> A = Tensor([[1, 2]], requires_grad=True)  # (1, 2)
    >>> B = Tensor([[3], [4]], requires_grad=True)  # (2, 1)
    >>> C = A @ B  # (1, 1), result = [[11]]
    >>> # During backward: grad_output = [[1]]
    >>> # grad_A = [[1]] @ [[3, 4]] = [[3, 4]]
    >>> # grad_B = [[1, 2]].T @ [[1]] = [[1], [2]]

    HINTS:
    - Matrix multiplication gradients involve transposing one input
    - Use np.swapaxes(array, -2, -1) to transpose last two dimensions
    - This preserves batch dimensions for 3D+ tensors
    - For a vector b, use b.data[:, np.newaxis] and np.expand_dims(grad_output, -1),
      then np.squeeze(grad_b, axis=-1) at the end. For a vector a, use
      a.data[np.newaxis, :] and axis -2 in the same way.
    - Use np.matmul for the actual matrix multiplication
    """
    ### BEGIN SOLUTION
    a, b = self.inputs
    grad_a = grad_b = None

    # A vector behaves as a one-row left matrix or a one-column right matrix.
    # Restore those dimensions on the output gradient before applying the same
    # two matrix rules; remove them again before returning each input gradient.
    a_vector, b_vector = a.data.ndim == 1, b.data.ndim == 1
    a_matrix = a.data[np.newaxis, :] if a_vector else a.data
    b_matrix = b.data[:, np.newaxis] if b_vector else b.data
    matrix_grad = grad_output
    if b_vector:
        matrix_grad = np.expand_dims(matrix_grad, -1)
    if a_vector:
        matrix_grad = np.expand_dims(matrix_grad, -2)

    if a.requires_grad:
        grad_a = np.matmul(matrix_grad, np.swapaxes(b_matrix, -2, -1))
        if a_vector:
            grad_a = np.squeeze(grad_a, axis=-2)
    if b.requires_grad:
        grad_b = np.matmul(np.swapaxes(a_matrix, -2, -1), matrix_grad)
        if b_vector:
            grad_b = np.squeeze(grad_b, axis=-1)

    return grad_a, grad_b
    ### END SOLUTION

# %% [markdown]
r"""
### 🧪 Unit Test: Arithmetic Backward Passes

Four arithmetic rules and the matrix multiply, checked before you go on to the
shape operations. Each is small enough to differentiate by hand, so this test
states the expected gradient rather than probing for one.

**What we're testing**: Add, Sub, Mul, Div and MatMul backward, against
hand-computed gradients rather than shapes
**Why it matters**: A gradient with the right shape and the wrong value trains a
model that quietly learns the wrong thing. Shape checks pass for a transposed
matmul gradient and for a subtraction that forgets its sign
**Expected**: Add passes the gradient through, Sub negates the second operand,
Mul swaps the operands, Div carries the squared denominator, and MatMul matches
G@B^T and A^T@G
"""


# %% nbgrader={"grade": true, "grade_id": "test-arithmetic-backward", "locked": true, "points": 8}
def test_unit_arithmetic_backward():
    """🧪 Test the arithmetic and matmul backward passes."""
    print("🧪 Unit Test: Arithmetic Backward Passes...")

    # Note: We call backward() on each operation directly, in isolation, before
    # Tensor.backward() exists. requires_grad is a constructor argument from Module 01.

    # Test Add.backward
    a = Tensor([1, 2, 3])
    a.requires_grad = True
    b = Tensor([4, 5, 6])
    b.requires_grad = True
    add_func = Add(a, b)
    grad_output = np.array([1, 1, 1])
    grad_a, grad_b = add_func.backward(grad_output)
    assert np.allclose(grad_a, grad_output), f"Add.backward grad_a failed: {grad_a}"
    assert np.allclose(grad_b, grad_output), f"Add.backward grad_b failed: {grad_b}"

    # Test Mul.backward
    mul_func = Mul(a, b)
    grad_a, grad_b = mul_func.backward(grad_output)
    assert np.allclose(grad_a, b.data), f"Mul.backward grad_a failed: {grad_a}"
    assert np.allclose(grad_b, a.data), f"Mul.backward grad_b failed: {grad_b}"

    # Test Sub.backward: the second operand's gradient carries the minus sign
    sub_func = Sub(a, b)
    grad_output = np.array([1, 1, 1])
    grad_a, grad_b = sub_func.backward(grad_output)
    assert np.allclose(grad_a, grad_output), f"Sub.backward grad_a failed: {grad_a}"
    assert np.allclose(grad_b, -grad_output), f"Sub.backward grad_b failed: {grad_b}"

    # Test Div.backward: d(a/b)/da = 1/b, d(a/b)/db = -a/b^2
    div_func = Div(a, b)
    grad_a, grad_b = div_func.backward(grad_output)
    assert np.allclose(grad_a, 1.0 / b.data), f"Div.backward grad_a failed: {grad_a}"
    assert np.allclose(grad_b, -a.data / b.data ** 2), f"Div.backward grad_b failed: {grad_b}"

    # Test MatMul.backward. Shapes alone would pass for a transposed or
    # swapped implementation, so pin the values: dA = G @ B^T, dB = A^T @ G.
    a_mat = Tensor([[1, 2], [3, 4]])
    a_mat.requires_grad = True
    b_mat = Tensor([[5, 6], [7, 8]])
    b_mat.requires_grad = True
    matmul_func = MatMul(a_mat, b_mat)
    grad_mat = np.ones((2, 2))
    grad_a, grad_b = matmul_func.backward(grad_mat)
    assert np.allclose(grad_a, grad_mat @ b_mat.data.T), f"MatMul.backward grad_a: {grad_a}"
    assert np.allclose(grad_b, a_mat.data.T @ grad_mat), f"MatMul.backward grad_b: {grad_b}"

    # A batch of matrices: each one follows the same two rules by itself, so
    # only the last two axes are transposed.
    a_batch = Tensor(np.arange(8.0).reshape(2, 2, 2), requires_grad=True)
    b_batch = Tensor(np.arange(8.0, 16.0).reshape(2, 2, 2), requires_grad=True)
    grad_batch = np.arange(1.0, 9.0).reshape(2, 2, 2)
    grad_a, grad_b = MatMul(a_batch, b_batch).backward(grad_batch)
    for i in range(2):
        expected_a = grad_batch[i] @ b_batch.data[i].T
        expected_b = a_batch.data[i].T @ grad_batch[i]
        assert np.allclose(grad_a[i], expected_a), \
            f"Batched MatMul: transpose only the last two axes. Matrix {i} of grad_a should be\n{expected_a}\ngot\n{grad_a[i]}"
        assert np.allclose(grad_b[i], expected_b), \
            f"Batched MatMul: transpose only the last two axes. Matrix {i} of grad_b should be\n{expected_b}\ngot\n{grad_b[i]}"

    # A vector is promoted to a one-column or one-row matrix, and the added axis
    # is removed again, so each gradient has the shape of its own input.
    vec = Tensor([5.0, 6.0], requires_grad=True)
    grad_vec = np.array([1.0, 2.0])
    grad_a, grad_b = MatMul(a_mat, vec).backward(grad_vec)
    assert np.allclose(grad_a, [[5, 6], [10, 12]]), f"matrix @ vector: grad_a should be [[5, 6], [10, 12]], got {grad_a}"
    assert grad_b.shape == (2,), f"matrix @ vector: grad_b should have the vector's shape (2,), got {grad_b.shape}"
    assert np.allclose(grad_b, [7, 10]), f"matrix @ vector: grad_b should be [7, 10], got {grad_b}"
    grad_a, grad_b = MatMul(vec, b_mat).backward(grad_vec)
    assert grad_a.shape == (2,), f"vector @ matrix: grad_a should have the vector's shape (2,), got {grad_a.shape}"
    assert np.allclose(grad_a, [17, 23]), f"vector @ matrix: grad_a should be [17, 23], got {grad_a}"
    assert np.allclose(grad_b, [[5, 10], [6, 12]]), f"vector @ matrix: grad_b should be [[5, 10], [6, 12]], got {grad_b}"

    print("✅ Arithmetic backward passes work correctly!")

if __name__ == "__main__":
    test_unit_arithmetic_backward()


# %% [markdown]
r"""
### Permute: Gradient Rules for Transpose and General Reordering

Permute is transpose for more than two axes. The gradient is the same idea, with
one extra step: you have to invert the permutation rather than just reapply it.

**Mathematical Principle:**
```
If Z = A.permute(axes), then grad_A = grad_Z.permute(argsort(axes))
```

**Why argsort and not axes:**
```
axes = (2, 0, 1)  means  Z's axis 0 came from A's axis 2
                          Z's axis 1 came from A's axis 0
                          Z's axis 2 came from A's axis 1
To send gradients home you need the inverse map: (1, 2, 0) = argsort(axes)
```

Reapplying `axes` works for a 2D transpose only because swapping twice is the
identity. It is wrong in general, which is what makes this one worth writing out.
"""

# %% nbgrader={"grade": false, "grade_id": "permute-backward", "solution": true}
#| exporti
@method_of(Permute)
def backward(self, grad_output):
    """
    Gradient computation for arbitrary axis permutation (general transpose).

    **Mathematical Rule:** If Y = X.permute(axes), then:
    - ∂L/∂X = grad_Y.permute(inverse_axes)

    **Example:** If axes = (0, 2, 1, 3), the inverse is (0, 2, 1, 3) (self-inverse).
    More generally, if axes = (2, 0, 1), the inverse is (1, 2, 0).

    **Key Insight:** To reverse a permutation, we need to know where each axis went.
    Position i of the output came from axis axes[i] of the input, so in the inverse,
    position axes[i] comes from axis i.

    **Applications:** Rearranging tensor dimensions for different computation patterns (e.g., swapping batch and feature dimensions).

    Compute gradient for permutation.

    The gradient is permuted back using the inverse permutation.

    **Mathematical Foundation:**
    - ∂(X.permute(axes))/∂X = grad_output.permute(inverse_axes)

    TODO: Implement gradient computation for permutation operation.

    APPROACH:
    1. Extract input tensor x from self.inputs
    2. Initialize grad_x to None
    3. If x requires gradients:
       - Normalize negative axes, then permute grad_output using their inverse
       - Use np.transpose(grad_output, np.argsort(normalized_axes))
    4. Return tuple (grad_x,)

    EXAMPLE:
    >>> X = Tensor([[[1, 2], [3, 4]]], requires_grad=True)  # (1, 2, 2)
    >>> Y = X.permute((0, 2, 1))  # Swap last two dims → (1, 2, 2)
    >>> # During backward: inverse axes computed with np.argsort(self.axes)
    >>> # grad_X = np.transpose(grad_output, inverse_axes)

    HINTS:
    - Normalize axes with axis % x.data.ndim before finding their inverse
    - Apply np.transpose(grad_output, inverse_axes)
    - Return as single-element tuple: (grad_x,)
    """
    ### BEGIN SOLUTION role="scaffold"
    x, = self.inputs
    grad_x = None

    if isinstance(x, Tensor) and x.requires_grad:
        # Permute gradient back to original axis order.
        # If axes[i] = j, then inverse_axes[j] = i.
        normalized_axes = tuple(axis % x.data.ndim for axis in self.axes)
        inverse_axes = tuple(np.argsort(normalized_axes))
        grad_x = np.transpose(grad_output, inverse_axes)

    return (grad_x,)
    ### END SOLUTION

# %% [markdown]
r"""
### Slice.backward: Gradient Rules for Indexing

Slicing selects a subset of coordinates and leaves the rest untouched. The chain rule mirrors this partition: positions selected by the slice receive the upstream gradient $\bar{Z}$, while unselected positions contributed nothing to the output and receive zero.

$$\begin{aligned}
\text{Forward Slice:} \quad & Z = A[\text{key}] \\
\text{Backward VJP:} \quad & \bar{A} = \mathbf{0}_{\text{shape}(A)}, \quad \bar{A}[\text{key}] \mathrel{+}= \bar{Z}
\end{aligned}$$

| Element Position | Forward Role | Backward Derivative $\frac{\partial Z}{\partial A_i}$ | Gradient Received $\bar{A}_i$ |
| :--- | :--- | :--- | :--- |
| **Indexed ($i \in \text{key}$)** | Copied into output slice $Z$ | $1$ | $\bar{Z}_{\text{subscript}}$ (accumulated via `np.add.at`) |
| **Unindexed ($i \notin \text{key}$)** | Dropped from output | $0$ | $0$ (remains unperturbed in zeros scaffold) |

This is the first backward implementation that constructs a tensor matching the shape of its **input** rather than reshaping its output. Module 11 will reuse this scatter-add pattern for embedding lookup, at vocabulary scale.
"""

# %% nbgrader={"grade": false, "grade_id": "slice-backward", "solution": true}
#| exporti
@method_of(Slice)
def backward(self, grad_output):
    """
    Gradient computation for tensor slicing/indexing operations.

    **Mathematical Rule:** If Y = X[key], then:
    - ∂Loss/∂X[key] = grad_output
    - ∂Loss/∂X[other positions] = 0

    **Key Insight:** Slicing is a masking operation. The backward
    places gradients back into the original tensor positions, with
    zeros everywhere else.

    **Applications:** Sequence slicing, batch selection, and selecting subsets
    of tensor data for computation.

    **Examples:**
    >>> x = Tensor([1, 2, 3, 4, 5], requires_grad=True)
    >>> y = x[:3]  # Slice first 3 elements
    >>> loss = y.sum()
    >>> loss.backward()
    >>> # x.grad = [1, 1, 1, 0, 0] - gradients only for sliced positions

    Compute gradient for slicing operation.

    Args:
        grad_output: Gradient flowing backward from sliced output

    Returns:
        Tuple with single gradient for input tensor

    **Mathematical Foundation:**
    - Slicing extracts a subset of elements
    - Backward scatters gradients back to original positions
    - Unsliced positions receive zero gradient

    **Example:**
    If X = [a, b, c, d, e] and Y = X[1:4] = [b, c, d]
    Then dL/dX = [0, dL/db, dL/dc, dL/dd, 0]

    TODO: Implement gradient computation for slicing/indexing operation.

    APPROACH:
    1. Extract input tensor from self.inputs
    2. Initialize grad_input to None
    3. If tensor requires gradients:
       - Create zeros array: grad_input = np.zeros(the input's shape (self.inputs[0].shape))
       - Scatter gradients back: np.add.at(grad_input, self.key, grad_output)
    4. Return tuple (grad_input,)

    EXAMPLE:
    >>> X = Tensor([1, 2, 3, 4, 5], requires_grad=True)
    >>> Y = X[:3]  # Slice first 3 elements → [1, 2, 3]
    >>> # During backward: grad_output = [1, 1, 1]
    >>> # grad_X = [1, 1, 1, 0, 0] (gradients only for sliced positions)

    HINTS:
    - Create zero gradient array with original tensor shape
    - np.add.at(grad_input, self.key, grad_output) scatters through any index
      (single index, ranges, tuples) and ACCUMULATES when an index repeats,
      where plain assignment would silently keep only the last value
    - Return as single-element tuple: (grad_input,)
    """
    ### BEGIN SOLUTION role="scaffold"
    tensor, = self.inputs
    grad_input = None

    if isinstance(tensor, Tensor) and tensor.requires_grad:
        # Create gradient array with same shape as original tensor
        grad_input = np.zeros(tensor.shape, dtype=np.float32)

        # Scatter gradients back into the sliced positions (the inverse of the
        # forward slice). np.add.at accumulates when an index was used twice.
        np.add.at(grad_input, self.key, grad_output)

    return (grad_input,)
    ### END SOLUTION

# %% [markdown]
r"""
### Reshape.backward: Gradient Rules for Changing Shape

Reshape keeps the same elements in the same order under a new shape (NumPy can often reuse the buffer; TinyTorch copies it). Because elements are neither duplicated, scaled, nor discarded, the vector-Jacobian product is simply a reshape of the upstream gradient back to the input's original geometry.

$$\begin{aligned}
\text{Forward View:} \quad & Z = \text{reshape}(A, \text{shape}_{\text{new}}) \\
\text{Backward View:} \quad & \bar{A} = \text{reshape}(\bar{Z}, \text{shape}(A))
\end{aligned}$$

| Direction | Tensor | Shape Transformation | Memory Layout |
| :--- | :--- | :--- | :--- |
| **Forward** | $A \to Z$ | $(d_0, d_1, \dots) \to (s_0, s_1, \dots)$ | Same elements in the same order, new shape |
| **Backward** | $\bar{Z} \to \bar{A}$ | $(s_0, s_1, \dots) \to (d_0, d_1, \dots)$ | Restores stashed input shape from `self.inputs[0].shape` |

Every operation in this structural group stashes what the forward pass consumed: `Reshape` saves input shape, `Slice` saves index keys, and `Permute` saves the new axis order, `axes`.
"""

# %% nbgrader={"grade": false, "grade_id": "reshape-backward", "solution": true}
#| exporti
@method_of(Reshape)
def backward(self, grad_output):
    """
    Gradient computation for reshape operation.

    **Mathematical Rule:** If Y = X.reshape(new_shape), then:
    - ∂L/∂X = grad_Y.reshape(X.shape)

    **Key Insight:** Reshape just rearranges the same elements.
    The gradient is simply reshaped back to the original shape!

    **Applications:** Flattening tensors for linear layers, reshaping
    between convolutional and dense layers.

    Compute gradient for reshape.

    Args:
        grad_output: Gradient flowing backward from output

    Returns:
        Tuple with single gradient for input tensor

    **Mathematical Foundation:**
    - ∂(X.reshape(...))/∂X = grad_output.reshape(X.shape)
    - Just reshape the gradient back!

    TODO: Implement gradient computation for reshape operation.

    APPROACH:
    1. Extract input tensor x from self.inputs
    2. Initialize grad_x to None
    3. If x requires gradients:
       - Reshape grad_output back to original shape
       - Use grad_output.reshape(the input's shape (self.inputs[0].shape))
    4. Return tuple (grad_x,)

    EXAMPLE:
    >>> X = Tensor([[1, 2], [3, 4]], requires_grad=True)  # (2, 2)
    >>> Y = X.reshape(4)  # [1, 2, 3, 4]
    >>> # During backward: grad_output = [1, 1, 1, 1]
    >>> # grad_X = grad_output.reshape((2, 2)) = [[1, 1], [1, 1]]

    HINTS:
    - Reshape just rearranges elements, doesn't change values
    - Simply reshape gradient back to original shape
    - Use .reshape() method on grad_output numpy array
    - Return as single-element tuple: (grad_x,)
    """
    ### BEGIN SOLUTION role="scaffold"
    x, = self.inputs
    grad_x = None

    if isinstance(x, Tensor) and x.requires_grad:
        # Reshape gradient back to original shape
        grad_x = grad_output.reshape(x.shape)

    return (grad_x,)
    ### END SOLUTION

# %% [markdown]
r"""
### Sum.backward: Gradient Rules for Reduction Operations

Sum operations reduce tensor rank and element count by aggregating across one or all axes. Because addition has a unit local derivative ($\frac{\partial}{\partial a_i} \sum_k a_k = 1$), the upstream gradient is broadcast back to every contributing input coordinate.

$$\begin{aligned}
\text{Full Sum Reduction:} \quad & z = \sum_{i} a_i \implies \frac{\partial z}{\partial a_i} = 1 \implies \bar{a} = \bar{z} \cdot \mathbf{1}_{\text{shape}(a)} \\
\text{Axis Reduction:} \quad & z_j = \sum_{i} A_{ij} \implies \frac{\partial z_j}{\partial A_{ij}} = 1 \implies \bar{A} = \text{broadcast}(\bar{z}, \text{shape}(A))
\end{aligned}$$

| Sum Variation | Forward Operation | Upstream Gradient $\bar{z}$ | Backward VJP $\bar{a}$ |
| :--- | :--- | :--- | :--- |
| **Full Scalar Sum** | $z = \sum a \in \mathbb{R}$ | Scalar $\bar{z} \in \mathbb{R}$ | `np.ones_like(a) * grad_output` |
| **Axis-Specific Sum** | $Z = \sum_{k} A \in \mathbb{R}^{\dots}$ | Tensor $\bar{Z}$ | Broadcast $\bar{Z}$ along reduced axes to `A.shape` |
"""

# %% nbgrader={"grade": false, "grade_id": "sum-backward", "solution": true}
#| exporti
@method_of(Sum)
def backward(self, grad_output):
    """
    Gradient computation for tensor sum.

    **Mathematical Rule:** If z = sum(a), then ∂z/∂a[i] = 1 for all i

    **Key Insight:** Sum distributes the gradient equally to all input elements.
    The gradient is broadcast from the reduced output back to input shape.

    **Applications:** Used in loss functions, mean operations, and
    anywhere tensor reduction occurs.

    Compute gradients for sum operation.

    Args:
        grad_output: Gradient flowing backward from output

    Returns:
        Tuple containing gradient for the input tensor

    **Mathematical Foundation:**
    - ∂sum(a)/∂a[i] = 1 → grad_a = ones_like(a) * grad_output

    TODO: Implement gradient computation for sum reduction operation.

    APPROACH:
    1. Extract input tensor from self.inputs
    2. If tensor requires gradients:
       - If an axis was summed away (self.axis set, keepdims False), put it back:
         np.expand_dims(grad_output, axis=self.axis)
       - Create ones array: np.ones_like(tensor.data)
       - Multiply by grad_output: ones * grad_output
       - Return as tuple: (grad_tensor,)
    3. Else return (None,)

    EXAMPLE:
    >>> X = Tensor([1, 2, 3], requires_grad=True)
    >>> Y = X.sum()  # Y = 6 (scalar)
    >>> # During backward: grad_output = 1 (scalar)
    >>> # grad_X = [1, 1, 1] * 1 = [1, 1, 1]

    HINTS:
    - Sum distributes gradient equally to all elements
    - Use np.ones_like(tensor.data) to create gradient template
    - Multiply ones by grad_output (broadcasting works once the summed axis is back)
    - Return as single-element tuple: (grad_result,)
    """
    ### BEGIN SOLUTION role="scaffold"
    tensor, = self.inputs

    if isinstance(tensor, Tensor) and tensor.requires_grad:
        # For axis-reduced sums, expand grad_output back along the summed
        # axis before broadcasting, so each row/column gets its own gradient.
        if self.axis is not None and not self.keepdims:
            grad_output = np.expand_dims(grad_output, axis=self.axis)
        return np.ones_like(tensor.data) * grad_output,
    return None,
    ### END SOLUTION

# %% [markdown]
r"""
### Mean, Max, Copy, MaskedFill.backward: The Remaining Module 01 Operations

Every operation Module 01 gave a forward needs a backward, or the first `loss.mean()` you write will stop here. These four are short:

- **Mean** is a Sum divided by the number of elements averaged, so each element receives the output gradient over that count.
- **Max** routes the gradient to the element that won and nothing to the rest. `apply()` saves the operation's output on the node as `self.output`, so the winners are wherever the input equals it. If several elements tie, the gradient is split evenly among them (PyTorch's `x.max()` splits the same way; `x.max(dim=...)` sends it all to the one index it returns).
- **Copy** changed nothing, so the gradient passes straight through.
- **MaskedFill** overwrote the masked positions with a constant, so they receive no gradient; everything else passes through.
"""

# %% nbgrader={"grade": false, "grade_id": "mean-max-copy-maskedfill-backward", "solution": true}
#| exporti
def _expand_reduced(grad_output, shape, axis, keepdims):
    """Broadcast a reduced gradient back to the shape it was reduced from."""
    if axis is not None and not keepdims:
        axes = (axis,) if isinstance(axis, (int, np.integer)) else tuple(axis)
        for ax in sorted(ax % len(shape) for ax in axes):
            grad_output = np.expand_dims(grad_output, axis=ax)
    return np.broadcast_to(grad_output, shape)


@method_of(Mean)
def backward(self, grad_output):
    """
    Gradient computation for tensor mean.

    **Mathematical Rule:** If z = mean(a) over N elements, then ∂z/∂a[i] = 1/N

    TODO: Spread the gradient evenly, divided by the number of elements averaged.

    APPROACH:
    1. tensor, = self.inputs
    2. Count elements along the reduced axes (even when the output is empty)
    3. Expand grad_output back to tensor.data.shape with _expand_reduced, divide by count
    """
    ### BEGIN SOLUTION role="scaffold"
    tensor, = self.inputs

    if isinstance(tensor, Tensor) and tensor.requires_grad:
        axes = tuple(range(tensor.data.ndim)) if self.axis is None else self.axis
        axes = (axes,) if isinstance(axes, (int, np.integer)) else tuple(axes)
        count = np.prod([tensor.data.shape[axis] for axis in axes], dtype=int)
        return _expand_reduced(grad_output, tensor.data.shape, self.axis, self.keepdims) / count,
    return None,
    ### END SOLUTION


@method_of(Max)
def backward(self, grad_output):
    """
    Gradient computation for tensor max.

    **Mathematical Rule:** ∂max(a)/∂a[i] = 1 where a[i] is the maximum, else 0

    TODO: Send the gradient to the winning positions only.

    APPROACH:
    1. Expand self.output.data back to the input shape with _expand_reduced
    2. winners = (tensor.data == expanded output)
    3. Return the expanded grad_output times winners, divided by the number of ties per output
    """
    ### BEGIN SOLUTION role="scaffold"
    tensor, = self.inputs

    if not (isinstance(tensor, Tensor) and tensor.requires_grad):
        return None,

    shape = tensor.data.shape
    # 1. Which positions won? Compare the input against the max broadcast back.
    winners = tensor.data == _expand_reduced(self.output.data, shape, self.axis, self.keepdims)
    # 2. Share the gradient equally among tied winners.
    if self.axis is None:
        ties = np.sum(winners)
    else:
        ties = _expand_reduced(np.sum(winners, axis=self.axis, keepdims=True), shape, self.axis, True)
    # 3. Route the upstream gradient to the winners only.
    grad = _expand_reduced(grad_output, shape, self.axis, self.keepdims)
    return grad * winners / ties,
    ### END SOLUTION


@method_of(Copy)
def backward(self, grad_output):
    """
    Gradient computation for a copy: the values did not change, so neither does the gradient.

    TODO: Return grad_output unchanged (as a one-element tuple).
    """
    ### BEGIN SOLUTION role="scaffold"
    tensor, = self.inputs

    if isinstance(tensor, Tensor) and tensor.requires_grad:
        return grad_output,
    return None,
    ### END SOLUTION


@method_of(MaskedFill)
def backward(self, grad_output):
    """
    Gradient computation for masked_fill.

    **Mathematical Rule:** Masked positions received a constant, so their gradient is 0.
    Every other position passed through unchanged.

    TODO: Zero the gradient where self.mask is True.

    HINT: grad_output * ~self.mask
    """
    ### BEGIN SOLUTION role="scaffold"
    tensor, = self.inputs

    if isinstance(tensor, Tensor) and tensor.requires_grad:
        return grad_output * ~self.mask,
    return None,
    ### END SOLUTION

# %% [markdown]
r"""
### 🧪 Unit Test: Shape and Reduction Backward Passes

This test validates the shape ops that move gradients around and the reductions
that spread one gradient back over many inputs.

**What we're testing**: Every backward in this section, against hand-computed
gradients rather than shapes alone
**Why it matters**: A backward with the right shape and the wrong values trains
a model that quietly learns the wrong thing. Shape checks pass for a slice that
drops its scatter and for a max that rewards every element instead of the winner
**Expected**: Permute inverts its axes, Slice scatters into the sliced positions
and zeros elsewhere, MaskedFill gives masked positions nothing, and Sum, Mean
and Max distribute as their definitions require
"""

# %% nbgrader={"grade": true, "grade_id": "test-shape-reduction-backward", "locked": true, "points": 0}
def test_unit_shape_reduction_backward():
    """🧪 Test the shape and reduction backward passes."""
    print("🧪 Unit Test: Shape and Reduction Backward Passes...")

    # The shape operations move gradients around rather than scaling them, so
    # each one is checked by where the gradient lands, not by its magnitude.
    x = Tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    x.requires_grad = True

    # Permute: the gradient comes back through the INVERSE permutation. This
    # uses three axes on purpose. A 2D transpose is its own inverse, so a
    # backward that permutes by axes instead of argsort(axes) would pass it.
    cube = Tensor(np.arange(24, dtype=np.float32).reshape(2, 3, 4))
    cube.requires_grad = True
    perm_axes = (1, 2, 0)
    perm_func = Permute(cube, axes=perm_axes)
    g_perm = np.arange(24, dtype=np.float32).reshape(3, 4, 2)
    grad_cube, = perm_func.backward(g_perm)
    assert grad_cube.shape == cube.shape, f"Permute.backward shape: {grad_cube.shape}"
    expected_perm = np.transpose(g_perm, np.argsort(perm_axes))
    assert np.allclose(grad_cube, expected_perm), f"Permute.backward failed: {grad_cube}"

    # Reshape: same elements, original shape restored
    g_reshape = np.arange(6, dtype=np.float32).reshape(3, 2)
    reshape_func = Reshape(x, shape=(3, 2))
    grad_x, = reshape_func.backward(g_reshape)
    assert np.allclose(grad_x, g_reshape.reshape(2, 3)), f"Reshape.backward failed: {grad_x}"

    # Slice: gradient is scattered back into the sliced positions, zeros elsewhere
    v = Tensor([1.0, 2.0, 3.0, 4.0])
    v.requires_grad = True
    slice_func = Slice(v, key=slice(1, 3))
    grad_v, = slice_func.backward(np.array([10.0, 20.0]))
    assert np.allclose(grad_v, [0.0, 10.0, 20.0, 0.0]), f"Slice.backward failed: {grad_v}"

    # MaskedFill: masked positions consumed a constant, so they get no gradient
    mask = np.array([[True, False, False], [False, False, True]])
    fill_func = MaskedFill(x, mask=mask, value=-1e9)
    g_ones = np.ones((2, 3))
    grad_x, = fill_func.backward(g_ones)
    assert np.allclose(grad_x, np.where(mask, 0.0, 1.0)), f"MaskedFill.backward failed: {grad_x}"

    # The reductions spread one output gradient back over the inputs it summarized.
    sum_func = Sum(x)
    grad_x, = sum_func.backward(np.array(2.0))
    assert np.allclose(grad_x, np.full((2, 3), 2.0)), f"Sum.backward failed: {grad_x}"

    mean_func = Mean(x)
    grad_x, = mean_func.backward(np.array(6.0))
    assert np.allclose(grad_x, np.full((2, 3), 1.0)), f"Mean.backward failed: {grad_x}"

    # Max reads the forward result that apply() records on the node.
    # This test runs before Tensor.backward() exists, so stand that value in.
    max_func = Max(x)
    max_func.output = Tensor(np.max(x.data))
    grad_x, = max_func.backward(np.array(1.0))
    expected_max = np.zeros((2, 3))
    expected_max[1, 2] = 1.0          # only the winning element receives gradient
    assert np.allclose(grad_x, expected_max), f"Max.backward failed: {grad_x}"

    print("✅ Function classes work correctly!")

if __name__ == "__main__":
    test_unit_shape_reduction_backward()

# %% [markdown]
r"""
### 🧪 Unit Test: Broadcasting in Gradients
This test validates that gradient reduction works correctly when operations
involve broadcasting. This is crucial for real-world training where bias terms,
normalization parameters, and other operations broadcast over batches.

**What we're testing**: Gradient shape correctness with broadcasting
**Why it matters**: Without proper reduction, bias gradients would have wrong shapes
**Expected**: Gradients match original tensor shapes after reduction
"""

# %% nbgrader={"grade": true, "grade_id": "test-broadcast-gradients", "locked": true, "points": 0}
def test_unit_broadcast_gradients():
    """🧪 Test gradient broadcasting reduction."""
    print("🧪 Unit Test: Broadcasting in Gradients...")

    # Note: We call backward() on each operation directly, in isolation, before
    # Tensor.backward() exists.

    # Scenario 1: Bias-like broadcasting (most common case)
    # Shape: (batch, features) + (features,) → (batch, features)
    x = Tensor(rng.standard_normal((4, 3)))
    x.requires_grad = True
    bias = Tensor(np.ones(3))
    bias.requires_grad = True
    
    add_func = Add(x, bias)
    grad_output = np.ones((4, 3))
    grad_x, grad_bias = add_func.backward(grad_output)
    
    # Check shapes
    assert grad_x.shape == x.data.shape, \
        f"Expected grad_x shape {x.data.shape}, got {grad_x.shape}"
    assert grad_bias.shape == bias.data.shape, \
        f"Expected grad_bias shape {bias.data.shape}, got {grad_bias.shape}"
    
    # Check values: bias gradient should sum over batch dimension
    expected_bias_grad = np.ones(3) * 4  # Sum of 4 ones = 4
    assert np.allclose(grad_bias, expected_bias_grad), \
        f"Expected bias grad {expected_bias_grad}, got {grad_bias}"
    
    print("  ✓ Bias-like broadcasting works")
    
    # Scenario 2: Scalar broadcasting
    # Shape: (3, 4) + scalar → (3, 4)
    x = Tensor(rng.standard_normal((3, 4)))
    x.requires_grad = True
    scalar_val = 5.0
    
    add_func = Add(x, Tensor(scalar_val))
    grad_output = np.ones((3, 4))
    grad_x, grad_scalar = add_func.backward(grad_output)
    
    assert grad_x.shape == x.data.shape, \
        f"Expected grad_x shape {x.data.shape}, got {grad_x.shape}"
    print("  ✓ Scalar broadcasting works")
    
    # Scenario 3: Multiple dimension broadcasting
    # Shape: (32, 10, 5) + (10, 1) → (32, 10, 5)
    x = Tensor(rng.standard_normal((32, 10, 5)))
    x.requires_grad = True
    y = Tensor(rng.standard_normal((10, 1)))
    y.requires_grad = True
    
    mul_func = Mul(x, y)
    grad_output = np.ones((32, 10, 5))
    grad_x, grad_y = mul_func.backward(grad_output)
    
    assert grad_x.shape == x.data.shape, \
        f"Expected grad_x shape {x.data.shape}, got {grad_x.shape}"
    assert grad_y.shape == y.data.shape, \
        f"Expected grad_y shape {y.data.shape}, got {grad_y.shape}"
    
    print("  ✓ Multi-dimension broadcasting works")
    
    # Scenario 4: Test all operations (Add, Mul, Sub, Div)
    a = Tensor(rng.standard_normal((8, 16)))
    a.requires_grad = True
    b = Tensor(rng.standard_normal(16))
    b.requires_grad = True
    
    # Test Addition
    add_func = Add(a, b)
    grad_a, grad_b = add_func.backward(np.ones((8, 16)))
    assert grad_b.shape == (16,), f"Add.backward: Expected (16,), got {grad_b.shape}"
    
    # Test Multiplication
    mul_func = Mul(a, b)
    grad_a, grad_b = mul_func.backward(np.ones((8, 16)))
    assert grad_b.shape == (16,), f"Mul.backward: Expected (16,), got {grad_b.shape}"
    
    # Test Subtraction
    sub_func = Sub(a, b)
    grad_a, grad_b = sub_func.backward(np.ones((8, 16)))
    assert grad_b.shape == (16,), f"Sub.backward: Expected (16,), got {grad_b.shape}"
    
    # Test Division
    div_func = Div(a, b)
    grad_a, grad_b = div_func.backward(np.ones((8, 16)))
    assert grad_b.shape == (16,), f"Div.backward: Expected (16,), got {grad_b.shape}"
    
    print("  ✓ All operations handle broadcasting correctly")
    
    # Scenario 5: Real-world case - Linear layer gradient
    # Simulates: output = input @ weight + bias
    # where bias is (out_features,) and output is (batch, out_features)
    batch_size, out_features = 32, 128
    output_grad = rng.standard_normal((batch_size, out_features))
    bias = Tensor(np.zeros(out_features))
    bias.requires_grad = True

    # In real Linear layer, bias gradient comes from output gradient
    activations = Tensor(np.zeros((batch_size, out_features)))
    activations.requires_grad = True
    add_func = Add(activations, bias)
    _, grad_bias = add_func.backward(output_grad)
    
    assert grad_bias.shape == (out_features,), \
        f"Linear layer bias: Expected ({out_features},), got {grad_bias.shape}"
    
    # Verify gradient is sum over batch
    expected = output_grad.sum(axis=0)
    assert np.allclose(grad_bias, expected), \
        "Bias gradient should equal sum over batch dimension"
    
    print("  ✓ Real-world Linear layer scenario works")
    
    print("✅ Broadcasting gradient tests pass!")

if __name__ == "__main__":
    test_unit_broadcast_gradients()

# %% [markdown]
r"""
## 🔧 Integration: Enhancing Tensor with Autograd Capabilities

Now we'll enhance the existing Tensor class to use these gradient functions and build computation graphs automatically.

**Computation Graph Formation:**
```
Before Autograd:             After Autograd:
  x → operation → y           x → [Function] → y
                                     ↓
                               Stores operation
                               for backward pass
```

**The Enhancement Strategy:**
1. **Add backward() method** - Triggers gradient computation
2. **Complete operations** - Give every operation from Modules 01-04 its backward() rule
3. **Track computation graphs** - Each tensor remembers how it was created
4. **Maintain compatibility** - All existing code continues to work

**Critical Design Decision:**
We enhance the EXISTING Tensor class rather than creating a new one.
This means:
- ✅ All previous modules continue working unchanged
- ✅ No import changes needed
- ✅ Gradients are "opt-in" via requires_grad=True
- ✅ No confusion between Tensor types
"""

# %% [markdown]
r"""
### Gradient Rules for Activations and Losses

The Function classes above covered arithmetic and shape. This next group covers
the two remaining kinds of node in a network's graph: the activations that sit
between layers, and the losses that sit at the very end.

They share a property the earlier group did not. Most of them can compute their
gradient from values they already have, usually their own output, without
re-running the forward computation. Two do not: GELU recomputes its sigmoid gate
and cross-entropy recomputes its softmax, which costs a little time and saves
storing one more array. Watch for the difference as you work through them. An engine
that re-ran every forward computation would add that cost to every backward pass.

```
ReLU     -> gate: gradient passes or it does not
Sigmoid  -> z·(1-z)          from the output alone
Tanh     -> 1-z²             from the output alone
Softmax  -> outputs coupled: raising one lowers the others
GELU     -> smooth gate: both what passes AND how open the gate is
MSE, BCE -> the losses, where every backward pass begins
```
"""

# %% nbgrader={"grade": false, "grade_id": "relu-backward", "solution": true}
#| exporti
@method_of(ReLUFunction)
def backward(self, grad_output):
    """
    Gradient computation for ReLU activation.

    ReLU: f(x) = max(0, x)
    Derivative: f'(x) = 1 if x > 0, else 0

    Compute gradient for ReLU.

    TODO: Implement gradient computation for ReLU activation.

    APPROACH:
    1. Extract input tensor from self.inputs
    2. If tensor requires gradients:
       - Compute ReLU mask: (tensor.data > 0).astype(np.float32)
       - Multiply grad_output by mask: grad_output * relu_grad
       - Return as tuple: (result,)
    3. Else return (None,)

    EXAMPLE:
    >>> X = Tensor([-2, -1, 0, 1, 2], requires_grad=True)
    >>> Y = ReLU()(X)  # [0, 0, 0, 1, 2]
    >>> # During backward: grad_output = [1, 1, 1, 1, 1]
    >>> # relu_mask = [0, 0, 0, 1, 1] (1 where x > 0)
    >>> # grad_X = [0, 0, 0, 1, 1]

    HINTS:
    - ReLU derivative: 1 if x > 0, else 0
    - Use boolean mask: tensor.data > 0
    - Convert to float32 for gradient computation
    """
    ### BEGIN SOLUTION
    tensor, = self.inputs

    if isinstance(tensor, Tensor) and tensor.requires_grad:
        # ReLU gradient: 1 if x > 0, else 0
        relu_grad = (tensor.data > 0).astype(np.float32)
        return grad_output * relu_grad,
    return None,
    ### END SOLUTION

# %% [markdown]
r"""
### SigmoidFunction.backward: Gradient Rules for Sigmoid

Sigmoid's derivative has a property worth exploiting: it can be written entirely
in terms of the OUTPUT, so the backward pass never needs the input.

**Mathematical Principle:**
```
If z = σ(a) = 1 / (1 + e^-a), then ∂z/∂a = z · (1 - z)
```

**Why saving the output beats saving the input:**
```
Saving a:  recompute σ(a), then σ(a)·(1-σ(a))   -> one exp per element, again
Saving z:  z·(1-z) directly                     -> two multiplies, no exp
```

**The systems consequence**: the gradient peaks at 0.25 (when z = 0.5) and decays
toward zero at both tails. Stack ten sigmoid layers and the gradient reaching the
first one is scaled by at most 0.25^10 -- about one in a million. That is the
vanishing gradient problem, and it is why ReLU replaced sigmoid in hidden layers.
"""

# %% nbgrader={"grade": false, "grade_id": "sigmoid-backward", "solution": true}
#| exporti
@method_of(SigmoidFunction)
def backward(self, grad_output):
    """
    Gradient computation for sigmoid activation.

    Sigmoid: σ(x) = 1/(1 + exp(-x))
    Derivative: σ'(x) = σ(x) * (1 - σ(x))

    Compute gradient for sigmoid.

    TODO: Implement gradient computation for sigmoid activation.

    APPROACH:
    1. Extract input tensor from self.inputs
    2. If tensor requires gradients:
       - Use saved output: σ(x) = self.output.data
       - Compute sigmoid derivative: σ'(x) = σ(x) * (1 - σ(x))
       - Multiply by grad_output: grad_output * sigmoid_grad
       - Return as tuple: (result,)
    3. Else return (None,)

    EXAMPLE:
    >>> X = Tensor([0.0], requires_grad=True)
    >>> Y = Sigmoid()(X)  # Y = 0.5
    >>> # During backward: grad_output = 1
    >>> # σ'(0) = 0.5 * (1 - 0.5) = 0.25
    >>> # grad_X = 1 * 0.25 = 0.25

    HINTS:
    - Sigmoid derivative: σ'(x) = σ(x) * (1 - σ(x))
    - Output is saved as self.output by apply(), which this module completes further down
    - This avoids recomputing sigmoid during backward pass
    """
    ### BEGIN SOLUTION role="scaffold"
    tensor, = self.inputs

    if isinstance(tensor, Tensor) and tensor.requires_grad:
        # σ'(x) = σ(x) * (1 - σ(x)), using the output apply() saved on this node
        sigmoid_grad = self.output.data * (1 - self.output.data)
        return grad_output * sigmoid_grad,
    return None,
    ### END SOLUTION

# %% [markdown]
r"""
### TanhFunction.backward: Gradient Rules for Tanh

Tanh is sigmoid's zero-centered cousin, and its gradient is also expressible from
the output alone.

**Mathematical Principle:**
```
If z = tanh(a), then ∂z/∂a = 1 - z²
```

**Compared with sigmoid:**
```
tanh max gradient: 1.0   (at z = 0)
sigmoid max gradient: 0.25
```

Tanh saturates too, but its gradient peaks four times higher, so it vanishes more
slowly through depth. That is the whole reason tanh outlasted sigmoid inside RNNs
long after ReLU had taken over feed-forward networks.
"""

# %% nbgrader={"grade": false, "grade_id": "tanh-backward", "solution": true}
#| exporti
@method_of(TanhFunction)
def backward(self, grad_output):
    """
    Gradient computation for tanh activation.

    Tanh: tanh(x) = (eˣ - e⁻ˣ) / (eˣ + e⁻ˣ)
    Derivative: tanh'(x) = 1 - tanh(x)²

    Compute gradient for tanh.

    TODO: Implement gradient computation for tanh activation.

    APPROACH:
    1. Extract input tensor from self.inputs
    2. If tensor requires gradients:
       - Use saved output: tanh(x) = self.output.data
       - Compute tanh derivative: tanh'(x) = 1 - tanh(x)²
       - Multiply by grad_output: grad_output * tanh_grad
       - Return as tuple: (result,)
    3. Else return (None,)

    EXAMPLE:
    >>> X = Tensor([0.0], requires_grad=True)
    >>> Y = Tanh()(X)  # Y = 0.0
    >>> # During backward: grad_output = 1
    >>> # tanh'(0) = 1 - 0² = 1
    >>> # grad_X = 1 * 1 = 1

    HINTS:
    - Tanh derivative: tanh'(x) = 1 - tanh(x)²
    - Output is saved as self.output by apply(), which this module completes further down
    - This avoids recomputing tanh during backward pass
    """
    ### BEGIN SOLUTION role="scaffold"
    tensor, = self.inputs

    if isinstance(tensor, Tensor) and tensor.requires_grad:
        # tanh'(x) = 1 - tanh(x)², using the output apply() saved on this node
        tanh_grad = 1 - self.output.data ** 2
        return grad_output * tanh_grad,
    return None,
    ### END SOLUTION

# %% [markdown]
r"""
### SoftmaxFunction.backward: Gradient Rules for a Coupled Output

Softmax is the first backward here where outputs are not independent. Raising one
logit lowers every other probability, because they must still sum to one. The
gradient has to account for that coupling.

**Mathematical Principle:**
```
If z = softmax(a), the Jacobian is
    ∂z_i/∂a_j = z_i · (δ_ij - z_j)
which contracts with an incoming gradient g to
    grad_a = z · (g - Σ_k g_k · z_k)
```

**Why the subtraction term exists:**
```
Σ_k g_k · z_k  is the probability-weighted average of the incoming gradient.
Subtracting it removes the component that would push all logits the same way --
which softmax ignores anyway, since adding a constant to every logit changes
nothing.
```

Computing the full n×n Jacobian would cost O(n²) per sample. The contracted form
above is O(n). For a 50,000-token vocabulary that is the difference between
feasible and not.
"""

# %% nbgrader={"grade": false, "grade_id": "softmax-backward", "solution": true}
#| exporti
@method_of(SoftmaxFunction)
def backward(self, grad_output):
    """
    Gradient computation for softmax activation.

    Softmax: softmax(x)[i] = exp(x[i]) / sum(exp(x))
    Derivative: ∂softmax/∂x[i] = softmax[i] * (δ[i,j] - softmax[j])

    For gradient computation:
    grad_x[i] = softmax[i] * (grad_y[i] - sum(grad_y * softmax))

    **Key Insight:** The gradient depends on all elements of softmax due to
    the normalization, not just the element being differentiated.

    Compute gradient for softmax.

    Mathematical formula:
    ∂L/∂x[i] = softmax[i] * (∂L/∂y[i] - sum_j(∂L/∂y[j] * softmax[j]))

    This can be vectorized as:
    grad_x = softmax * (grad_y - sum(grad_y * softmax, keepdims=True))

    TODO: Implement gradient computation for softmax activation.

    APPROACH:
    1. Extract input tensor from self.inputs
    2. If tensor requires gradients:
       - Compute sum term: np.sum(grad_output * self.output.data, axis=self.dim, keepdims=True)
       - Compute gradient: self.output.data * (grad_output - sum_term)
       - Return as tuple: (grad_x,)
    3. Else return (None,)

    EXAMPLE:
    >>> X = Tensor([[1.0, 2.0, 3.0]], requires_grad=True)
    >>> Y = Softmax()(X)  # [[0.09, 0.24, 0.67]] approximately
    >>> # During backward: grad_output = [[1, 0, 0]]
    >>> # sum_term = sum([1*0.09, 0*0.24, 0*0.67]) = 0.09
    >>> # grad_X[i] = softmax[i] * (grad_output[i] - sum_term)

    HINTS:
    - Softmax gradient depends on all elements due to normalization
    - Use keepdims=True in np.sum to maintain dimensions for broadcasting
    - Vectorized formula: softmax * (grad_output - sum(grad_output * softmax))
    """
    ### BEGIN SOLUTION role="scaffold"
    tensor, = self.inputs

    if isinstance(tensor, Tensor) and tensor.requires_grad:
        softmax = self.output.data
        # Compute sum(grad_output * softmax) along the softmax dimension
        sum_term = np.sum(grad_output * softmax, axis=self.dim, keepdims=True)

        # Softmax gradient: softmax * (grad_output - sum_term)
        grad_x = softmax * (grad_output - sum_term)

        return (grad_x,)
    return (None,)
    ### END SOLUTION

# %% [markdown]
r"""
### GELUFunction.backward: Gradient Rules for the Transformer Activation

GELU is the canonical activation inside modern transformer feed-forward blocks (built in Module 13). Unlike ReLU, GELU is smooth everywhere with continuous, non-zero derivatives across negative values.

**Mathematical Formulation (Sigmoid Approximation):**
$$\begin{aligned}
z &= a \cdot s, \quad \text{where } s = \sigma(1.702 a) \\
\frac{\partial z}{\partial a} &= \underbrace{s}_{\text{pass-through value}} + \underbrace{a \cdot 1.702 \cdot s(1 - s)}_{\text{gate movement rate}}
\end{aligned}$$

- **ReLU**: Evaluates $z = \max(0, a)$ with backward derivative $\bar{a} = \bar{z} \cdot \mathbb{I}(a > 0)$. Fast branchless comparison executed in a single memory streaming pass.
- **GELU**: Evaluates $z = a \cdot \sigma(1.702 a)$ with backward derivative $\bar{a} = \bar{z} [s + 1.702 a s(1 - s)]$. Higher arithmetic intensity requiring 1 exponential, 4 multiplications, and 1 addition per element, which Module 17 will revisit as a kernel-fusion candidate.
"""

# %% nbgrader={"grade": false, "grade_id": "gelu-backward", "solution": true}
#| exporti
@method_of(GELUFunction)
def backward(self, grad_output):
    """
    Gradient computation for GELU activation.

    GELU: f(x) = x * Φ(x) where Φ is the CDF of the standard normal.
    Module 02 implements the sigmoid form gelu(x) ≈ x * σ(1.702x), so this
    backward differentiates that same expression.

    **Key Insight:** GELU is smooth, so negative inputs still receive a small
    gradient, unlike ReLU's hard zero.

    TODO: Implement gradient computation for GELU activation.

    APPROACH:
    1. Extract input tensor from self.inputs
    2. If tensor requires gradients:
       - Compute s = σ(1.702 * x) with Module 02's stable sigmoid
       - Product rule: gelu_grad = s + x * (s * (1 - s)) * 1.702
       - At negative/positive infinity use the limiting derivatives 0/1
       - Multiply by grad_output
    3. Else return (None,)

    HINTS:
    - SigmoidFunction().forward(1.702 * x) gives a stable σ without rewriting it
    - The two terms are "what passes" and "how the gate moves"; both carry gradient
    """
    ### BEGIN SOLUTION role="scaffold"
    tensor, = self.inputs

    if isinstance(tensor, Tensor) and tensor.requires_grad:
        x = tensor.data
        # forward: gelu(x) = x * sig(1.702x)   (Module 02)
        # d/dx [x * sig(1.702x)] = sig(1.702x) + x * 1.702 * sig(1.702x) * (1 - sig(1.702x))
        # Large finite inputs may overflow the gate, which correctly saturates.
        with np.errstate(over='ignore'):
            sig = SigmoidFunction().forward(1.702 * x)
        # At infinity the correction tends to zero; avoid evaluating inf * 0.
        finite_x = np.where(np.isinf(x), 0.0, x)
        gelu_grad = sig + finite_x * (sig * (1.0 - sig)) * 1.702

        return (grad_output * gelu_grad,)
    return (None,)
    ### END SOLUTION

# %% [markdown]
r"""
### 🧪 Unit Test: Activation Backward Passes

Five activations, five derivatives, and no way to eyeball whether any of them is
right. So this test does not hardcode the five formulas. It perturbs each input
slightly, measures how the output actually moves, and checks the backward pass
against that measurement. A derivative that is subtly wrong, a sign flipped or a
term dropped, shows up as a mismatch no matter which activation it belongs to.

**What we're testing**: Every activation backward, against central differences
taken through its own forward
**Why it matters**: A wrong activation gradient does not crash. The network
trains, slowly and to a worse place, and the cause is invisible in the loss curve
**Expected**: Analytic and numeric gradients agree to within 1e-3
"""


# %% nbgrader={"grade": true, "grade_id": "test-activation-backward", "locked": true, "points": 10}
def test_unit_activation_backward():
    """🧪 Test activation backward passes against finite differences."""
    print("🧪 Unit Test: Activation Backward Passes...")

    def numeric_check(cls, x_np, upstream, name):
        """Compare cls.backward against central differences through cls.forward."""
        t = Tensor(x_np.copy())
        t.requires_grad = True
        node = cls(t)
        # apply() records the forward result on the node; some backwards read it.
        node.output = Tensor(node.forward(x_np.copy()))
        analytic, = node.backward(upstream)

        eps = 1e-3
        numeric = np.zeros_like(x_np, dtype=np.float64)
        flat = x_np.astype(np.float64).ravel()
        for i in range(flat.size):
            hi, lo = flat.copy(), flat.copy()
            hi[i] += eps
            lo[i] -= eps
            f_hi = cls(Tensor(hi.reshape(x_np.shape))).forward(hi.reshape(x_np.shape))
            f_lo = cls(Tensor(lo.reshape(x_np.shape))).forward(lo.reshape(x_np.shape))
            numeric.ravel()[i] = np.sum(upstream * (f_hi - f_lo)) / (2 * eps)

        assert np.allclose(analytic, numeric, atol=1e-3), (
            f"{name}.backward disagrees with finite differences.\n"
            f"  analytic: {np.asarray(analytic).ravel()}\n"
            f"  numeric:  {numeric.ravel()}"
        )
        print(f"✅ {name} gradient matches finite differences")

    # Values chosen to sit on both sides of zero, so a sign error cannot hide.
    x = np.array([-1.5, -0.25, 0.75, 2.0], dtype=np.float32)
    ones = np.ones_like(x)

    numeric_check(ReLUFunction, x, ones, "ReLU")
    numeric_check(SigmoidFunction, x, ones, "Sigmoid")
    numeric_check(TanhFunction, x, ones, "Tanh")
    numeric_check(GELUFunction, x, ones, "GELU")

    # Softmax needs a non-uniform upstream gradient. It is shift-invariant, so a
    # uniform upstream produces an all-zero gradient and would pass against a
    # backward that returns zeros unconditionally.
    upstream = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    numeric_check(SoftmaxFunction, x, upstream, "Softmax")

    # An upstream gradient of ones cannot show whether ReLU used it, and ReLU
    # has no derivative at x = 0, so pin both by hand.
    t = Tensor([-1.0, 0.0, 2.0], requires_grad=True)
    grad_t, = ReLUFunction(t).backward(np.array([5.0, 5.0, 5.0]))
    assert np.allclose(grad_t, [0.0, 0.0, 5.0]), \
        f"ReLU.backward should multiply grad_output by the mask, with mask 0 at x = 0: expected [0, 0, 5], got {grad_t}"

    print("✅ Activation backward passes work correctly!")

if __name__ == "__main__":
    test_unit_activation_backward()


# %% [markdown]
r"""
### MSEFunction.backward: Gradient Rules for Mean Squared Error

Loss functions are where the backward pass begins. MSE has the gentlest gradient
of the losses in this module, and the most obvious.

**Mathematical Principle:**
```
If L = (1/n)·Σ(pred - target)², then ∂L/∂pred = (2/n)·(pred - target)
```

**Why the gradient is just the scaled error:**
```
prediction too high  -> (pred - target) > 0 -> gradient positive -> step down
prediction too low   -> (pred - target) < 0 -> gradient negative -> step up
prediction exact     -> gradient 0          -> no update
```

**The systems consequence**: the gradient is proportional to the error, so a
single wildly wrong prediction produces a wildly large gradient. That is why MSE
is sensitive to outliers, and why the training loop in Module 08 will need gradient
clipping.
"""

# %% nbgrader={"grade": false, "grade_id": "mse-backward", "solution": true}
#| exporti
@method_of(MSEFunction)
def backward(self, grad_output):
    """
    Gradient computation for Mean Squared Error Loss.

    MSE: L = mean((predictions - targets)²)
    Derivative: ∂L/∂predictions = 2 * (predictions - targets) / N

    Compute gradient for MSE loss.

    TODO: Implement gradient computation for Mean Squared Error loss.

    APPROACH:
    1. Extract predictions tensor from self.inputs
    2. Compute the prediction gradient: 2 * (predictions - targets) / N,
       multiplied by grad_output
    3. The loss is symmetric in its two inputs, so the target gradient is
       the negation of the prediction gradient
    4. Return a gradient only for an input that requires one, None otherwise

    EXAMPLE:
    >>> predictions = Tensor([2.0, 3.0], requires_grad=True)
    >>> targets = Tensor([1.0, 2.0])
    >>> loss = MSELoss()(predictions, targets)  # (1² + 1²)/2 = 1.0
    >>> # During backward: grad_output = 1
    >>> # grad = 2 * ([2, 3] - [1, 2]) / 2 = [1, 1]

    HINTS:
    - MSE derivative: ∂MSE/∂pred = 2 * (pred - target) / N
    - N = np.size(targets.data) (total number of elements)
    - Multiply by grad_output for chain rule
    - Targets usually do not require gradients, but when they do (e.g.
      matching one network's output to another's), ∂L/∂target = -∂L/∂pred
    """
    ### BEGIN SOLUTION
    predictions, targets = self.inputs

    # Gradient: 2 * (predictions - targets) / N
    num_samples = np.size(targets.data)
    grad = 2.0 * (predictions.data - targets.data) / num_samples * grad_output

    grad_pred = grad if isinstance(predictions, Tensor) and predictions.requires_grad else None
    grad_target = -grad if isinstance(targets, Tensor) and targets.requires_grad else None
    return grad_pred, grad_target
    ### END SOLUTION

# %% [markdown]
r"""
### BinaryCrossEntropyFunction.backward: Gradient Rules for Binary Cross-Entropy

Binary cross-entropy is the loss for yes/no predictions. Its gradient looks
alarming written out, then collapses into something remarkably clean.

**Mathematical Principle:**
```
If L = -[y·log(p) + (1-y)·log(1-p)], then
    ∂L/∂p = (p - y) / (p·(1 - p))
```

**And when p came from a sigmoid, the pieces cancel:**
```
∂L/∂logit = ∂L/∂p · ∂p/∂logit
          = (p - y)/(p(1-p))  ·  p(1-p)
          = p - y
```

The same clean form as MSE, arrived at by a very different route. This
cancellation is why sigmoid and BCE are always paired.

**The systems consequence**: the un-cancelled form divides by p·(1-p), which goes
to zero as the model becomes confident. A confident wrong prediction produces a
gradient that overflows. Real frameworks fuse sigmoid and BCE into one operation
so the cancellation happens before any division does.

**Clipping has a price**: the forward pass clips p into [1e-7, 1 - 1e-7] before
taking logarithms, so any prediction outside that interval sits on a flat piece
of the loss and receives exactly zero gradient, however wrong it is.
"""

# %% nbgrader={"grade": false, "grade_id": "bce-backward", "solution": true}
#| exporti
@method_of(BinaryCrossEntropyFunction)
def backward(self, grad_output):
    """
    Gradient computation for Binary Cross-Entropy Loss.

    BCE: L = -[y*log(p) + (1-y)*log(1-p)]
    Derivative: ∂L/∂p = (p - y) / (p*(1-p)*N)

    Compute gradient for BCE loss.

    TODO: Implement gradient computation for Binary Cross-Entropy loss.

    APPROACH:
    1. Extract predictions tensor from self.inputs
    2. If predictions requires gradients:
       - Clip predictions: p = np.clip(predictions.data, eps, 1-eps)
       - Get targets: y = targets.data
       - Apply BCE derivative: (p - y) / (p * (1-p) * N)
       - Zero it outside the clipping interval, where forward is constant
       - Multiply by grad_output
    3. If targets require gradients (soft labels produced by another model):
       - L is linear in y, so ∂L/∂y = -(log(p) - log(1-p)) / N, times grad_output
    4. Return (prediction gradient, target gradient), None for any input
       that does not require a gradient

    EXAMPLE:
    >>> predictions = Tensor([0.7, 0.3], requires_grad=True)
    >>> targets = Tensor([1.0, 0.0])
    >>> loss = BinaryCrossEntropyLoss()(predictions, targets)
    >>> # During backward: grad = (p - y) / (p * (1-p) * N)

    HINTS:
    - BCE derivative: ∂BCE/∂p = (p - y) / (p * (1-p)) per sample
    - Clip predictions to avoid log(0) instability; outer regions have zero gradient
    - At the clipping boundaries, use the one-sided derivative from the interior
    - Divide by N for mean loss
    - The target gradient uses the same clipped p the forward pass used
    """
    ### BEGIN SOLUTION role="scaffold"
    predictions, targets = self.inputs
    eps = EPSILON
    p = np.clip(predictions.data, eps, 1 - eps)
    y = targets.data
    num_samples = np.size(targets.data)

    grad_pred = None
    if isinstance(predictions, Tensor) and predictions.requires_grad:
        # Gradient: (p - y) / (p * (1-p) * N)
        grad = (p - y) / (p * (1 - p) * num_samples)
        # Forward is constant outside the clipping interval. At a boundary,
        # choose the derivative from the interior of that interval.
        unclipped = (predictions.data >= eps) & (predictions.data <= 1 - eps)
        grad_pred = np.where(unclipped, grad, 0.0) * grad_output

    grad_target = None
    if isinstance(targets, Tensor) and targets.requires_grad:
        # L is linear in y: ∂L/∂y = -(log p - log(1-p)) / N
        grad_target = -(np.log(p) - np.log(1 - p)) / num_samples * grad_output

    return grad_pred, grad_target
    ### END SOLUTION

# %% [markdown]
r"""
### Softmax Probabilities, Reused from Module 02

CrossEntropyFunction.backward needs the softmax probabilities of the logits as a
plain array. Module 02 already solved the hard part, subtracting the row maximum
before exponentiating so large logits cannot overflow, and its `SoftmaxFunction`
does its arithmetic on NumPy arrays. So this helper is one line: call that
operation's `forward` on the array rather than deriving the trick a second time.
"""

# %% nbgrader={"grade": false, "grade_id": "stable-softmax-helper", "solution": false}
#| export
def _stable_softmax(logits_data):
    """Softmax over the last axis of a (batch, classes) array, via Module 02's numerically stable operation."""
    return SoftmaxFunction().forward(logits_data)

# %% [markdown]
r"""
### 🧪 Unit Test: Stable Softmax Helper

**What we're testing**: Numerically stable softmax computation
**Why it matters**: Unstable softmax causes NaN/Inf in cross-entropy gradients
**Expected**: Probabilities sum to 1.0, correct values, no overflow on large inputs
"""

# %% nbgrader={"grade": true, "grade_id": "test-stable-softmax-helper", "locked": true, "points": 0}
def test_unit_stable_softmax():
    """🧪 Test stable softmax helper."""
    print("🧪 Unit Test: Stable Softmax Helper...")

    # Basic correctness
    logits = np.array([[1.0, 2.0, 3.0]])
    probs = _stable_softmax(logits)
    assert np.allclose(probs.sum(axis=1), 1.0), f"Softmax should sum to 1, got {probs.sum(axis=1)}"

    # Verify correct values
    expected = np.exp(logits) / np.sum(np.exp(logits), axis=1, keepdims=True)
    assert np.allclose(probs, expected), f"Softmax values wrong: {probs}"

    # Numerical stability: large values that would overflow naive exp()
    large_logits = np.array([[1000.0, 1001.0, 1002.0]])
    probs_large = _stable_softmax(large_logits)
    assert not np.any(np.isnan(probs_large)), "Stable softmax should handle large values"
    assert not np.any(np.isinf(probs_large)), "Stable softmax should not overflow"
    assert np.allclose(probs_large.sum(axis=1), 1.0), "Large softmax should sum to 1"

    # Batch dimension
    batch_logits = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    batch_probs = _stable_softmax(batch_logits)
    assert batch_probs.shape == (3, 2), f"Expected (3, 2), got {batch_probs.shape}"
    assert np.allclose(batch_probs.sum(axis=1), np.ones(3)), "Each row should sum to 1"

    print("✅ Stable softmax helper works correctly!")

if __name__ == "__main__":
    test_unit_stable_softmax()

# %% [markdown]
r"""
### 🧪 Unit Test: Loss Backward Passes

A loss gradient is the first thing the whole backward pass consumes, so an error
here scales every gradient behind it. These two are small enough to differentiate
by hand, which is what this test does: it states the closed form and checks it.

**What we're testing**: MSE and binary cross-entropy backward against their
closed-form gradients
**Why it matters**: A loss gradient off by a constant factor still trains, just
at the wrong learning rate, and a missing 1/N makes that factor the batch size
**Expected**: MSE gives 2(p - t)/N and BCE gives (p - t)/(p(1 - p)N)
"""


# %% nbgrader={"grade": true, "grade_id": "test-loss-backward", "locked": true, "points": 10}
def test_unit_loss_backward():
    """🧪 Test loss backward passes against closed-form gradients."""
    print("🧪 Unit Test: Loss Backward Passes...")

    preds = Tensor([0.5, 0.8, 0.2, 0.9])
    preds.requires_grad = True
    targets = Tensor([1.0, 1.0, 0.0, 0.0])
    n = preds.data.size

    # MSE: d/dp mean((p - t)^2) = 2(p - t)/N
    mse = MSEFunction(preds, targets)
    mse.output = Tensor(np.mean((preds.data - targets.data) ** 2))
    grad_p, grad_t = mse.backward(np.array(1.0))
    expected = 2 * (preds.data - targets.data) / n
    assert np.allclose(grad_p, expected), f"MSE.backward failed: {grad_p} vs {expected}"
    print("✅ MSE gradient is 2(p - t)/N")

    # The factor of two and the division by N are the two things that go missing,
    # and neither shows up as a crash, so pin them separately.
    assert not np.allclose(grad_p, (preds.data - targets.data) / n), \
        "MSE.backward is missing its factor of 2"
    assert not np.allclose(grad_p, 2 * (preds.data - targets.data)), \
        "MSE.backward is missing its division by N"

    # An upstream gradient of 1 cannot show whether MSE used it, and a 1D input
    # cannot show whether N counts every element or only the rows.
    preds_2d = Tensor([[0.5, 0.8], [0.2, 0.9]], requires_grad=True)
    targets_2d = Tensor([[1.0, 1.0], [0.0, 0.0]], requires_grad=True)
    grad_p, grad_t = MSEFunction(preds_2d, targets_2d).backward(np.array(3.0))
    expected = 3 * 2 * (preds_2d.data - targets_2d.data) / 4
    assert np.allclose(grad_p, expected), \
        f"MSE.backward should multiply by grad_output (3) and divide by all 4 elements: expected {expected}, got {grad_p}"
    assert grad_t is not None and np.allclose(grad_t, -expected), \
        f"The target gradient should be the negated prediction gradient: expected {-expected}, got {grad_t}"

    # BCE: d/dp mean(-[t log p + (1-t) log(1-p)]) = (p - t) / (p(1-p)N)
    bce = BinaryCrossEntropyFunction(preds, targets)
    p_c = np.clip(preds.data, 1e-7, 1 - 1e-7)
    bce.output = Tensor(np.mean(-(targets.data * np.log(p_c)
                                  + (1 - targets.data) * np.log(1 - p_c))))
    grad_p, grad_t = bce.backward(np.array(1.0))
    expected = (p_c - targets.data) / (p_c * (1 - p_c) * n)
    assert np.allclose(grad_p, expected, atol=1e-5), \
        f"BCE.backward failed: {grad_p} vs {expected}"
    print("✅ BCE gradient is (p - t)/(p(1 - p)N)")

    print("✅ Loss backward passes work correctly!")

if __name__ == "__main__":
    test_unit_loss_backward()


# %% [markdown]
r"""
### One-Hot Encoding

Converts integer ground-truth target indices into one-hot binary indicator vectors. This transformation is required to compute the vector-Jacobian product for categorical cross-entropy loss:

$$\nabla_{\mathbf{z}} \mathcal{L}_{\text{CE}} = \frac{1}{B} (\mathbf{p} - \mathbf{y}_{\text{one\_hot}})$$

$$\mathbf{t} = \begin{bmatrix} 0 \\ 2 \\ 1 \end{bmatrix} \quad \xrightarrow{\text{one-hot}} \quad Y = \begin{bmatrix} 1 & 0 & 0 \\ 0 & 0 & 1 \\ 0 & 1 & 0 \end{bmatrix} \begin{matrix} \leftarrow \text{sample 0 (label 0)} \\ \leftarrow \text{sample 1 (label 2)} \\ \leftarrow \text{sample 2 (label 1)} \end{matrix}$$
"""

# %% nbgrader={"grade": false, "grade_id": "one-hot-helper", "solution": true}
#| export
def _one_hot_encode(targets, batch_size, num_classes):
    """
    Convert class indices to one-hot vectors.

    Args:
        targets: numpy array of integer class indices, shape (batch_size,)
        batch_size: number of samples
        num_classes: number of classes

    Returns:
        numpy array of one-hot vectors, shape (batch_size, num_classes)

    TODO: Implement one-hot encoding of target class indices.

    APPROACH:
    1. Create zeros array: np.zeros((batch_size, num_classes), dtype=np.float32)
    2. Set target positions to 1.0: result[np.arange(batch_size), targets] = 1.0
    3. Return the one-hot array

    EXAMPLE:
    >>> targets = np.array([0, 2, 1])
    >>> one_hot = _one_hot_encode(targets, batch_size=3, num_classes=3)
    >>> # one_hot = [[1, 0, 0], [0, 0, 1], [0, 1, 0]]

    HINT: Use advanced indexing with np.arange for the row indices.
    """
    ### BEGIN SOLUTION role="scaffold"
    one_hot = np.zeros((batch_size, num_classes), dtype=np.float32)
    one_hot[np.arange(batch_size), targets] = 1.0
    return one_hot
    ### END SOLUTION

# %% [markdown]
r"""
### 🧪 Unit Test: One-Hot Encoding Helper

**What we're testing**: Conversion from class indices to one-hot vectors
**Why it matters**: Incorrect one-hot encoding produces wrong cross-entropy gradients
**Expected**: Each row has exactly one 1.0, at the correct class position
"""

# %% nbgrader={"grade": true, "grade_id": "test-one-hot-helper", "locked": true, "points": 0}
def test_unit_one_hot_encode():
    """🧪 Test one-hot encoding helper."""
    print("🧪 Unit Test: One-Hot Encoding Helper...")

    # Basic test
    targets = np.array([0, 2, 1])
    result = _one_hot_encode(targets, batch_size=3, num_classes=3)
    expected = np.array([[1, 0, 0], [0, 0, 1], [0, 1, 0]], dtype=np.float32)
    assert np.allclose(result, expected), f"One-hot encoding wrong: {result}"

    # Single sample
    result_single = _one_hot_encode(np.array([1]), batch_size=1, num_classes=4)
    assert result_single.shape == (1, 4), f"Expected (1, 4), got {result_single.shape}"
    assert result_single[0, 1] == 1.0, "Target class should be 1.0"
    assert result_single.sum() == 1.0, "Should have exactly one 1.0"

    # Each row sums to 1
    targets_batch = np.array([0, 1, 2, 3, 4])
    result_batch = _one_hot_encode(targets_batch, batch_size=5, num_classes=5)
    assert np.allclose(result_batch.sum(axis=1), np.ones(5)), "Each row should sum to 1"

    print("✅ One-hot encoding helper works correctly!")

if __name__ == "__main__":
    test_unit_one_hot_encode()

# %% [markdown]
r"""
### CrossEntropyFunction.backward: Gradient Rules for Cross-Entropy Loss

The cross-entropy gradient combines three sub-computations:
1. **Stable softmax**: Convert raw logits to probabilities
2. **One-hot encoding**: Convert target indices to indicator vectors
3. **Gradient formula**: `(softmax - one_hot) / batch_size`

```
Logits: [2.0, 1.0, 0.1]     Target: class 0

Step 1 - Softmax:   [0.659, 0.242, 0.099]
Step 2 - One-hot:   [1.000, 0.000, 0.000]
Step 3 - Gradient:  [0.659-1, 0.242-0, 0.099-0] / 1 = [-0.341, 0.242, 0.099]
```

The gradient is simply "how far off each class probability is from the target."
This is one of the most elegant results in machine learning.
"""

# %% nbgrader={"grade": false, "grade_id": "ce-backward", "solution": true}
#| exporti
@method_of(CrossEntropyFunction)
def backward(self, grad_output):
    """
    Gradient computation for Cross-Entropy Loss.

    CrossEntropy: L = -mean(log_softmax(logits)[targets])

    The gradient with respect to logits is remarkably elegant:
    ∂L/∂logits = (softmax(logits) - one_hot(targets)) / N

    This is one of the most beautiful results in machine learning:
    - The gradient is simply the difference between predictions and targets
    - It naturally scales with how wrong we are
    - It's numerically stable when computed via softmax

    Compute gradient for cross-entropy loss.

    Uses helper functions for each sub-computation:
    - _stable_softmax(): Converts logits to probabilities (numerically stable)
    - _one_hot_encode(): Converts target indices to one-hot vectors

    TODO: Implement gradient computation for Cross-Entropy loss.

    APPROACH:
    1. Extract logits tensor from self.inputs
    2. If logits requires gradients:
       - Compute softmax using _stable_softmax(logits.data)
       - Encode targets using _one_hot_encode(targets, batch_size, num_classes)
       - Apply CE derivative: (softmax - one_hot) / batch_size
       - Multiply by grad_output
       - Return (result, None): targets carry no gradient
    3. Else return (None, None)

    EXAMPLE:
    >>> logits = Tensor([[2.0, 1.0, 0.1]], requires_grad=True)
    >>> targets = Tensor([0])  # Correct class is 0
    >>> loss = CrossEntropyLoss()(logits, targets)
    >>> # softmax ≈ [0.66, 0.24, 0.10]
    >>> # one_hot = [1, 0, 0]
    >>> # grad = ([0.66, 0.24, 0.10] - [1, 0, 0]) / 1 = [-0.34, 0.24, 0.10]

    HINTS:
    - CE gradient: (softmax(logits) - one_hot(targets)) / batch_size
    - Use _stable_softmax() for numerically stable softmax
    - Use _one_hot_encode() for target encoding
    """
    ### BEGIN SOLUTION role="scaffold"
    logits, targets = self.inputs

    if isinstance(logits, Tensor) and logits.requires_grad:
        orig_shape = logits.data.shape
        num_classes = orig_shape[-1]
        flat_logits = logits.data.reshape(-1, num_classes)
        flat_targets = targets.data.reshape(-1).astype(int)
        total_samples = flat_logits.shape[0]

        softmax = _stable_softmax(flat_logits)
        one_hot = _one_hot_encode(flat_targets, total_samples, num_classes)

        # Gradient: (softmax - one_hot) / total_samples
        grad = (softmax - one_hot) / total_samples
        if len(orig_shape) != 2:
            grad = grad.reshape(orig_shape)

        return grad * grad_output, None
    return None, None
    ### END SOLUTION

# %% [markdown]
r"""
### LogSoftmax.backward: Gradient Rules for Log-Softmax

`log_softmax` from Module 04 is an operation too, and models that call it directly (rather than through `CrossEntropyLoss`) need its gradient.

**Mathematical Rule:** If y = log_softmax(x) along an axis, then
∂L/∂x = grad_y - softmax(x) * sum(grad_y) along that axis, and softmax(x) = exp(y).
"""

# %% nbgrader={"grade": false, "grade_id": "log-softmax-backward", "solution": true}
#| exporti
@method_of(LogSoftmax)
def backward(self, grad_output):
    """
    Gradient computation for log-softmax.

    TODO: Implement grad_output - exp(output) * sum(grad_output) along self.dim.

    APPROACH:
    1. softmax = np.exp(self.output.data)  (apply() saved the log-softmax output on the node)
    2. total = np.sum(grad_output, axis=self.dim, keepdims=True)
    3. Return (grad_output - softmax * total,)
    """
    ### BEGIN SOLUTION role="scaffold"
    tensor, = self.inputs

    if isinstance(tensor, Tensor) and tensor.requires_grad:
        softmax = np.exp(self.output.data)
        total = np.sum(grad_output, axis=self.dim, keepdims=True)
        return grad_output - softmax * total,
    return None,
    ### END SOLUTION

# %% [markdown]
r"""
### 🧪 Unit Test: Cross-Entropy and Log-Softmax Backward Passes

Both gradients pass through a softmax, and both look plausible when they are
wrong. As with the activations, the test measures how the forward result moves
and holds the backward pass to that measurement.

**What we're testing**: Cross-entropy and log-softmax backward, against central
differences taken through their own forwards
**Why it matters**: Every classifier and language model in this course trains
through one of these two gradients
**Expected**: Analytic and numeric gradients agree, including for a batch of
sequences, where N counts every position
"""

# %% nbgrader={"grade": true, "grade_id": "test-class-loss-backward", "locked": true, "points": 0}
def test_unit_class_loss_backward():
    """🧪 Test cross-entropy and log-softmax backward against finite differences."""
    print("🧪 Unit Test: Cross-Entropy and Log-Softmax Backward Passes...")

    def numeric_gradient(fn, x):
        """Central differences of a scalar function, one element at a time."""
        eps = 1e-4
        grad = np.zeros_like(x)
        for i in np.ndindex(x.shape):
            hi, lo = x.copy(), x.copy()
            hi[i] += eps
            lo[i] -= eps
            grad[i] = (fn(hi) - fn(lo)) / (2 * eps)
        return grad

    x = np.array([[2.0, 1.0, 0.1], [0.3, -1.2, 0.8]])
    # An upstream gradient that differs per element, so using it wrongly shows.
    upstream = np.array([[1.0, -2.0, 0.5], [0.0, 3.0, 1.0]])

    logits = Tensor(x, requires_grad=True)
    node = LogSoftmax(logits, dim=-1)
    node.output = Tensor(node.forward(x))
    analytic, = node.backward(upstream)
    numeric = numeric_gradient(lambda v: np.sum(upstream * node.forward(v)), x)
    assert np.allclose(analytic, numeric, atol=1e-4), \
        f"LogSoftmax.backward: expected {numeric}, got {analytic}"
    print("✅ Log-softmax gradient matches finite differences")

    # Cross-entropy on a plain batch, then on (batch, position, class) logits.
    for shape, target in [((2, 3), [0, 2]), ((1, 2, 3), [[0, 2]])]:
        x_ce = x.reshape(shape)
        logits = Tensor(x_ce, requires_grad=True)
        targets = Tensor(target)
        node = CrossEntropyFunction(logits, targets)
        node.output = Tensor(node.forward(x_ce, targets.data))
        analytic, target_grad = node.backward(np.array(3.0))
        numeric = 3.0 * numeric_gradient(lambda v: node.forward(v, targets.data), x_ce)
        assert np.allclose(analytic, numeric, atol=1e-4), \
            f"CrossEntropy.backward on {shape}: expected {numeric}, got {analytic}"
        assert target_grad is None, "Class labels carry no gradient"
    print("✅ Cross-entropy gradient matches finite differences")

    print("✅ Cross-entropy and log-softmax backward passes work correctly!")

if __name__ == "__main__":
    test_unit_class_loss_backward()

# %% [markdown]
r"""
### Turning Gradient Tracking Off

Recording the graph costs memory, and two situations never use it: making predictions, and updating weights inside an optimizer. The next cell supplies `no_grad`, a context manager that pauses recording, and `is_grad_enabled`, which reports whether recording is on.
"""

# %% nbgrader={"grade": false, "grade_id": "no-grad-context", "solution": false}
#| export
# ===== Global Gradient Tracking Flag =====
# Why this exists: During inference or parameter updates, we don't need to build
# computation graphs. Skipping graph construction saves memory and time.
# This matches PyTorch's torch.no_grad() behavior.
_GRAD_TRACKING_ENABLED = True


def is_grad_enabled():
    """Check if gradient tracking is currently enabled.

    Returns True when operations should build computation graphs,
    False when inside a no_grad() context.
    """
    return _GRAD_TRACKING_ENABLED


class no_grad:
    """Context manager that disables gradient tracking.

    When entering this context, all operations will skip computation graph
    construction, so tensors produced inside will have requires_grad=False
    regardless of their inputs. This is essential for:

    1. **Inference**: No need to track gradients when making predictions
    2. **Parameter updates**: Optimizers modify weights without recording history
    3. **Memory savings**: Skipping graph construction reduces memory usage

    Matches PyTorch's torch.no_grad() API.

    **Example:**
    ```python
    x = Tensor([2.0], requires_grad=True)

    with no_grad():
        y = x * 2  # No graph built, y.requires_grad = False

    z = x * 3  # Graph IS built (outside no_grad)
    z.backward()  # Works normally
    ```

    **Nesting is safe:**
    ```python
    with no_grad():
        with no_grad():  # Inner context
            y = x * 2    # Still no graph
        z = x * 3        # Still no graph (outer context active)
    w = x * 4  # Graph IS built (all contexts exited)
    ```
    """

    def __enter__(self):
        """Save previous state and disable gradient tracking."""
        global _GRAD_TRACKING_ENABLED
        # Save previous state so nested contexts restore correctly
        self._prev_state = _GRAD_TRACKING_ENABLED
        _GRAD_TRACKING_ENABLED = False
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Restore previous gradient tracking state."""
        global _GRAD_TRACKING_ENABLED
        _GRAD_TRACKING_ENABLED = self._prev_state
        return False  # Don't suppress exceptions


# %% [markdown]
r"""
### Walking the Graph in the Right Order

We have every gradient rule. What remains is the traversal: given the output,
visit the graph and hand each tensor its gradient. The obvious approach is
recursion -- compute a tensor's gradient, then immediately recurse into its
parents (the inputs it was computed from). That works, right up until a tensor is used twice.

<div align="center">
  <img src="gradient_fanin_accumulation.svg" alt="Gradient Fan-in Accumulation" width="680px">
</div>

Here `y` feeds the multiply twice, so the true gradient at `y` is the SUM of
what both edges send back. Naive recursion reaches `y` on the first edge and
descends the whole subtree below it, then does the same again for the second
edge. If each descent carries only its own edge's share, the sums come out
right, but the work doubles at every reused node, which is exponential on a
graph with several of them. If a descent carries the total stored in `y.grad` so
far, the first share is sent down twice and the gradient is wrong.

Recursion also cannot free anything as it goes. Standing at a node, it has no
way to know whether another edge will arrive there later, so releasing the node
on the way past would drop exactly the second contribution.

The fix is a **topological order**: an ordering of the graph in which every
consumer of a tensor appears before the tensor itself.

<div align="center">
  <img src="autograd_margin_diamond.svg" alt="Diamond DAG Gradient Accumulation" width="260px">
</div>

| Traversal Phase | Nodes Ordered | Upstream Inflow ($\nabla_{\text{out}} \mathcal{L}$) | Invariant / Status |
| :--- | :--- | :--- | :--- |
| **0. Post-Order DFS** | `[x, y, loss]` | Visits a tensor's inputs before the tensor itself | Builds post-order recursion stack |
| **1. Reversed Order** | `[loss, y, x]` | Seeds traversal with $\nabla_{\text{loss}} \mathcal{L} = 1.0$ | Topological sort: all consumers precede inputs |
| **2. Branch Fan-In** | Node `y` | $\bar{y}_{\text{branch1}} + \bar{y}_{\text{branch2}}$ | **Accumulation complete**: `y.grad += vjp` before descending |
| **3. Leaf Resolution** | Node `x` | $\text{VJP}(y \to x)$ | Visited once after all consumers finalize |

Process tensors in that order and each one is visited exactly once, at the
moment its gradient is complete. Correct, and linear in the size of the graph $\mathcal{O}(|V| + |E|)$ rather than exponential.

This is the piece that makes reverse-mode AD practical, and it is why PyTorch,
JAX, and every other framework sort before they walk. `backward()` below builds
the order with a depth-first post-order traversal, reverses it, then makes a
single pass -- accumulating into each `.grad` and passing each parent its share.

The order buys something beyond correctness. Because every consumer of a tensor
is visited before the tensor itself, each `grad_fn` is read exactly once, so it
could be released the moment the walk passes it. PyTorch frees memory that way,
node by node as the sweep advances. `backward()` below releases the whole tape
in one pass at the end instead, which is easier to read and gives identical
gradients. Either schedule is safe only because of the sort. It is the sort that
turns "might be needed again" into "already done with".
"""

# %% [markdown]
r"""
### Completing apply() and Adding backward()

Module 01 left two slots open. `Function.apply()` runs an operation but forgets it, and `Tensor.backward()` raises. The cell below fills both in:

1. **`apply()` records the graph** - After running `forward()`, the output remembers the operation that produced it (`_grad_fn`) whenever an input has `requires_grad=True`
2. **`backward()` drives traversal** - Implements reverse-mode automatic differentiation over the topologically sorted tape
3. **Transparent operator dispatch** - Tensor's operators were already routed through `apply()` in Module 01, so all arithmetic syntax (`+`, `*`, `@`) builds autograd tapes automatically

| Milestone | Execution Step | State Transition | Autograd Tape Status |
| :--- | :--- | :--- | :--- |
| **Module 01** | `x + y` | `Add.apply(x, y) → Tensor` | Stateless arithmetic; no node retained |
| **Module 06** | `x + y` | `Add.apply(x, y) → Tensor(grad_fn=AddBackward)` | Graph recorded; backward pass enabled |

This mirrors the shape of PyTorch's `torch.autograd.Function`, with two
deliberate simplifications. PyTorch separates the graph node from the operation
and threads saved state through a context object (`forward(ctx, ...)` and
`backward(ctx, ...)` are static, and inputs are stashed with
`ctx.save_for_backward`), while TinyTorch keeps one instance per call and stores
its inputs and output on `self`. PyTorch also populates `.grad` on leaves only,
where `backward()` here fills it in on every tensor it visits, which costs a
little memory and makes the whole graph inspectable while you are learning it.
"""

# %% nbgrader={"grade": false, "grade_id": "apply-and-backward", "solution": false}
#| exporti
@method_of(Function)
def __repr__(self):
    """The name PyTorch shows for a grad_fn, e.g. <AddBackward> or <Conv2dBackward>."""
    name = type(self).__name__
    if name.endswith("Function"):
        name = name[: -len("Function")]
    return f"<{name}Backward>"


@method_of(Function)
@classmethod
def apply(cls, *inputs, **params):
    """
    Run the operation and, when a gradient is wanted, remember it on the output.

    This replaces the Module 01 version, which computed the result and forgot
    the operation. Two things are new. The node keeps its output (several
    backward() rules need it), and when any input has requires_grad=True and
    tracking is on, the output records the node in `_grad_fn`. The chain of
    `_grad_fn` links is the computation graph.
    """
    node = cls(*inputs, **params)
    out = Tensor(node.forward(*[t.data for t in inputs]))
    node.output = out
    if _GRAD_TRACKING_ENABLED and any(t.requires_grad for t in inputs):
        out.requires_grad = True
        out._grad_fn = node
    return out


@method_of(Tensor)
def backward(self, gradient=None, retain_graph=False):
    """
    Compute gradients via backpropagation.

    This is the key method that makes training possible!
    It implements reverse-mode automatic differentiation.

    **Algorithm:**
    1. Build a topological order of the graph, so every tensor is visited
       only after all of the operations that consumed it
    2. Seed the output tensor with the incoming gradient
    3. Walk that order once, accumulating into each tensor's `.grad` and
       handing each parent its share
    4. Release the graph once, at the end (unless retain_graph=True)

    **Why the topological order matters.** A tensor can feed more than one
    operation -- a residual connection, a reused activation, or something as
    small as `loss = y * y`. Its true gradient is the SUM of what every
    consumer sends back, so it must not propagate until all of them have
    contributed. Walking the graph in topological order guarantees exactly
    that, and visits every tensor exactly once.

    **Args:**
        gradient: External gradient to seed backpropagation. If None, assumes
            scalar output and uses ones_like as the seed.
        retain_graph: If False (default), releases the computation graph after
            backward to free memory. Set True if you need to call backward()
            multiple times on the same graph. Otherwise, recompute the forward
            pass before using an intermediate again. Retaining this graph does
            not provide higher-order derivatives; backward uses NumPy arrays.

    **Example:**
    ```python
    x = Tensor([2.0], requires_grad=True)
    y = x * 3
    y.backward()   # Computes gradients for x, then releases the graph
    print(x.grad)  # [3.0]

    # A reused tensor accumulates from every consumer:
    h = x * 2
    (h * h).backward()   # dL/dx = 2*(2x)*2 = 8*x
    ```
    """

    # Only compute gradients if required
    if not self.requires_grad:
        return

    # Initialize gradient if not provided (for scalar outputs)
    if gradient is None:
        if self.data.size == 1:
            gradient = np.ones_like(self.data)
        else:
            raise ValueError(
                f"backward() called on non-scalar tensor without gradient argument.\n"
                f"  Tensor shape: {self.shape}\n"
                f"  Issue: For non-scalar outputs, you must provide the gradient from the next layer.\n"
                f"  Fix: Call backward(gradient) with the gradient tensor from the loss function."
            )

    if isinstance(gradient, Tensor):
        gradient = gradient.data
    gradient = np.asarray(gradient)
    if gradient.shape != self.shape:
        raise ValueError(
            f"backward gradient shape {gradient.shape} must match output shape {self.shape}. "
            "Supply one gradient value per output element."
        )

    # ---- Step 1: topological sort -------------------------------------
    # Depth-first from the output, appending each tensor only AFTER its
    # parents. Reversing that post-order gives an order in which every
    # consumer of a tensor appears before the tensor itself.
    topo_order = []
    seen = set()
    # Iterative depth-first post-order (a recursive visit would hit Python's
    # recursion limit on a few thousand chained operations).
    stack = [(self, False)]
    while stack:
        tensor, expanded = stack.pop()
        if expanded:
            topo_order.append(tensor)
            continue
        if id(tensor) in seen:
            continue
        # Check every intermediate before changing any gradients. A released
        # intermediate has no grad_fn, but it is not a new leaf: stopping there
        # would silently lose the gradient to the original inputs.
        if getattr(tensor, "_graph_released", False):
            raise RuntimeError(
                "Trying to backward through a graph that was released. "
                "Recompute the forward pass, or use retain_graph=True on the earlier backward()."
            )
        seen.add(id(tensor))
        stack.append((tensor, True))
        fn = tensor._grad_fn
        if fn is not None:
            for parent in fn.inputs:
                if isinstance(parent, Tensor) and parent.requires_grad:
                    stack.append((parent, False))
    topo_order.reverse()

    # ---- Step 2: seed the output --------------------------------------
    # pending[id(tensor)] holds the gradient accumulated from the consumers
    # visited so far. Keying by id() makes the identity lookup explicit. Tensor
    # hashes by identity today, so the tensor itself would work as a key, but an
    # elementwise __eq__ (which frameworks do add) would quietly break that.
    pending = {id(self): gradient}

    # ---- Step 3: one pass, in topological order ------------------------
    for tensor in topo_order:
        grad = pending.get(id(tensor))
        if grad is None:
            continue

        if not tensor.requires_grad:
            continue

        # Accumulate into this tensor's .grad
        if tensor.grad is None:
            tensor.grad = np.zeros_like(tensor.data)
        grad = _reduce_broadcast_grad(grad, tensor.grad.shape)
        if np.shape(grad) != tensor.grad.shape:
            raise ValueError(f"gradient of shape {np.shape(grad)} does not match tensor of shape {tensor.grad.shape}")
        tensor.grad += grad

        # Hand each parent its share
        fn = tensor._grad_fn
        if fn is None:
            continue
        parent_grads = fn.backward(grad)
        for parent, parent_grad in zip(fn.inputs, parent_grads):
            if not isinstance(parent, Tensor) or parent_grad is None:
                continue
            if not parent.requires_grad:
                continue
            parent_grad = _reduce_broadcast_grad(parent_grad, parent.data.shape)
            if np.shape(parent_grad) != parent.data.shape:
                raise ValueError(
                    f"{fn!r} returned a gradient of shape {np.shape(parent_grad)} for an input of shape {parent.data.shape}"
                )
            if id(parent) in pending:
                pending[id(parent)] = pending[id(parent)] + parent_grad
            else:
                pending[id(parent)] = parent_grad

    # ---- Step 4: release the graph, once ------------------------------
    # The graph holds references to every intermediate tensor, so without
    # this, memory grows with each training step. One sweep at the end is the
    # simplest place to do it. The topological order also makes per-node
    # release safe, since each grad_fn is read exactly once, and that is how
    # PyTorch frees memory as it walks. Same gradients either way.
    if not retain_graph:
        for tensor in topo_order:
            if tensor._grad_fn is not None:
                tensor._graph_released = True
            tensor._grad_fn = None


@method_of(Tensor)
def zero_grad(self):
    """
    Clear the stored gradient (sets it to None).

    Call this before each backward pass to prevent gradient accumulation
    from previous iterations.
    """
    self.grad = None

# %% [markdown]
r"""
### 🧪 Unit Test: Tensor Autograd Enhancement

This test validates our enhanced Tensor class computes gradients correctly.

**What we're testing**: Gradient computation and chain rule implementation
**Why it matters**: This is the core of automatic differentiation
**Expected**: Correct gradients for various operations and computation graphs
"""

# %% nbgrader={"grade": true, "grade_id": "test-tensor-autograd", "locked": true, "points": 20}
def test_unit_tensor_autograd():
    """🧪 Test Tensor autograd enhancement."""
    print("🧪 Unit Test: Tensor Autograd Enhancement...")

    # Test simple gradient computation
    x = Tensor([2.0], requires_grad=True)
    y = x * 3
    z = y + 1  # z = 3x + 1, so dz/dx = 3

    z.backward()
    assert np.allclose(x.grad, [3.0]), f"Expected [3.0], got {x.grad}"

    # Test matrix multiplication gradients
    a = Tensor([[1.0, 2.0]], requires_grad=True)  # 1x2
    b = Tensor([[3.0], [4.0]], requires_grad=True)  # 2x1
    c = a.matmul(b)  # 1x1, result = [[11.0]]

    c.backward()
    assert np.allclose(a.grad, [[3.0, 4.0]]), f"Expected [[3.0, 4.0]], got {a.grad}"
    assert np.allclose(b.grad, [[1.0], [2.0]]), f"Expected [[1.0], [2.0]], got {b.grad}"

    # Test computation graph with multiple operations
    x = Tensor([1.0, 2.0], requires_grad=True)
    y = x * 2      # y = [2, 4]
    z = y.sum()    # z = 6

    z.backward()
    assert np.allclose(x.grad, [2.0, 2.0]), f"Expected [2.0, 2.0], got {x.grad}"

    # zero_grad() clears the gradient, so the next backward starts fresh
    x.zero_grad()
    assert x.grad is None, "zero_grad() should clear the gradient"

    # no_grad() pauses recording, nests, and restores the previous state
    with no_grad():
        with no_grad():
            pass
        assert not is_grad_enabled(), "Leaving an inner no_grad() should not re-enable tracking"
        assert not (x * 2).requires_grad, "Operations inside no_grad() should not be recorded"
    assert is_grad_enabled() and (x * 2).requires_grad, "Tracking should resume after no_grad()"

    print("✅ Tensor autograd enhancement works correctly!")

if __name__ == "__main__":
    test_unit_tensor_autograd()


# %% [markdown]
r"""
### 🧪 Unit Test: Gradients Through a Reused Tensor

This test validates the topological traversal: a tensor consumed by more than
one operation must accumulate from every consumer before it propagates.

**What we're testing**: Gradients are correct when an intermediate tensor is used twice
**Why it matters**: Residual connections, attention, and any `y * y` hit this path;
a traversal that passes on only the first edge's share loses the rest, which for
`y * y` silently halves the gradient
**Expected**: Analytic gradients, with the default `retain_graph=False`
"""

# %% nbgrader={"grade": true, "grade_id": "test-reused-tensor-gradients", "locked": true, "points": 10}
def test_unit_reused_tensor_gradients():
    """🧪 Test gradient accumulation through a tensor with multiple consumers."""
    print("🧪 Unit Test: Reused Tensor Gradients...")

    # loss = (x @ W)^2  ->  dL/dW = 2(xW)x = 24,  dL/dx = 2(xW)W = 36
    x = Tensor(np.array([[2.0]]), requires_grad=True)
    W = Tensor(np.array([[3.0]]), requires_grad=True)
    y = x.matmul(W)
    (y * y).backward()
    assert np.allclose(W.grad, 24.0), f"Expected dL/dW = 24, got {W.grad}"
    assert np.allclose(x.grad, 36.0), f"Expected dL/dx = 36, got {x.grad}"
    print("   ✅ y = x@W, loss = y*y: both gradients correct")

    # out = z + z  ->  dout/dW = 2x = 4
    x2 = Tensor(np.array([[2.0]]), requires_grad=True)
    W2 = Tensor(np.array([[3.0]]), requires_grad=True)
    z = x2.matmul(W2)
    (z + z).backward()
    assert np.allclose(W2.grad, 4.0), f"Expected dout/dW = 4, got {W2.grad}"
    print("   ✅ z = x@W, out = z+z: gradient accumulates from both edges")

    # A tensor reused at several depths: each level doubles the gradient
    x3 = Tensor(np.array([[1.0]]), requires_grad=True)
    W3 = Tensor(np.array([[1.0]]), requires_grad=True)
    h = x3.matmul(W3)
    for _ in range(8):
        h = h + h
    h.backward()
    assert np.allclose(W3.grad, 2 ** 8), f"Expected 2^8 = 256, got {W3.grad}"
    print("   ✅ eight reuse levels: gradient is 2^8, computed in one pass")

    # Across separate backward calls, retaining the graph is an explicit choice.
    leaf = Tensor([2.0], requires_grad=True)
    shared = leaf * 2
    (shared * 3).sum().backward(retain_graph=True)
    (shared * 4).sum().backward()
    assert np.allclose(leaf.grad, [14.0]), "Both retained branches must reach the leaf"
    try:
        (shared * 5).sum().backward()
    except RuntimeError as error:
        assert "released" in str(error)
    else:
        raise AssertionError("A released intermediate must not silently stop gradient flow")
    assert np.allclose(leaf.grad, [14.0]), "Rejected backward must leave gradients unchanged"

    vector = Tensor([1.0, 2.0], requires_grad=True)
    try:
        vector.backward(np.ones((3, 2)))
    except ValueError as error:
        assert "shape" in str(error)
    else:
        raise AssertionError("The incoming gradient must match the output shape")

    print("✅ Reused-tensor gradients work correctly!")

if __name__ == "__main__":
    test_unit_reused_tensor_gradients()

# %% [markdown]
r"""
### In-Place Operations Break Autograd

**THIS IS THE MOST COMMON SILENT FAILURE IN TINYTORCH!**

#### Critical Rule: Never Modify Tensors In-Place When requires_grad=True

**WRONG ❌ - This Corrupts the Gradient Graph:**
```python
x = Tensor([1.0, 2.0, 3.0], requires_grad=True)
y = (x * x).sum()      # .sum() because backward() starts from a scalar
x.data[0] = 999        # ❌ Mul saved x, and backward will read the new value
y.backward()
x.grad                 # ❌ [1998., 4., 6.] -- the first entry should be 2.
```

**RIGHT ✅ - Leave the Recorded Values Alone:**
```python
x = Tensor([1.0, 2.0, 3.0], requires_grad=True)
y = (x * x).sum()
y.backward()
x.grad                 # ✅ [2., 4., 6.]

# Need different values? Start a new tensor and a new forward pass.
x = Tensor([999.0, 2.0, 3.0], requires_grad=True)
```

Both blocks run as written. The only difference is the assignment to `x.data`
between the forward and backward passes, and it changes the first gradient from
2 to 1998.

#### Why This Breaks Everything

Autograd records operations on the **original tensor values**. When you modify `.data` directly:

1. **Forward pass** records: "y = sum(x * x)" and saves x = [1, 2, 3]
2. **You corrupt**: x.data[0] = 999, so the saved array now reads [999, 2, 3]
3. **Backward pass** computes 2x from the corrupted array: 2 x 999 = 1998, not 2

**The computation graph becomes inconsistent** - forward used [1, 2, 3], backward uses [999, 2, 3].

#### Avoid These Between Forward and Backward

```python
# ❌ FORBIDDEN - Direct index assignment
x.data[0] = value
x.data[:, 0] = values
x.data[mask] = values

# ❌ FORBIDDEN - In-place arithmetic
x.data += other
x.data *= scalar
x.data -= value

# ❌ FORBIDDEN - NumPy in-place operations
np.copyto(x.data, value)
np.add(x.data, other, out=x.data)
x.data.fill(value)

# ✅ CORRECT - Create new tensors
x = x + other              # Creates new tensor
x = Tensor(x.data + other) # Explicit new tensor
x = Tensor([new_values])   # Complete replacement
```

#### Real-World Example: Parameter Update Gone Wrong

```python
# ❌ WRONG - touching a parameter BETWEEN forward and backward
W = Tensor([[0.5], [0.3]], requires_grad=True)
h = x * 2                # x.requires_grad is True: something upstream is learning
y = h.matmul(W)
loss = compute_loss(y, target)
W.data *= 0.9            # ❌ the recorded graph still points at W
loss.backward()          # ❌ the gradient sent back to h (and x) uses the modified W

# ✅ CORRECT - update AFTER backward, once the graph has been released
W = Tensor([[0.5], [0.3]], requires_grad=True)
h = x * 2
y = h.matmul(W)
loss = compute_loss(y, target)
loss.backward()
W.data -= 0.01 * W.grad  # ✅ exactly what Module 07's optimizers will do
```

#### How to Debug In-Place Corruption

If your gradients look wrong or you get mysterious errors:

1. **Search your code** for `.data[` assignments
2. **Search for** in-place operators: `+=`, `-=`, `*=`, `/=` on `.data`
3. **Check custom functions** that modify tensors
4. **Verify** parameter updates run after backward(), never between forward and backward

#### Why PyTorch Has torch.no_grad()

PyTorch switches gradient tracking off wherever a computation must not be recorded:
parameter updates, and evaluation passes that would otherwise save every forward
tensor. TinyTorch has the same switch:

```python
from tinytorch.core.autograd import no_grad
with no_grad():
    logits = model(x)   # forward only: no graph, no saved tensors
```

Module 07's optimizers will not need it: they write `param.data` after `backward()`
has released the graph, so nothing is recording. Reach for `no_grad()` in
evaluation loops, where the saved forward tensors would only cost memory.

**How it works**: `no_grad()` sets a global flag that all tracked operations check.
When the flag is off, operations skip graph construction entirely -- the result tensor
will have `requires_grad=False` regardless of its inputs.

#### Why Not Update Early?

**Question**: "Why not update `.data` between forward and backward and save a pass?"

**Answer**: The recorded graph holds references to the tensors it saw during the
forward pass. Change one of them and backward() differentiates a computation that
never happened. Saving a pass is not worth a wrong gradient.

**Bottom Line**: Between the forward pass and `backward()`, treat every tensor in the graph as **immutable**. After `backward()` has released the graph, updating a parameter's `.data` is safe, and that is what an optimizer does.

---
"""

# %% [markdown]
r"""
## 📊 Systems Analysis: Computation Graph Memory

Let's understand ONE key systems concept: **computation graph memory overhead**.

This single analysis reveals why gradient tracking is expensive and why frameworks make gradient tracking opt-in.
"""

# %%
def analyze_computation_graph_memory():
    """📊 Demonstrate memory overhead of computation graphs."""
    print("📊 Analyzing Computation Graph Memory...")
    print("=" * 60)

    def retained_bytes(output: Tensor) -> tuple[int, int]:
        """Walk the whole tape and total the bytes it keeps alive.

        Each node holds the output it produced plus whatever its backward()
        rule will read, so the tape pins roughly one tensor per operation.
        Looking only at `output._grad_fn` would find the LAST node and nothing
        else, so this follows the same parent links `backward()` follows.
        """
        seen, total, nodes = set(), 0, 0
        stack = [output]
        while stack:
            tensor = stack.pop()
            if id(tensor) in seen:
                continue
            seen.add(id(tensor))
            if tensor._grad_fn is None:
                continue  # A leaf. Its bytes exist with or without autograd.
            nodes += 1
            total += tensor.data.nbytes
            for parent in tensor._grad_fn.inputs:
                if isinstance(parent, Tensor):
                    stack.append(parent)
        return total, nodes

    shape = (500, 500)
    print(f"\nTape retained for one {shape} tensor, by chain length")
    print("-" * 60)
    print(f"{'Ops':>4}  {'Nodes':>6}  {'Base KB':>9}  {'Tape KB':>9}  {'Ratio':>7}")

    for num_ops in [1, 2, 4, 8, 16]:
        x = Tensor(rng.standard_normal(shape), requires_grad=True)
        y = x
        for _ in range(num_ops):
            y = y * 2  # Each operation appends one node to the tape
        tape_bytes, nodes = retained_bytes(y)
        base_memory = x.data.nbytes
        print(f"{num_ops:>4}  {nodes:>6}  {base_memory / 1000:>9.1f}  "
              f"{tape_bytes / 1000:>9.1f}  {tape_bytes / base_memory:>6.1f}x")

    # The same chain inside no_grad() records nothing at all.
    x = Tensor(rng.standard_normal(shape), requires_grad=True)
    with no_grad():
        y = x
        for _ in range(16):
            y = y * 2
    no_grad_bytes, no_grad_nodes = retained_bytes(y)
    print(f"\n   Same 16-op chain inside no_grad(): "
          f"{no_grad_bytes / 1000:.1f} KB retained, {no_grad_nodes} nodes")

    print("\n" + "=" * 60)
    print("📊 KEY INSIGHTS:")
    print("   1. Each operation pins the tensors its backward rule will read")
    print("   2. Memory scales with number of operations, not just parameters")
    print("   3. Deep networks have more graph overhead than shallow ones")
    print("   4. This is why requires_grad is opt-in, not default!")

    print("\n🚀 REAL-WORLD IMPLICATIONS:")
    print("   - Training uses ~2-3x memory of inference")
    print("   - torch.no_grad() context saves memory during evaluation")

    print("\n" + "=" * 60)

if __name__ == "__main__":
    analyze_computation_graph_memory()

# %% [markdown]
r"""
## 🧪 Module Integration Test

Final validation that everything works together correctly.
"""

# %% nbgrader={"grade": true, "grade_id": "module-integration", "locked": true, "points": 25}
def test_module():
    """🧪 Module Test: Complete Integration

    Comprehensive test of entire module functionality.

    This final test runs before module summary to ensure:
    - All unit tests pass
    - Autograd works for complex computation graphs
    - Module is ready for integration with TinyTorch
    """
    print("🧪 RUNNING MODULE INTEGRATION TEST")
    print("=" * 50)

    # Run all unit tests
    print("Running unit tests...")
    test_unit_stable_softmax()
    test_unit_one_hot_encode()
    test_unit_class_loss_backward()
    test_unit_reduce_broadcast_grad()
    test_unit_arithmetic_backward()
    test_unit_shape_reduction_backward()
    test_unit_broadcast_gradients()
    test_unit_activation_backward()
    test_unit_loss_backward()
    test_unit_tensor_autograd()
    test_unit_reused_tensor_gradients()

    print("\nRunning integration scenarios...")

    # Test 1: Multi-layer computation graph
    print("🧪 Integration Test: Multi-layer Neural Network...")

    # Create a 3-layer computation: x -> Linear -> Linear -> Linear -> loss
    x = Tensor([[1.0, 2.0]], requires_grad=True)
    W1 = Tensor([[0.5, 0.3, 0.1], [0.2, 0.4, 0.6]], requires_grad=True)
    b1 = Tensor([[0.1, 0.2, 0.3]], requires_grad=True)

    # First layer
    h1 = x.matmul(W1) + b1
    assert h1.shape == (1, 3)
    assert h1.requires_grad == True

    # Second layer
    W2 = Tensor([[0.1], [0.2], [0.3]], requires_grad=True)
    h2 = h1.matmul(W2)
    assert h2.shape == (1, 1)

    # Compute simple loss (just square the output for testing)
    loss = h2 * h2

    # Backward pass
    loss.backward()

    # Verify all parameters have gradients
    assert x.grad is not None
    assert W1.grad is not None
    assert b1.grad is not None
    assert W2.grad is not None
    assert x.grad.shape == x.shape
    assert W1.grad.shape == W1.shape

    print("✅ Multi-layer neural network gradients work!")

    # Test 2: Gradient accumulation
    print("🧪 Integration Test: Gradient Accumulation...")

    x = Tensor([2.0], requires_grad=True)

    # First computation
    y1 = x * 3
    y1.backward()
    first_grad = x.grad.copy()

    # Second computation (should accumulate)
    y2 = x * 5
    y2.backward()

    assert np.allclose(x.grad, first_grad + 5.0), "Gradients should accumulate"
    print("✅ Gradient accumulation works!")

    # Test 3: Complex mathematical operations
    print("🧪 Integration Test: Complex Operations...")

    a = Tensor([[1.0, 2.0], [3.0, 4.0]], requires_grad=True)
    b = Tensor([[2.0, 1.0], [1.0, 2.0]], requires_grad=True)

    # Complex computation: ((a @ b) + a) * b
    temp1 = a.matmul(b)  # Matrix multiplication
    temp2 = temp1 + a    # Addition
    result = temp2 * b   # Element-wise multiplication
    final = result.sum() # Sum reduction

    final.backward()

    assert a.grad is not None
    assert b.grad is not None
    assert a.grad.shape == a.shape
    assert b.grad.shape == b.shape

    print("✅ Complex mathematical operations work!")

    # Test 4: the reductions and views every model uses
    print("🧪 Integration Test: Reductions and Views...")

    x = Tensor([[1.0, 5.0, 3.0], [4.0, 2.0, 6.0]], requires_grad=True)
    (x.mean() + x.max(axis=1).sum() + x.contiguous().sum()).backward()
    assert np.allclose(x.grad, np.full((2, 3), 1 / 6) + np.array([[0, 1, 0], [0, 0, 1]]) + 1)
    print("✅ Mean, max, and copy gradients work!")

    print("\n" + "=" * 50)
    print("🎉 ALL TESTS PASSED! Module ready for export.")
    print("Run: tito module complete 06")

# %% [markdown]
r"""
## 🤔 ML Systems Reflection Questions

Before we wrap up, reflect on these systems-level questions. Modules 01 through 06 are all you need.

### Question 1: Computational Graph Memory
**Scenario**: A 10-layer neural network processes a single sample. Each layer performs matrix multiplication (matmul) and addition (bias).

**Question**: How much memory does the computation graph use compared to just storing the weights?

**Consider**:
- What tensors must be saved during forward pass for backward pass?
- If weights take 10MB total, estimate graph memory overhead
- When is the graph freed?

---

### Question 2: Gradient Accumulation
**Scenario**: A weight matrix is shared between two computation paths in a network (like a tied-weights architecture), so it appears twice in the graph your `backward()` walks.

**Question**: Your `backward()` accumulates with `grad = grad + new_grad` rather than assigning. Why is `+=` the correct rule for a tensor with two consumers, and what would the walk produce if it assigned instead?

**Consider**:
- What does the chain rule say about a variable appearing in two terms of the same expression?
- Which of the two contributions survives an assignment, and does the answer depend on traversal order?
- Why must the topological order reach a tensor only after every consumer has handed it something?
- The same rule persists across calls to `backward()`. What does that cost you if you never call `zero_grad()`?

---

### Question 3: Backward Pass Cost
**Scenario**: A forward pass through a 3-layer MLP takes 10ms.

**Question**: Is the backward pass faster, slower, or the same speed as the forward pass? Why?

**Consider**:
- Operations in forward pass: matmul, activation, addition
- Operations in backward pass: matmul (for gradients), element-wise multiplication (chain rule)
- Number of matmul operations: forward vs. backward
- Memory access patterns: reading vs. writing gradients

**Hint**: Think about matrix multiplication gradients:
```
Forward:  y = x @ W       (one matmul)
Backward: grad_x = grad_y @ W.T     (one matmul)
          grad_W = x.T @ grad_y     (another matmul)
```

---

### Question 4: Graph Retention
**Scenario**: You're training a language model that processes sequences of varying lengths.

**Question**: When should you call `.zero_grad()`? What happens if you forget?

**Consider**:
- Gradient accumulation behavior (Question 2)
- Memory growth over multiple iterations
- Training correctness: what values do parameters see?

**Example**:
```python
for batch in dataloader:
    # Should zero_grad() go here?
    loss = model(batch)
    loss.backward()
    optimizer.step()
    # Or should zero_grad() go here?
```

---

### Question 5: Production Pattern
**Scenario**: PyTorch and TensorFlow use `requires_grad` flags instead of always tracking gradients for every tensor.

**Question**: Why? What's the performance benefit of making gradient tracking opt-in?

**Consider**:
- Memory: What gets stored when requires_grad=True vs. False?
- Compute: What operations are skipped when requires_grad=False?
- Typical model: What percentage of tensors need gradients?
  - Inputs (data): requires_grad = ?
  - Weights: requires_grad = ?
  - Intermediate activations: requires_grad = ?
  - Targets (labels): requires_grad = ?

**Hint**: In a typical training loop, think about:
- How many tensors are created per forward pass?
- How many of those tensors are actually parameters that need updates?
- What's the memory multiplier for gradient tracking?

---

After answering these questions, consider:
1. **Which surprised you most?** What behavior was counterintuitive?
2. **What trade-offs exist?** Memory vs. compute? Simplicity vs. efficiency?
3. **How does this connect to Module 01?** Why did we include requires_grad, grad, and backward() from the start?
4. **What production patterns emerged?** What choices would you make differently for a research prototype vs. production system?

These questions prepare you for Module 07 (Optimizers), where you'll use these gradients to actually update parameters and train models!
"""

# %% [markdown]
r"""
## ⭐ Aha Moment: Gradients Flow Automatically

**What you built:** An autograd engine that computes gradients through computation graphs.

**Why it matters:** Before autograd, you had to derive and code gradients by hand for every
operation, which was error-prone and tedious. Your engine does this automatically! When you call
`backward()`, gradients flow from the loss back through every operation to every parameter.

This is the magic behind deep learning. PyTorch, TensorFlow, and JAX all have autograd
engines at their core. You just built one yourself!
"""

# %%
def demo_autograd():
    """🎯 See gradients computed automatically."""
    print("🎯 AHA MOMENT: Gradients Flow Automatically")
    print("=" * 45)

    # Simple example: y = x^2, so dy/dx = 2x
    x = Tensor(np.array([3.0]), requires_grad=True)
    y = x * x  # y = x^2

    print(f"x = {x.data[0]}")
    print(f"y = x^2 = {y.data[0]}")

    # Backward pass computes gradient
    y.backward()

    # Show computed vs expected gradient
    expected_grad = 2 * x.data[0]
    print(f"\nExpected: dy/dx = 2x = 2 * {x.data[0]} = {expected_grad}")
    print(f"Computed: {x.grad[0]}")
    print(f"Match: {np.allclose(x.grad[0], expected_grad)}")

    print("\n✨ Gradients computed automatically, with no manual derivatives!")

# %%
if __name__ == "__main__":
    test_module()
    print("\n")
    demo_autograd()

# %% [markdown]
r"""
## 🚀 MODULE SUMMARY: Autograd Engine

Congratulations! You've built the gradient engine that makes neural networks learn!

### Key Accomplishments
- **Enhanced Tensor class** with backward() method (no new wrapper classes!)
- **Built computation graph tracking** for automatic differentiation
- **Completed backward() for every operation** (Add, Mul, Matmul, Sum, ...), writing the MatMul, ReLU, and MSE rules yourself
- **Completed apply()** so every operation records itself in the graph
- **Tested complex multi-layer** computation graphs with gradient propagation

### Systems Insights Discovered
- **Reverse vs forward mode**: One sweep yields all $N$ gradients; forward mode would need $N$ sweeps for the same scalar loss
- **Memory overhead**: The tape pins one saved tensor per operation, so the cost grows with depth rather than sitting at a fixed multiple of the parameters (measured 1x at one op, 16x at sixteen)
- **Gradient accumulation**: Allows processing large batches in smaller chunks, and is why `zero_grad()` is needed between steps
- **Backward pass cost**: For matrix multiplication, up to 2x the forward FLOPs, because each forward matmul needs two in backward, one per input (the first layer needs only one when the input batch has no gradient)
- **Graph release**: `backward()` frees the tape by default; `retain_graph=True` keeps it for a second walk

### Ready for Next Steps
Your autograd implementation enables optimization!
Export with: `tito module complete 06`

**Next**: Module 07 will add optimizers (SGD, Adam) that use these gradients to actually train neural networks!
"""
