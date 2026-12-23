# 👩‍🏫 TinyTorch Instructor Guide

Complete guide for teaching ML Systems Engineering with TinyTorch.

## 🎯 Course Overview

TinyTorch teaches ML systems engineering through building, not just using. Students construct a complete ML framework from tensors to transformers, understanding memory, performance, and scaling at each step.

## 🛠️ Instructor Setup

### **1. Initial Setup**
```bash
# Clone and setup
git clone https://github.com/harvard-edge/cs249r_book.git
cd cs249r_book/tinytorch

# Virtual environment (MANDATORY)
python -m venv .venv
source .venv/bin/activate

# Install with instructor tools
pip install -r requirements.txt

# NBGrader must be on PATH for instructor workflows. The repo declares an
# extra that pulls nbgrader and the notebook tooling together:
python -m pip install -e ".[grading]"

# For course deployments, install it system-wide or in the managed grading
# environment instead.

# Setup grading infrastructure (creates assignments/ and nbgrader_config.py)
tito nbgrader init
```

### **2. Verify Installation**
```bash
tito system health
# Should show all green checkmarks

tito nbgrader
# Should show available NBGrader commands
```

## 📝 Assignment Workflow

### **NBGrader Scope**
NBGrader is instructor/developer tooling. TinyTorch stages notebooks into nbgrader's expected assignment layout; nbgrader itself handles release notebook generation, collection, autograding, feedback, and grade export.

Tito owns TinyTorch-specific staging. It keeps the existing grading policy from source metadata, and it only treats regions delimited by `### BEGIN SOLUTION` / `### END SOLUTION` as removable solution content. Setup, import, demo, and visible-check cells without those markers are kept in the student release and locked when staged.

### **Using NBGrader via Tito**
We provide `tito nbgrader` commands for grading workflows.

### **Release Tiers**

TinyTorch supports three assignment staging tiers via `--tier <tier>`:

| Release Tier | CLI Flag | Student Implementation Scope | Best For |
|:---|:---|:---|:---|
| **Student** *(Default)* | `--tier student` | **54 core regions** (185 secondary helper blocks scaffolded) | Standard 16-week university courses (Harvard CS249r model); see the sample schedule below |
| **Challenge** | `--tier challenge` | Regions marked `role="challenge"` *(currently unannotated: no `role="challenge"` region exists yet, so `tito nbgrader generate --tier challenge` refuses rather than emit the full reference)* | Advanced graduate courses, hackathons, honors tracks |
| **Instructor** | `--tier instructor` | **0 Blocks** (complete reference solutions retained) | Solution keys, grading rubrics, and TA references |

#### The "One-Archetype-Per-Concept" Pedagogical Model
In a standard course, students should build the foundational mechanisms without suffering from repetitive typing fatigue:
- **Core Archetypes (Student builds)**: Matrix multiplication, strided views, autograd backward Vector-Jacobian Products, numerical log-sum-exp stabilization, multi-head projection splitting, causal attention masking, KV cache token indexing, and INT8 quantization scale/zero-point math.
- **Scaffolded Helpers (`role="scaffold"`)**: Secondary methods, repetitive shape checkers, pretty-printers, and auxiliary helpers. Once a student demonstrates mastery of the first representative concept, downstream boilerplate is provided.

### **Hardware Extensions Track (`tinytorch.extensions`)**
To expose students to production accelerator bridging without breaking the pure-NumPy curriculum:
- **`simd_ops.py` / `cpp_simd_gemm.cpp`**: C++ matrix multiply and fused bias + GELU, vectorized for AVX2/NEON and compiled on first use. Multithreaded only when an OpenMP runtime is present (on macOS, `brew install libomp`); `simd_build_info()` reports which build a student got.
- **`cuda_ops.py`**: Matrix multiply on an NVIDIA GPU through CUDA; falls back to NumPy.
- **`triton_gelu.py`**: Triton kernel that fuses bias + GELU on an NVIDIA GPU; needs PyTorch and Triton, falls back to NumPy.
- **`mps_ops.py`**: Matrix multiply on the Apple GPU through PyTorch's MPS backend; needs PyTorch, falls back to NumPy.

Hardware extensions are optional and ungraded, and every one falls back to NumPy, so autograding never depends on them. The book's final chapter walks the code and measures each against NumPy.

### **1. Prepare Assignments**
```bash
# Stage student assignment (default: 54 core regions)
tito nbgrader generate 01_tensor --tier student

# Or stage full challenge assignment
# (the challenge tier has no annotated regions yet and refuses to stage)

# Create student release notebook with solutions removed
tito nbgrader release 01_tensor

# Student version will be in: assignments/release/01_tensor/
```

### **2. Distribute to Students**
```bash
# Option A: GitHub Classroom (recommended)
# 1. Create assignment repository from TinyTorch
# 2. Add the files generated under assignments/release/
# 3. Students clone and work

# Option B: Direct distribution
# Share the release/ directory contents
```

### **3. Collect Submissions**
```bash
# Collect all students
tito nbgrader collect 01_tensor

# Or specific student
tito nbgrader collect 01_tensor --student student_id
```

> **`collect` reads nbgrader's exchange, which `tito nbgrader release` does not
> fill.** `release` maps to nbgrader's `generate_assignment`, which writes the
> student version to `assignments/release/` on your machine. `collect` maps to
> nbgrader's `CollectApp`, which moves files students submitted *into the
> exchange* with `nbgrader submit`. The exchange is a shared directory
> (`/srv/nbgrader/exchange` by default) and is not supported on Windows.
>
> Two workable paths:
>
> - **Exchange.** Set up the exchange directory, hand it out with
>   `nbgrader release_assignment`, have students run `nbgrader submit`, then
>   `tito nbgrader collect` works as written.
> - **Hand distribution** (GitHub Classroom, LMS, a zip). Skip `collect`
>   entirely and place each submission yourself at
>   `assignments/submitted/<student_id>/<assignment_id>/`, then go straight to
>   `tito nbgrader autograde`.

### **4. Auto-Grade**
```bash
# Grade all submissions
tito nbgrader autograde 01_tensor

# Grade specific student
tito nbgrader autograde 01_tensor --student student_id
```

### **5. Manual Review**
```bash
# Use NBGrader's formgrader for manual review
# This launches a web interface for:
# - Reviewing ML Systems question responses
# - Adding feedback comments
# - Adjusting auto-grades
nbgrader formgrader
```

### **6. Generate Feedback**
```bash
# Create feedback files for students
tito nbgrader feedback 01_tensor
```

### **7. Export Grades**
```bash
# Export grades report
tito nbgrader report

# Or specific assignment/module
tito nbgrader report --assignment 01_tensor
```

## 📊 Grading Components

### **Auto-Graded (70%)**
- Code implementation correctness
- Test passing
- Function signatures
- Output validation

### **Manually Graded (30%)**
- ML Systems Reflection Questions, 4 to 6 per module (97 in total across the
  twenty modules, five being the common case, plus 5 bonus questions)
- At 10 points each that is 40 to 60 points of manual marking per module, so
  scale the weight to your own total rather than assuming a fixed 30%
- Focus on understanding, not perfection

### **Grading Rubric for ML Systems Questions**

| Points | Criteria |
|--------|----------|
| 9-10 | Demonstrates deep understanding, references specific code, discusses systems implications |
| 7-8 | Good understanding, some code references, basic systems thinking |
| 5-6 | Surface understanding, generic response, limited systems perspective |
| 3-4 | Attempted but misses key concepts |
| 0-2 | No attempt or completely off-topic |

**What to Look For:**
- References to actual implemented code
- Memory/performance analysis
- Scaling considerations
- Production system comparisons
- Understanding of trade-offs

## 📋 Sample Solutions for Grading Calibration

This section provides sample solutions to help calibrate grading standards. Use these as reference points when evaluating student submissions.

### Module 01: Tensor - Memory Footprint

**Excellent Solution (9-10 points)**:
```python
def memory_footprint(self):
    """Calculate tensor memory in bytes."""
    return self.data.nbytes
```
**Why Excellent**:
- Concise and correct
- Uses NumPy's built-in `nbytes` property
- Clear docstring
- Handles all tensor shapes correctly

**Good Solution (7-8 points)**:
```python
def memory_footprint(self):
    """Calculate memory usage."""
    return np.prod(self.data.shape) * self.data.dtype.itemsize
```
**Why Good**:
- Correct implementation
- Manually calculates (shows understanding)
- Works but less efficient than using `nbytes`
- Minor: docstring could be more specific

**Acceptable Solution (5-6 points)**:
```python
def memory_footprint(self):
    size = 1
    for dim in self.data.shape:
        size *= dim
    return size * 4  # Assumes float32
```
**Why Acceptable**:
- Correct logic but hardcoded dtype size
- Works for float32 but fails for other dtypes
- Shows understanding of memory calculation
- Missing proper dtype handling

### Module 06: Autograd - Backward Pass

**Excellent Solution (9-10 points)**:
```python
def backward(self, gradient=None):
    """Backward pass through computational graph."""
    if gradient is None:
        gradient = np.ones_like(self.data)

    self.grad = gradient if self.grad is None else self.grad + gradient

    if self.grad_fn is not None:
        # Compute gradients for inputs
        input_grads = self.grad_fn.backward(gradient)

        # Propagate to input tensors
        if isinstance(input_grads, tuple):
            for input_tensor, input_grad in zip(self.grad_fn.inputs, input_grads):
                if input_tensor.requires_grad:
                    input_tensor.backward(input_grad)
        else:
            if self.grad_fn.inputs[0].requires_grad:
                self.grad_fn.inputs[0].backward(input_grads)
```
**Why Excellent**:
- Handles both scalar and tensor gradients
- Properly checks `requires_grad` before propagating
- Handles tuple returns from grad_fn
- Clear variable names and structure

**Good Solution (7-8 points)**:
```python
def backward(self, gradient=None):
    if gradient is None:
        gradient = np.ones_like(self.data)
    self.grad = gradient
    if self.grad_fn:
        grads = self.grad_fn.backward(gradient)
        for inp, grad in zip(self.grad_fn.inputs, grads):
            inp.backward(grad)
```
**Why Good**:
- Correct traversal
- Overwrites `self.grad`, so a tensor used twice gets the wrong gradient
- Missing `requires_grad` check (minor issue)
- Assumes grads is always iterable (may fail for single input)
- Works for most cases but less robust

**Acceptable Solution (5-6 points)**:
```python
def backward(self, grad):
    self.grad = grad
    if self.grad_fn:
        self.grad_fn.inputs[0].backward(self.grad_fn.backward(grad))
```
**Why Acceptable**:
- Basic backward pass works
- Only handles single input (fails for multi-input operations)
- Missing None gradient handling
- Shows understanding but incomplete

### Module 09: Convolutions - Spatial Operations

**Excellent Solution (9-10 points)**:
```python
def forward(self, x):
    """Forward pass with explicit loops for clarity."""
    requires_grad = x.requires_grad
    x = x.data
    batch_size, in_channels, height, width = x.shape
    out_height = (height - self.kernel_size + 2 * self.padding) // self.stride + 1
    out_width = (width - self.kernel_size + 2 * self.padding) // self.stride + 1

    output = np.zeros((batch_size, self.out_channels, out_height, out_width))

    # Apply padding
    if self.padding > 0:
        x = np.pad(x, ((0, 0), (0, 0), (self.padding, self.padding),
                      (self.padding, self.padding)), mode='constant')

    # Explicit convolution loops
    for b in range(batch_size):
        for oc in range(self.out_channels):
            for oh in range(out_height):
                for ow in range(out_width):
                    h_start = oh * self.stride
                    w_start = ow * self.stride
                    h_end = h_start + self.kernel_size
                    w_end = w_start + self.kernel_size

                    window = x[b, :, h_start:h_end, w_start:w_end]
                    output[b, oc, oh, ow] = np.sum(window * self.weight[oc]) + self.bias[oc]

    return Tensor(output, requires_grad=requires_grad)
```
**Why Excellent**:
- Clear output shape calculation
- Proper padding handling
- Explicit loops make O(kernel_size²) complexity visible
- Correct gradient tracking setup
- Well-structured and readable

**Good Solution (7-8 points)**:
```python
def forward(self, x):
    B, C, H, W = x.shape
    out_h = (H - self.kernel_size) // self.stride + 1
    out_w = (W - self.kernel_size) // self.stride + 1
    out = np.zeros((B, self.out_channels, out_h, out_w))

    for b in range(B):
        for oc in range(self.out_channels):
            for i in range(out_h):
                for j in range(out_w):
                    h = i * self.stride
                    w = j * self.stride
                    out[b, oc, i, j] = np.sum(
                        x[b, :, h:h+self.kernel_size, w:w+self.kernel_size]
                        * self.weight[oc]
                    ) + self.bias[oc]
    return Tensor(out)
```
**Why Good**:
- Correct implementation
- Missing padding support (works only for padding=0)
- Less clear variable names
- Missing requires_grad propagation

**Acceptable Solution (5-6 points)**:
```python
def forward(self, x):
    out = np.zeros((x.shape[0], self.out_channels, x.shape[2]-2, x.shape[3]-2))
    for b in range(x.shape[0]):
        for c in range(self.out_channels):
            for i in range(out.shape[2]):
                for j in range(out.shape[3]):
                    out[b, c, i, j] = np.sum(x[b, :, i:i+3, j:j+3] * self.weight[c])
    return Tensor(out)
```
**Why Acceptable**:
- Basic convolution works
- Hardcoded kernel_size=3 (not general)
- No stride or padding support
- Shows understanding but incomplete

### Module 12: Attention - Scaled Dot-Product Attention

**Excellent Solution (9-10 points)**:
```python
def forward(self, query, key, value, mask=None):
    """Scaled dot-product attention with numerical stability."""
    # Compute attention scores
    scores = np.matmul(query, np.swapaxes(key, -1, -2)) / np.sqrt(self.d_k)

    # Apply mask if provided
    if mask is not None:
        scores = np.where(mask, scores, -1e9)

    # Softmax with numerical stability
    exp_scores = np.exp(scores - np.max(scores, axis=-1, keepdims=True))
    attention_weights = exp_scores / np.sum(exp_scores, axis=-1, keepdims=True)

    # Apply attention to values
    output = np.matmul(attention_weights, value)

    return output, attention_weights
```
**Why Excellent**:
- Proper scaling factor (1/√d_k)
- Numerical stability with max subtraction
- Mask handling
- Returns both output and attention weights
- Clear and well-documented

**Good Solution (7-8 points)**:
```python
def forward(self, q, k, v):
    scores = np.dot(q, k.T) / np.sqrt(q.shape[-1])
    weights = np.exp(scores) / np.sum(np.exp(scores), axis=-1, keepdims=True)
    return np.dot(weights, v)
```
**Why Good**:
- Correct formula
- `k.T` works only for unbatched 2D input
- Missing numerical stability (may overflow)
- Missing mask support
- Works but less robust

**Acceptable Solution (5-6 points)**:
```python
def forward(self, q, k, v):
    scores = np.dot(q, k.T)
    weights = np.exp(scores) / np.sum(np.exp(scores))
    return np.dot(weights, v)
```
**Why Acceptable**:
- Basic attention mechanism
- Missing scaling factor
- Missing numerical stability
- Incorrect softmax (should be per-row)

### Grading Guidelines Using Sample Solutions

**When Evaluating Student Code**:

1. **Correctness First**: Does it pass all tests?
   - If no: Maximum 6 points (even if well-written)
   - If yes: Proceed to quality evaluation

2. **Code Quality**:
   - **Excellent (9-10)**: Production-ready, handles edge cases, well-documented
   - **Good (7-8)**: Correct and functional, minor improvements possible
   - **Acceptable (5-6)**: Works but incomplete or has issues

3. **Systems Thinking**:
   - **Excellent**: Discusses memory, performance, scaling implications
   - **Good**: Some systems awareness
   - **Acceptable**: Focuses only on correctness

4. **Common Patterns**:
   - Look for: Proper error handling, edge case consideration, documentation
   - Red flags: Hardcoded values, missing checks, unclear variable names

**Remember**: These are calibration examples. Adjust based on your course level and learning objectives. The goal is consistent evaluation, not perfection.

## 📚 Module Teaching Notes

### **Module 01: Tensor**
- **Focus**: Memory layout, data structures
- **Key Concept**: Understanding memory is crucial for ML performance
- **Demo**: Show memory profiling, copying behavior

### **Module 02: Activations**
- **Focus**: Vectorization, numerical stability
- **Key Concept**: Small details matter at scale
- **Demo**: Gradient vanishing/exploding

### **Module 03-05: Layers, Losses & Data**
- **Focus**: Composition, parameter management, data pipelines
- **Key Concept**: Building blocks combine into complex systems
- **Project**: Build layers, define loss functions, load datasets

### **Module 06-08: Autograd, Optimizers & Training**
- **Focus**: Automatic differentiation, gradient descent, end-to-end training
- **Key Concept**: The training loop is where all components come together
- **Project**: Train a real model on TinyDigits (MNIST is an optional extension)

### **Module 09-13: CNNs & Transformers**
- **Focus**: Spatial operations, tokenization, attention, full architectures
- **Key Concept**: O(N²) attention operations become bottlenecks at scale
- **Demo**: Profile attention memory usage, build a working GPT

### **Module 14-19: Optimization & Systems**
- **Focus**: Profiling, quantization, compression, acceleration, memoization, benchmarking
- **Key Concept**: Academic vs production requirements; measure before optimizing
- **Demo**: Model compression, KV caching, performance profiling

### **Module 20: Capstone**
- **Focus**: Benchmark submission and competition
- **Key Concept**: Professional benchmarking with standardized reporting
- **Capstone**: Demonstrate framework capabilities with reproducible results

> **Before you grade on it**: `tito benchmark capstone` is not implemented. It
> says so, exits with an error, and saves nothing. Grade Module 20 on the
> submission the student generates from their own `BenchmarkReport` inside the
> notebook.

## 🎯 Learning Objectives

By course end, students should be able to:

1. **Build** complete ML systems from scratch
2. **Analyze** memory usage and computational complexity
3. **Debug** performance bottlenecks
4. **Optimize** for production deployment
5. **Understand** framework design decisions
6. **Apply** systems thinking to ML problems

## 📈 Tracking Progress

### **Individual Progress**
```bash
# Check one student's grades (requires nbgrader and a gradebook)
tito nbgrader report --student student_id
```

### **Class Overview**
```bash
# Export class-wide progress as CSV
tito nbgrader report --format csv
```

`tito module status` reports the progress of the checkout it runs in and takes no
options, so it cannot select a student or export a file.

### **Identify Struggling Students**
Look for:
- Missing module completions
- Low scores on ML Systems questions
- Incomplete module submissions

## 💡 Teaching Tips

### **1. Emphasize Building Over Theory**
- Have students type the code each module asks for, rather than pasting it
- Run tests immediately after implementation
- Break and fix things intentionally

### **2. Connect to Production Systems**
- Show PyTorch/TensorFlow equivalents
- Discuss real-world bottlenecks
- Share production war stories

### **3. Make Performance Visible**
```python
# Use profilers liberally
from tinytorch.perf.profiling import Profiler

profiler = Profiler()
print(profiler.measure_latency(model, x))

# Show memory usage
print(profiler.measure_memory(model, x.shape))
```

### **4. Encourage Systems Questions**
- "What would break at 1B parameters?"
- "How would you distribute this?"
- "What's the bottleneck here?"

## 🔧 Troubleshooting

### **Common Student Issues**

**Environment Problems**
```bash
# Student fix:
tito system health
tito module reset XX  # Reset specific module if needed
```

**Module Import Errors**
```bash
# Re-export the student's own notebook (never `tito dev export`, which installs the reference solutions)
tito module complete XX
```

**Test Failures**
```bash
# Detailed test output
tito module test MODULE --verbose
```

### **NBGrader Issues**

**Database Locked**
```bash
# Close every program that has the gradebook open, then retry the command.
# If it stays locked, find the process that holds it (macOS and Linux):
lsof assignments/gradebook.db
```

Do not move or replace `gradebook.db` while it is locked. It holds the recorded grades.

**Missing Submissions**
```bash
# Check submission directory
ls assignments/submitted/*/MODULE/
```

## 📊 Sample Schedule (16 Weeks)

| Week | Module | Focus |
|------|--------|-------|
| 1 | 01 Tensor | Data Structures, Memory |
| 2 | 02 Activations | Non-linearity Functions |
| 3 | 03 Layers | Neural Network Components |
| 4 | 04 Losses | Optimization Objectives |
| 5 | 05 DataLoader | Data Pipeline |
| 6 | 06 Autograd | Automatic Differentiation |
| 7 | 07 Optimizers | Training Algorithms |
| 8 | 08 Training | Complete Training Loop |
| 9 | Midterm Project | Build and Train Network |
| 10 | 09 Convolutions | Conv2d, pooling, BatchNorm2d, CNNs |
| 11 | 10 Tokenization | Text Processing |
| 12 | 11 Embeddings | Word Representations |
| 13 | 12 Attention | Attention Mechanisms |
| 14 | 13 Transformers | Transformer Architecture |
| 15 | 14-19 Optimization | Profiling, Quantization, etc. |
| 16 | 20 Capstone | Torch Olympics Competition |

## 🎓 Assessment Strategy

### **Continuous Assessment (70%)**
- Module completion: 3.2% each × 20 = 64%
- Checkpoint achievements: 6%

### **Projects (30%)**
- Midterm: Build and train CNN (15%)
- Final: Extend the `GPT` built in Module 13 (15%)

## 📚 Additional Resources

- [MLSys Book](https://mlsysbook.ai) - Companion textbook
- [Course Discussions](https://github.com/harvard-edge/cs249r_book/discussions)
- [Issue Tracker](https://github.com/harvard-edge/cs249r_book/issues)

---

**Need help? Open an issue or contact the TinyTorch team!**
