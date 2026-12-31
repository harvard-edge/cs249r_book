<div align="center">

# Tiny🔥Torch

### Build Your Own ML Framework From Scratch

[![Version](https://img.shields.io/github/v/tag/harvard-edge/cs249r_book?filter=tinytorch-v*&label=version&color=D4740C&logo=fireship&logoColor=white)](https://github.com/harvard-edge/cs249r_book/releases?q=tinytorch)
[![Status](https://img.shields.io/badge/status-preview-orange?logo=github)](https://github.com/harvard-edge/cs249r_book/discussions/1076)
[![Docs](https://img.shields.io/badge/docs-mlsysbook.ai-blue?logo=readthedocs)](https://mlsysbook.ai/tinytorch)
[![Python](https://img.shields.io/badge/python-3.10+-3776ab?logo=python&logoColor=white)](https://python.org)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Harvard](https://img.shields.io/badge/Harvard-CS249r-A51C30?logo=data:image/svg+xml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAyNCAyNCI+PHBhdGggZmlsbD0id2hpdGUiIGQ9Ik0xMiAyTDIgN2wxMCA1IDEwLTV6TTIgMTdsMTAgNSAxMC01TTIgMTJsMTAgNSAxMC01Ii8+PC9zdmc+)](https://mlsysbook.ai)

**Most ML courses teach you to *use* frameworks. TinyTorch teaches you to *build* them.**

[The Vision](#why-tinytorch) · [20 Modules](#-20-progressive-modules) · [Share Feedback](https://github.com/harvard-edge/cs249r_book/discussions/1076)

</div>

---

<!-- EARLY-RELEASE-CALLOUT:START -->
> [!NOTE]
> **📌 Early release (2026)**
>
> TinyTorch is **live and usable**. It shipped with the **2026** MLSysBook refresh and we expect **steady iteration**: modules, APIs, and course materials will keep improving. Community input drives what we prioritize next.
>
> **Classroom release**: Spring 2027 | **Right now**: [Help shape TinyTorch](#-help-shape-tinytorch)
<!-- EARLY-RELEASE-CALLOUT:END -->

---

## Why TinyTorch?

Everyone wants to be an astronaut 🧑‍🚀. Very few want to be the rocket scientist 🚀.

In machine learning, we see the same pattern. Everyone wants to train models, run inference, deploy AI. Very few want to understand how the frameworks actually work. Even fewer want to build one.

**The world is full of users. We do not have enough builders.**

### The Solution: AI Bricks 🧱

TinyTorch teaches you the **AI bricks**: the stable engineering foundations you can use to build any AI system.

- **Small enough to learn from**: bite-sized code that runs even on a Raspberry Pi
- **Big enough to matter**: showing the real architecture of how frameworks are built

A Harvard University course that transforms you from framework user to systems engineer, giving you the deep understanding needed to optimize, debug, and innovate at the foundation of AI.

---

## What You'll Build

A **complete ML framework** capable of:

🎯 **North Star Achievement**: Train CNNs for image classification
- Real computer vision on standard benchmark datasets
- Built entirely from scratch using only NumPy
- Measured honestly against the cost of pure-NumPy execution: the optional
  CIFAR-10 quick run reaches 37% on ten classes where guessing gets 10%

**Additional Capabilities**:
- GPT-style language models with attention mechanisms
- Modern optimizers (Adam, SGD) with learning rate scheduling
- Performance profiling, optimization, and competitive benchmarking

**No dependencies on PyTorch or TensorFlow - everything is YOUR code!**

---

## 🛠 Help Shape TinyTorch

We're sharing TinyTorch early because we'd rather shape the direction with community input than build in isolation. Before diving into code, we want to hear from you:

**If you're a student:**
→ What hands-on labs or projects would help you learn ML systems?

**If you teach:**
→ What would make TinyTorch easy to bring into a course?

**If you're a practitioner:**
→ What real-world systems tasks should we simulate?

**For everyone:**
→ What natural extensions belong in this "AI bricks" model?

📣 **[Share your thoughts in the discussion →](https://github.com/harvard-edge/cs249r_book/discussions/1076)**

---

## Current Status

<table width="100%" style="width:100%">
  <thead>
    <tr>
      <th align="left" width="33%">Ready</th>
      <th align="left" width="33%">In Progress</th>
      <th align="left" width="34%">Coming Soon</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>✅ All 20 modules implemented</td>
      <td>🔧 Community leaderboard</td>
      <td>📅 Hosted cloud GPU environments</td>
    </tr>
    <tr>
      <td>✅ 2,200+ unit, CLI, integration, & milestone tests</td>
      <td>🔧 Binder / WebAssembly preview</td>
      <td>📅 Video walkthrough lectures</td>
    </tr>
    <tr>
      <td>✅ <code>tito</code> CLI workflow & progress tracking</td>
      <td></td>
      <td></td>
    </tr>
    <tr>
      <td>✅ Historical milestones (1958 Perceptron to 2024 GPU Kernels)</td>
      <td></td>
      <td></td>
    </tr>
    <tr>
      <td>✅ NBGrader classroom autograding (student and instructor tiers; the challenge tier has no annotated regions yet)</td>
      <td></td>
      <td></td>
    </tr>
    <tr>
      <td>✅ Instructor guides & classroom resources</td>
      <td></td>
      <td></td>
    </tr>
  </tbody>
</table>

**Want to explore the code?** [Browse the repository structure](#repository-structure) to see how modules are organized.

**Adventurous early adopter?** Local installation works, but expect rough edges. See the [Quick Start Guide](guide/getting-started.qmd):

```bash
# Install TinyTorch in your current directory:
curl -sSL mlsysbook.ai/tinytorch/install.sh | bash
cd tinytorch && source .venv/bin/activate && tito setup
```

---

## 🏗️ 20 Progressive Modules

Build your framework through four progressive parts:

<table width="100%" style="width:100%">
  <thead>
    <tr>
      <th align="left" width="20%">Part</th>
      <th align="left" width="15%">Modules</th>
      <th align="left" width="65%">What You Build</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td align="center"><b>I. Foundations</b></td>
      <td align="center">01-08</td>
      <td>Tensors, activations, layers, losses, dataloader, autograd, optimizers, training</td>
    </tr>
    <tr>
      <td align="center"><b>II. Vision</b></td>
      <td align="center">09</td>
      <td>Conv2d, CNNs for image classification</td>
    </tr>
    <tr>
      <td align="center"><b>III. Language</b></td>
      <td align="center">10-13</td>
      <td>Tokenization, embeddings, attention, transformers</td>
    </tr>
    <tr>
      <td align="center"><b>IV. Optimization</b></td>
      <td align="center">14-20</td>
      <td>Profiling, quantization, compression, acceleration, memoization, benchmarking, capstone</td>
    </tr>
  </tbody>
</table>

Each module asks: **"Can I build this capability from scratch?"**

📖 **[Full curriculum and module details →](https://mlsysbook.ai/tinytorch)**

---

## 🏆 Historical Milestones

As you progress, unlock recreations of landmark ML achievements:

<table width="100%" style="width:100%">
  <thead>
    <tr>
      <th align="left" width="15%">Year</th>
      <th align="left" width="35%">Milestone</th>
      <th align="left" width="50%">Your Achievement</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td align="center"><b>1958</b></td>
      <td>Perceptron</td>
      <td>Binary classification forward pass, before training exists</td>
    </tr>
    <tr>
      <td align="center"><b>1969</b></td>
      <td>XOR Crisis</td>
      <td>Multi-layer networks solve non-linear problems</td>
    </tr>
    <tr>
      <td align="center"><b>1986</b></td>
      <td>MLP Revival</td>
      <td>Multi-layer network training with backpropagation</td>
    </tr>
    <tr>
      <td align="center"><b>1998</b></td>
      <td>CNN Revolution</td>
      <td><b>Image classification with convolutions</b></td>
    </tr>
    <tr>
      <td align="center"><b>2017</b></td>
      <td>Transformer Era (TinyGPT)</td>
      <td>Autoregressive Shakespeare generation, Python/C code completion, and concept Q&A</td>
    </tr>
    <tr>
      <td align="center"><b>2018+</b></td>
      <td>MLPerf Optimization Olympics</td>
      <td>Triad benchmarking, kernel acceleration, and Pareto trade-offs</td>
    </tr>
    <tr>
      <td align="center"><b>2024</b></td>
      <td>Custom Kernels</td>
      <td>YOUR tiled, fused, and im2col kernels checked against NumPy, then timed against bundled C++ SIMD, Apple Metal, and Triton kernels</td>
    </tr>
  </tbody>
</table>

**These aren't toy demos**: they're historically significant ML achievements rebuilt with YOUR framework!

---

## Learning Philosophy

```python
# Traditional Course:
import torch
model.fit(X, y)  # Magic happens

# TinyTorch:
# You implement every component
# You measure memory usage
# You optimize performance
# You understand the systems
```

**Why Build Your Own Framework?**
- **Deep Understanding** - Know exactly what `loss.backward()` does
- **Systems Thinking** - Understand memory, compute, and scaling
- **Debugging Skills** - Fix problems at any level of the stack
- **Production Ready** - Learn patterns used in real ML systems

---

## Documentation

<table width="100%" style="width:100%">
  <thead>
    <tr>
      <th align="left" width="25%">Audience</th>
      <th align="left" width="75%">Resources</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><b>Students</b></td>
      <td><a href="https://mlsysbook.ai/tinytorch">Course Website</a> ・ <a href="guide/getting-started.qmd">Getting Started</a></td>
    </tr>
    <tr>
      <td><b>Instructors</b></td>
      <td><a href="INSTRUCTOR.md">Instructor Guide</a></td>
    </tr>
    <tr>
      <td><b>Contributors</b></td>
      <td><a href="CONTRIBUTING.md">Contributing Guide</a></td>
    </tr>
  </tbody>
</table>

---

## Repository Structure

```text
TinyTorch/
├── src/                        # 💻 Python source files (developers/contributors edit here)
│   ├── 01_tensor/              # Module 01: Tensor operations from scratch
│   │   ├── 01_tensor.py        # Python source (version controlled)
│   │   └── module.yaml         # Module metadata
│   │   # Chapter content lives in tinytorch/guide/modules/01_tensor.qmd
│   ├── 02_activations/         # Module 02: ReLU, Softmax activations
│   ├── 03_layers/              # Module 03: Linear layers, Module system
│   ├── 04_losses/              # Module 04: MSE, CrossEntropy losses
│   ├── 05_dataloader/          # Module 05: Efficient data pipelines
│   ├── 06_autograd/            # Module 06: Automatic differentiation
│   ├── 07_optimizers/          # Module 07: SGD, Adam optimizers
│   ├── 08_training/            # Module 08: Complete training loops
│   ├── 09_convolutions/        # Module 09: Conv2d, MaxPool2d, CNNs
│   ├── 10_tokenization/        # Module 10: Text processing
│   ├── 11_embeddings/          # Module 11: Token & positional embeddings
│   ├── 12_attention/           # Module 12: Multi-head attention
│   ├── 13_transformers/        # Module 13: Complete transformer blocks
│   ├── 14_profiling/           # Module 14: Performance analysis
│   ├── 15_quantization/        # Module 15: Model compression (precision reduction)
│   ├── 16_compression/         # Module 16: Pruning & distillation
│   ├── 17_acceleration/        # Module 17: Hardware optimization
│   ├── 18_memoization/         # Module 18: KV-cache/memoization
│   ├── 19_benchmarking/        # Module 19: Performance measurement
│   └── 20_capstone/            # Module 20: Complete ML systems
│
├── modules/                    # 📓 Generated notebooks (learners work here)
│   ├── 01_tensor/              # Auto-generated by `tito module start 01`
│   │   └── tensor.ipynb        # The notebook you implement in
│   └── ...                     # (20 module directories)
│                               # Exported code lands in tinytorch/core/, not here
│
├── datasets/                   # 💾 TinyVerse offline educational micro-datasets (<550 KB)
│   ├── tinydigits/             # 8x8 handwritten digits (1,000 train / 200 test)
│   ├── tinypy/                 # Algorithmic Python code snippets for TinyGPT
│   ├── tinytalks/              # Q&A pairs on deep learning & TinyTorch concepts
│   └── tinyshakespeare/        # Bundled Shakespeare sample for instant next-token LM
│
├── guide/                      # 🌐 Course website & lab guide (Quarto)
│   ├── index.qmd               # Landing page
│   ├── _quarto.yml             # Site navigation & configuration
│   ├── install.sh              # One-line installer (served at mlsysbook.ai/tinytorch/install.sh)
│   ├── modules/                # Module chapter QMDs
│   ├── milestones/             # Milestone chapter QMDs
│   ├── tito/                   # tito CLI reference
│   └── community/              # Community / about pages
│
├── milestones/                 # 🏆 Historical ML evolution - prove what you built!
│   ├── 01_1958_perceptron/     # Rosenblatt's first trainable network
│   ├── 02_1969_xor/            # Minsky's challenge & multi-layer solution
│   ├── 03_1986_mlp/            # Backpropagation & TinyDigits
│   ├── 04_1998_cnn/            # LeCun's CNNs & CIFAR-10
│   ├── 05_2017_transformer/    # Attention mechanisms, TinyGPT & code completion
│   ├── 06_2018_mlperf/         # MLPerf to Generative Serving
│   └── 07_2024_kernels/        # Custom Kernels (YOUR Module 17 kernels vs. SIMD, Metal & Triton)
│
├── tito/                       # 🎛️ CLI tool for streamlined workflows
│   ├── main.py                 # Entry point
│   ├── commands/               # 26 command modules
│   └── core/                   # Core utilities
│
├── tinytorch/                  # 📦 Generated package (import from here)
│   ├── core/                   # Core ML components
│   └── ...                     # Your built framework!
│
└── tests/                      # ✅ Module, CLI, integration, and milestone tests
```

**Key workflow**: `src/*.py` → `modules/*.ipynb` → `tinytorch/*.py`

---

## 🧪 Testing & Verification Architecture

TinyTorch features an automated, multi-tiered test suite (~2,300 tests across 20 modules) engineered to catch defects early and deliver immediate educational feedback to learners.

- **Three-Phase Module Testing (`tito module test <NN>`)**:
  1. **Phase 1: Inline Unit Tests** - Immediate assertion checks embedded directly within notebook cells.
  2. **Phase 2: Educational Pytest (`--tinytorch`)** - Displays structured `WHAT`, `WHY`, and `STUDENT LEARNING` explanations on failures to guide learners through fixes.
  3. **Phase 3: Cumulative Integration Tests** - Runs cross-module integration tests inherited up through the current module.
- **Cross-Module Integration (`tests/integration/`)**: Backpropagation validation across deep layers, full training loops, and end-to-end computer vision and NLP pipelines.
- **Bug & Hardware Regressions (`tests/regression/`)**: Prevents silent backprop regressions, verifies shape compatibility, and validates hardware acceleration parity (C++ SIMD, Apple Metal MPS, Triton).
- **Historical Milestones (`tests/milestones/`)**: Proves student-built frameworks can train real neural architectures (1958 Perceptron to 2024 GPU Kernels).

For the full test suite breakdown, conventions, and running instructions, see **[tests/README.md](tests/README.md)**.

---

## Join the Community

TinyTorch is part of the [ML Systems Book](https://mlsysbook.ai) ecosystem. We're building an open community of learners and educators passionate about ML systems.

**Ways to get involved:**
- ⭐ Star this repo to show support
- 💬 Join [Discussions](https://github.com/harvard-edge/cs249r_book/discussions) to ask questions
- 🐛 Report issues or suggest improvements
- 🤝 Contribute modules, fixes, or documentation

See [CONTRIBUTING.md](CONTRIBUTING.md) for guidelines.

---

## Related Projects

"TinyTorch" is a popular name for educational ML frameworks. We acknowledge excellent projects with similar names:

- [tinygrad](https://github.com/tinygrad/tinygrad) - George Hotz's minimalist framework
- [micrograd](https://github.com/karpathy/micrograd) - Andrej Karpathy's tiny autograd
- [MiniTorch](https://minitorch.github.io/) - Cornell's educational framework

**Our TinyTorch** distinguishes itself through its 20-module curriculum, NBGrader integration, ML systems focus, and connection to the [ML Systems Book](https://mlsysbook.ai) ecosystem.

---

## Contributors

Thanks to these wonderful people who helped improve TinyTorch!

**Legend:** 🪲 Bug Hunter · 🧑‍💻 Code Warrior · ✍️ Documentation · 🎨 Design · 🧠 Ideas · 🔎 Reviewer · 🧪 Testing · 🛠️ Tooling

<!-- ALL-CONTRIBUTORS-LIST:START - Do not remove or modify this section -->
<!-- prettier-ignore-start -->
<!-- markdownlint-disable -->
<table width="100%" style="width:100%">
  <tbody>
    <tr>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/profvjreddi"><img src="https://avatars.githubusercontent.com/profvjreddi?v=4?s=80" width="80px;" alt="Vijay Janapa Reddi"/><br /><sub><b>Vijay Janapa Reddi</b></sub></a><br />🪲 🧑‍💻 🎨 ✍️ 🧠 🔎 🧪 🛠️</td>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/Shashank-Tripathi-07"><img src="https://avatars.githubusercontent.com/u/178375647?v=4?v=4?s=80" width="80px;" alt="Rocky"/><br /><sub><b>Rocky</b></sub></a><br />🪲 🧑‍💻 🎨 ✍️ 🧪 🛠️</td>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/kai4avaya"><img src="https://avatars.githubusercontent.com/kai4avaya?v=4?s=80" width="80px;" alt="kai"/><br /><sub><b>kai</b></sub></a><br />🪲 🧑‍💻 🎨 ✍️ 🧪</td>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/minhdang26403"><img src="https://avatars.githubusercontent.com/minhdang26403?v=4?s=80" width="80px;" alt="Dang Truong"/><br /><sub><b>Dang Truong</b></sub></a><br />🪲 🧑‍💻 ✍️ 🧪</td>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/ngbolin"><img src="https://avatars.githubusercontent.com/u/9389997?v=4?v=4?s=80" width="80px;" alt="Ng Bo Lin"/><br /><sub><b>Ng Bo Lin</b></sub></a><br />🪲 🧑‍💻 ✍️ 🧪</td>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/farhan523"><img src="https://avatars.githubusercontent.com/u/62025759?v=4?v=4?s=80" width="80px;" alt="Farhan Asghar"/><br /><sub><b>Farhan Asghar</b></sub></a><br />🪲 🧑‍💻 🎨 ✍️</td>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/vedant-a-joshi"><img src="https://avatars.githubusercontent.com/u/77033374?v=4?v=4?s=80" width="80px;" alt="Vedant Joshi"/><br /><sub><b>Vedant Joshi</b></sub></a><br />🪲 🧑‍💻 ✍️ 🧪</td>
    </tr>
    <tr>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/SatnamCodes"><img src="https://avatars.githubusercontent.com/u/139437542?v=4?v=4?s=80" width="80px;" alt="Satnam Singh"/><br /><sub><b>Satnam Singh</b></sub></a><br />🧑‍💻 ✍️ 🧪 🛠️</td>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/iskhakovzak"><img src="https://avatars.githubusercontent.com/u/220977873?v=4?v=4?s=80" width="80px;" alt="WS_ZR"/><br /><sub><b>WS_ZR</b></sub></a><br />🪲 🧑‍💻 ✍️ 🧪</td>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/didier-durand"><img src="https://avatars.githubusercontent.com/didier-durand?v=4?s=80" width="80px;" alt="Didier Durand"/><br /><sub><b>Didier Durand</b></sub></a><br />🪲 🧑‍💻 ✍️</td>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/rnjema"><img src="https://avatars.githubusercontent.com/rnjema?v=4?s=80" width="80px;" alt="rnjema"/><br /><sub><b>rnjema</b></sub></a><br />🧑‍💻 ✍️ 🛠️</td>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/AndreaMattiaGaravagno"><img src="https://avatars.githubusercontent.com/u/22458187?v=4?v=4?s=80" width="80px;" alt="AndreaMattiaGaravagno"/><br /><sub><b>AndreaMattiaGaravagno</b></sub></a><br />🪲 🧑‍💻 ✍️</td>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/Pratham-ja"><img src="https://avatars.githubusercontent.com/u/114498234?v=4?v=4?s=80" width="80px;" alt="Pratham Chaudhary"/><br /><sub><b>Pratham Chaudhary</b></sub></a><br />🪲 🧑‍💻 ✍️</td>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/asgalon"><img src="https://avatars.githubusercontent.com/u/45242704?v=4?v=4?s=80" width="80px;" alt="asgalon"/><br /><sub><b>asgalon</b></sub></a><br />🪲 🧑‍💻 ✍️</td>
    </tr>
    <tr>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/bdub-1"><img src="https://avatars.githubusercontent.com/u/100250017?v=4?v=4?s=80" width="80px;" alt="bdub"/><br /><sub><b>bdub</b></sub></a><br />🪲 🧑‍💻 ✍️</td>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/Lanqiao-Luca"><img src="https://avatars.githubusercontent.com/u/42632206?v=4?v=4?s=80" width="80px;" alt="程序员澜桥-Luca"/><br /><sub><b>程序员澜桥-Luca</b></sub></a><br />🪲 🧑‍💻 🧪</td>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/karthikdani"><img src="https://avatars.githubusercontent.com/karthikdani?v=4?s=80" width="80px;" alt="Karthik Dani"/><br /><sub><b>Karthik Dani</b></sub></a><br />🪲 🧑‍💻</td>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/avikde"><img src="https://avatars.githubusercontent.com/avikde?v=4?s=80" width="80px;" alt="Avik De"/><br /><sub><b>Avik De</b></sub></a><br />🪲 🧪</td>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/Takosaga"><img src="https://avatars.githubusercontent.com/Takosaga?v=4?s=80" width="80px;" alt="Takosaga"/><br /><sub><b>Takosaga</b></sub></a><br />🪲 ✍️</td>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/joeswagson"><img src="https://avatars.githubusercontent.com/joeswagson?v=4?s=80" width="80px;" alt="joeswagson"/><br /><sub><b>joeswagson</b></sub></a><br />🧑‍💻 🛠️</td>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/Roldao-Neto"><img src="https://avatars.githubusercontent.com/u/148023227?v=4?v=4?s=80" width="80px;" alt="Rolds"/><br /><sub><b>Rolds</b></sub></a><br />🪲 🧑‍💻</td>
    </tr>
    <tr>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/AdemolaAri"><img src="https://avatars.githubusercontent.com/u/49918815?v=4?v=4?s=80" width="80px;" alt="Ademola Arigbabuwo"/><br /><sub><b>Ademola Arigbabuwo</b></sub></a><br />🪲 ✍️</td>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/harishb00"><img src="https://avatars.githubusercontent.com/u/43300971?v=4?v=4?s=80" width="80px;" alt="Harish"/><br /><sub><b>Harish</b></sub></a><br />🧑‍💻 ✍️</td>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/Chufeng-Jiang"><img src="https://avatars.githubusercontent.com/u/80246982?v=4?v=4?s=80" width="80px;" alt="Chufeng JIANG"/><br /><sub><b>Chufeng JIANG</b></sub></a><br />🪲 🧑‍💻</td>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/Fabio-RibeiroB"><img src="https://avatars.githubusercontent.com/u/74654489?v=4?v=4?s=80" width="80px;" alt="Fábio"/><br /><sub><b>Fábio</b></sub></a><br />🧑‍💻 ✍️</td>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/aadityansha06"><img src="https://avatars.githubusercontent.com/u/96714228?v=4?v=4?s=80" width="80px;" alt="Aadityansha "/><br /><sub><b>Aadityansha </b></sub></a><br />🪲 🧑‍💻</td>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/euwyngoh"><img src="https://avatars.githubusercontent.com/u/211522196?v=4?v=4?s=80" width="80px;" alt="euwyngoh"/><br /><sub><b>euwyngoh</b></sub></a><br />🧑‍💻 ✍️</td>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/pratyushadk"><img src="https://avatars.githubusercontent.com/u/184196841?v=4?v=4?s=80" width="80px;" alt="Pratyush Adhikari"/><br /><sub><b>Pratyush Adhikari</b></sub></a><br />🧑‍💻 🧪</td>
    </tr>
    <tr>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/diegosaldonid-lab"><img src="https://avatars.githubusercontent.com/u/301918395?v=4?v=4?s=80" width="80px;" alt="diegosaldonid-lab"/><br /><sub><b>diegosaldonid-lab</b></sub></a><br />🪲 🧑‍💻</td>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/choyrim"><img src="https://avatars.githubusercontent.com/u/380261?v=4?v=4?s=80" width="80px;" alt="Choy Rim"/><br /><sub><b>Choy Rim</b></sub></a><br />🪲 🧑‍💻</td>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/hiimnhan"><img src="https://avatars.githubusercontent.com/u/35358825?v=4?v=4?s=80" width="80px;" alt="Nhan Nguyen"/><br /><sub><b>Nhan Nguyen</b></sub></a><br />🪲 🧑‍💻</td>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/ehhholi"><img src="https://avatars.githubusercontent.com/u/159473234?v=4?v=4?s=80" width="80px;" alt="ehhholi"/><br /><sub><b>ehhholi</b></sub></a><br />✍️ 🧪</td>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/AmirAlasady"><img src="https://avatars.githubusercontent.com/AmirAlasady?v=4?s=80" width="80px;" alt="Amir Alasady"/><br /><sub><b>Amir Alasady</b></sub></a><br />🪲</td>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/jettythek"><img src="https://avatars.githubusercontent.com/jettythek?v=4?s=80" width="80px;" alt="jettythek"/><br /><sub><b>jettythek</b></sub></a><br />🧑‍💻</td>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/wz1114841863"><img src="https://avatars.githubusercontent.com/wz1114841863?v=4?s=80" width="80px;" alt="wzz"/><br /><sub><b>wzz</b></sub></a><br />🪲</td>
    </tr>
    <tr>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/keo-dara"><img src="https://avatars.githubusercontent.com/u/175544368?v=4?v=4?s=80" width="80px;" alt="keo-dara"/><br /><sub><b>keo-dara</b></sub></a><br />🪲</td>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/Kobra299"><img src="https://avatars.githubusercontent.com/u/4283156?v=4?v=4?s=80" width="80px;" alt="Wayne Norman"/><br /><sub><b>Wayne Norman</b></sub></a><br />🪲</td>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/lalalostcode"><img src="https://avatars.githubusercontent.com/u/149884766?v=4?v=4?s=80" width="80px;" alt="Ilham Rafiqin"/><br /><sub><b>Ilham Rafiqin</b></sub></a><br />🪲</td>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/oscarf189"><img src="https://avatars.githubusercontent.com/u/28113740?v=4?v=4?s=80" width="80px;" alt="Oscar Flores"/><br /><sub><b>Oscar Flores</b></sub></a><br />✍️</td>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/sotoblanco"><img src="https://avatars.githubusercontent.com/u/46135649?v=4?v=4?s=80" width="80px;" alt="Pastor Soto"/><br /><sub><b>Pastor Soto</b></sub></a><br />✍️</td>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/salmanmkc"><img src="https://avatars.githubusercontent.com/u/32169182?v=4?v=4?s=80" width="80px;" alt="Salman Chishti"/><br /><sub><b>Salman Chishti</b></sub></a><br />🧑‍💻</td>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/adityamulik"><img src="https://avatars.githubusercontent.com/u/10626835?v=4?v=4?s=80" width="80px;" alt="Aditya Mulik"/><br /><sub><b>Aditya Mulik</b></sub></a><br />✍️</td>
    </tr>
    <tr>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/yarikoptic"><img src="https://avatars.githubusercontent.com/u/39889?v=4?v=4?s=80" width="80px;" alt="Yaroslav Halchenko"/><br /><sub><b>Yaroslav Halchenko</b></sub></a><br />🧑‍💻</td>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/RinZ27"><img src="https://avatars.githubusercontent.com/u/222222878?v=4?v=4?s=80" width="80px;" alt="Rin"/><br /><sub><b>Rin</b></sub></a><br />🧑‍💻</td>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/prawalpokharel"><img src="https://avatars.githubusercontent.com/u/57414987?v=4?v=4?s=80" width="80px;" alt="Prawal Pokharel"/><br /><sub><b>Prawal Pokharel</b></sub></a><br />🔎</td>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/cverrier"><img src="https://avatars.githubusercontent.com/u/17490658?v=4?v=4?s=80" width="80px;" alt="Clément Verrier"/><br /><sub><b>Clément Verrier</b></sub></a><br />🪲</td>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/abdullahgarcia"><img src="https://avatars.githubusercontent.com/u/1493300?v=4?v=4?s=80" width="80px;" alt="Abdullah Garcia"/><br /><sub><b>Abdullah Garcia</b></sub></a><br />🪲</td>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/ducnt3"><img src="https://avatars.githubusercontent.com/u/20330314?v=4?v=4?s=80" width="80px;" alt="Duc Nguyen Tien"/><br /><sub><b>Duc Nguyen Tien</b></sub></a><br />🧑‍💻</td>
    </tr>
  </tbody>
</table>

<!-- markdownlint-restore -->
<!-- prettier-ignore-end -->

<!-- ALL-CONTRIBUTORS-LIST:END -->

**Recognize a contributor:** Comment on any issue or PR:
```text
@all-contributors please add @username for bug, code, doc, or ideas
```

---

## Acknowledgments

Created by [Prof. Vijay Janapa Reddi](https://vijay.seas.harvard.edu) at Harvard University.

---

## License

MIT License - see [LICENSE](LICENSE) for details.

---

<div align="center">

<b><a href="https://mlsysbook.ai/tinytorch">Full Documentation</a></b> ・ <b><a href="https://github.com/harvard-edge/cs249r_book/discussions">Discussions</a></b> ・ <b><a href="https://mlsysbook.ai">ML Systems Book</a></b>

<b>Start Small. Go Deep. Build ML Systems.</b>

</div>
