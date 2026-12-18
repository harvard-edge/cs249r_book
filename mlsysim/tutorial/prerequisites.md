# MLSys·im Tutorial: Prerequisites and Setup

The exercises run on a CPU with Python 3.10 or later. The hardware registry
describes the accelerator under study.

## Installation

```bash
python -m pip install mlsysim
```

### Installing from source

```bash
git clone https://github.com/harvard-edge/cs249r_book.git
cd cs249r_book/mlsysim
pip install -e ".[full]"
```

The `[full]` extra includes visualization libraries (plotly, matplotlib)
and optimization solvers (scipy, ortools) used in some exercises.

## Verification

Run this command to verify your installation:

```bash
python3 -c "
import mlsysim
print(f'mlsysim v{mlsysim.__version__}')

# Quick smoke test: ResNet-50 on A100
from mlsysim import Engine, Hardware, Models
p = Engine.solve(Models.Vision.ResNet50, Hardware.Cloud.A100, batch_size=1)
print(f'ResNet-50 on A100: {p.latency:~P.2f}, bottleneck={p.bottleneck}')

"
```

The output identifies the installed version, the predicted latency, and the
limiting resource for the selected workload and device.

---

## Troubleshooting FAQ

### 1. `ModuleNotFoundError: No module named 'mlsysim'`

**Cause:** mlsysim is not installed in your active Python environment.

**Fix:**
```bash
# Check which Python you are using
which python3
python3 --version

# Install in the active environment
pip install mlsysim

# If using conda:
conda activate your_env
pip install mlsysim
```

### 2. `ModuleNotFoundError: No module named 'pint'`

**Cause:** Core dependency not installed (rare with pip, common with
manual source installs).

**Fix:**
```bash
pip install "pint>=0.24.4" "pydantic>=2.10.5" "numpy>=2.0" "typer>=0.25.1" "rich>=15.0.0" "pyyaml>=6.0"
```

### 3. `ImportError: cannot import name 'Hardware' from 'mlsysim'`

**Cause:** You have an outdated version of mlsysim or a name collision
with another package.

**Fix:**
```bash
# Check version
python3 -c "import mlsysim; print(mlsysim.__version__)"

# Upgrade to latest
pip install --upgrade mlsysim

# If name collision, check for local files named mlsysim.py
ls mlsysim.py 2>/dev/null && echo "Remove or rename this file!"
```

### 4. `pint.DimensionalityError` or unexpected unit errors

**Cause:** Mixing raw numbers with Pint Quantities. mlsysim uses
physical units throughout -- all inputs and outputs carry dimensions.

**Fix:**
```python
# Wrong: passing a raw number where a Quantity is expected
bandwidth = 100  # missing units!

# Right: use the unit registry
from mlsysim import ureg
bandwidth = 100 * ureg.GB / ureg.s
```

**General rule:** If a function expects bandwidth, memory, or time,
pass a Pint Quantity with explicit units. The error message will
tell you which units are expected.

---

## Optional: Visualization Setup

Some exercises include optional visualization. Install plotly for
interactive charts:

```bash
pip install 'mlsysim[viz]'
```

This adds `plotly` and `matplotlib` for `plot_roofline()` and
`plot_evaluation_scorecard()`.

---

## Tutorial Files

The [exercises](exercises.md) run in a Python interpreter or notebook.
When using a package installation, the
[exercise source](https://github.com/harvard-edge/cs249r_book/blob/dev/mlsysim/tutorial/exercises.md)
is available separately from the wheel.
