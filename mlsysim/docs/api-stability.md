---
title: "API stability"
subtitle: "Public interfaces and numerical reproducibility in the 0.3 series."
---

A calculation that must reproduce a published result needs an exact package
version and the original inputs. A patch release preserves the public
interfaces below, but a correction to a hardware specification or equation
can change an estimate.

## Versioning policy

| Series | Scope |
| --- | --- |
| `0.3.x` | Compatible interfaces, registry additions, and corrections to models and data. |
| `0.4.0` and later minor releases before 1.0 | Public interfaces may change. Each release documents changes in its changelog. |
| `1.0.0` and later | Breaking changes to stable interfaces require a major version change under [Semantic Versioning](https://semver.org/). |

## Stable interfaces in the 0.3 series

### Core Engine

```python
from mlsysim import Engine, Hardware, Models

result = Engine.solve(
    model=Models.Language.Llama3_8B,   # Validated Workload instance from Models.*
    hardware=Hardware.Cloud.H100,      # Validated HardwareNode instance from Hardware.*
    batch_size=32,                     # int
    precision="fp16",                  # str: "fp32", "tf32", "fp16", "bf16", "fp8", "int8", "int4"
    efficiency=0.45,                   # float: (0, 1]
)
```

The arguments shown above are stable. The Python API takes typed workload and
hardware objects. The CLI also accepts their short names.

### Curated registries

```python
from mlsysim import (
    Actuators,
    Agents,
    Datasets,
    Embodied,
    Hardware,
    Infrastructure,
    Models,
    Ops,
    Platforms,
    Scenarios,
    Sensors,
    Systems,
)

gpu = Hardware.Cloud.H100            # All current entries in 0.3.x are stable
gpu = Hardware.Cloud.A100
gpu = Hardware.Edge.JetsonOrinNX
model = Models.Language.Llama3_70B
model = Models.Language.GPT2
```

New entries may be *added* in patch releases across these registries
(plus `Literature` and `ReferenceStats`), but existing canonical entries will not be
removed or renamed within `0.3.x`.

### Registry paths

Use **nested canonical paths** in Python:

```python
import mlsysim

mlsysim.Hardware.Cloud.H100
mlsysim.Models.Language.Llama3_8B
mlsysim.Models.Vision.ResNet50
```

Flat aliases at the registry root (for example bare `H100` or `ResNet50` leaf names) were removed in the registry migration.
The CLI still resolves short names (`mlsysim eval Llama3_8B H100`) for convenience.

Solvers not listed in `mlsysim.__init__` (for example `CompressionModel`, `MoERoutingModel`)
import from `mlsysim.solvers`. Workload types import from `mlsysim.models.types`.

### Scenario Registry

```python
from mlsysim import ReferenceStats, Scenarios
```

`Scenarios.*` holds the inputs to executable examples. Some entries combine a
workload, hardware, and a latency or power budget. Others compare alternatives.
For example, `Scenarios.AcceleratorLifeExtension` supplies `short_life` and
`long_life`. `ReferenceStats.*`
holds non-executable sourced anchors, such as mobile power envelopes, Waymo
data-rate ranges, and TinyML case-study measurements.

There are no compatibility aliases between these namespaces. Use
`Scenarios.SmartDoorbell` for an executable case and
`ReferenceStats.MobilePower` for sourced non-executable anchors.

### PerformanceProfile Fields

The following fields on the result object returned by `Engine.solve()` are
stable:

| Field | Type | Description |
|-------|------|-------------|
| `latency` | `pint.Quantity` | Modeled elapsed time for one batch |
| `throughput` | `pint.Quantity` | Tokens/sec or samples/sec |
| `bottleneck` | `str` | `"Compute"` or `"Memory"` |
| `mfu` | `float` | Fraction of peak compute throughput spent on useful model work |
| `feasible` | `bool` | Whether the workload fits in memory |
| `energy` | `pint.Quantity` | Modeled device energy for the whole batch |

When the device has no registered power rating, `energy_available` is
false. The Python quantity then has units of joules and a NaN magnitude.
JSON output uses `null` for the missing estimate. An explicit zero-watt
rating produces zero joules.

### Unit Registry

```python
from mlsysim import ureg
```

The Pint unit registry instance is stable. All quantities returned by the
engine use this registry.

---

## Experimental API (may change in v0.4.0)

These interfaces work today and are covered by the test suite, but may evolve in
minor releases (`0.4.0`). Pin to `mlsysim ~= 0.3.0` (or `== 0.3.3` for exact value
reproducibility) when building automated grading or CI pipelines against them.

### Individual Solver Classes

```python
from mlsysim.solvers import DistributedModel, ForwardModel, ServingModel
```

Solver constructors and specialized keyword arguments may evolve across minor
releases. The `Engine.solve()` facade insulates single-node callers from those changes.

Solver classes are exported from `mlsysim.solvers`, not the package root. Use
`from mlsysim.solvers import ServingModel` so solver-specific dependencies stay
explicit and the root namespace remains reserved for registries, units, and
formatting helpers.

### Training Mode Parameter

```python
profile = Engine.solve(Models.Language.GPT2, Hardware.Cloud.H100, is_training=True)
```

The `is_training` flag on `Engine.solve()` may be complemented or replaced by dedicated
`Engine.train()` / `Engine.infer()` entry points in a future minor release.

### Pipeline Composition API

Use `Pipeline.register_callback` to observe the stages in a pipeline. The
`on_stage_end` callback receives `stage_name` and `result` as keyword arguments.
Callback signatures may change in `0.4.0`.

### Design Space Exploration (DSE) API

The `DSE`, `SynthesisSolver`, and `SensitivitySolver` search/sweep APIs are
actively expanding; parameter names and result schemas may evolve in `0.4.0`.

### CLI Commands and Flags

`mlsysim` CLI command names, subcommands, and flags may gain options or refine output
tables across minor releases. Shell scripts that parse CLI output should pass `--output json`
and pin to `~= 0.3.0`.

### Solver-Specific Result Fields

Fields on specialized result types (`DistributedResult`, `ServingResult`, etc.)
beyond the six core `PerformanceProfile` fields listed above may be extended or
reorganized in `0.4.0`.

---

## Deprecated (scheduled for removal in v0.4.0)

Interfaces listed here still work in `0.3.x` with deprecation warnings and are
scheduled for removal in the next minor release.

No public import path is deprecated in `0.3.3`. Deprecations will be listed here
and in the changelog before `0.4.0`.

---

## How to Protect Downstream Code

1. **Pin the dependency:** `mlsysim ~= 0.3.0` (allows `0.3.x` patches, blocks `0.4.0`), or `mlsysim == 0.3.3` in course autograders that assert exact numerical outputs.
2. **Use `Engine.solve()` as the primary single-node interface.** It is the most stable entry point.
3. **Import domain solvers from `mlsysim.solvers`.** Keep solver imports explicit.
4. **Run with warnings enabled** (`python3 -W default`) to catch deprecation notices early.
5. **Read the changelog** before any minor version upgrade.
