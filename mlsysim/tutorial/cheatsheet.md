# mlsysim Cheat Sheet

Single-page reference for the ISCA tutorial.

---

## Training time

```text
elapsed time = useful training FLOPs / (N × peak FLOP/s × local utilization × scaling efficiency × goodput)
```

Here `N` is the number of accelerators, and the peak rate is per accelerator
at the training precision. Local utilization describes productive computation
before distributed overhead. Scaling efficiency accounts for the time spent
on communication and pipeline bubbles. Goodput accounts for interruptions
such as checkpoints and recovery. An MFU computed from useful FLOPs and
**fleet step time** already includes distributed overhead. Use that MFU in
place of the product of local utilization and scaling efficiency.

## Equations

### Roofline Bottleneck

```
step_time = max(FLOPs / effective_compute_rate, bytes / effective_bandwidth) + overhead
```

If compute time > memory time, the workload is **compute-bound** (increase FLOP/s).
If memory time > compute time, the workload is **memory-bound** (increase bandwidth).

### Dense KV-Cache Footprint

```
KV_bytes = 2 x L x H_kv x D_head x S x B x bytes_per_elem
```

L = layers, H_kv = KV heads, D_head = head dimension, S = sequence length, B = batch size, `bytes_per_elem` = activation element bytes (`2` for FP16/BF16, `1` for FP8/INT8).
The factor of two counts both keys and values. Paged allocation rounds each sequence up to a whole number of blocks.

### Ring AllReduce Communication

```
T_allreduce = 2(N-1)/N x M/BW + 2(N-1) x alpha
```

N = workers, M = message bytes, BW = link bandwidth, alpha = per-message latency.
As N grows large, volume term approaches 2M/BW (bandwidth-optimal).

### Chinchilla Scaling Law

```
C ≈ 6PD
P* ≈ sqrt(C/120)  if D ≈ 20P
```

For a dense transformer, multiplying trainable parameters `P` by training
tokens `D` approximates the work in the parameterized layers. The factor
of six counts forward and backward arithmetic. The second expression uses the
Chinchilla token-to-parameter ratio as a design assumption.

### Carbon & Water Footprint

```
CO2_kg  = IT_Energy_kWh x PUE x Carbon_Intensity_gCO2/kWh / 1000
Water_L = IT_Energy_kWh x WUE_site
```

PUE = Power Usage Effectiveness (1.0 = ideal, 1.12 = typical hyperscale).
WUE_site = on-site Water Usage Effectiveness (L / kWh_IT, applied to pre-PUE IT equipment energy).
Use the carbon intensity, PUE, and WUE for each region and period being compared.

---

## Choosing an efficiency

The `efficiency` input derates the peak compute rate. In the serving model,
memory traffic contributes its own latency term. Use the sustained efficiency
of the compute kernels when calibrating that term. The MFU returned for a
whole step includes time lost to memory traffic and launch overhead. In the
fleet energy model, `mfu` enters a separate assumption about average power.

## Quick API Reference

### Single-Node Roofline

```python
from mlsysim import Engine, Hardware, Models

profile = Engine.solve(
    model=Models.Language.Llama3_8B,
    hardware=Hardware.Cloud.H100,
    batch_size=1,
    precision="fp16",       # "fp32", "fp16", "int8", "int4", "fp8"
    efficiency=0.5,
    is_training=False,      # True for training memory/FLOPs
)
# Returns: PerformanceProfile with .latency, .throughput, .bottleneck,
#          .memory_footprint, .mfu, .energy, .feasible
```

### LLM Serving (Prefill + Decode)

```python
from mlsysim import Hardware, Models
from mlsysim.solvers import ServingModel

result = ServingModel().solve(
    model=Models.Language.Llama3_8B,
    hardware=Hardware.Cloud.H100,
    seq_len=4096,
    batch_size=32,
    precision="fp16",
)
# Returns: ServingResult with .ttft, .itl, .kv_cache_size,
#          .total_memory_required, .feasible
```

### Distributed Training (3D Parallelism)

```python
from mlsysim import Models, Systems
from mlsysim.solvers import DistributedModel

result = DistributedModel().solve(
    model=Models.Language.Llama3_70B,
    fleet=Systems.Clusters.Research_256,
    batch_size=1024,
    tp_size=8, pp_size=4,
    precision="fp16",
    efficiency=0.4,
    overlap_comm=True,
)
# Returns: DistributedResult with .scaling_efficiency,
#          .step_latency_total, .dp_communication_latency,
#          .bubble_fraction, .effective_throughput, .parallelism
```

### Compression (Quantization / Pruning)

```python
from mlsysim import Hardware, Models
from mlsysim.solvers import CompressionModel

result = CompressionModel().solve(
    model=Models.Language.Llama3_8B,
    hardware=Hardware.Cloud.H100,
    method="quantization",      # "quantization", "pruning", "distillation"
    target_bitwidth=4,          # 4, 8, 16
    baseline_precision="fp16",  # defaults to "fp32" if omitted
    group_size=128,             # optional FP16 group-scale overhead (4.125 b/w -> 3.88x)
    accuracy_delta=-0.015,      # assumed change in the example task score
)
# Returns: CompressionResult with .compression_ratio, .compressed_size_gb,
#          .memory_savings_pct, .inference_speedup, .estimated_accuracy_delta
```

### Sustainability and Economics

```python
from mlsysim import Systems, Infrastructure
from mlsysim.solvers import SustainabilityModel, EconomicsModel

fleet = Systems.Clusters.Research_256

co2 = SustainabilityModel().solve(fleet, duration_days=30, datacenter=Infrastructure.Grids.Quebec, mfu=0.4)
# Returns: SustainabilityResult with .total_energy_kwh, .carbon_footprint_kg,
#          .water_usage_liters, .pue

tco = EconomicsModel().solve(fleet, duration_days=365, mfu=0.4)
# Returns: EconomicsResult with .tco_usd, .capex_usd, .total_opex_usd,
#          .opex_energy_usd, .carbon_footprint_kg
```

---

## Constraints and analysis tools

The `mlsysim.engine.walls.ALL_WALLS` registry groups the constraints and analysis tools by the quantity each one bounds.

| # | Wall / Solver | Quantity or mechanism |
|---|---------------|-----------|
| 1 | Compute | Peak FLOP/s ceiling of a single accelerator |
| 2 | Memory | HBM capacity and bandwidth ceilings |
| 3 | Software | Launch and framework overhead reduce the useful work completed per second |
| 4 | Serving | Prompt length and batch size determine whether computation or memory traffic limits each phase |
| 5 | Batching | Static batching wastes memory through KV-cache fragmentation |
| 6 | Streaming | Wafer-scale shifts bottleneck from HBM to injection interconnect |
| 7 | Tail Latency | P99 latency grows non-linearly as utilization approaches 1.0 |
| 8 | Ingestion | Storage I/O must supply data at the rate the accelerator consumes it |
| 9 | Transformation | CPU preprocessing cannot keep pace with accelerator throughput |
| 10 | Locality | Network topology limits bisection bandwidth between nodes |
| 11 | Complexity | Chinchilla scaling laws govern compute-optimal training |
| 12 | Reasoning | Inference-time compute scales with reasoning chain length |
| 13 | Fidelity | Compression trades model fidelity for efficiency |
| 14 | Communication | Distributed training requires synchronization across N nodes |
| 15 | Fragility | Component failures are inevitable at scale (MTBF/N) |
| 16 | Multi-tenant | Shared clusters introduce queueing delays |
| 17 | Capital | Total cost of ownership bounds what is economically feasible |
| 18 | Sustainability | Energy consumption converts to carbon and water footprint |
| 19 | Checkpoint | Periodic state saves impose I/O burst penalties on training MFU |
| 20 | Safety | Privacy and fairness guarantees impose computational overhead |
| 21 | Sensitivity | Identifies the binding constraint via numerical partial derivatives |
| 22 | Synthesis | Inverse Roofline: derive hardware specs from an SLA target |

---

## Looking up hardware and workloads

```python
from mlsysim import Hardware, Models

gpu = Hardware.Cloud.H100
print(gpu.peak_for_precision("fp16"), gpu.memory.capacity, gpu.memory.bandwidth)
model = Models.Language.Llama3_8B
print(model.name, model.parameters)
```

The [hardware registry](https://mlsysbook.ai/mlsysim/zoo/hardware.html)
and [model registry](https://mlsysbook.ai/mlsysim/zoo/models.html)
list the available entries.

---

## Textbook & Curriculum Cross-Links

See <https://mlsysbook.ai/mlsysim/curriculum-map.html> for direct links from every equation, wall, and solver to the corresponding *Machine Learning Systems* textbook chapter, interactive Marimo lab, and lecture slides.
