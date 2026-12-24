# MLSys·im Tutorial: Hands-On Exercises

The exercises compare analytical predictions for a workload as its hardware, batch size, or operating assumptions change. Run the setup and task blocks for each exercise together.

---

## Exercise 1: The Roofline Transition (Part 1: Single-Node Performance)

**Learning Objective:** Identify the batch size where a CNN workload transitions
from memory-bound to compute-bound on a datacenter GPU.

### Setup

```python
import mlsysim
from mlsysim import Engine, Hardware, Models

model = Models.Vision.ResNet50
hw    = Hardware.Cloud.A100
```

### Task

Sweep `batch_size` from 1 to 512 (powers of 2). For each, call
`Engine.solve()` and record the `bottleneck` field along with the
compute and memory latency components. Find the smallest batch size
where the compute term overtakes the memory term.

```python
for bs in [1, 2, 4, 8, 16, 32, 64, 128, 256, 512]:
    p = Engine.solve(model, hw, batch_size=bs, precision="fp16", efficiency=1.0)
    print(f"bs={bs:>4d}  bottleneck={p.bottleneck:<10s}  "
          f"T_compute={p.latency_compute.to('ms'):~P.3f}  "
          f"T_memory={p.latency_memory.to('ms'):~P.3f}  "
          f"throughput={p.throughput:~P.1f}")
```

### Question

At what batch size does ResNet-50's compute time overtake its memory time
on the A100? Compare `latency_compute` with `latency_memory` to find the
first compute-bound batch in the sweep.

### Hint

Watch for when `latency_compute > latency_memory`. The crossover is the
Roofline ridge point. The reported `bottleneck` field depends
on the overall arithmetic intensity calculation, so inspect both latency
components directly.

<details>
<summary><strong>Expected Answer</strong></summary>

ResNet-50 on the A100 is **memory-bound at batch sizes 1, 2, and 4** and **compute-bound from `batch_size=8`** (`T_compute = 0.210 ms` against `T_memory = 0.205 ms`). The sweep uses `efficiency=1.0`, the A100's peak rate. Every image adds arithmetic, but the batch reads the `51.1` MB of weights only once, so compute time grows faster than memory time. At `batch_size=512` the two are `13.456 ms` and `11.544 ms`.

Now rerun the sweep with `efficiency=0.5`. Compute takes twice as long, and ResNet-50 is compute-bound even at `batch_size=1`: a derated processor hides the transition. `Models.Language.Llama3_8B` reads far more bytes per operation. At `efficiency=1.0` it stays memory-bound through `batch_size=128` and becomes compute-bound at 256.

</details>

### Discussion

Why does this transition point matter for production deployment? Compare
ResNet-50 (compute-bound from batch_size=8) with Llama-3-8B (memory-bound
up to batch_size=128). What hardware characteristic should you optimize for
in each case: peak FLOP/s or memory bandwidth?

---

## Exercise 2: LLM Serving Capacity (Part 2: Serving and Inference)

**Learning Objective:** Determine how many concurrent LLM requests fit in
GPU memory, accounting for both model weights and KV-cache.

### Setup

```python
from mlsysim import Hardware, Models
from mlsysim.solvers import ServingModel

serving = ServingModel()
model   = Models.Language.Llama3_8B
hw      = Hardware.Cloud.H100
```

### Task

Sweep `batch_size` from 1 to 128 at `seq_len=4096`. Find the maximum
batch size where the serving result is still `feasible`.

```python
for bs in [1, 2, 4, 8, 16, 32, 64, 128]:
    r = serving.solve(model, hw, seq_len=4096, batch_size=bs, precision="fp16")
    print(f"bs={bs:>4d}  feasible={r.feasible}  "
          f"mem={r.total_memory_required:~P.1f}  "
          f"kv_cache={r.kv_cache_size:~P.1f}  "
          f"TTFT={r.ttft:~P.1f}  ITL={r.itl:~P.2f}")
```

### Question

How many concurrent Llama-3-8B requests can a single H100 (80 GiB / 85.9 GB) serve
at 4K context in FP16? What is the dominant memory consumer at that
maximum batch size: weights or KV-cache?

### Hint

H100 has 80 GiB (`85.9 GB`) HBM3. Llama-3-8B at FP16 is ~16 GB of weights.
Each request's KV-cache at 4096 tokens depends on the model's
layer count, head count, and head dimension.

<details>
<summary><strong>Expected Answer</strong></summary>

The maximum concurrent power-of-two batch size in the sweep is **128 requests** on the H100 (`80 GiB` = `85.90 GB` HBM3). At FP16, Llama-3-8B weights consume `14.96 GiB` (`16.06 GB`), and grouped-query attention (`H_kv = 8`) keeps each 4096-token request's KV-cache to `0.50 GiB` (`0.54 GB`). At `bs=128`, total memory reaches `78.96 GiB` (`84.78 GB`) — **KV-cache dominates** (`64.00 GiB` KV vs. `14.96 GiB` weights). Increasing concurrency past `bs=130` (e.g., `bs=136` at `82.96 GiB`) exceeds `80 GiB` HBM capacity and flips `feasible=False`.

</details>

### Discussion

What happens if you switch from FP16 to INT8 quantization? The weights
halve, but the KV-cache also shrinks. Which effect matters more for
concurrent serving capacity?

---

## Exercise 3: Quantization Trade-offs (Part 3: Compression and Efficiency)

**Learning Objective:** Quantify the memory savings and inference speedup
from INT4 quantization, and understand the accuracy trade-off.

### Setup

```python
from mlsysim import Engine, Hardware, Models
from mlsysim.solvers import CompressionModel

compress = CompressionModel()
model    = Models.Language.Llama3_8B
hw       = Hardware.Cloud.H100
```

### Task

Compare the FP16 baseline with INT4 quantization. Run the compression
model and then run `Engine.solve()` at both precisions.

```python
# Compare modeled storage with FP16 weights, including one FP16 scale per group.
result = compress.solve(
    model, hw, method="quantization", target_bitwidth=4,
    baseline_precision="fp16", group_size=128, accuracy_delta=-0.015,
)
print(f"Compression ratio:   {result.compression_ratio:.2f}x")
print(f"Original size:       {result.original_size_gb:~P.2f}")
print(f"Compressed size:     {result.compressed_size_gb:~P.2f}")
print(f"Memory savings:      {result.memory_savings_pct:.1f}%")
print(f"Inference speedup:   {result.inference_speedup:.2f}x")
print(f"Accuracy delta:      {result.estimated_accuracy_delta:+.1%}")

# Roofline comparison
fp16 = Engine.solve(model, hw, batch_size=1, precision="fp16", efficiency=0.5)
int4 = Engine.solve(model, hw, batch_size=1, precision="int4", efficiency=0.5)
print(f"\nFP16 latency: {fp16.latency:~P.2f}  bottleneck: {fp16.bottleneck}")
print(f"INT4 latency: {int4.latency:~P.2f}  bottleneck: {int4.bottleneck}")
```

### Question

What is the memory savings from the FP16 baseline to grouped INT4 (`group_size=128`) for Llama-3-8B?
Why is `accuracy_delta` passed explicitly rather than guessed from bitwidth alone? Does the compression ratio
become an equivalent speedup here, and why?

### Hint

`CompressionModel` measures compression ratio against `baseline_precision` (which defaults to `"fp32"`). With `baseline_precision="fp16"` and `group_size=128` (`16`-bit scale per `128` weights = `4.125` effective bits/weight), INT4 achieves `16 / 4.125 = 3.88x` (`4.00x` if `group_size=None`). Task degradation depends on the model and evaluation data. This example supplies an assumed accuracy delta. A measured accuracy curve can replace that assumption. The batch-one forward pass in this example is memory-bound, so reducing weight traffic reduces its estimated latency.

<details>
<summary><strong>Expected Answer</strong></summary>

- **Memory savings:** **74.2%** (`3.88x` compression with `group_size=128` FP16 block scales, reducing weights from `16.06 GB` to `4.14 GB`; `75.0%` / `4.00x` without group-scale metadata).
- **Accuracy delta:** The reported change in task score comes from the supplied `accuracy_delta=-0.015`. The storage calculation supplies no evidence about accuracy.
- **Inference speedup:** At `batch_size=1`, Llama-3-8B is **memory-bound**, so latency drops from `4.80 ms` (FP16) to `1.21 ms` (INT4, ~`3.98x` raw weight-read reduction on `Engine.solve`, or `3.88x` with group scales), under the modeled bandwidth limit. An implementation must also pay for unpacking and dequantization.

</details>

### Discussion

When would you choose INT8 over INT4? Consider a deployment where you
need <1% accuracy loss but also need to fit the model on a single GPU.
What is the optimal compression point?

---

## Exercise 4: Parallelism Strategy Search (Part 4: Distributed Training)

**Learning Objective:** Find the optimal 3D parallelism configuration
(TP x PP x DP) for training a 70B model on a 64-GPU cluster.

### Setup

```python
from mlsysim import Models
from mlsysim.solvers import ParallelismOptimizer

optimizer = ParallelismOptimizer()
model     = Models.Language.Llama3_70B
```

### Task

This exercise uses 64 GPUs, so build a custom fleet. Then run the optimizer.

```python
from mlsysim.systems.types import Fleet
from mlsysim.systems.registry import Nodes, Fabrics

fleet_64 = Fleet(
    name="64-GPU H100 Cluster",
    node=Nodes.DGX_H100,
    count=8,  # 8 nodes x 8 GPUs = 64
    fabric=Fabrics.InfiniBand_NDR
)

result = optimizer.solve(
    model, fleet_64,
    batch_size=512,
    precision="fp16",
    efficiency=0.4,
    overlap_comm=True
)

print(f"Best config:  {result.best_config}")
print(f"Best MFU:     {result.best_mfu:.3f}")
print(f"Best step time: {result.best_step_time:~P.1f}")
print(f"Configs explored: {result.total_searched}")

# Print top candidates
for c in result.top_candidates[:10]:
    cfg = c['config']
    print(f"  TP={cfg['tp']:>2d}  PP={cfg['pp']:>2d}  DP={cfg['dp']:>2d}  "
          f"MFU={c['mfu']:.3f}")
```

### Question

What is the optimal TP x PP x DP split for Llama-3-70B on 64 H100s at `batch_size=512`?
Why are `TP * PP < 16` splits eliminated outright, and why does `ParallelismOptimizer` keep `TP <= 8` within a single DGX node?

### Hint

Mixed-precision Adam requires `16 bytes/param` (`2 B` FP16 weights + `2 B` FP16 gradients + `12 B` FP32 master weights and moments), or `~1.03 TiB` (`1,130 GB`) of static training state for a `70.6B` model before activations! Without ZeRO sharding, `TP * PP` must be at least `16` just to fit in `80 GiB` HBM. Meanwhile, `TP` stays within a single DGX node (`TP <= 8` over NVLink at `450 GB/s` each way), while `ParallelismOptimizer` schedules one-sample pipeline microbatches (`M = batch_size // DP`) to shrink the pipeline bubble.

<details>
<summary><strong>Expected Answer</strong></summary>

The best layout is **TP=4, PP=16, DP=1**, with an MFU of `0.364` and a step time of
`19268.1 ms`. It is the highest modeled useful MFU among the feasible layouts tested.
Its step time includes communication and the pipeline bubble. Data
parallelism replicates the optimizer state; only tensor and pipeline
sharding reduce its per-device share in this example. A layout that passes
the static state check can still exceed device capacity when the solver adds
live activations and buffers. Tensor parallelism stays within a node to use
the faster local links. The first two rows tie at three digits: halving the pipeline depth and training two
replicas gives almost the same MFU. Both layouts with TP=8 fall to `0.340`.

</details>

### Discussion

What happens if you double the cluster to 128 GPUs? Does MFU go up or
down? Which parallelism dimension should absorb the extra GPUs?

---

## Exercise 5: Carbon Geography (Part 5: Sustainability)

**Learning Objective:** Quantify how datacenter location affects the
carbon footprint of a long training run.

### Setup

```python
from mlsysim import Infrastructure, Systems
from mlsysim.solvers import SustainabilityModel

sustain = SustainabilityModel()
fleet   = Systems.Clusters.Research_256  # 256 H100s
```

### Task

Compare a 30-day training run under the US-average and Quebec grid profiles.

```python
# US-average grid
r_va = sustain.solve(fleet, duration_days=30, datacenter=Infrastructure.Grids.US_Avg, mfu=0.4)
print(f"=== US Average Grid ===")
print(f"Energy:  {r_va.total_energy_kwh:~P,.0f}")
print(f"Carbon:  {r_va.carbon_footprint_kg:,.0f} kg CO2")
print(f"Water:   {r_va.water_usage_liters:,.0f} liters")

# Quebec (Hydro)
r_qc = sustain.solve(fleet, duration_days=30, datacenter=Infrastructure.Grids.Quebec, mfu=0.4)
print(f"\n=== Quebec (Hydroelectric) ===")
print(f"Energy:  {r_qc.total_energy_kwh:~P,.0f}")
print(f"Carbon:  {r_qc.carbon_footprint_kg:,.0f} kg CO2")
print(f"Water:   {r_qc.water_usage_liters:,.0f} liters")

print(f"\n=== Comparison ===")
print(f"Carbon reduction:  {(1 - r_qc.carbon_footprint_kg / r_va.carbon_footprint_kg) * 100:.1f}%")
print(f"Water reduction:   {(1 - r_qc.water_usage_liters / r_va.water_usage_liters) * 100:.1f}%")
```

### Question

How much carbon (in kg CO2) does moving from the US-average profile to Quebec save for
a 30-day training run on 256 H100s? What fraction of the total energy
is consumed by cooling and power delivery (not compute)?

### Hint

Quebec's carbon intensity in the registry is `20 gCO2/kWh` (hydro, cold-climate `PUE = 1.06`, `WUE = 0.0 L/kWh`) vs. US Average `429 gCO2/kWh` (mixed grid, `PUE = 1.12`, `WUE = 1.8 L/kWh`). `SustainabilityModel` scales chip power proportionally (`30%` idle TDP + `70% * MFU` dynamic TDP), applies `PUE` to facility electricity and carbon, and applies on-site `WUE` to pre-PUE IT energy (`74,834 kWh`).

<details>
<summary><strong>Expected Answer</strong></summary>

- **Energy:** At `mfu=0.4`, each H100 draws `406 W` (`0.30 + 0.70 * 0.40 = 58%` of `700 W` TDP), giving `74,834 kWh` of IT energy over 30 days. Facility energy is **`83,814 kWh`** on the US Average grid (`PUE = 1.12`, so `10.7%` of total facility energy goes to cooling and power delivery) vs. **`79,324 kWh`** in Quebec (`PUE = 1.06`, `5.7%` infrastructure overhead).
- **Carbon:** The US-average profile produces **`35,956 kg CO2`** vs. **`1,586 kg CO2`** in Quebec — saving **`34,370 kg CO2`** (**`95.6%` reduction**).
- **Water:** US Average evaporative cooling consumes **`134,701 liters`** (`74,834 kWh_IT * 1.8 L/kWh`) vs. **`0 liters`** in Quebec's cold-climate closed-loop cooling (**`100.0%` reduction**).

Nearly all of the carbon savings come from the grid's generation mix (`20` vs. `429 gCO2/kWh`), under the power and cooling assumptions used here.

</details>

### Discussion

If you also factor in cost (electricity price per kWh), does Quebec remain
the optimal choice? Use `EconomicsModel` to find out. What about the
network latency penalty if your team is in California?

---

## Exercise 6: Pareto-Optimal Serving (Part 6: Economics and Fleet Design)

**Learning Objective:** Given a fixed budget, find the serving configuration
that maximizes throughput while meeting latency SLAs.

### Setup

```python
from mlsysim import Hardware, Infrastructure, Models, Systems
from mlsysim.solvers import EconomicsModel, ServingModel
from mlsysim.systems.types import Fleet, Node, NetworkFabric
from mlsysim.systems.registry import Nodes, Fabrics

serving = ServingModel()
econ    = EconomicsModel()
model   = Models.Language.Llama3_8B
```

### Task

Compare three hardware options for serving Llama-3-8B at 4K context,
with a $1M annual budget and 128 output tokens per request. Assume full batches run back to back throughout the year.

```python
configs = [
    ("A100 cluster", Hardware.Cloud.A100, Nodes.DGX_A100, 20),   # ~20 nodes
    ("H100 cluster", Hardware.Cloud.H100, Nodes.DGX_H100, 8),    # ~8 nodes
    ("B200 cluster", Hardware.Cloud.B200, Nodes.DGX_B200, 4),     # ~4 nodes
]

for name, hw, node_template, n_nodes in configs:
    fleet = Fleet(
        name=name, node=node_template, count=n_nodes,
        fabric=Fabrics.InfiniBand_NDR, region=Infrastructure.Grids.US_Avg
    )
    # Economics: 365-day TCO
    tco = econ.solve(fleet, duration_days=365, mfu=0.3)

    # Approximate the batch duration using the final-context decode latency.
    r = serving.solve(model, hw, seq_len=4096, batch_size=32, precision="fp16")

    outputs = 128
    final = serving.solve(model, hw, seq_len=4096 + outputs - 1, batch_size=32, precision="fp16")
    if not final.feasible or tco.tco_usd >= 1_000_000:
        print(f"{name}: outside the memory or annual budget limit")
        continue
    batch_s = r.ttft.m_as("s") + (outputs - 1) * final.itl.m_as("s")
    total_gpus = fleet.total_accelerators
    requests_per_second = total_gpus * 32 / batch_s
    requests_per_year = requests_per_second * 365 * 24 * 3600
    cost_per_million = tco.tco_usd / requests_per_year * 1e6
    print(f"\n=== {name} ({total_gpus} GPUs) ===")
    print(f"  TCO:        ${tco.tco_usd:,.0f}")
    print(f"  TTFT:       {r.ttft:~P.1f}")
    print(f"  Final-context ITL: {final.itl:~P.2f}")
    print(f"  Requests/s: {requests_per_second:,.1f}")
    print(f"  Cost per million requests: ${cost_per_million:,.2f}")
    print(f"  Final context fits: {final.feasible}")
    print(f"  Peak modeled memory per GPU: {final.total_memory_required:~P.1f}")
```

### Question

With a $1M annual budget, which hardware generation provides the best
cost-per-request for Llama-3-8B serving? Is it always the newest GPU?

### Hint

Newer GPUs have higher unit cost but also higher bandwidth and FLOP/s.
The Pareto-optimal choice depends on whether serving is memory-bound
(bandwidth matters) or compute-bound (FLOP/s matter), and how many
GPUs the budget buys.

<details>
<summary><strong>Expected Answer</strong></summary>

The **B200 fleet is cheapest, at `$39.98` per million requests**, against `$57.71` for the
H100 fleet and `$97.94` for the A100 fleet. All three pass the budget and memory checks.
The newest accelerator wins here because its speed outweighs its price. A higher
B200 price could reverse the order, so try one. Each request pays the prefill time once and
then one interval for each remaining token. Averaging the annual bill over
decode-only throughput would give a different quantity. Idle periods,
partial batches, and queueing would also change the cost per request.

</details>

### Discussion

How does the analysis change if you add a latency SLA (e.g., ITL < 20ms)?
Does the Pareto-optimal choice shift when you constrain latency instead
of only minimizing cost?

---

## Exercise 7: TinyML SLA Feasibility (Part 7: Edge and TinyML)

**Learning Objective:** Determine whether a keyword-spotting CNN can meet
a real-time SLA on a microcontroller.

### Setup

```python
from mlsysim import Engine, Hardware, Models

model = Models.Tiny.DS_CNN
hw = Hardware.Tiny.nRF52840
```

### Task

Check if DS-CNN keyword spotting meets a 30ms latency SLA on the
nRF52840. Then explore what happens at different precisions and
efficiency levels.

```python
# Baseline: INT8 (native on Cortex-M4F)
p_int8 = Engine.solve(model, hw, batch_size=1, precision="int8", efficiency=0.3)
print(f"=== DS-CNN on nRF52840 (INT8) ===")
print(f"Latency:    {p_int8.latency:~P.2f}")
print(f"Bottleneck: {p_int8.bottleneck}")
print(f"Memory:     {p_int8.memory_footprint:~P.2f}")
print(f"Feasible:   {p_int8.feasible}")
print(f"Energy:     {p_int8.energy:~P.4f}")
print(f"Meets 30ms: {p_int8.latency.to('ms').magnitude < 30}")

# Compare: FP16 (no hardware support -- uses FP32 path)
p_fp16 = Engine.solve(model, hw, batch_size=1, precision="fp16", efficiency=0.1)
print(f"\n=== DS-CNN on nRF52840 (FP16 emulated) ===")
print(f"Latency:    {p_fp16.latency:~P.2f}")
print(f"Meets 30ms: {p_fp16.latency.to('ms').magnitude < 30}")

# Sweep efficiency to find the minimum required
for eff in [0.1, 0.2, 0.3, 0.4, 0.5]:
    p = Engine.solve(model, hw, batch_size=1, precision="int8", efficiency=eff)
    print(f"eff={eff:.1f}  latency={p.latency:~P.2f}  meets_30ms={p.latency.to('ms').magnitude < 30}")
```

### Question

Can DS-CNN meet a 30ms SLA on the nRF52840? If not, what is the binding
constraint, and what hardware or algorithmic change would close the gap?

### Hint

The nRF52840 has `128 MOPS` at INT8 and `64 MFLOP/s` at FP32. `Models.Tiny.DS_CNN`
has `200K` parameters and `20M` FLOPs per inference. Do the back-of-envelope math: `20M / (128M * efficiency)`.
Is this compute-bound or memory-bound?

<details>
<summary><strong>Expected Answer</strong></summary>

- **INT8 at `efficiency=0.3`:** DS-CNN inference takes **`521.33 ms`** on the nRF52840 (`520.83 ms` compute + `0.50 ms` dispatch tax), far exceeding the `30 ms` SLA. The workload is **compute-bound**: `20M FLOPs / (128 MOPS * 0.3) = 520.83 ms` vs. `0.78 ms` memory time (`200 KB` INT8 weights fit inside the nRF52840's `256 KiB` on-chip SRAM at `0.256 GB/s`, avoiding the `0.064 GB/s` Flash ceiling).
- **FP16 emulated (`efficiency=0.1`):** Slows to **`3,125.50 ms`** (`~3.13 s`) because the Cortex-M4F lacks native FP16 Tensor/SIMD units and falls back to the `64 MFLOP/s` FP32 path.
- **Energy:** Under the utilization-scaled power model (`15 mW` TDP), the modeled energy for one `521 ms` INT8 inference is **`3.99 mJ`**. Battery life also depends on invocation frequency, idle power, and battery capacity.
- **The gap:** Even at `efficiency=1.0`, raw INT8 compute takes `20M / 128M + 0.5 ms = 156.75 ms`, over `5x` slower than `30 ms`. Upgrading to `Hardware.Tiny.ESP32_S3` (`0.0024 TOPS` = `2.4 GOPS` vector INT8) brings latency down to **`28.78 ms`** at `efficiency=0.3`, meeting the `30 ms` real-time SLA.

</details>

### Discussion

How do the estimates distinguish
parameter count from work per inference and latency? Compare the predicted latency on `Hardware.Tiny.ESP32_S3` at `efficiency=0.3` with the same target.
What if you needed to run MobileNetV2? Try
`Engine.solve(Models.Vision.MobileNetV2, hw, ...)` and observe
the `feasible` field for the registered memory capacity.

---

## Exercise 8: Capstone: Fleet Design Under Constraints (Parts 1-7)

**Learning Objective:** Design a complete serving fleet for Llama-3-70B
at 1000 QPS, within a $5M annual budget, deployed across two regions.

### Setup

```python
from math import ceil

from mlsysim import Hardware, Infrastructure, Models
from mlsysim.solvers import (
    CompressionModel,
    EconomicsModel,
    ServingModel,
    SustainabilityModel,
)
from mlsysim.systems.types import Fleet
from mlsysim.systems.registry import Nodes, Fabrics

model    = Models.Language.Llama3_70B
serving  = ServingModel()
econ     = EconomicsModel()
sustain  = SustainabilityModel()
compress = CompressionModel()
```

### Task

Size a fleet for the following conditions. Use the US-average grid as a proxy for the US site.
- **Throughput:** 1000 QPS (queries per second) total across two regions
- **Latency:** ITL < 50ms per token
- **Budget:** < $5M annual TCO
- **Carbon:** < 500 tonnes CO2/year
- **Regions:** one US site and one Quebec site

**Step 1:** Determine per-GPU serving capacity (for interactive chat with 256-token prompts and 128-token responses).

```python
# Does Llama-3-70B fit on a single H100 at FP16 vs. INT4?
r_fp16 = serving.solve(model, Hardware.Cloud.H100, seq_len=256, batch_size=1, precision="fp16")
print(f"Single H100 (FP16): TTFT={r_fp16.ttft:~P.1f}  ITL={r_fp16.itl:~P.1f}  feasible={r_fp16.feasible}")

# Assume packed INT4 weights and KV entries. The example omits scale metadata.
c = compress.solve(
    model, Hardware.Cloud.H100, method="quantization", target_bitwidth=4,
    baseline_precision="fp16", accuracy_delta=-0.015,
)
print(f"INT4 compression: {c.compression_ratio:.2f}x ({c.compressed_size_gb:~P.1f})  accuracy_delta={c.estimated_accuracy_delta:+.1%}")

r = serving.solve(model, Hardware.Cloud.H100, seq_len=256, batch_size=32, precision="int4")
print(f"Single H100 (INT4, bs=32): TTFT={r.ttft:~P.1f}  ITL={r.itl:~P.1f}  feasible={r.feasible}")
```

**Step 2:** Estimate whole-request capacity. The prompt pass produces the first
output token. Each subsequent token reads a longer context. Use the
final-context ITL for all subsequent intervals as a conservative approximation
within this fixed-batch model.

```python
out_tokens = 128
batch_size = 32
final = serving.solve(model, Hardware.Cloud.H100, seq_len=256 + out_tokens - 1,
                      batch_size=batch_size, precision="int4")
if not final.feasible:
    raise ValueError("The final context exceeds accelerator memory")
batch_time_s = r.ttft.m_as("s") + (out_tokens - 1) * final.itl.m_as("s")
qps_per_gpu = batch_size / batch_time_s
gpus_needed = ceil(1000 / qps_per_gpu)
gpus_per_node = Nodes.DGX_H100.accelerators_per_node
nodes_needed = ceil(gpus_needed / gpus_per_node)
print(f"Full-batch service time: {batch_time_s:.2f} s, capacity: {qps_per_gpu:.2f} requests/s per GPU")
print(f"Minimum at full batches: {gpus_needed} GPUs, or {nodes_needed} whole nodes")
print(f"Final-context inter-token latency: {final.itl.to('ms'):~P.2f}")
```

**Step 3:** Check budget and carbon for each region split.

```python
for us_pct in [0.3, 0.5, 0.7]:
    # Reserve one spare node across the fleet.
    n_total = nodes_needed + 1
    n_us = round(n_total * us_pct)
    n_qc = n_total - n_us

    fleet_us = Fleet(name="US East", node=Nodes.DGX_H100, count=n_us,
                     fabric=Fabrics.InfiniBand_NDR, region=Infrastructure.Grids.US_Avg)
    fleet_qc = Fleet(name="Quebec", node=Nodes.DGX_H100, count=n_qc,
                     fabric=Fabrics.InfiniBand_NDR, region=Infrastructure.Grids.Quebec)

    tco_us = econ.solve(fleet_us, duration_days=365, mfu=0.3)
    tco_qc = econ.solve(fleet_qc, duration_days=365, mfu=0.3)
    co2_us = sustain.solve(fleet_us, duration_days=365, mfu=0.3)
    co2_qc = sustain.solve(fleet_qc, duration_days=365, mfu=0.3)

    total_tco = tco_us.tco_usd + tco_qc.tco_usd
    total_co2 = (co2_us.carbon_footprint_kg + co2_qc.carbon_footprint_kg) / 1000  # tonnes
    print(f"{n_us} US nodes / {n_qc} Quebec nodes:  "
          f"TCO=${total_tco:,.0f}  CO2={total_co2:.1f}t")
```

### Question

What is your recommended fleet configuration? How many total GPUs,
what regional split, and does INT4 quantization change your answer?

### Hint

Check the resident context at the end of generation, then compare the
final-context ITL with the latency target. Round the capacity requirement up
to a whole number of nodes before comparing annual costs and emissions.

<details>
<summary><strong>Expected Answer</strong></summary>

FP16 weights do not fit on one H100. The packed INT4 model does, with a batch of 32. If
every batch is full, one GPU serves `8.60 requests/s`, so the load needs **117 GPUs, or 15
whole nodes**. Reserving an
additional node provides aggregate capacity for a single-node outage
if traffic can move between sites. Of the tested placements, the split
with the most nodes in Quebec has the lowest modeled operational emissions: `65.9t` of CO2
for 5 US and 11 Quebec nodes, against `134.9t` for the reverse. The three totals differ by
about `$1,000`, so location decides the carbon and hardly touches the cost.
Operating throughout a whole-region outage would require enough capacity
in the surviving region to handle the entire request rate.

</details>

### Discussion

What are the failure modes of this design? What happens when a full
DGX node goes down in the Quebec region? How does the ReliabilityModel
inform your redundancy strategy? Should you over-provision by N+1 or N+2?

---

## Textbook & Curriculum Cross-Links

To pair each exercise above with its corresponding *Machine Learning Systems* textbook chapter, study sheet, and lecture slide deck, see the [Cross-Volume Physics & Chapter Map](https://mlsysbook.ai/mlsysim/curriculum-map.html).
