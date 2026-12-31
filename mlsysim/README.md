# MLSys·im

MLSys·im estimates how long a machine learning workload takes, how much
memory it occupies, and how those quantities change with the hardware.
It runs on a CPU. The hardware under study enters the calculation through
its specifications.

## A first calculation

Install the package with `python -m pip install mlsysim`. This example
compares the time to perform the arithmetic for an image batch with the
time to move its data through device memory.

```python
from mlsysim import Engine, Hardware, Models

for batch in (1, 32):
    profile = Engine.solve(
        model=Models.Vision.ResNet50,
        hardware=Hardware.Cloud.A100,
        batch_size=batch,
        precision="fp16",
        efficiency=1.0,
    )
    print(batch, profile.latency_compute.to("ms"), profile.latency_memory.to("ms"))
```

The example uses peak FP16 throughput. The large batch reuses the weights
across images. The ratio between arithmetic work and memory traffic therefore
changes with batch size. The larger time sets the roofline estimate before
launch overhead. For a particular implementation, the efficiency parameter
can be set from a measurement of sustained compute throughput.

The example sets `efficiency=1.0`, so its times are lower bounds. A real
batch-one run is slower.

The [getting-started guide](https://mlsysbook.ai/mlsysim/getting-started.html)
explains the returned quantities. The
[accuracy page](https://mlsysbook.ai/mlsysim/accuracy.html) compares estimates
with published measurements, and the
[calibration report](https://mlsysbook.ai/mlsysim/empirical-calibration.html)
lists the checks that ship with the package and the assumptions supplied to
each one.

## What it is and is not

MLSys·im is a first-principles estimator. Each answer follows from a short
formula and the published specifications of the model and the hardware, so a
student can redo it by hand. Its estimates are idealized. Compute and memory times are floors when `efficiency` is 1, and the default of 0.5 is a placeholder. They leave out
the time a server waits to fill a batch, the software overhead of a real
framework, and scheduling.

It is not a profiler, a benchmark, or a simulator that follows individual
requests. It has no measured error for a workload that nobody has timed. The
[accuracy page](https://mlsysbook.ai/mlsysim/accuracy.html) compares its estimates
with published measurements and reports the error in each case.

The package is alpha. Interfaces and defaults can change between minor
releases, and the [stability policy](https://mlsysbook.ai/mlsysim/api-stability.html)
says which ones.

## When to use something else

Use a measurement or a published benchmark such as MLPerf when a decision
depends on the number. Three research tools answer questions this package does
not, and its authors have checked each against real hardware or real runs.

- [Vidur](https://arxiv.org/abs/2405.05465) simulates LLM inference from
  profiled operator runtimes and a predictive model. It evaluates a workload
  under different batching and scheduling policies. Its authors report less
  than 9% error in latency.
- [LLMCompass](https://arxiv.org/abs/2312.03134) evaluates hardware designs
  for LLM inference, with a mapper and an area-based cost model. Its authors
  report an average error of 10.4% in operator latency and 4.1% in LLM
  inference latency against real hardware.
- [Calculon](https://github.com/calculon-ai/calculon) is an analytical model
  of LLM training and inference for studies that search hardware and software
  configurations together. Its repository includes a validation against
  Megatron runs on an A100 system.

## Choosing a model

| Question | Python interface |
| --- | --- |
| Which resource limits a batch on one device? | `Engine.solve` |
| How much memory does each training accelerator need? | `TrainingMemoryModel` |
| How does a parallel layout change training step time? | `DistributedModel` |
| How long do the first and subsequent output tokens take? | `ServingModel` |
| How many replicas can meet a request rate and latency target? | `ServingCapacityModel` |

Import the specialized models from `mlsysim.solvers`. The
[Python API guide](https://mlsysbook.ai/mlsysim/choosing-an-api.html)
describes their inputs and units. An estimate of device memory depends on
which tensors the solver includes. A serving latency estimate also depends
on the prompt length, batch size, and scheduling assumptions. Match these
inputs when comparing an estimate with a runtime trace.

## Command line

```bash
mlsysim zoo hardware
mlsysim eval ResNet50 A100 --batch-size 32
mlsysim --output json serve Llama3_8B H100 --seq-len 2048 --batch-size 1
```

A YAML plan records a workload and system configuration for repeated
evaluations. The [CLI reference](https://mlsysbook.ai/mlsysim/cli-reference.html)
covers its schema, constraints, and optimizer commands. The base package
includes the CLI. Install `mlsysim[viz]` for plotting or `mlsysim[opt]` for statistical tests and
the optional optimization backends.

## Development and model contracts

See [CONTRIBUTING.md](CONTRIBUTING.md) for an isolated installation, the package
layout, validation commands, and numerical-change review. The executable
[calibration report](docs/empirical-calibration.md) separates calibration checks
from comparisons that fit nothing. [RELEASE.md](RELEASE.md) describes the
release gates and packaging checks.

## How to Cite

If you use mlsysim in your research or teaching, please cite:

```bibtex
@software{mlsysim2026,
  author       = {Janapa Reddi, Vijay},
  title        = {{MLSys$\cdot$im}: First-Principles Infrastructure Modeling for Machine Learning Systems},
  year         = {2026},
  url          = {https://mlsysbook.ai/mlsysim},
  version      = {0.4.1},
  institution  = {Harvard University}
}
```

## Contributors

The following contributors maintain the package, documentation, and examples.

**Legend:** Bug Hunter · Code Contributor · Documentation Contributor · Design Contributor · Idea Contributor · Code Reviewer · Test Engineer · Tool Builder

<!-- ALL-CONTRIBUTORS-LIST:START - Do not remove or modify this section -->
<!-- prettier-ignore-start -->
<!-- markdownlint-disable -->
<table width="100%" style="width:100%">
  <tbody>
    <tr>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/profvjreddi"><img src="https://avatars.githubusercontent.com/profvjreddi?v=4?s=80" width="80px;" alt="Vijay Janapa Reddi"/><br /><sub><b>Vijay Janapa Reddi</b></sub></a><br />🧑‍💻 🎨 ✍️ 🧠 maintenance</td>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/prawalpokharel"><img src="https://avatars.githubusercontent.com/u/57414987?v=4?v=4?s=80" width="80px;" alt="Prawal Pokharel"/><br /><sub><b>Prawal Pokharel</b></sub></a><br />🪲 🧑‍💻 🎨 ✍️ 🔎 🧪 🛠️</td>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/Shashank-Tripathi-07"><img src="https://avatars.githubusercontent.com/u/178375647?v=4?v=4?s=80" width="80px;" alt="Rocky"/><br /><sub><b>Rocky</b></sub></a><br />🪲 🧑‍💻 🎨 ✍️ 🔎</td>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/Shakhtar-Sankur"><img src="https://avatars.githubusercontent.com/u/312389772?v=4?v=4?s=80" width="80px;" alt="Sankur Kundu"/><br /><sub><b>Sankur Kundu</b></sub></a><br />🪲 🧑‍💻 ✍️ 🧠 🧪</td>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/farhan523"><img src="https://avatars.githubusercontent.com/u/62025759?v=4?v=4?s=80" width="80px;" alt="Farhan Asghar"/><br /><sub><b>Farhan Asghar</b></sub></a><br />🪲 🧑‍💻 🎨 ✍️</td>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/Nishitha-Rajesh"><img src="https://avatars.githubusercontent.com/u/222974421?v=4?v=4?s=80" width="80px;" alt="Nishitha-Rajesh"/><br /><sub><b>Nishitha-Rajesh</b></sub></a><br />🪲 🧑‍💻 ✍️ 🛠️</td>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/aadityansha06"><img src="https://avatars.githubusercontent.com/u/96714228?v=4?v=4?s=80" width="80px;" alt="Aadityansha "/><br /><sub><b>Aadityansha </b></sub></a><br />🪲 🧑‍💻 🧪</td>
    </tr>
    <tr>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/ShivtejG236"><img src="https://avatars.githubusercontent.com/u/91597404?v=4?v=4?s=80" width="80px;" alt="Shivtej Gaikwad"/><br /><sub><b>Shivtej Gaikwad</b></sub></a><br />🪲 🧑‍💻 🧪</td>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/kjlintong"><img src="https://avatars.githubusercontent.com/u/40327910?v=4?v=4?s=80" width="80px;" alt="Tong Lin"/><br /><sub><b>Tong Lin</b></sub></a><br />🧑‍💻 ✍️ 🧪</td>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/lynnyulinlin-debug"><img src="https://avatars.githubusercontent.com/u/252566641?v=4?v=4?s=80" width="80px;" alt="lynnyulinlin-debug"/><br /><sub><b>lynnyulinlin-debug</b></sub></a><br />🪲 🧑‍💻 🧠</td>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/ningy904-debug"><img src="https://avatars.githubusercontent.com/u/230598091?v=4?v=4?s=80" width="80px;" alt="ningy904-debug"/><br /><sub><b>ningy904-debug</b></sub></a><br />🪲 🧑‍💻 🧪</td>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/theharshyadhav"><img src="https://avatars.githubusercontent.com/u/272161845?v=4?v=4?s=80" width="80px;" alt="Harsh Yadav"/><br /><sub><b>Harsh Yadav</b></sub></a><br />🪲 🧑‍💻 🧪</td>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/Honorllq"><img src="https://avatars.githubusercontent.com/u/96655721?v=4?v=4?s=80" width="80px;" alt="Honorllq"/><br /><sub><b>Honorllq</b></sub></a><br />🪲 🧑‍💻 🧪</td>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/asgalon"><img src="https://avatars.githubusercontent.com/u/45242704?v=4?v=4?s=80" width="80px;" alt="Peter Koellner"/><br /><sub><b>Peter Koellner</b></sub></a><br />🪲 ✍️</td>
    </tr>
    <tr>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/hzeljko"><img src="https://avatars.githubusercontent.com/hzeljko?v=4?s=80" width="80px;" alt="Zeljko Hrcek"/><br /><sub><b>Zeljko Hrcek</b></sub></a><br />🧑‍💻</td>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/nyxst4ck"><img src="https://avatars.githubusercontent.com/u/289980115?v=4?v=4?s=80" width="80px;" alt="nyxst4ck"/><br /><sub><b>nyxst4ck</b></sub></a><br />✍️</td>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/arashmparsa"><img src="https://avatars.githubusercontent.com/u/236871152?v=4?v=4?s=80" width="80px;" alt="Arash Mehrabi Parsa"/><br /><sub><b>Arash Mehrabi Parsa</b></sub></a><br />🪲</td>
    </tr>
  </tbody>
</table>

<!-- markdownlint-restore -->
<!-- prettier-ignore-end -->

<!-- ALL-CONTRIBUTORS-LIST:END -->

**Recognize a contributor:** Comment on any issue or PR:
```text
@all-contributors please add @username for code, doc, ideas, or bug
```

---

## License

**Code:** [Apache License 2.0](LICENSE.md). It is free for commercial and non-commercial use, with a patent grant and an attribution requirement.

**Registry data:** The hardware, model, system, and infrastructure specifications that ship inside the package are distributed under the same Apache License 2.0 as the code. The values are quoted from the vendor documents and papers named in each entry's provenance record. Product names are trademarks of their owners.

**Documentation:** [Creative Commons Attribution-NonCommercial-ShareAlike 4.0 (CC-BY-NC-SA-4.0)](https://creativecommons.org/licenses/by-nc-sa/4.0/). The tutorials and prose on [mlsysbook.ai/mlsysim](https://mlsysbook.ai/mlsysim) are teaching materials that accompany the *Machine Learning Systems* textbook. The textbook itself is published by MIT Press under CC BY-NC-ND 4.0.

The two licenses are separate on purpose. The Python package is permissively licensed so that engineers and researchers can use it anywhere, including commercially. The documentation keeps a non-commercial license to prevent its republication as a paid course or textbook.

Copyright &copy; 2026 Vijay Janapa Reddi and MLSys·im contributors.
