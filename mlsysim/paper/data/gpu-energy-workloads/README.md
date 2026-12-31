# GPU board energy on more workloads and a third GPU

This is a second declared test of MLSys·im's two device-power assumptions: rated
TDP, and `Engine.solve`'s energy-proportional rule, TDP × (0.30 + 0.70 ×
utilization). It uses the runner, protocol, trial counts, engine settings and
analysis of `../gpu-energy/`, whose README documents them. It adds Llama-2-7B
and Llama-2-13B, which use multi-head attention (one key-value head per query
head, where Llama-3.1-8B uses grouped-query attention), and Mixtral-8x7B, a
mixture-of-experts model that runs in bf16, its native format. It adds the H200
as a third GPU and measures Llama-3.1-8B and ResNet-50 training again on new
boards.

Apart from the new models and GPU, these runs differ from `../gpu-energy/` in
six ways:

- The seed is 2198 (it was 2193), so the random prompt tokens differ. The seed
  has nothing to do with the number of the pull request that added
  `../gpu-energy/`.
- Every configuration is held out, where the first plan marked six H100
  configurations as calibration rows.
- The configuration ids name the model, so `h100-llama-b1-p128` there is
  `h100-llama31-8b-b1-p128` here.
- A run measures its configurations in plan order. Here that goes through both
  prompt lengths at each batch size (batch 1 with 128 tokens, batch 1 with
  2,048, batch 8 with 128, and so on). `../gpu-energy/` went through the batch
  sizes at each prompt length.
- The container image was built again. Its base image had moved on, from
  Python 3.11.12 and glibc 2.36 to Python 3.11.18 and glibc 2.41, and 29
  unpinned packages (web and serialization libraries such as aiohttp, protobuf
  and pydantic) have other versions. vLLM, PyTorch, torchvision, Transformers,
  nvidia-ml-py, CUDA 12.4 and cuDNN are the same.
- Six of the 20 used runs report NVIDIA driver 620.70.06. Every run of
  `../gpu-energy/` reports 610.57.04.

The efficiencies are the `engine/empirical.py` anchors that `../gpu-energy/`
used: 0.5 for every language model (the Llama-3-8B decode anchor), and 0.13 and
0.26 for ResNet-50 training on the H100 and the A100. The H200 has no anchor, so
it uses the H100's 0.13, since the registry gives both the same 989 TFLOP/s
dense FP16 peak.

| File | Role |
| --- | --- |
| `plan.json` | The configuration matrix, declared before any run, with every efficiency and the questions the analysis answers. |
| `pilot-plan.json` | `plan.json` with two trials per configuration and a note saying so. The pilot runs used it. |
| `runs/<run-id>/` | One measurement session on one GPU, as in `../gpu-energy/`: a `manifest.json` that hashes the run's `trials.jsonl`. The `trials.jsonl` files are not committed (see `../README.md`). 28 manifests are committed. 20 runs are used and 8 are excluded, each with its reason in `summary.provenance.json`. |
| `summary.csv`, `summary.provenance.json`, `device_choice.csv` | Written from `mlsysim/` by `paper/scripts/analyze_gpu_energy.py --root paper/data/gpu-energy-workloads`. With the raw `trials.jsonl` files in place, the same command with `--check` replays them. `make publication-check` replays the raw trials of `../gpu-energy/` only. |

## Results (measured 2026-11-19)

**Runs.** 20 runs are used, two per model and GPU, and each of the 20 ran on
a different physical board (by NVML UUID). Every configuration has 20
measured trials (10 per run, after one warm-up), and none failed. One A100
board reports a 500 W power limit and the other five 400 W. `power_limits_w`
gives each row's limits, and only the A100 Llama-2-7B rows show 400/500. Six of
the 20 runs report NVIDIA driver 620.70.06. The other 14, like every run of
`../gpu-energy/`, report 610.57.04. Eight runs are kept and excluded:

- one container that Modal served with an `A100 80GB PCIe`, which the runner
  refused to measure;
- seven pilot runs, measured under `pilot-plan.json` (SHA-256
  `36f9d1c8864ebd9229a40a199e0fdf348cf4cd4549f59315f007a7bad6f88163`). The
  first pilot (`pilot-…`) measured Llama-2-7B on the H100, and Mixtral inference
  and ResNet-50 training on the H200. Its Llama-2-13B trials on the A100 and the
  H200 failed (see below). The second pilot (`pilot2-…`) measured Llama-2-13B on
  all three GPUs.

Figures below are ranges over the configurations in `summary.csv`. Energy
ratios are estimate over measured energy per unit of work.

The plan declared four questions. The answers:

1. **Decode power at low utilization.** For every model on every GPU, decode
   draws 65–98% of TDP while its FLOP utilization is 0.2–6%. Over the measured
   time, the proportional rule gives 0.32–0.46 of the measured decode energy,
   and TDP gives 1.02–1.54.
2. **Offsetting errors.** For the three dense models, `ServingModel`'s decode
   step is 0.49–0.73 of the measured one (0.59–0.72 on the H100, 0.63–0.73 on
   the A100, 0.49–0.64 on the H200). In all 54 dense decode rows the modeled
   step is shorter than the measured one and TDP is above the measured power.
   TDP over the modeled time gives 0.63–0.99 of the measured decode energy. In
   39 of the 54 rows it is closer to 1, by absolute difference, than either
   power assumption over the measured time: 16 of 18 on the H100, 13 of 18 on
   the A100 and 10 of 18 on the H200 (11 of 12 in `../gpu-energy/`). The 15
   other rows are at batch 8 or 16.
3. **Device choice.** `device_choice.csv` has 37 comparisons: prefill and
   decode for the six configurations of each dense model on three GPUs, plus
   ResNet-50 training. Over all 37, TDP over the measured time picks the
   meter's device 28 times, the proportional rule over the measured time 30
   times, and each modeled-time estimate 24 times. In 25 of the 37 the same
   device wins on every pairing of one board per GPU, and in all 25 it is the
   H200. The other 12 are prefill comparisons in which the H200 and the H100
   are the two lowest. In ten of them the two are within 0.25–1.4% of each
   other. In the other two, a single 128-token prompt with Llama-3.1-8B and
   with Llama-2-13B, the H100 uses 12% more on average, but one H100 board
   uses 0.3–0.4% less than one H200 board. On the 25:
   - TDP over the measured time picks the meter's device 23 times. The
     exceptions are Llama-2-7B prefill at batch 1 with a 128-token prompt,
     where it picks the A100, and Llama-2-13B prefill at batch 8 with
     128-token prompts, where the H100 is 0.6% faster and it picks the H100.
   - The proportional rule over the measured time picks it 24 times. It also
     picks the H100 for Llama-2-13B prefill at batch 8 with 128-token prompts.
   - Both modeled-time estimates favor the H200 for a single 128-token prompt
     on each dense model. Of these three prefill comparisons only Llama-2-7B's
     is among the 25. Reading the weights takes longer on the H100.
     At the other prompt lengths and batches, compute limits the modeled
     prefill time on both boards. They share the same FP16 compute peak,
     dispatch cost, power rating, and assumed efficiency, so the energy
     estimates tie. The analysis selects the first device in the plan on a tie.
     Among the 25 comparisons where every board pairing favors the H200,
     this tie rule accounts for all six misses by the proportional model
     and five by the rated-power model. The latter favors the A100 on
     ResNet-50 training. In these six comparisons, the H200 draws 1.1–6.8%
     less energy per unit of work than the H100.
4. **Mixtral-8x7B** (H200 only). The pattern depends on the batch size:
   - At batch 1, the modeled decode step is 1.68 of the measured one.
     `decode_step` reads all resident weights for a mixture-of-experts model
     (its docstring calls this conservative). Reading all 93.4 GB of weights
     in the measured step of 11.6 ms would take 8.0 TB/s, more than the H200's
     4.8 TB/s, so the engine reads less than all of them, as it would if it
     reads only the experts each token selects.
     The time and power errors compound, and TDP over the modeled time gives
     2.38–2.44 of the measured decode energy.
   - At batch 8 and 16, the modeled step is 0.68–0.94 of the measured one,
     and TDP over the modeled time gives 0.70–0.99, close to the dense
     models' 0.63–0.99.
   - The modeled prefill is 0.46–0.56 of the measured one above one 128-token
     prompt, and 0.19 at one 128-token prompt. `ServingModel` counts prefill
     FLOPs over the 12.9B active parameters, as `decode_step` does, so the
     modeled time and the utilization use the same FLOP count, as for the
     dense models.

**Prefill.** For the dense models above one 128-token prompt, prefill draws
99–104% of TDP on the H100 and 98–102% on the H200. On the A100 it draws
97–99%, apart from the Llama-2-7B rows. They are the only rows that include the
500 W board, and they draw 108–110% of the 400 W TDP. Prefill power is the
corrected energy over the corrected time (see `../gpu-energy/README.md`), so
its average can come out above the power limit, as on the H100 and the H200
here, and it is less certain than the power of a measured phase, most of all
for short prefills. TDP over the measured time gives 0.91–1.03 of the measured
energy, close to the 0.92–1.01 of `../gpu-energy/`.

**Idle** power with the workload resident is 18–21% of TDP on every GPU. The
proportional rule assumes 30%.

**Repeated configurations.** Llama-3.1-8B and ResNet-50 training were measured
again on new boards, with the new seed. The ratios below compare the two
`summary.csv` files. The pairing counts use each run's mean energy from
`trials.jsonl`, as `measured_every_run_pair` does.

- **A100.** The earlier pair of boards had 400 W and 500 W limits, and both
  new boards have 400 W. Energy per unit of work is within 1% of the earlier
  measurement for decode and training. For prefill it is 0.93–1.05 of it, and
  the time is 3–10% longer. That fits the first test, where the 500 W board
  ran large prefill faster for more energy.
- **H100.** Energy per unit of work is 0.91–0.99 of the earlier measurement.
  The time is 2–4% shorter for Llama-3.1-8B and 0.6% shorter for training.

For Llama-3.1-8B decode, the H100's energy relative to the A100's is 5–9% lower
than in `../gpu-energy/` in all six configurations. Three comparisons change
sides. In `../gpu-energy/` the H100 used 3.7–7.8% more energy than the A100,
and here:

- batch 1 with 128-token prompts: the A100 was lower on all four board
  pairings there, and the H100 is lower on all four here;
- batch 1 with 2,048-token prompts: the A100 was lower on three of four
  pairings there, and the H100 is lower on all four here;
- batch 16 with 128-token prompts: the A100 was lower on all four pairings
  there. Here the H100 is lower on two of four, and 0.6% lower on average.

At batch 8 the A100 is still lower on average, by 0.1% with 128-token prompts
and 1.0% with 2,048-token prompts, and the H100 is lower on two of four
pairings in each, where it was lower on none.

Within each test, the two H100 boards differ by 0.1–3.9% in Llama-3.1-8B
decode energy, but both new boards are 4.5–10% below both earlier ones. The two
tests also differ in seed, and one new H100 Llama-3.1-8B run used the newer
driver, so these two tests alone cannot say what caused the change.
`../gpu-energy-boards/` and `../gpu-energy-seeds/` measured more boards to find
out. On the same board, the seed changes decode energy by less than 1% on
average. The two H100 boards of `../gpu-energy/` used the most decode energy of
all 16 H100 runs in the four tests, in every configuration, and those runs also
differ from the later ones in date, container image and configuration order.
Over the eight H100 and eight A100 boards of the first three tests, no
Llama-3.1-8B decode configuration has the H100 or the A100 lower on every
pairing.

These results cover two boards per model and GPU, one engine (vLLM
0.6.4.post1), language models of 7B to 47B parameters on one GPU, Mixtral on
the H200 only, and ResNet-50 at one batch size, at the board boundary only. The
data do not test a scheduling decision.

## Changes made after measuring began

The plan, the runner and the protocol did not change. The launcher,
`paper/scripts/modal_gpu_energy.py`, had three fixes during the measurements:

- **Tokenizer.** In the first pilot, every Llama-2-13B trial failed because
  `NousResearch/Llama-2-13b-hf` has no `tokenizer.json` and the download step
  skipped its `tokenizer.model`. The download step now fetches
  `tokenizer.model` too, and the second pilot ran Llama-2-13B on all three
  GPUs.
- **Copies in the volume.** Each run also saves its files in the Modal volume,
  so a lost connection to the local client does not lose a run.
- **One container per run.** In the matrix launch, Modal ran queued runs in
  containers that had finished a run, and for each the launcher returned the
  files the container still held. On the H200, five run folders held the same
  Llama-2-7B run. On the A100, six folders held the same refusal from the one
  container that was served a PCIe card. These copies, four on the H200 and
  five on the A100, were removed before the analysis. GPU functions now use
  single-use containers, and each call writes to a fresh folder.

After the matrix launch, the A100 runs were launched again, and the four H200
runs whose folders held copies were measured again with the fixed launcher. The
second A100 launch ran before the single-use fix. Its six runs have six
different Modal task ids, six different boards, and commands that match their
folders, so none of them is a copy. That launch gave two runs on SXM4 boards for
every model.

After the last run, these launcher changes followed. None of them changes a
measurement.

- In a plan with more than one language model, every run folder now names its
  model.
- A failed copy to the volume no longer loses the run.
- The volume copy keeps the runner's exit code beside the run folder. Inside
  the folder it would make a run copied back from the volume fail
  verification. No committed run was copied back.
- The runner gets its configurations in plan order, as in `../gpu-energy/`.
  The committed runs listed training first. The runner measures training first
  either way, so only the command recorded in the manifest differs.

On 2026-12-31 the analysis was changed to take vLLM's extra decode step out of
prefill, as `../gpu-energy/README.md` describes. The prefill figures above are
the corrected ones.

## Running the measurements

From `mlsysim/`, after `modal setup`:

```sh
GPU_ENERGY_DATA=gpu-energy-workloads modal run --detach paper/scripts/modal_gpu_energy.py
PYTHONPATH=. python paper/scripts/analyze_gpu_energy.py --root paper/data/gpu-energy-workloads
```

Each language model gets its own run and container on each GPU, and ResNet-50
training joins the Llama-3.1-8B run. The committed runs came from these
launches on 2026-11-19:

```sh
# pilots, from a folder gpu-energy-workloads-pilot that held pilot-plan.json as plan.json
GPU_ENERGY_DATA=gpu-energy-workloads-pilot modal run paper/scripts/modal_gpu_energy.py --devices H100,A100,H200 --repeats 1 \
    --configs h200-mixtral-8x7b-b16-p2048,h200-llama2-13b-b16-p2048,h200-resnet50-train-b256,a100-llama2-13b-b16-p2048,h100-llama2-7b-b16-p2048 --label pilot
GPU_ENERGY_DATA=gpu-energy-workloads-pilot modal run paper/scripts/modal_gpu_energy.py --devices H100,A100,H200 --repeats 1 \
    --configs h100-llama2-13b-b16-p2048,a100-llama2-13b-b16-p2048,h200-llama2-13b-b16-p2048 --label pilot2
# the matrix, then the A100 runs again, then the four H200 runs again
GPU_ENERGY_DATA=gpu-energy-workloads modal run --detach paper/scripts/modal_gpu_energy.py
GPU_ENERGY_DATA=gpu-energy-workloads modal run --detach paper/scripts/modal_gpu_energy.py --devices A100
GPU_ENERGY_DATA=gpu-energy-workloads modal run --detach paper/scripts/modal_gpu_energy.py --devices H200 --repeats 1
```

The pilot runs were then moved into `runs/`. With the current launcher, every
run folder of this plan names its model, so `pilot-h100-…` would now be
`pilot-h100-llama2-7b-…`. The protocol, the boundary, the summary columns and
the device comparison are described in `../gpu-energy/README.md`.
