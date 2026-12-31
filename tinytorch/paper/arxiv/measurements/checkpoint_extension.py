"""Peak memory, time, and gradients of one training step with and without the
activation checkpointing extension. Run from the tinytorch folder:

    PYTHONPATH=$PWD python3 paper/arxiv/measurements/checkpoint_extension.py out.json COMMIT

Peak memory is what tracemalloc records above the level before the step (NumPy
reports its arrays to tracemalloc). Memory and time are measured in separate
passes because tracemalloc slows the program.
"""
import gc, json, platform, statistics, sys, time, tracemalloc
import numpy as np
from tinytorch.core.tensor import Tensor
from tinytorch.core.activations import ReLU
from tinytorch.core.layers import Linear
from tinytorch.core.losses import MSELoss
import tinytorch.core.autograd  # noqa: F401  (attaches the backward rules)
from tinytorch.extensions import LoRALinear, checkpoint
from tinytorch.core.optimizers import Adam

LAYERS, WIDTH, BATCH, SEGMENT, RUNS = 16, 32, 512, 4, 15


def build():
    r = np.random.default_rng(0)   # set the weights here: both arms must start alike
    layers = [Linear(WIDTH, WIDTH) for _ in range(LAYERS)]
    for l in layers:
        l.weight.data = (r.standard_normal((WIDTH, WIDTH)) * np.sqrt(2 / WIDTH)).astype(np.float32)
    params = [p for l in layers for p in l.parameters()]
    for p in params:
        p.requires_grad = True
    return layers, params


def step(layers, x, y, use):
    relu = ReLU()
    h = x
    for i in range(0, LAYERS, SEGMENT):
        def block(t, part=layers[i:i + SEGMENT]):
            for l in part:
                t = relu(l(t))
            return t
        h = checkpoint(block, h) if use else block(h)
    MSELoss()(h, y).backward()


def data():
    r = np.random.default_rng(1)
    return (Tensor(r.standard_normal((BATCH, WIDTH)).astype(np.float32), requires_grad=True),
            Tensor(r.standard_normal((BATCH, WIDTH)).astype(np.float32)))


def grads(params):
    return [np.array(p.grad.data if isinstance(p.grad, Tensor) else p.grad) for p in params]


res = {"config": dict(layers=LAYERS, width=WIDTH, batch=BATCH, segment=SEGMENT, runs=RUNS)}
kept = {}
for name, use in (("plain", False), ("checkpointed", True)):
    peaks = []
    for _ in range(3):
        layers, params = build(); x, y = data(); gc.collect()
        tracemalloc.start(); base = tracemalloc.get_traced_memory()[0]; tracemalloc.reset_peak()
        step(layers, x, y, use)
        peaks.append(tracemalloc.get_traced_memory()[1] - base); tracemalloc.stop()
        kept[name] = grads(params)
    res[name] = {"peak_bytes": peaks}
times = {"plain": [], "checkpointed": []}
for _ in range(RUNS):                       # alternate the two arms
    for name, use in (("plain", False), ("checkpointed", True)):
        layers, params = build(); x, y = data(); gc.collect()
        t = time.perf_counter(); step(layers, x, y, use); times[name].append(time.perf_counter() - t)
for k, v in times.items():
    res[k]["seconds"] = v; res[k]["median_seconds"] = statistics.median(v)
split = []                                  # share of a plain step spent in the forward pass
for _ in range(RUNS):
    layers, params = build(); x, y = data(); relu = ReLU(); t0 = time.perf_counter(); h = x
    for l in layers:
        h = relu(l(h))
    loss = MSELoss()(h, y); t1 = time.perf_counter(); loss.backward(); split.append((t1 - t0, time.perf_counter() - t1))
res["plain_forward_backward_seconds"] = split
res["forward_share"] = statistics.median(f / (f + b) for f, b in split)
res["max_abs_gradient_difference"] = float(max(np.abs(a - b).max() for a, b in zip(kept["plain"], kept["checkpointed"])))
res["max_abs_gradient"] = float(max(np.abs(a).max() for a in kept["plain"]))
res["gradients_identical"] = all(np.array_equal(a, b) for a, b in zip(kept["plain"], kept["checkpointed"]))
res["peak_ratio"] = statistics.median(res["checkpointed"]["peak_bytes"]) / statistics.median(res["plain"]["peak_bytes"])
res["time_ratio_of_medians"] = res["checkpointed"]["median_seconds"] / res["plain"]["median_seconds"]
res["time_ratio_each_run"] = [b / a for a, b in zip(times["plain"], times["checkpointed"])]

np.random.seed(0)
lora = LoRALinear(512, 512, rank=4); dense = Linear(512, 512)
n = lambda ps: int(sum(p.data.size for p in ps))
before = lora.weight.data.copy(); opt = Adam(lora.parameters(), lr=0.01)
xs = Tensor(np.random.randn(8, 512).astype(np.float32)); ys = Tensor(np.random.randn(8, 512).astype(np.float32))
losses = []
for _ in range(50):
    loss = MSELoss()(lora(xs), ys); losses.append(float(loss.data)); loss.backward(); opt.step(); opt.zero_grad()
res["lora"] = {"trained_parameters": n(lora.parameters()), "dense_parameters": n(dense.parameters()),
               "frozen_weight_unchanged": bool((before == lora.weight.data).all()),
               "loss_first": losses[0], "loss_last": losses[-1]}
res["tinytorch_commit"] = sys.argv[2]; res["machine"] = platform.platform(); res["python"] = platform.python_version(); res["numpy"] = np.__version__
res["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
json.dump(res, open(sys.argv[1], "w"), indent=1)
print({k: v for k, v in res.items() if k not in ("plain", "checkpointed")})
print({k: (res[k]["peak_bytes"], res[k]["median_seconds"]) for k in ("plain", "checkpointed")})
