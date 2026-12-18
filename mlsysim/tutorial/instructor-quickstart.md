# Instructor Quick-Start Guide

This demonstration compares the time to transfer model weights with the time
to perform the arithmetic in one forward pass. Students can repeat the
calculation on a laptop.

## Set up the demonstration

```bash
python -m pip install mlsysim
python -c "import mlsysim; print(mlsysim.__version__)"
```

Record the installed version with the assignment so students can reproduce
the outputs.

## Compare two accelerators

```python
import mlsysim

model = mlsysim.Models.Language.Llama3_8B
a100 = mlsysim.Hardware.Cloud.A100
h100 = mlsysim.Hardware.Cloud.H100

for batch in (1, 256):
    a = mlsysim.Engine.solve(model, a100, batch_size=batch, precision="fp16", efficiency=0.5)
    h = mlsysim.Engine.solve(model, h100, batch_size=batch, precision="fp16", efficiency=0.5)
    print(batch, a.bottleneck, h.bottleneck, (a.latency / h.latency).m_as(""))

print("Bandwidth ratio", (h100.memory.bandwidth / a100.memory.bandwidth).m_as(""))
print("FP16 peak ratio", (h100.peak_for_precision("fp16") / a100.peak_for_precision("fp16")).m_as(""))
```

At batch size one, the weight transfer limits both accelerators. Ask the
class which hardware ratio explains the modeled speedup. Increasing the
batch size shares the weight read across more work. For an exercise about
specific prompt lengths and the KV cache, use `ServingModel`.

## Choosing exercises

| Week | Topic | mlsysim Exercise |
|------|-------|-----------------|
| 2 | Roofline Model | Batch-size sweep: find the compute↔memory crossover |
| 4 | LLM Serving | KV cache capacity: how many concurrent requests? |
| 6 | Quantization | Compress Llama-3 to INT4: what's the fleet impact? |
| 8 | Distributed Training | Scale from 8 to 256 GPUs: find the efficiency cliff |
| 10 | TCO & Carbon | Move training to Quebec: how much carbon saved? |
| 12 | Design Challenge | $5M budget, Llama-3 70B at 1000 QPS — design the fleet |

Worked solutions accompany the problems in
[exercises.md](exercises.md).

---

## What Students Need

- Python 3.10+
- `pip install mlsysim`
- No GPU required. No cloud account. Everything runs on a laptop CPU.
- See [prerequisites.md](prerequisites.md) for detailed setup.

## Teaching materials

| Material | File | Description |
|----------|------|-------------|
| Tutorial slides | `slides/tutorial_module*.tex` | Lecture slides with speaker notes |
| Exercises | `exercises.md` | Hands-on problems with expected answers |
| Cheat sheet | `cheatsheet.md` | Single-page reference (Iron Law + key equations) |
| Pre/post quiz | `assessment/quiz.md` | Questions with explanations of the answer choices |
| Backward design | `DESIGN.md` | Learning goals and teaching notes |
| Figures | `slides/images/svg/` | Diagrams of the roofline model and collective communication |

## Auto-Grading Hint

mlsysim returns typed Pydantic objects. You can auto-grade by checking:

```python
# Setup fixture + student's chosen batch size
model = mlsysim.Models.Language.Llama3_8B
hardware = mlsysim.Hardware.Cloud.H100
student_batch = 1

# Student submits their analysis
result = mlsysim.Engine.solve(model, hardware, batch_size=student_batch)

# Auto-grade: check the bottleneck label
assert result.bottleneck == "Memory", "Expected Memory-bound at batch=1"

# Auto-grade: check MFU is in the right range
assert 0.001 < result.mfu < 0.01, f"MFU {result.mfu:.3f} outside expected range"

# Auto-grade: check feasibility
assert result.feasible, "Model should fit on this hardware"
```

This works with Gradescope, nbgrader, or any Python-based autograder.

## Connecting the exercise to the textbook

The [chapter map](https://mlsysbook.ai/mlsysim/curriculum-map.html) pairs
worked examples with the chapters that introduce the relevant constraints.

## Getting Help

- **Issues:** [github.com/harvard-edge/cs249r_book/issues](https://github.com/harvard-edge/cs249r_book/issues) (use the mlsysim template)
- **Documentation:** [mlsysbook.ai/mlsysim](https://mlsysbook.ai/mlsysim)
- **Citation:** See CITATION.cff in the package root
