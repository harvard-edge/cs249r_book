"""The TP decode README, the math page and the paper quote numbers from paper/data/gpu-tp-decode."""

import csv
import re
import statistics
import sys
from pathlib import Path

import pytest

from mlsysim import Hardware, Models
from mlsysim.solvers import ServingModel

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "paper" / "data" / "gpu-tp-decode"
MATH_PAGE = ROOT / "docs" / "math.qmd"
LAYERS = {"llama31_8b": 32, "llama2_13b": 40, "llama31_70b": 80}


def read(name: str) -> list[dict]:
    with (DATA / f"{name}.csv").open() as stream:
        return list(csv.DictReader(stream))


@pytest.fixture(scope="module")
def readme() -> str:
    return (DATA / "README.md").read_text(encoding="utf-8")


@pytest.mark.parametrize(
    "gpu, pod, workload, version, cell",
    [
        ("H100", "H100-A", "llama31_8b", "0.6.4.post1", "f1"),
        ("H200", "H200", "llama31_8b", "0.6.4.post1", "f1"),
        ("A100", "A100", "llama31_8b", "0.6.4.post1", "f1"),
        ("H100", "H100-A", "llama31_70b", "0.6.4.post1", "descriptive-v064"),
        ("H100", "H100-A", "llama31_8b", "0.35.0", "descriptive-v035"),
        ("H100", "H100-A", "llama31_70b", "0.35.0", "descriptive-v035"),
    ],
)
def test_fixed_cost_table(readme, gpu, pod, workload, version, cell):
    runs = [r for r in read("host_share") if (r["pod_type"], r["workload"], r["cell"], r["batch"]) == (pod, workload, cell, "1")
            and r["run"] in ("1", "2")]
    assert len(runs) == 2
    for r in runs:
        assert float(r["a_ms"]) == pytest.approx(float(r["a_h_ms"]) + float(r["a_g_ms"]), abs=1e-4)
    total, wait, busy = (", ".join(f"{float(r[c]):.2f}" for r in runs) for c in ("a_ms", "a_h_ms", "a_g_ms"))
    layer = ", ".join(f"{1000 * float(r['a_g_ms']) / LAYERS[workload]:.0f}" for r in runs)
    model = {"llama31_8b": "Llama-3.1-8B", "llama31_70b": "Llama-3.1-70B"}[workload]
    assert f"| {model} | {gpu} | {version} | {total} | {wait} | {busy} | {layer} µs |" in readme


@pytest.mark.parametrize(
    "version, cell, group, count, text",
    [
        ("v064", "f1", "13B and 70B, batch 1, TP 2 to 8", 18, "5.6% (16%) | 52% (85%) | 47% (72%)"),
        ("v064", "f1", "8B, batch 1, TP 2 to 8", 6, "12% (19%) | 72% (88%) | 66% (75%)"),
        ("v035", "descriptive-v035", "70B, batch 1, TP 2 to 8", 10, "7.3% (9.2%) | 33% (48%) | 30% (37%)"),
        ("v035", "descriptive-v035", "8B, batch 1, TP 1", 2, "0.4% (0.4%) | 25% (25%) | 25% (25%)"),
    ],
)
def test_layer_time_table(readme, version, cell, group, count, text):
    fits = [float(r["a_ms"]) for r in read("host_share") if (r["pod_type"], r["workload"], r["cell"], r["batch"])
            == ("H100-A", "llama31_8b", cell, "1") and r["run"] in ("1", "2")]
    layer_ms = statistics.fmean(fits) / LAYERS["llama31_8b"]
    rows = [r for r in read("layer_cost") if r["version"] == version and r["group"] == group]
    assert len(rows) == count
    with_layers, alone, with_allreduce = [], [], []
    for r in rows:
        modeled = float(r["p1_serving_ms"]) + layer_ms * LAYERS[r["workload"]]
        with_layers.append(abs(modeled / float(r["itl_ms"]) - 1))
        alone.append(abs(float(r["p1_serving_ms"]) / float(r["itl_ms"]) - 1))
        with_allreduce.append(abs(float(r["p2_composed_ms"]) / float(r["itl_ms"]) - 1))
        assert modeled == pytest.approx(float(r["p1_and_layers_ms"]), rel=1e-4)

    quoted = re.findall(r"[\d.]+", text)
    measured = [100 * f(e) for e in (with_layers, alone, with_allreduce) for f in (statistics.median, max)]
    assert quoted == [f"{m:.{len(q.partition('.')[2])}f}" for q, m in zip(quoted, measured, strict=True)]
    line = next(line for line in readme.splitlines() if line.endswith(f"| {text} |"))
    assert f"| {layer_ms:.3f} |" in line and f"{count} steps" in line


def test_other_cpu_model(readme):
    waits = [float(r["a_h_ms"]) for r in read("host_share") if (r["pod_type"], r["cell"]) == ("H100-B", "f1")
             and r["run"] in ("1", "2")]
    assert f"gave {waits[0]:.2f} and {waits[1]:.2f} ms for 8B" in readme


@pytest.mark.skipif(not MATH_PAGE.is_file(), reason="The docs are distributed with the repository")
def test_math_page_example():
    """ServingModel's step for Llama-3.1-8B on one H100, with and without the measured layer time."""
    page = MATH_PAGE.read_text(encoding="utf-8")
    measured = statistics.fmean(float(r["itl_ms"]) for r in read("layer_cost")
                                if r["version"] == "v035" and r["group"] == "8B, batch 1, TP 1")

    def step(layer_overhead_ms: float) -> float:
        result = ServingModel().solve(Models.Language.Llama3_8B, Hardware.Cloud.H100, seq_len=384,
                                      layer_overhead_ms=layer_overhead_ms)
        return result.itl.to("ms").magnitude

    assert f"takes {measured:.2f} ms" in page
    layer_ms = {}
    for version, cell in (("v064", "f1"), ("v035", "descriptive-v035")):
        fits = [float(r["a_ms"]) for r in read("host_share") if (r["pod_type"], r["workload"], r["cell"], r["batch"])
                == ("H100-A", "llama31_8b", cell, "1") and r["run"] in ("1", "2")]
        layer_ms[version] = round(statistics.fmean(fits) / LAYERS["llama31_8b"], 3)
    new = layer_ms["v035"]
    assert f"gives {step(0.0):.2f} ms by default and {step(new):.2f} ms with\n`layer_overhead_ms={new}`" in page
    assert f"gives {layer_ms['v064']}," in page
    assert step(0.0) < measured < step(new)


def test_paper_sentence_fails_when_the_data_stop_supporting_it(monkeypatch, readme):
    monkeypatch.syspath_prepend(str(ROOT / "paper" / "scripts"))
    import paper_scenarios

    values = paper_scenarios.tp_decode_fixed_cost()
    assert values["share"]["collective"] == pytest.approx(0.211, abs=0.001)
    by_run = sorted(100 * run["collective"] for run in values["share_by_run"])
    assert f"AllReduces are {by_run[0]:.0f} to {by_run[1]:.0f}% of the fixed GPU time" in readme

    real = csv.DictReader

    def slow_host(stream):
        for row in real(stream):
            if row.get("cell") == "descriptive-v035":
                row["a_h_ms"] = row["a_ms"]
            yield row

    monkeypatch.setattr(paper_scenarios.csv, "DictReader", slow_host)
    with pytest.raises(ValueError, match="no longer support"):
        paper_scenarios.tp_decode_fixed_cost()
    sys.modules.pop("paper_scenarios", None)
