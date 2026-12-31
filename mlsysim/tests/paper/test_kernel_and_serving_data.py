"""The README tables of paper/data/gpu-kernels and paper/data/public-serving match their CSV files."""

import csv
from pathlib import Path

import pytest

DATA = Path(__file__).resolve().parents[2] / "paper" / "data"


def rows(name):
    with open(DATA / name, encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def table(folder, first_header):
    """The README table whose first header cell is ``first_header``, as {first cell: other cells}."""
    lines = (DATA / folder / "README.md").read_text(encoding="utf-8").splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith(f"| {first_header} |"))
    out = {}
    for line in lines[start + 2:]:
        if not line.startswith("|"):
            break
        first, *rest = [cell.strip() for cell in line.strip("|").split("|")]
        out[first] = rest
    return out


def percent(value):
    value = 100 * float(value)
    return f"{value:.0f}%" if value >= 9.95 else f"{value:.1f}%"


def test_bandwidth_and_rates():
    shown = table("gpu-kernels", "GPU")
    rates = {(r["device"], r["precision"]): r["efficiency"] for r in rows("gpu-kernels/compute_rates.csv")}
    data = rows("gpu-kernels/bandwidth.csv")
    assert set(shown) == {r["device"] for r in data}
    for r in data:
        cells = [r["cards"], f"{float(r['read_gbs']):,.0f}", percent(r["read_over_registry"])]
        for precision in ("fp32", "tf32", "bf16", "fp8"):
            value = rates.get((r["device"], precision))
            cells.append("n/a" if value is None else f"{float(value):.2f}" if value else "no entry")
        assert shown[r["device"]] == cells


def test_time_errors_and_labels():
    shown = {name.lower(): cells for name, cells in table("gpu-kernels", "Kernels").items()}
    data = {(r["group"].lower(), r["prediction"]): r for r in rows("gpu-kernels/prediction_errors.csv")
            if r["device"] == "all"}
    assert set(shown) == {group for group, _ in data}
    for group, cells in shown.items():
        registry, measured = data[group, "registry"], data[group, "measured inputs"]
        assert cells == [f"{int(registry['points']):,}", percent(registry["median_abs_error"]),
                         percent(measured["median_abs_error"])]
    text = " ".join((DATA / "gpu-kernels" / "README.md").read_text(encoding="utf-8").split())
    total = next(r for r in rows("gpu-kernels/labels.csv") if r["device"] == "all")
    far, registry_far, measured_far, near, registry_near, measured_near = (int(v) for k, v in total.items() if k != "device")
    assert f"right bound on {registry_far:,} of {far:,}. With the measured inputs it is right on all {measured_far:,}." in text
    assert f"On the {near} points closer to the knee" in text
    assert f"right on {registry_near} ({registry_near / near:.0%})" in text
    assert f"right on {measured_near} ({measured_near / near:.0%})" in text


def test_fixed_cutoff_baseline():
    """The README's simple rule, scored from the measured knees over the study's token counts."""
    tokens = sorted([2**i for i in range(14)] + [48, 96, 192, 384, 768])
    knees = [float(r["measured_m"]) for r in rows("gpu-kernels/knees.csv")]
    text = " ".join((DATA / "gpu-kernels" / "README.md").read_text(encoding="utf-8").split())

    def score(cutoff):
        far, near = [], []
        for knee in knees:
            for m in tokens:
                (near if knee / 2 <= m <= 2 * knee else far).append((m < cutoff) == (m < knee))
        return sum(far), len(far), sum(near), len(near)

    far, far_total, near, near_total = score(256)
    assert (far_total, near_total) == (2040, 544)
    assert f"right on all {far:,} far points and on {near} ({near / near_total:.0%}) of the {near_total} near ones" in text
    for cutoff in (192, 128):
        far, _, near, _ = score(cutoff)
        assert f"{far:,} and {near}" in text


def test_attention_and_large_kernels_within_25_percent():
    data = {(r["device"], r["group"]): r for r in rows("gpu-kernels/prediction_errors.csv")
            if r["prediction"] == "measured inputs"}
    data_center = [data[gpu, "prefill attention"] for gpu in ("H100", "H200", "B200", "B300", "A100")]
    assert sum(int(r["points"]) for r in data_center) == 120
    assert all(float(r["share_within_25pct"]) == 0 for r in data_center)
    assert f"{float(data['all', 'decode attention']['share_within_25pct']):.0%}" == "39%"
    assert f"{float(data['all', 'matrix multiply, M from 1,024']['share_within_25pct']):.0%}" == "99%"


def test_a100_power_limits():
    shown = table("gpu-kernels", "Power limit")
    data = {(r["power_limit_w"], r["quantity"]): r for r in rows("gpu-kernels/a100_power_limits.csv")}
    for limit in ("400", "500"):
        cells = [data[limit, "efficiency fp32"]["cards"], f"{float(data[limit, 'read bandwidth, GB/s']['median']):,.0f}"]
        cells += [f"{float(data[limit, f'efficiency {p}']['median']):.2f}" for p in ("fp32", "tf32", "fp16", "bf16")]
        assert shown[f"{limit} W"] == cells
    for precision in ("tf32", "fp16", "bf16"):
        assert float(data["400", f"efficiency {precision}"]["max"]) < float(data["500", f"efficiency {precision}"]["min"])


def test_serving_all_devices():
    shown = table("public-serving", "Inputs")
    data = {(r["variant"], r["metric"]): r for r in rows("public-serving/summary.csv") if r["grouping"] == "all"}
    labels = {"As shipped": "V0", "With the time per layer": "V1", "And uBenchX bandwidth": "V2",
              "And efficiency fitted on serving data": "V3", "And the prefills between decode steps": "S1"}
    assert list(shown) == list(labels)
    for label, cells in shown.items():
        variant = labels[label]
        want = []
        for metric in ("TPOT", "TTFT"):
            r = data[variant, metric]
            want += [f"{float(r['predicted_over_measured']):.2f}", percent(r["median_abs_error"])]
        assert cells == want


@pytest.mark.parametrize("metric", ["TPOT", "throughput per GPU", "TTFT"])
def test_serving_with_kernel_inputs(metric):
    shown = {name.lower(): cells for name, cells in table("public-serving", "Metric").items()}
    data = {r["variant"]: r for r in rows("public-serving/kernel_inputs.csv")
            if r["metric"] == metric and r["concurrency"] == "all"}
    errors = [percent(data[variant]["median_abs_error"]) for variant in ("V0", "V1", "V2", "V3", "V4")]
    assert shown[metric.lower()] == [data["V2"]["rows"], *errors]
