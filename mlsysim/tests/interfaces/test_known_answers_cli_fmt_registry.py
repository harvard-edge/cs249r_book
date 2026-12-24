"""Known answers for command results, formatted text, and registry digits."""
import json
from pathlib import Path

import pytest
import yaml
from typer.testing import CliRunner

import mlsysim
from mlsysim import Hardware, Infrastructure, Models
from mlsysim.cli.main import app
from mlsysim.cli.schemas import MlsysPlanSchema, _resolve_hardware
from mlsysim.fmt import fmt, fmt_count, fmt_percent_range, fmt_time
from mlsysim.core.units import Q_, ureg

ROOT = Path(mlsysim.__file__).parents[1]
runner = CliRunner()


def _plan(tmp_path, **changes):
    plan = yaml.safe_load((ROOT / "examples/yaml/test_fleet_plan.yaml").read_text())
    plan["workload"].update(batch_size=64, seq_len=128)
    for key, value in changes.items():
        plan[key] = {**plan.get(key, {}), **value} if isinstance(value, dict) else value
    path = tmp_path / "plan.yaml"
    path.write_text(yaml.safe_dump(plan))
    return path


def _eval(tmp_path, bound=None):
    changes = {"constraints": {"assert": [bound]}} if bound else {}
    r = runner.invoke(app, ["eval", str(_plan(tmp_path, **changes)), "-o", "json"])
    return r.exit_code, json.loads(r.stdout)


def test_assertion_bounds_are_inclusive_and_directional(tmp_path):
    """A metric equal to its max or min passes; crossing either fails with exit 3."""
    _, free = _eval(tmp_path)
    x = free["m_tco_usd"]
    name = "macro.tco_usd"
    for bound, violated in [({"max": x}, False), ({"min": x}, False), ({"max": x * 0.9}, True),
                            ({"min": x * 1.1}, True), ({"max": x * 1.1}, False), ({"min": x * 0.9}, False)]:
        code, out = _eval(tmp_path, {"metric": name, **bound})
        assert (code == 3) is violated, (bound, code)
        assert bool(out.get("violations")) is violated, bound


def test_assertion_on_an_unknown_metric_fails(tmp_path):
    """A misspelled metric must not pass a CI gate silently."""
    code, out = _eval(tmp_path, {"metric": "macro.no_such_metric", "max": 1})
    assert code == 3
    assert "not available" in out["violations"][0]


def test_serve_throughput_counts_the_batch():
    """One decode step makes one token per request, so 8 requests make 8 / ITL."""
    r = runner.invoke(app, ["serve", "Llama3_8B", "H100", "--batch-size", "8", "-o", "json"])
    d = json.loads(r.stdout)
    assert d["tokens_per_sec"] == pytest.approx(8 / (d["itl_ms"] / 1000), abs=0.06)


def test_batching_command_uses_every_accelerator_as_a_replica(tmp_path):
    """The command must match the solver called with the plan's 64 replicas, not 1."""
    from mlsysim.solvers import BatchingOptimizer

    path = _plan(tmp_path)
    s = MlsysPlanSchema.model_validate(yaml.safe_load(path.read_text()))
    kw = dict(model=s.model_obj, hardware=s.hardware_obj, seq_len=128, sla_latency_ms=1500, arrival_rate_qps=200,
              precision="fp16", efficiency=0.45)
    many = BatchingOptimizer().solve(num_replicas=64, **kw)
    one = BatchingOptimizer().solve(num_replicas=1, **kw)
    assert many.best_batch_size != one.best_batch_size
    r = runner.invoke(app, ["optimize", "batching", str(path), "--sla-ms", "1500", "--qps", "200", "-o", "json"])
    assert r.exit_code == 0
    assert json.loads(r.stdout)["best_batch_size"] == many.best_batch_size


def test_eval_optimize_and_placement_agree_on_one_plan(tmp_path):
    """Three commands read one plan, so step time, MFU and the price of a region must match."""
    from mlsysim import Models
    from mlsysim.solvers import DistributedModel

    path = str(_plan(tmp_path, workload={"name": "GPT2", "batch_size": 4096}))
    card = json.loads(runner.invoke(app, ["eval", path, "-o", "json"]).stdout)
    found = json.loads(runner.invoke(app, ["optimize", "parallelism", path, "-o", "json"]).stdout)
    plan = MlsysPlanSchema.model_validate(yaml.safe_load(Path(path).read_text()))

    def step(tp, pp, dp):
        """One step with gradients sent after the backward pass, as both commands assume."""
        return DistributedModel().solve(
            Models.Language.GPT2, plan.fleet_obj, batch_size=4096, seq_len=128, tp_size=tp, pp_size=pp,
            efficiency=plan.hardware.efficiency, microbatch_count=4096 // dp if pp > 1 else 1,
        ).step_latency_total.m_as("ms")

    assert card["p_step_latency"] == pytest.approx(step(1, 1, 64))
    assert float(found["best_step_time"].split()[0]) == pytest.approx(step(**found["best_config"]))

    from mlsysim.solvers import EconomicsModel, PlacementOptimizer
    from mlsysim import Infrastructure

    fleet = MlsysPlanSchema.model_validate(yaml.safe_load(Path(path).read_text())).fleet_obj
    mfu = card["p_mfu"]
    placed = json.loads(runner.invoke(app, ["optimize", "placement", path, "--region", "Quebec", "-o", "json"]).stdout)
    bill = EconomicsModel().solve(fleet, 14.0, grid=Infrastructure.Grids.Quebec, mfu=mfu)
    assert placed["objective_value"] == pytest.approx(bill.tco_usd + 100 * bill.carbon_footprint_kg / 1000)

    # Without --region the search covers every registered grid, Norway included.
    everywhere = json.loads(runner.invoke(app, ["optimize", "placement", path, "-o", "json"]).stdout)
    assert everywhere["objective_value"] <= placed["objective_value"]
    assert everywhere["objective_value"] == pytest.approx(PlacementOptimizer().solve(fleet, 14.0, mfu=mfu).objective_value)


def test_audit_relative_speed_is_below_one_for_a_slower_device():
    """A laptop or edge reference is slower than an H100, so its relative speed is < 1."""
    d = json.loads(runner.invoke(app, ["--output", "json", "audit", "--workload", "ResNet50"]).stdout)
    assert d["h100_relative_speed"] is not None
    assert 0 < d["h100_relative_speed"] < 1


def test_rack_member_gets_one_share_of_memory_bandwidth():
    """One of 72 accelerators owns 1/72 of the rack's bandwidth."""
    rack = _resolve_hardware("GB200_NVL72")
    plan = MlsysPlanSchema.model_validate({
        "version": "1.0", "name": "rack", "workload": {"name": "Llama3_8B"},
        "hardware": {"name": "GB200_NVL72", "accelerators": 72}})
    assert (plan.hardware_obj.memory.bandwidth * 72 / rack.memory.bandwidth).m_as("") == pytest.approx(1)


def test_plan_node_link_is_one_way():
    """H100 NVLink 4 is 18 links * 25 GB/s = 450 GB/s in each direction (900 total)."""
    plan = MlsysPlanSchema.model_validate({
        "version": "1.0", "name": "node", "workload": {"name": "Llama3_8B"},
        "hardware": {"name": "H100", "accelerators": 8}})
    assert plan.fleet_obj.node.intra_node_bw.m_as("GB/s") == pytest.approx(18 * 25)


def test_plan_rejects_a_total_that_contradicts_its_topology():
    """2 nodes * 8 accelerators = 16, not 32."""
    with pytest.raises(ValueError, match="must equal"):
        MlsysPlanSchema.model_validate({
            "version": "1.0", "name": "x", "workload": {"name": "Llama3_8B"},
            "hardware": {"name": "H100", "node_count": 2, "accelerators_per_node": 8, "accelerators": 32}})


def test_plan_rejects_a_node_size_with_no_count():
    """Eight accelerators a node says nothing about how many nodes to use."""
    with pytest.raises(ValueError, match="requires hardware.node_count or"):
        MlsysPlanSchema.model_validate({
            "version": "1.0", "name": "x", "workload": {"name": "Llama3_8B"},
            "hardware": {"name": "H100", "accelerators_per_node": 8}})


@pytest.mark.parametrize("hardware, message", [
    ({"accelerators": 1, "accelerators_per_node": 8}, "divisible"),
    ({"accelerators": 8, "intra_node_bw": "0 GB/s"}, "above zero"),
    ({"accelerators": 8, "fabric_bandwidth": "0 GB/s"}, "above zero"),
])
def test_plan_rejects_hardware_that_cannot_exist(hardware, message):
    """One accelerator does not fill a node of eight, and a dead link never finishes."""
    with pytest.raises(ValueError, match=message):
        MlsysPlanSchema.model_validate({
            "version": "1.0", "name": "x", "workload": {"name": "Llama3_8B"},
            "hardware": {"name": "H100", **hardware}})


def test_out_of_memory_error_exits_with_the_physics_code():
    """The documented exit code for a memory violation is 2."""
    from mlsysim.cli.exceptions import error_shield
    from mlsysim.core.exceptions import OOMError

    with pytest.raises(SystemExit) as stop:
        with error_shield("json"):
            raise OOMError("too big")
    assert stop.value.code == 2


def test_words_are_singular_only_at_one():
    """English uses the plural for fractions of a count and for 1.5."""
    assert str(fmt_count(0, label="request")).endswith("requests")
    assert str(fmt_time(1.5 * ureg.hour, ureg.hour, precision=1, style="word")).endswith("hours")


def test_trim_keeps_a_zero_that_carries_information():
    """2.04 is 2% from 2, beyond the 1% tolerance, so "2.0" keeps its decimal."""
    assert str(fmt(2.04, precision=1, trim_trailing_zeros=True)) == "2.0"


def test_percent_range_rejects_reversed_ends():
    """M157."""
    with pytest.raises(ValueError, match="hi >= lo"):
        fmt_percent_range(0.5, 0.2, precision=0)


# Published values, each beside its source. A wrong digit in the YAML fails here.
SPECS = [
    # M109 NVIDIA DGX B300 datasheet / M111 AMD MI300X data sheet / M116 NVIDIA H200 datasheet
    (lambda: Hardware.Cloud.B300.tdp, 1400, "W"),
    (lambda: Hardware.Cloud.MI300X.compute.precision_flops["fp32"], 163.4, "TFLOPs/s"),
    (lambda: Hardware.Cloud.H200.memory.bandwidth, 4.8, "TB/s"),
    # M118 PCIe 3.0: 8 GT/s * 16 lanes * 128/130 / 8 bits = 15.754 GB/s
    (lambda: Hardware.Cloud.V100.interconnect.bandwidth, 8e9 * 16 * 128 / 130 / 8 / 1e9, "GB/s"),
    # M121 Apple M3 Max (16-core CPU): LPDDR5-6400 on a 512-bit bus = 409.6 GB/s, sold as 400
    (lambda: Hardware.Workstation.MacBookM3Max.memory.bandwidth, 6400e6 * 512 / 8 / 1e9, "GB/s"),
    # M126 Meta Llama 3 model card: 15T+ training tokens
    (lambda: Models.Language.Llama3_70B.training_tokens, 15e12, "count"),
    # M128 MobileNetV1 1.0-224: 569M multiply-adds * 2
    (lambda: Models.Vision.MobileNetV1.inference_flops, 569e6 * 2, "flop"),
    # M129 one multiply and one add per parameter: 2 * 2.8B
    (lambda: Models.StateSpace.Mamba_2_8B.inference_flops, 2 * 2.8e9, "flop"),
    # M122 Jouppi et al. (2021), Table 2: FP32 multiply at 7 nm
    (lambda: Hardware.Tech.Op.FlopFp32_7nm.energy, 1.31, "pJ/flop"),
]


@pytest.mark.parametrize("get,value,unit", SPECS)
def test_published_spec(get, value, unit):
    assert get().m_as(unit) == pytest.approx(value, rel=0.03)


def test_published_grid_values():
    """The coal grid uses the IPCC AR5 lifecycle median for coal, 820 g/kWh.
    Iceland's registry PUE is 1.06, near the floor of 1 that free cooling approaches."""
    assert Infrastructure.Grids.Poland.carbon_intensity_g_kwh == pytest.approx(820)
    assert 1 < Infrastructure.Grids.Iceland.pue < 1.1


@pytest.mark.parametrize("bound", ["min", "max"])
def test_a_metric_that_is_not_a_number_breaks_its_bound(bound):
    from mlsysim.cli.schemas import ConstraintsConfig

    limits = ConstraintsConfig.model_validate({"assert": [{"metric": "energy", bound: 1}]})
    assert len(limits.violations({"energy": float("nan")})) == 1
    assert limits.violations({"energy": 1.0}) == []
