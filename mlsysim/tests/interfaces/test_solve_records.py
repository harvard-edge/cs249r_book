"""A saved calculation must carry its question, its sources, and its substitutions."""

import json

import pytest
from typer.testing import CliRunner

from mlsysim import Hardware, Models, Systems, record_solve, replay_record
from mlsysim.cli.main import app
from mlsysim.solvers import DistributedModel, ServingCapacityModel, ServingModel

runner = CliRunner()


def test_a_custom_device_survives_json_and_replays_to_the_same_answer():
    card = Hardware.Cloud.H100.model_copy(update={"name": "My GPU", "unit_cost": None})
    saved = record_solve(
        ServingCapacityModel(),
        model=Models.Language.Llama3_8B,
        hardware=card,
        qps=5,
        target_p99_latency_ms=20000,
        output_tokens=128,
    )
    loaded = json.loads(json.dumps(saved, allow_nan=False))
    assert loaded["inputs"]["hardware"]["value"]["name"] == "My GPU"
    assert loaded["inputs"]["max_seq_len"] > 0  # a default the caller never typed
    assert json.loads(replay_record(loaded).model_dump_json()) == loaded["result"]


def test_a_fleet_replays():
    saved = record_solve(
        DistributedModel(), model=Models.Vision.ResNet50, fleet=Systems.Clusters.Research_256, batch_size=2048
    )
    assert json.loads(replay_record(json.loads(json.dumps(saved))).model_dump_json()) == saved["result"]


def test_a_record_names_its_sources_and_substitutions():
    with pytest.warns(UserWarning, match="int4"):
        saved = record_solve(
            ServingModel(), model=Models.Language.Llama3_8B, hardware=Hardware.Cloud.H100, seq_len=512, precision="int4"
        )
    assert "int4" in saved["warnings"][0]
    assert saved["inputs"]["hardware"]["value"]["metadata"]["provenance"]["url"].startswith("https://")


@pytest.mark.parametrize("kind", ["os:system", "mlsysim.solvers:ServingModel", "subprocess:Popen"])
def test_a_record_cannot_build_anything_but_package_data(kind):
    saved = {"solver": "ServingModel", "inputs": {"model": {"type": kind, "value": {}}}}
    with pytest.raises(ValueError):
        replay_record(saved)
    with pytest.raises(ValueError):
        replay_record({"solver": "__file__", "inputs": {}})


def test_json_output_reports_a_precision_substitution_on_stdout():
    result = runner.invoke(app, ["serve", "Llama3_8B", "H100", "-p", "int4", "-o", "json"])
    assert result.exit_code == 0
    assert any("int4" in message for message in json.loads(result.stdout)["warnings"])
    clean = runner.invoke(app, ["serve", "Llama3_8B", "H100", "-o", "json"])
    assert "warnings" not in json.loads(clean.stdout)


@pytest.mark.parametrize(
    "command, near", [(["H10O"], "H100"), (["MyGPU"], "schema --type hardware")]
)
def test_an_unknown_device_error_says_what_to_do(command, near):
    result = runner.invoke(app, ["serve", "Llama3_8B", *command, "-o", "json"])
    assert result.exit_code == 1 and near in json.loads(result.stdout)["reason"]


PLAN = """
version: "1.0"
name: limits
workload: {name: GPT2, batch_size: 128, seq_len: 1024}
hardware: {name: H100, node_count: 8, accelerators_per_node: 8}
constraints:
  assert:
    - {metric: performance.step_latency, max: %s}
    - {metric: macro.tco_usd, max: 1}
"""


def test_layout_search_honors_the_plan_limits(tmp_path):
    plan = tmp_path / "plan.yaml"
    command = ["optimize", "parallelism", str(plan), "-o", "json"]
    plan.write_text(PLAN % 1e6)
    loose = runner.invoke(app, command)
    best = json.loads(loose.stdout)
    assert loose.exit_code == 0 and "violations" not in best
    assert "macro.tco_usd" in best["warnings"][0]
    steps = [float(c["step_time"].split()[0]) for c in best["top_candidates"]]
    assert steps[0] == min(steps)
    plan.write_text(PLAN % (steps[0] * 0.99))
    tight = runner.invoke(app, command)
    assert tight.exit_code == 3
    assert "performance.step_latency" in json.loads(tight.stdout)["violations"][0]


def test_layout_search_returns_a_slower_layout_when_only_that_one_meets_the_plan(tmp_path):
    plan = tmp_path / "plan.yaml"
    command = ["optimize", "parallelism", str(plan), "-o", "json"]
    plan.write_text(PLAN % 1e6)
    layouts = json.loads(runner.invoke(app, command).stdout)["top_candidates"]
    second = float(layouts[1]["step_time"].split()[0])
    assert second > float(layouts[0]["step_time"].split()[0])
    plan.write_text((PLAN % 1e6).replace("max: 1000000.0", f"min: {second * 0.9999999}"))
    result = runner.invoke(app, command)
    assert result.exit_code == 0
    assert json.loads(result.stdout)["best_config"] == layouts[1]["config"]


def test_a_record_holds_numpy_inputs_and_infinity():
    import numpy as np

    from mlsysim.core.units import Q_
    from mlsysim.solvers import AmdahlModel

    call = dict(model=Models.Language.Llama3_8B, hardware=Hardware.Cloud.H100, seq_len=512)
    saved = record_solve(ServingModel(), batch_size=np.int64(2), efficiency=np.float32(0.5), **call)
    assert json.loads(json.dumps(saved, allow_nan=False))["inputs"]["batch_size"] == 2
    limit = record_solve(AmdahlModel(), stages={"a": Q_("1 s"), "b": Q_("2 s")}, stage="a", speedup=float("inf"))
    again = replay_record(json.loads(json.dumps(limit, allow_nan=False)))
    assert json.loads(again.model_dump_json()) == limit["result"]


def test_a_record_refuses_what_it_cannot_rebuild():
    class Mine(type(Hardware.Cloud.H100)):
        pass

    card = Mine.model_validate(Hardware.Cloud.H100.model_dump())
    with pytest.raises(TypeError, match="outside mlsysim"):
        record_solve(ServingModel(), model=Models.Language.Llama3_8B, hardware=card, seq_len=64)


def test_serve_json_keeps_a_small_token_rate():
    result = json.loads(runner.invoke(app, ["serve", "Llama3_8B", "H100", "-e", "1e-7", "-o", "json"]).stdout)
    assert result["tokens_per_sec"] == pytest.approx(1000 / result["itl_ms"]) and result["tokens_per_sec"] > 0


def test_a_record_holds_a_layout_search_and_keeps_infinity():
    from mlsysim import Systems
    from mlsysim.solvers import ParallelismOptimizer, TailLatencyModel

    fleet = Systems.Clusters.Research_256.model_copy(update={"count": 1})
    call = dict(model=Models.Language.OPT_13B, fleet=fleet, batch_size=8)
    saved = json.loads(json.dumps(record_solve(ParallelismOptimizer(), **call), allow_nan=False))
    assert replay_record(saved).best_config == saved["result"]["best_config"]
    # 300 requests per second at 5 ms each overload one server.
    queue = record_solve(TailLatencyModel(), arrival_rate_qps=300, service_latency_ms=5)
    assert queue["result"]["slo_headroom_ratio"] == "inf"


def test_layout_search_reports_every_layout_it_priced():
    from mlsysim import Systems
    from mlsysim.solvers import ParallelismOptimizer

    fleet = Systems.Clusters.Research_256.model_copy(update={"count": 1})
    call = dict(model=Models.Language.OPT_13B, fleet=fleet, batch_size=8, seq_len=128)
    everything = ParallelismOptimizer().solve(**call)
    best = everything.best_mfu
    only = ParallelismOptimizer().solve(**call, accept=lambda layout: layout["mfu"] >= best)
    assert only.total_searched == everything.total_searched > len(only.top_candidates)


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        ("max: 1000000.0", "max: 0.0, max: 1000000.0", "duplicate"),
        ("max: 1000000.0", "max: true", "true/false"),
        ("batch_size: 128", "batch_size: true", "true/false"),
        ("seq_len: 1024", "seq_len: 01024", "YAML does not read"),
    ],
)
def test_a_plan_with_a_silent_mistake_is_rejected(tmp_path, old, new, message):
    text = PLAN % 1e6
    assert old in text
    plan = tmp_path / "plan.yaml"
    plan.write_text(text.replace(old, new, 1))
    for command in (["eval", str(plan)], ["optimize", "parallelism", str(plan)]):
        result = runner.invoke(app, command)
        assert result.exit_code == 1
        assert message in result.output


def test_single_device_plan_warns_when_generation_would_not_fit(tmp_path):
    plan = tmp_path / "plan.yaml"
    text = "version: '1.0'\nname: x\nworkload: {name: Llama3_8B, batch_size: 16, seq_len: %d}\nhardware: {name: H100}\n"
    for length, warned in ((128, False), (131072, True)):
        plan.write_text(text % length)
        result = runner.invoke(app, ["eval", str(plan), "-o", "json"])
        assert result.exit_code == 0, result.output
        assert any("KV cache" in w for w in json.loads(result.stdout).get("warnings", [])) is warned
