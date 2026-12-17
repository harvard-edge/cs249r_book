import math
import json
from pathlib import Path

import pytest
from pydantic import ValidationError
from typer.testing import CliRunner

from mlsysim.cli.main import app
from mlsysim.cli.schemas import MlsysPlanSchema


ROOT = Path(__file__).resolve().parents[2]
runner = CliRunner()


def test_eval_json_sla_failure_is_single_json_object():
    result = runner.invoke(
        app,
        ["--output", "json", "eval", str(ROOT / "examples/yaml/test_assert_plan.yaml")],
    )

    assert result.exit_code == 3
    payload = json.loads(result.stdout)
    assert payload["status"] == "sla_failed"
    assert payload["violations"]
    assert "m_tco_usd" in payload


def test_optimize_parallelism_json_is_serializable():
    result = runner.invoke(
        app,
        ["--output", "json", "optimize", "parallelism", str(ROOT / "examples/yaml/test_fleet_plan.yaml")],
    )

    assert result.exit_code == 0
    payload = json.loads(result.stdout)
    assert payload["best_config"]
    assert isinstance(payload["top_candidates"], list)


def test_eval_accepts_command_local_output_option():
    result = runner.invoke(
        app,
        ["eval", "Llama3_8B", "H100", "-o", "json"],
    )

    assert result.exit_code == 0
    payload = json.loads(result.stdout)
    assert payload["scenario"] == "Llama3_8B on H100"
    assert payload["f_status"] == "PASS"


def test_eval_rejects_unknown_precision():
    result = runner.invoke(
        app,
        ["eval", "Llama3_8B", "H100", "--precision", "fp6", "-o", "json"],
    )

    assert result.exit_code == 1
    payload = json.loads(result.stdout)
    assert payload["status"] == "error"
    assert "precision 'fp6' is not supported" in payload["reason"]


def test_plan_builds_fleet_from_explicit_topology():
    schema = MlsysPlanSchema.model_validate(
        {
            "version": "1.0",
            "name": "Topology test",
            "workload": {"name": "Llama3_8B", "batch_size": 16},
            "hardware": {
                "name": "H100",
                "accelerators": 16,
                "accelerators_per_node": 4,
                "intra_node_bw": "400 GB/s",
                "fabric_bandwidth": "200 Gbit/s",
            },
        }
    )

    assert schema.fleet_obj.total_accelerators == 16
    assert schema.fleet_obj.count == 4
    assert schema.fleet_obj.node.accelerators_per_node == 4
    assert schema.fleet_obj.node.intra_node_bw.m_as("GB/s") == pytest.approx(400)
    assert schema.fleet_obj.fabric.bandwidth.m_as("Gbit/s") == pytest.approx(200)


def test_plan_builds_fleet_from_node_count_topology():
    schema = MlsysPlanSchema.model_validate(
        {
            "version": "1.0",
            "name": "Node count topology test",
            "workload": {"name": "Llama3_8B", "batch_size": 16},
            "hardware": {
                "name": "H100",
                "node_count": 2,
                "accelerators_per_node": 8,
                "fabric_bandwidth": "400 Gbit/s",
            },
        }
    )

    assert schema.hardware.total_accelerators == 16
    assert schema.fleet_obj.count == 2
    assert schema.fleet_obj.total_accelerators == 16


def test_plan_rejects_legacy_nodes_field():
    with pytest.raises(ValidationError, match="Extra inputs"):
        MlsysPlanSchema.model_validate(
            {
                "version": "1.0",
                "name": "Legacy nodes topology",
                "workload": {"name": "Llama3_8B"},
                "hardware": {
                    "name": "H100",
                    "nodes": 16,
                },
            }
        )


def test_plan_rejects_non_divisible_topology():
    with pytest.raises(ValidationError, match="total accelerators must be divisible"):
        MlsysPlanSchema.model_validate(
            {
                "version": "1.0",
                "name": "Bad topology",
            "workload": {"name": "Llama3_8B"},
            "hardware": {
                "name": "H100",
                "accelerators": 10,
                "accelerators_per_node": 4,
            },
        }
        )


def test_plan_rejects_unknown_fields():
    with pytest.raises(ValidationError, match="Extra inputs|extra_forbidden"):
        MlsysPlanSchema.model_validate(
            {
                "version": "1.0",
                "name": "Bad plan",
                "workload": {"name": "Llama3_8B", "stray_field": True},
                "hardware": {"name": "H100"},
            }
        )


def test_zoo_accepts_command_local_output_option():
    result = runner.invoke(app, ["zoo", "hardware", "-o", "json"])

    assert result.exit_code == 0
    payload = json.loads(result.stdout)
    assert "hardware" in payload
    assert payload["hardware"]


def test_zoo_models_accepts_polymorphic_workloads():
    result = runner.invoke(app, ["zoo", "models", "-o", "json"])

    assert result.exit_code == 0
    payload = json.loads(result.stdout)
    assert "models" in payload
    assert any(row["name"] == "Stable Diffusion v1.5" for row in payload["models"])
    dlrm = next(row for row in payload["models"] if row["name"] == "DLRM")
    assert dlrm["parameters"] is None


def test_audit_json_is_single_json_object():
    result = runner.invoke(app, ["audit", "-o", "json"])

    assert result.exit_code == 0
    payload = json.loads(result.stdout)
    assert payload["workload"] == "Llama3_8B"
    assert payload["reference_hardware"]
    assert "environment" in payload


def test_audit_rejects_unknown_workload():
    result = runner.invoke(app, ["audit", "--workload", "NoSuchModel", "-o", "json"])

    assert result.exit_code == 1
    payload = json.loads(result.stdout)
    assert payload["status"] == "error"
    assert "NoSuchModel" in payload["reason"]


def test_invalid_output_format_is_rejected():
    result = runner.invoke(app, ["eval", "Llama3_8B", "H100", "-o", "xml"])

    assert result.exit_code == 1
    assert result.stdout == ""
    assert "unsupported output format" in result.stderr


def test_serve_rejects_unsupported_html_output():
    result = runner.invoke(app, ["serve", "Llama3_8B", "H100", "-o", "html"])

    assert result.exit_code == 1
    assert result.stdout == ""
    assert "not supported by this command" in result.stderr


def test_serve_markdown_output_is_markdown_table():
    result = runner.invoke(app, ["serve", "Llama3_8B", "H100", "-o", "markdown"])

    assert result.exit_code == 0
    assert result.stdout.startswith("## Serving Analysis")
    assert "| TTFT (prefill) |" in result.stdout


def test_schema_accepts_command_local_output_option():
    result = runner.invoke(app, ["schema", "-o", "json"])

    assert result.exit_code == 0
    payload = json.loads(result.stdout)
    assert payload["type"] == "object"
    assert "model_obj" not in payload.get("properties", {})
    assert "hardware_obj" not in payload.get("properties", {})
    assert "fleet_obj" not in payload.get("properties", {})


def test_schema_rejects_markdown_output():
    result = runner.invoke(app, ["schema", "-o", "markdown"])

    assert result.exit_code == 1
    assert result.stdout == ""
    assert "not supported by this command" in result.stderr


def test_schema_rejects_unknown_type():
    result = runner.invoke(app, ["schema", "--type", "nope", "-o", "json"])

    assert result.exit_code == 1
    payload = json.loads(result.stdout)
    assert payload["status"] == "error"
    assert "Unknown schema type" in payload["reason"]


def test_zoo_without_category_lists_both():
    # 2026-06-06 UX fix: the CATEGORY argument is genuinely optional now
    # (--help always marked it optional, but the command used to error).
    # Omitting it renders both registries and exits 0.
    result = runner.invoke(app, ["zoo"])

    assert result.exit_code == 0
    assert "Hardware Zoo" in result.stdout
    assert "Models Zoo" in result.stdout


def test_zoo_without_category_prints_one_json_document():
    result = runner.invoke(app, ["zoo", "-o", "json"])
    assert result.exit_code == 0
    registries = json.loads(result.stdout)
    for name in ["hardware", "models"]:
        single = runner.invoke(app, ["-o", "json", "zoo", name])
        assert registries[name] == json.loads(single.stdout)[name]


@pytest.mark.parametrize("args", [
    ["--unknown"], ["misspelled-command"], ["eval", "Llama3_8B", "H100", "--unknown"],
    ["serve", "Llama3_8B"], ["optimize", "batching", "cluster.yaml"],
])
def test_usage_errors_have_a_distinct_exit_from_capacity_failures(args):
    invalid = runner.invoke(app, args)
    assert invalid.exit_code == 1
    assert "Usage:" in invalid.stderr


def test_quick_eval_over_capacity_returns_the_failed_scorecard():
    result = runner.invoke(app, ["eval", "Llama3_70B", "T4", "-o", "json"])
    assert result.exit_code == 2
    assert json.loads(result.stdout)["f_status"] == "FAIL"


def test_zoo_names_and_keys_resolve_to_the_displayed_entry():
    from mlsysim import Hardware, Models
    from mlsysim.cli.schemas import _resolve_hardware, _resolve_model

    result = runner.invoke(app, ["zoo", "-o", "json"])
    assert result.exit_code == 0
    payload = json.loads(result.stdout)
    for group, registry, resolve in (("hardware", Hardware, _resolve_hardware), ("models", Models, _resolve_model)):
        for row in payload[group]:
            target = getattr(getattr(registry, row["category"]), row["key"])
            assert resolve(row["key"]) is target
            assert resolve(row["name"]) is target


def test_workload_file_schema_validates_the_shipped_model_variants():
    from jsonschema import Draft202012Validator
    import yaml

    result = runner.invoke(app, ["schema", "--type", "workload"])
    assert result.exit_code == 0
    schema = json.loads(result.stdout)
    Draft202012Validator.check_schema(schema)
    validator = Draft202012Validator(schema)
    for source in (ROOT / "mlsysim/models/data").glob("*.yaml"):
        for key, entry in yaml.safe_load(source.read_text()).items():
            validator.validate({**entry, "__key__": key})

    bert = yaml.safe_load((ROOT / "mlsysim/models/data/language.yaml").read_text())["BERT_Base"]
    assert validator.is_valid({key: value for key, value in bert.items() if key != "__type__"})
    for invalid in ({"__type__": "UnknownWorkload"}, {"__type__": "CNNWorkload"}, {"misspelled_field": 1}):
        assert not validator.is_valid({**bert, **invalid})


def test_cli_reference_cluster_plan_has_a_feasible_parallel_layout(tmp_path):
    import re

    reference = (ROOT / "docs/cli-reference.qmd").read_text()
    section = reference.split("### YAML Cluster Evaluation", 1)[1]
    example = re.search(r"^```yaml\n(.+?)\n```$", section, re.MULTILINE | re.DOTALL)
    assert example is not None
    plan_path = tmp_path / "cluster.yaml"
    plan_path.write_text(example[1])
    result = runner.invoke(app, ["optimize", "parallelism", str(plan_path), "-o", "json"])
    assert result.exit_code == 0, result.stdout
    assert json.loads(result.stdout)["best_config"]


@pytest.mark.parametrize("bounds", [{}, {"max": float("nan")}, {"min": float("inf")}, {"min": 1, "max": 0}])
def test_assertions_require_finite_ordered_bounds(tmp_path, bounds):
    import yaml

    plan = yaml.safe_load((ROOT / "examples/yaml/test_fleet_plan.yaml").read_text())
    plan["constraints"] = {"assert": [{"metric": "performance.step_latency", **bounds}]}
    target = tmp_path / "plan.yaml"
    target.write_text(yaml.safe_dump(plan))
    result = runner.invoke(app, ["eval", str(target), "-o", "json"])
    assert result.exit_code == 1
    assert json.loads(result.stdout)["status"] == "error"


def test_fleet_plan_length_reaches_evaluation_and_layout_search(tmp_path):
    import yaml
    from mlsysim.solvers import DistributedModel, ParallelismOptimizer

    plan = yaml.safe_load((ROOT / "examples/yaml/test_fleet_plan.yaml").read_text())
    plan["workload"].update(batch_size=8, seq_len=32)
    plan["hardware"]["accelerators"] = 8
    target = tmp_path / "short.yaml"
    target.write_text(yaml.safe_dump(plan))
    schema = MlsysPlanSchema.model_validate(plan)
    kwargs = dict(model=schema.model_obj, fleet=schema.fleet_obj, batch_size=schema.workload.batch_size,
                  seq_len=schema.workload.seq_len, efficiency=schema.hardware.efficiency,
                  precision=schema.hardware.precision)
    evaluation = runner.invoke(app, ["eval", str(target), "-o", "json"])
    assert evaluation.exit_code == 2  # Llama 3 8B's replicated training state exceeds one H100.
    report = json.loads(evaluation.stdout)
    assert report["f_status"] == report["p_status"] == "FAIL"
    assert report["p_step_latency"] == pytest.approx(
        DistributedModel().solve(**kwargs).step_latency_total.m_as("ms")
    )
    optimized = runner.invoke(app, ["optimize", "parallelism", str(target), "-o", "json"])
    assert optimized.exit_code == 0
    assert json.loads(optimized.stdout)["best_mfu"] == pytest.approx(ParallelismOptimizer().solve(**kwargs).best_mfu)


def test_batch_search_with_unmet_sla_fails_without_recommending_a_batch(tmp_path):
    import yaml

    plan = yaml.safe_load((ROOT / "examples/yaml/test_fleet_plan.yaml").read_text())
    plan["workload"]["seq_len"] = 1
    target = tmp_path / "batch.yaml"
    target.write_text(yaml.safe_dump(plan))
    for output in ["json", "text"]:
        result = runner.invoke(app, ["optimize", "batching", str(target), "--sla-ms", "0.001",
                                     "--qps", "1", "-o", output])
        assert result.exit_code == 3
        if output == "json":
            assert json.loads(result.stdout)["is_feasible"] is False
        else:
            assert "No feasible batch" in result.stderr
            assert "Best Configuration" not in result.stdout


def test_one_accelerator_from_a_rack_uses_per_device_supply():
    from mlsysim.cli.schemas import _resolve_hardware

    rack = _resolve_hardware("GB200_NVL72")
    plan = MlsysPlanSchema.model_validate({
        "version": "1.0", "name": "one accelerator",
        "workload": {"name": "Llama3_8B"},
        "hardware": {"name": "GB200_NVL72", "accelerators": 1},
    })
    assert plan.hardware_obj.memory.capacity == rack.memory.capacity / rack.accelerator_count
    # The rack capacity is the sum of 72 x 186 GiB per GPU (NVIDIA's 13.4 TB label).
    assert math.isclose(plan.hardware_obj.memory.capacity.m_as("GiB"), 186.0, rel_tol=1e-12)
    assert plan.hardware_obj.compute.peak_flops == rack.compute.peak_flops / rack.accelerator_count


def test_audit_distinguishes_host_fallback_from_a_measured_device(monkeypatch):
    from mlsysim.cli.commands import audit

    monkeypatch.setattr(audit, "_get_gpu_info", lambda: ("unknown", "CPU/Generic"))
    resnet = runner.invoke(app, ["audit", "-w", "ResNet50", "-o", "json"])
    payload = json.loads(resnet.stdout)
    assert payload["reference_selection"] == "fallback"
    assert payload["throughput_unit"] == "samples/s"
    assert payload["h100_relative_speed"] > 0
    large = runner.invoke(app, ["audit", "-w", "Llama3_405B", "-o", "json"])
    assert json.loads(large.stdout)["h100_relative_speed"] is None


def test_html_scorecard_escapes_plan_label_and_displays_skipped_capacity(tmp_path):
    import yaml

    plan = yaml.safe_load((ROOT / "examples/yaml/test_fleet_plan.yaml").read_text())
    plan["name"] = "Training < budget & capacity"
    plan["workload"].update(name="GPT2_Small", batch_size=64)
    target = tmp_path / "report.yaml"
    target.write_text(yaml.safe_dump(plan))
    result = runner.invoke(app, ["eval", str(target), "-o", "html"])
    assert result.exit_code == 0
    assert "Training &lt; budget &amp; capacity" in result.stdout
    assert "Feasibility: SKIPPED" in result.stdout
