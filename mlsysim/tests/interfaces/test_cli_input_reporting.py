"""The CLI names the input that is wrong and prints user text as written."""

import yaml
from typer.testing import CliRunner

from mlsysim.cli.main import app

runner = CliRunner()


def plan(tmp_path, **changes):
    data = {
        "version": "1.0", "name": "Plan [draft] A",
        "workload": {"name": "Llama3_8B", "batch_size": 1},
        "hardware": {"name": "H100"},
    }
    data.update(changes)
    path = tmp_path / "plan.yaml"
    path.write_text(yaml.safe_dump(data))
    return str(path)


def test_brackets_in_names_are_printed_literally(tmp_path):
    result = runner.invoke(app, ["eval", plan(tmp_path)])
    assert "Plan [draft] A" in result.stdout, result.output
    bad = runner.invoke(app, ["eval", "[/b]", "H100"])
    assert bad.exit_code == 1 and "[/b]" in bad.stderr
    bad = runner.invoke(app, ["-o", "markdown", "eval", "[/b]", "H100"])
    assert bad.exit_code == 1 and "[/b]" in bad.stderr
    missing = runner.invoke(app, ["-o", "markdown", "eval", "plan[draft].yaml"])
    assert missing.exit_code == 1 and "plan[draft].yaml" in missing.stderr


def test_flags_cannot_silently_lose_to_a_plan_file(tmp_path):
    result = runner.invoke(app, ["eval", plan(tmp_path), "--batch-size", "64"])
    assert result.exit_code == 1 and "--batch-size" in result.stderr


def test_validation_errors_name_the_field(tmp_path):
    result = runner.invoke(app, ["eval", plan(tmp_path, workload={"batch_size": 1})])
    assert result.exit_code == 1 and "workload." in result.stderr


def test_text_scorecard_reports_latency_and_throughput():
    result = runner.invoke(app, ["eval", "ResNet50", "H100"])
    assert " ms" in result.stdout and "samples/s" in result.stdout


def test_negative_carbon_tax_is_rejected(tmp_path):
    result = runner.invoke(app, ["optimize", "placement", plan(tmp_path), "--carbon-tax", "-5"])
    assert result.exit_code == 1
