"""The command line names what it computed and what a plan is missing."""

import json

import pytest
from typer.testing import CliRunner

from mlsysim.cli.main import app

runner = CliRunner()
WORKLOAD = "workload: {name: GPT2, batch_size: 128, seq_len: 1024}\n"
HARDWARE = "hardware: {name: H100, node_count: %d, accelerators_per_node: 1}\n"


def _eval(tmp_path, body):
    plan = tmp_path / "plan.yaml"
    plan.write_text('version: "1.0"\nname: plan\n' + body)
    return runner.invoke(app, ["eval", str(plan), "-o", "json"])


def test_a_one_accelerator_plan_says_it_covers_a_forward_pass(tmp_path):
    one = json.loads(_eval(tmp_path, WORKLOAD + HARDWARE % 1).stdout)
    assert any("one forward pass" in w and "one token per sample" in w for w in one["warnings"])
    two = json.loads(_eval(tmp_path, WORKLOAD + HARDWARE % 2).stdout)
    assert not any("one forward pass" in w for w in two.get("warnings", []))


@pytest.mark.parametrize("body, missing", [
    (WORKLOAD, "'hardware'"), (HARDWARE % 1, "'workload'"), ("", "'workload' or 'hardware'"),
])
def test_a_plan_with_a_missing_block_names_it(tmp_path, body, missing):
    result = _eval(tmp_path, body)
    assert result.exit_code == 1
    assert f"no {missing} block" in json.loads(result.stdout)["reason"]


def test_a_batch_that_does_not_fit_has_no_token_rate():
    # 128 caches of 8,192 tokens need 137 GB. An H100 has 86 GB.
    result = runner.invoke(app, ["serve", "Llama3_8B", "H100", "-s", "8192", "-b", "128", "-o", "json"])
    assert result.exit_code == 2
    assert json.loads(result.stdout)["tokens_per_sec"] is None
    text = runner.invoke(app, ["serve", "Llama3_8B", "H100", "-s", "8192", "-b", "128"])
    assert "unavailable" in text.stdout
