"""Execute the documented public entry points without importing private helpers."""

from math import isclose
from pathlib import Path
import re

import pytest

from mlsysim import Hardware, Q_
from mlsysim.engine.evaluation import SystemEvaluation
from mlsysim.engine.results import ServingResult
from mlsysim.engine.engine import PerformanceProfile


def test_python_api_guide_examples_execute():
    """Keep the onboarding examples and their documented result types usable."""
    guide = Path(__file__).parents[2] / "docs" / "choosing-an-api.qmd"
    examples = re.findall(r"```\{python\}\n(.*?)\n```", guide.read_text(), re.DOTALL)
    assert len(examples) == 3, "Review result contracts when adding an API example."
    results = []
    for source in examples:
        namespace = {}
        exec(compile(source, str(guide), "exec"), namespace)
        results.append(namespace)

    assert isinstance(results[0]["profile"], PerformanceProfile)
    assert isinstance(results[1]["serving"], ServingResult)
    assert isinstance(results[2]["scorecard"], SystemEvaluation)
    assert results[0]["profile"].latency.check("[time]")
    assert results[1]["serving"].itl.check("[time]")
    assert results[1]["serving"].kv_cache_size.check("byte")


def test_code_walkthrough_reaches_the_documented_result_contract():
    guide = Path(__file__).parents[2] / "docs" / "code-walkthrough.qmd"
    examples = re.findall(r"```\{python\}\n(.*?)\n```", guide.read_text(), re.DOTALL)
    assert len(examples) == 1
    namespace = {}
    exec(compile(examples[0], str(guide), "exec"), namespace)
    assert type(namespace["case"]).__name__ == "ServingScenario"
    assert isinstance(namespace["result"], ServingResult)
    assert namespace["result"].itl.check("[time]")
    # The walkthrough names physical owners, not compatibility __module__ values.
    paths = re.findall(r"\|[^\n]+\| `([^`]+\.py)` \|", guide.read_text())
    engine = Path(__file__).parents[2] / "mlsysim" / "engine"
    assert len(paths) == 4
    for path in paths:
        assert (engine / path).is_file(), f"Walkthrough source moved: {path}"
    catalog = engine / paths[0]
    assert "Llama3_70B_ServingH100 =" in catalog.read_text()


def visible_examples(name):
    """Run a page as a reader would, without hidden Quarto setup."""
    guide = Path(__file__).parents[2] / "docs" / name
    if not guide.suffix:
        guide = guide.with_suffix(".qmd")
    blocks = re.findall(r"^```(?:python|\{python\})\n(.*?)^```", guide.read_text(), re.M | re.S)
    namespace = {}
    for block in blocks:
        if "#| echo: false" not in block:
            exec(compile(block, str(guide), "exec"), namespace)
    return namespace


def test_reader_can_follow_the_plotted_tutorials():
    pyplot = pytest.importorskip("matplotlib.pyplot", reason="Tutorial plotting uses the viz extra.")
    try:
        for name in ["tutorials/00_hello_roofline", "tutorials/01_memory_wall"]:
            assert visible_examples(name)["fig"].axes
    finally:
        pyplot.close("all")


def test_contributor_guide_runs_its_extension_and_tests():
    namespace = visible_examples("extending-the-engine")
    efficiency = namespace["results"]["PowerEfficiencyModel"]
    assert efficiency.flops_per_watt.m_as("TFLOP/s/W") > 0
    namespace["test_power_efficiency_h100"]()
    namespace["test_power_efficiency_no_tdp"]()


def test_documented_efficiency_sweep_exercises_both_roofline_regimes(capsys):
    visible_examples("accuracy")
    rows = [line.strip("|").split("|") for line in capsys.readouterr().out.splitlines()]
    compute, memory = rows[2:]
    assert "ResNet" in compute[0] and "Llama" in memory[0]
    assert float(compute[1].split()[0]) > float(compute[2].split()[0])
    assert memory[1].strip() == memory[2].strip()


def test_training_search_tutorial_finds_a_feasible_sla_candidate():
    examples = visible_examples("tutorials/12_design_space_exploration")
    assert examples["six_second_result"] is None
    unrestricted = examples["result"]["best_result"]["DistributedModel"]
    constrained = examples["sla_result"]["best_result"]["DistributedModel"]
    assert unrestricted.node_profile.feasible and constrained.node_profile.feasible
    assert constrained.step_latency_total.m_as("s") <= 8 < unrestricted.step_latency_total.m_as("s")
    assert constrained.scaling_efficiency >= 0.65
    assert constrained.effective_throughput < unrestricted.effective_throughput


def test_registry_and_callback_examples_are_self_contained():
    visible_examples("api-stability.md")
    visible_examples("zoo/infra")
    visible_examples("tutorial/cheatsheet")
    node = visible_examples("contributing")["training_cluster"].node
    assert node.intra_node_bw == node.accelerator.nvlink.bandwidth_per_direction
    pipeline = visible_examples("tutorials/01_pipeline_callbacks")
    hardware = pipeline["training_job"]["fleet"].node.accelerator
    result = pipeline["custom_results"]["PowerEfficiencyModel"]
    assert result.flops_per_watt == hardware.compute.peak_flops / hardware.tdp


@pytest.mark.parametrize(
    "guide", ["solver-guide", "for-engineers", "extending-the-engine", "tutorials/01_pipeline_callbacks"]
)
def test_peak_per_watt_examples_use_positive_power_ratings(guide):
    model = visible_examples(guide)["PowerEfficiencyModel"]()
    gpu = Hardware.Cloud.H100
    estimate = model.solve(gpu).flops_per_watt
    assert estimate.units == Q_("1 TFLOPs/s/W").units
    assert estimate == gpu.compute.peak_flops / gpu.tdp
    for rating in (None, Q_("0 W")):
        with pytest.raises(ValueError, match="positive TDP"):
            model.solve(gpu.model_copy(update={"tdp": rating}))


def test_inverse_roofline_and_serving_use_distinct_capacity_checks():
    examples = visible_examples("tutorials/09_sensitivity")
    specs = examples["specs"]
    peak = specs.required_flops.m_as("TFLOP/s")
    useful = (specs.total_ops / examples["target"]).m_as("TFLOP/s")
    assert isclose(peak * examples["efficiency"], useful)
    candidates = examples["candidates"]
    assert {name for name, result in candidates.items() if result.feasible} == {"H200", "B200"}
    assert all(result.kv_cache_size.m_as("GB") > 0 for result in candidates.values())


def test_cluster_scaling_and_pipeline_examples_fit_in_memory():
    scaling = visible_examples("tutorials/06_scaling_1000_gpus")
    assert scaling["baseline"].node_profile.feasible
    assert all(r.node_profile.feasible for r in scaling["results"].values())

    example = visible_examples("tutorials/distributed")
    assert example["local_batch"] * example["result_dp"].parallelism["dp"] == example["global_batch"]
    for (_, microbatches), result in example["pipeline"].items():
        assert result.node_profile.feasible
        assert microbatches * result.parallelism["dp"] <= example["global_batch"]
    assert example["pipeline"][8, 16].bubble_fraction < example["pipeline"][8, 1].bubble_fraction


def test_full_stack_input_rate_counts_global_samples_once_per_step():
    examples = visible_examples("tutorials/12_full_stack_audit")
    assert examples["node"].intra_node_bw == examples["h100"].nvlink.bandwidth_per_direction
    training = examples["dist_result"]
    assert training.node_profile.feasible
    bytes_per_step = (examples["data_result"].demand_bw * training.step_latency_total).m_as("B")
    assert isclose(bytes_per_step, examples["global_batch"] * examples["seq_len"] * 4)


def test_changelog_lines_do_not_start_accidental_lists():
    """A wrapped line such as ``546) and`` turns the rest of its bullet into a numbered list."""
    changelog = (Path(__file__).parents[2] / "CHANGELOG.md").read_text(encoding="utf-8")
    assert not re.findall(r"^\s+\d+[.)] .*", changelog, flags=re.M)
