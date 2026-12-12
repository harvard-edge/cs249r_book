"""Execute the documented public entry points without importing private helpers."""

from pathlib import Path
import re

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
    guide = Path(__file__).parents[2] / "docs" / f"{name}.qmd"
    blocks = re.findall(r"^```(?:python|\{python\})\n(.*?)^```", guide.read_text(), re.M | re.S)
    namespace = {}
    for block in blocks:
        if "#| echo: false" not in block:
            exec(compile(block, str(guide), "exec"), namespace)
    return namespace


def test_reader_can_follow_the_plotted_tutorials():
    import pytest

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
