import pytest
import subprocess
import sys
from pathlib import Path
from mlsysim.engine.evaluation import SystemEvaluator
from mlsysim.hardware.registry import Hardware
from mlsysim.models.registry import Models
from mlsysim import Q_, Scenario, Scenarios, plot_evaluation_scorecard
from mlsysim.systems.registry import Systems


ROOT = Path(__file__).resolve().parents[1]


def test_top_level_import_exports_quantity_constructor_without_pyplot():
    """The public API should expose Q_ without importing GUI plotting backends."""
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys, mlsysim; "
                "assert mlsysim.Q_('1 GB').magnitude == 1; "
                "assert 'matplotlib.pyplot' not in sys.modules"
            ),
        ],
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert Q_("1 GB").magnitude == 1


def test_system_evaluation_json_contract_includes_tco():
    """Machine-readable scorecards expose flat m_* economics keys."""
    evaluation = SystemEvaluator.evaluate(
        scenario_name="contract",
        model_obj=Models.Language.Llama3_8B,
        hardware_obj=Hardware.Cloud.H100,
        batch_size=256,
        precision="fp16",
        efficiency=0.4,
        fleet_obj=Systems.Clusters.Research_256,
        nodes=256,
        duration_days=1.0,
    )

    payload = evaluation.to_dict()
    assert payload["m_status"] == "PASS"
    assert payload["m_tco_usd"] > 0
    assert "macro" not in payload


def test_distributed_evaluation_exposes_real_effective_mfu():
    evaluation = SystemEvaluator.evaluate(
        scenario_name="distributed-mfu",
        model_obj=Models.Language.Llama3_8B,
        hardware_obj=Hardware.Cloud.H100,
        batch_size=512,
        precision="fp16",
        efficiency=0.4,
        fleet_obj=Systems.Clusters.Research_256,
        nodes=256,
    )

    metrics = evaluation.performance.metrics
    assert 0 < metrics["mfu"] <= 1
    assert metrics["mfu"] == pytest.approx(metrics["node_mfu"] * metrics["scaling_efficiency"])


def test_single_node_evaluation_passed_all_with_skipped_macro():
    evaluation = SystemEvaluator.evaluate(
        scenario_name="single-node",
        model_obj=Models.Vision.ResNet50,
        hardware_obj=Hardware.Cloud.A100,
        batch_size=1,
        precision="fp16",
        efficiency=0.5,
    )
    assert evaluation.macro.status == "SKIPPED"
    assert evaluation.passed_all is True


def test_infeasible_single_node_marks_performance_failed():
    evaluation = SystemEvaluator.evaluate(
        scenario_name="oom",
        model_obj=Models.Language.GPT4,
        hardware_obj=Hardware.Tiny.ESP32_S3,
        batch_size=1,
        precision="fp16",
        efficiency=0.5,
    )
    assert evaluation.feasibility.status == "FAIL"
    assert evaluation.performance.status == "FAIL"


@pytest.mark.parametrize("workload,expected", [(Models.Language.Llama3_8B, "FAIL"), (Models.Language.GPT2_Small, "SKIPPED")])
def test_distributed_scorecards_use_the_resident_training_state(workload, expected):
    from mlsysim.core.exceptions import OOMError
    from mlsysim.solvers import DistributedModel

    fleet = Systems.Clusters.Research_256
    hardware = fleet.node.accelerator
    batch = fleet.total_accelerators
    case = Scenario(name="Distributed memory", description="Replicated training", workload=workload, system=fleet)
    profile = DistributedModel().solve(workload, fleet, batch_size=batch).node_profile
    assert workload.size_in_bytes("fp16") <= hardware.memory.capacity
    for card in (case.evaluate(batch_size=batch),
                 SystemEvaluator.evaluate(case.name, workload, hardware, batch, "fp16", 0.5, fleet, batch)):
        assert card.feasibility.status == expected
        assert card.performance.status == ("PASS" if profile.feasible else "FAIL")
        assert card.feasibility.metrics["memory_used_gb"] == pytest.approx(profile.memory_footprint.m_as("GB"))
        assert card.passed_all == profile.feasible
    if expected == "FAIL":
        with pytest.raises(OOMError, match="training state exceeds capacity"):
            case.validate(batch_size=batch)


def test_scorecard_plot_accepts_scenario_evaluation_quantities():
    """Scenario evaluations expose Pint quantities; plots normalize them."""
    pytest.importorskip("matplotlib")
    evaluation = Scenarios.SmartDoorbell.evaluate()
    fig, ax = plot_evaluation_scorecard(evaluation)
    try:
        assert len(ax.patches) == 2
        assert all(patch.get_width() > 0 for patch in ax.patches)
    finally:
        fig.clf()


@pytest.mark.parametrize("days", [0.0, 1.0])
def test_distributed_economics_uses_requested_period_and_reported_fleet_mfu(days):
    from mlsysim.solvers import EconomicsModel

    fleet = Systems.Clusters.Research_256
    score = SystemEvaluator.evaluate("fleet", Models.Language.Llama3_8B, fleet.node.accelerator,
                                     512, "fp16", 0.4, fleet, fleet.total_accelerators, days)
    assert score.macro.status == "PASS"
    expected = EconomicsModel().solve(fleet, days, mfu=score.performance.metrics["mfu"])
    assert score.macro.metrics["energy_cost"] == pytest.approx(expected.opex_energy_usd)
    assert score.macro.metrics["tco_usd"] == pytest.approx(expected.tco_usd)
