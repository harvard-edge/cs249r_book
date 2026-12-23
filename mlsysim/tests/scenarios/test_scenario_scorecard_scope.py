"""A reference forward pass cannot validate a different unit of work."""

import pytest

from mlsysim import Q_, Scenarios
from mlsysim.core.exceptions import SLAViolation


@pytest.mark.parametrize("case,target,scope,solver", [
    (Scenarios.LocalTraining, Q_("100 ms"), "training_step", "SingleNodeModel"),
    (Scenarios.ChatbotServing, Q_("500 ms"), "ttft", "ServingModel"),
])
def test_task_specific_latency_is_unassessed_by_a_forward_pass(case, target, scope, solver):
    assert case.sla_latency == target
    for scenario in (case, case.variant(name="Renamed", sla_latency=Q_("1 us"))):
        card = scenario.evaluate()
        assert card.feasibility.status == "WARNING"
        assert card.performance.status == "WARNING"
        assert not card.passed_all
        assert "forward pass" in card.feasibility.summary.lower()
        assert "unassessed" in card.performance.summary.lower()
        assert solver in card.performance.summary
        assert card.performance.metrics["latency_scope"] == "forward_pass"
        assert card.performance.metrics["target_scope"] == scope
        assert card.performance.metrics["sla_latency"] == scenario.sla_latency
        with pytest.raises(ValueError, match=solver):
            scenario.validate()


def test_generic_doorbell_still_checks_its_forward_pass_latency():
    assert Scenarios.SmartDoorbell.validate()
    with pytest.raises(SLAViolation):
        Scenarios.SmartDoorbellResponsiveChime.validate()
