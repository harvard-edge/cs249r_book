"""Constructed reliability cases with independent probability and accounting oracles."""

from decimal import Decimal, localcontext
import math

import pytest

from mlsysim import Q_, Scenarios, Systems
from mlsysim.physics import (
    calc_availability_stacked,
    calc_checkpoint_waste,
    calc_failure_probability,
    calc_mtbf_cluster,
    calc_step_event_probability,
)
from mlsysim.solvers import OutageCostModel, RecoveryBudgetModel, ReliabilityModel, RetryPolicyModel, SeriesFailureModel


@pytest.mark.parametrize("probability,replicas", [("1e-18", 10**9), ("0.001", 12), ("1", 1), ("0", 5)])
def test_fleet_event_probabilities_match_decimal_survival(probability, replicas):
    with localcontext() as context:
        context.prec = 60
        expected = float(1 - (1 - Decimal(probability)) ** replicas)
    p = float(probability)
    assert calc_availability_stacked(p, replicas) == pytest.approx(expected, rel=2e-15, abs=0)
    assert calc_step_event_probability(p, replicas, Q_("1 hour")) == pytest.approx(expected, rel=2e-15, abs=0)
    assert calc_step_event_probability(p, replicas, Q_("0 second")) == 0


def test_short_job_retains_positive_poisson_risk():
    with localcontext() as context:
        context.prec = 60
        expected = float(1 - (-Decimal("1e-18")).exp())
    assert calc_failure_probability(1e12, 1e-6) == pytest.approx(expected, rel=2e-15, abs=0)


def test_zero_event_rate_has_infinite_wait_and_zero_event_bearing_steps():
    scenario = Scenarios.SdcExposure10K.variant(event_rate=0)
    assert math.isinf(scenario.steps_between)
    assert math.isinf(scenario.interval.m_as("hour"))
    assert scenario.run_events == 0
    assert scenario.variant(run_duration=None).run_events is None


def test_redundant_service_retains_rare_downtime():
    scenario = Scenarios.ServingReplica99.variant(availability=0.5, replicas=60)
    # Count one all-down outcome among 2^60 equally likely replica states.
    assert scenario.replicated_downtime_per_year.m_as("second") == pytest.approx(365 * 86400 / 2**60, abs=0)


def test_retry_coverage_sums_each_accepted_history_once():
    result = RetryPolicyModel().solve(0.3, Q_("2 USD"), 4, 0.8, Q_("5 USD"))
    failing = Decimal("0.7")
    reached = [failing**j for j in range(4)]
    expected_attempts = float(sum(reached))
    success_probability = float(sum(weight * Decimal("0.3") for weight in reached))
    assert result.coverage == pytest.approx(success_probability)
    assert result.expected_attempts == pytest.approx(expected_attempts)
    assert result.sequential_per_accepted.m_as("USD") == pytest.approx(2 * expected_attempts / success_probability)


@pytest.mark.parametrize("p,k,strong", [(0, 2, 0.5), (0.2, 0, 0.5), (0.2, 1.5, 0.5), (0.2, 2, 1.1)])
def test_retry_cost_rejects_undefined_policy(p, k, strong):
    with pytest.raises(ValueError):
        RetryPolicyModel().solve(p, Q_("1 USD"), k, strong, Q_("2 USD"))


def test_hazard_aggregation_accounts_for_every_critical_component():
    # Two eight-device nodes with one switch each. The switch and GPU hazards add by node.
    result = SeriesFailureModel().solve(16, 8, {"gpu": Q_("10 khour"), "switch": Q_("50 khour")}, {"gpu": 8, "switch": 1})
    assert result.mtbf.m_as("hour") == pytest.approx(1 / (16 / 10000 + 2 / 50000))
    with pytest.raises(ValueError, match="same component classes"):
        SeriesFailureModel().solve(16, 8, {"gpu": Q_("10 khour")}, {"gpu": 8, "switch": 1})


def test_negative_times_cannot_create_goodput_or_checkpoint_credits():
    with pytest.raises(ValueError, match="avg_recovery_time_s"):
        ReliabilityModel().solve(Systems.Clusters.Research_256, 1, avg_recovery_time_s=-1e6)
    with pytest.raises(ValueError, match="write_time"):
        calc_checkpoint_waste(-1, 1, 100)
    with pytest.raises(ValueError, match="correlation_factor"):
        calc_mtbf_cluster(100, 10, -1)


def test_outage_subfleet_bound_and_rate_units():
    result = OutageCostModel().solve(2, 8, Q_("15 minute"), Q_("144 USD/day"), {"one": Q_("30 minute")})
    assert result.direct_cost == 2 * (15 / 60) * (144 / 24)
    assert result.job_cost_with_rollback["one"] == 8 * ((15 + 30) / 60) * (144 / 24)
    with pytest.raises(ValueError, match="failed_devices"):
        OutageCostModel().solve(5, 1, Q_("2 hour"), Q_("3 USD/hour"))


def test_recovery_budget_counts_lost_device_hours_and_serial_phases():
    profile = Systems.Reliability.Recovery.model_copy(update={
        "checkpoint_write_bw_gbs": 2, "detection_time_s": 3, "restart_time_s": 4, "warmup_time_s": 5,
    })
    result = RecoveryBudgetModel().solve(Q_("4 GB"), profile, Q_("12 hour"), 8)
    expected_restart = 3 + 4 + 4 / 2 + 5
    assert result.total.m_as("s") == expected_restart
    assert result.gpu_hours_per_day == pytest.approx(8 * (24 / 12) * expected_restart / 3600)
    with pytest.raises(ValueError, match="checkpoint_bytes"):
        RecoveryBudgetModel().solve(Q_("-4 GB"), profile, Q_("12 hour"), 8)
    with pytest.raises(ValueError, match="checkpoint_write_bw_gbs"):
        profile.model_copy(update={"checkpoint_write_bw_gbs": 0}).cold_restart_time(Q_("4 GB"))
