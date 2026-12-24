"""Preemption accounting."""

import pytest

from mlsysim import Q_
from mlsysim.engine.solvers.orchestration import PreemptionTaxModel
from mlsysim.systems.reliability import RecoveryProfile


def test_preemption_tax():
    recovery = RecoveryProfile(
        heartbeat_timeout_s=7,
        reschedule_time_s=9,
        detection_time_s=16,
        restart_time_s=30,
        warmup_time_s=20,
        checkpoint_write_bw_gbs=4,
    )
    # Planned restart takes 30 + 10 + 20 seconds without detection, plus 14 minutes of redo.
    result = PreemptionTaxModel().solve(
        8, Q_(40, "GB"), Q_(14, "minute"), Q_(0.25, "1/hour"), recovery, Q_(3, "USD/hour")
    )
    assert result.per_event.m_as("minute") == pytest.approx(15)
    # Two device hours per event, six events per day.
    assert result.cost_per_event == pytest.approx(2 * 3)
    assert result.gpu_hours_per_day == pytest.approx(2 * 6)
