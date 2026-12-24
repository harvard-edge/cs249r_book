"""Independent examples for curation."""

import pytest

from mlsysim import Q_
from mlsysim.engine.solvers.curation import AdmissionOrderModel, RunSplitLeakageModel, StagingBurstModel


def test_run_split_leakage():
    result = RunSplitLeakageModel().solve(3, 0.25, 64, 8)
    # Of 64 equally likely triples, 27 are all held out and one all training. Pairs split only 6 of 16 times.
    assert result.straddling_tasks == pytest.approx(36)
    assert result.majority_attempts == pytest.approx(3)


def test_admission_order():
    result = AdmissionOrderModel().solve({"a": (0.25, Q_(2, "s")), "b": (0.5, Q_(6, "s"))}, [["b", "a"], ["a", "b"]], 8)
    # Eight attempts yield one admission. Checking a first costs 16+12 seconds versus 48+8.
    assert result.time_per_admitted[1].m_as("s") == pytest.approx(28)
    assert result.saving == pytest.approx(0.5)


def test_staging_burst():
    result = StagingBurstModel().solve(
        20, Q_(4, "s"), 6, Q_(800, "ms"), Q_(3, "s"), Q_(4, "MB"), Q_(200, "MB"), Q_(5, "s")
    )
    # Five arrive and two drain each second. Reserve 80 MB in flight plus 60 MB during reaction.
    assert result.time_to_full.m_as("s") == pytest.approx(200 / 12)
    assert result.high_watermark == pytest.approx(0.3)
