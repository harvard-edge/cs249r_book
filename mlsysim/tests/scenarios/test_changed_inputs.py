"""What scenarios answer when an input changes the case they were written for."""

import pytest

from mlsysim import Q_, Scenarios
from mlsysim.solvers import RingTraceModel


def test_a_deadline_shorter_than_the_weight_read_admits_no_requests():
    assert Scenarios.Gpt2XlChatDecodeBatchesH100.max_batch_within(Q_("0.5 ms")) == 0


def test_a_service_with_no_slack_lends_nothing():
    assert Scenarios.DiurnalServingLending1K.variant(serving_average=290).lent == 0


def test_the_speedup_target_uses_whole_devices():
    # Growing three devices by 1.5 gives four, not 4.5.
    case = Scenarios.Gpt3ClusterDoubling1K.variant(n_devices=3, factor=1.5)
    assert case.superlinear_threshold == pytest.approx(4 / 3 * case.breakeven_speedup)


def test_an_inference_longer_than_its_period_is_rejected():
    case = Scenarios.KeywordSpottingOnEsp32S3
    with pytest.raises(ValueError, match="longer than"):
        case.variant(period=case.inference_time / 2).result


def test_a_ring_needs_one_chunk_per_worker():
    with pytest.raises(ValueError, match="2 chunks each"):
        RingTraceModel().solve([[1, 2, 3], [4, 5, 6]])


def test_a_split_too_lopsided_to_straddle_says_so():
    with pytest.raises(ValueError, match="max_attempts"):
        Scenarios.EightAttemptRunSplit.variant(train_fraction=0.99).result


def test_a_second_unbiased_component_adds_one_to_the_expected_statistic():
    # E[(X + b)^2 + Y^2] = 2 + b^2 for standard normal X and Y. Integrating their density
    # outside the 95% disk gives the detection probability 0.524933.
    result = Scenarios.RackEndMisdatedUpdateConsistency.variant(dimension=2).result
    one = Scenarios.RackEndMisdatedUpdateConsistency.result
    assert result.nis_expected == pytest.approx(one.nis_expected + 1)
    assert result.detection[0] == pytest.approx(0.524933, abs=1e-6)
