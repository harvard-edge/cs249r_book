"""Undefined ratios, missing measurements, and allowances outside their range."""

import math
import re

import pytest

from mlsysim import Hardware, Models, Q_, Scenarios
from mlsysim.core._rounding import exceeds
from mlsysim.core.optimization.exhaustive_backend import ExhaustiveBackend
from mlsysim.engine.results import SolverResult
from mlsysim.physics import calc_cdf_quantile, calc_scurve_rest_to_rest_time
from mlsysim.solvers import (
    CompressionModel,
    DutyCycledPowerModel,
    FailureTriageModel,
    IrreversibleLossModel,
    KingmanQueueModel,
    RetryJitterModel,
    StoppingBudgetModel,
    StorageAmplificationModel,
    TailLatencyModel,
)


def test_a_missing_measurement_exceeds_nothing():
    nan = float("nan")
    assert not exceeds(nan, 1.0) and not exceeds(1.0, nan)
    assert exceeds(1.1, 1.0) and not exceeds(0.1 + 0.2, 0.3)
    drift = Scenarios.FraudAmountKs
    assert not drift.flags_statistic(nan)
    gripper = Scenarios.GripperStrokeTransfer
    assert not type(gripper)(**{**vars(gripper), "part_width": nan * gripper.part_width}).donor_clears


@pytest.mark.parametrize("clear", [None, Q_("1 m")])
@pytest.mark.parametrize("jerk", [None, Q_("5 m/s**3")])
def test_a_machine_at_rest_needs_no_stopping_distance(jerk, clear):
    r = StoppingBudgetModel().solve(
        Q_("0 m/s"), Q_("100 ms"), Q_("1 m/s**2"), jerk=jerk, clear_distance=clear
    )
    assert r.stop_distance.magnitude == 0
    assert clear is None or r.fits
    assert r.braking_over_delay is None and r.delay_share_of_braking is None


def test_a_queue_without_variability_has_no_wait_ratio():
    r = KingmanQueueModel().solve(Q_("500 ms"), 0, 0, 0.5, 0.75, 1)
    assert r.wait_low.magnitude == r.wait_high.magnitude == 0
    assert r.wait_ratio is None and r.unit_wait_utilization is None


def test_equal_remainders_go_to_the_first_category():
    # Quotas of 0.3 and 1.3 round to two removals; the tie goes to the category named first.
    r = FailureTriageModel().solve(
        5, 1, {"a": 0.06, "b": 0.26}, Q_("1e6 param"), 10, 1, 1, Q_("1 TFLOPs/s"), 1, Q_("1 USD/hour")
    )
    assert r.removed == {"a": 1, "b": 1}


def test_stages_that_never_run_draw_no_power():
    r = DutyCycledPowerModel().solve({"x": Q_("1 W")}, {"x": 0}, Q_("1 W"))
    assert r.average_power.magnitude == 0 and r.reduction == math.inf


def test_a_perfect_check_leaves_no_loss():
    r = IrreversibleLossModel().solve(0.1, Q_("100 USD"), 1.0, 1.0, Q_("1 USD"), 0.0)
    assert r.loss_with_check.magnitude == 0 and r.reduction == math.inf and r.missed_share == 0


def test_no_retries_still_have_a_spread():
    r = RetryJitterModel().solve(0, Q_("10 ms"), Q_("10 s"))
    assert r.spread_ratio == pytest.approx(1000) and r.synchronized_rate.magnitude == 0


def test_compression_reports_a_rate_the_device_does_not_register():
    solve = CompressionModel().solve
    noted = solve(Models.Language.Llama3_8B, Hardware.Cloud.H100, target_bitwidth=4)
    assert "int4" in noted.constraint_trace[0]
    assert not solve(Models.Language.Llama3_8B, Hardware.Cloud.H100, target_bitwidth=8).constraint_trace


def test_grid_search_never_selects_an_undefined_cost():
    cost = lambda x: float("nan") if x[0] == 0 else x[0]  # noqa: E731
    r = ExhaustiveBackend().compile(cost, [(0, 1)], 2).solve()
    assert r.best_configuration["optimal_variable"] == 1.0 and r.feasible


def test_an_explicit_zero_is_not_replaced_by_the_default():
    feedback = Scenarios.CreditServiceBiasFeedback
    assert feedback.gap_at(1, 0) != feedback.gap_at(1)


def test_operational_load_reports_when_no_count_reaches_capacity():
    sketch = Scenarios.OperationalLoadSketch.model_copy(update={"team_capacity": float("inf")})
    with pytest.raises(ValueError, match="capacity"):
        _ = sketch.crossing_models


def test_an_infinite_result_survives_json():
    r = DutyCycledPowerModel().solve({"x": Q_("1 W")}, {"x": 0}, Q_("1 W"))
    assert type(r).model_validate_json(r.model_dump_json()).reduction == math.inf


@pytest.mark.parametrize("edited, passages", [(1, 1), (5, 2), (10, 3)])
def test_reindexing_never_embeds_more_passages_than_the_corpus_holds(edited, passages):
    # Ten files of 100 tokens hold three whole 256-token passages.
    byte = Q_("1 byte")
    r = StorageAmplificationModel().solve(
        10, 100, 400 * byte, byte, 2, 4 * byte, 256, 128, 2 * byte, 8, 4 * byte, edited, 100, 50, 10
    )
    assert r.chunks == 3 and r.edited_chunks == passages


def test_a_whole_bit_width_may_be_a_float():
    r = CompressionModel().candidate(
        Models.Language.Llama3_8B, Hardware.Cloud.H100, target_bitwidth=8.0, require_hardware_support=True
    )
    assert r.feasible and r.label == "INT8 quantization"


def test_a_queue_at_capacity_never_clears():
    # 4.8 requests/s at 0.625 s each fill three replicas exactly.
    r = TailLatencyModel().solve(4.8, 625, 3)
    assert not r.is_stable and math.isinf(r.p99_latency.magnitude)
    # One replica faces three times the load it can serve.
    assert TailLatencyModel().solve(4.8, 625, 1).queue_utilization == pytest.approx(3)


def test_a_move_that_just_reaches_its_acceleration_limit_reaches_it():
    # Four 0.1 s jerk ramps at 20 m/s^3 cover 2 j t^3 = 0.04 m and peak at 2 m/s^2.
    r = calc_scurve_rest_to_rest_time(Q_("0.04 m"), Q_("2 m/s**2"), Q_("20 m/s**3"))
    assert r["reaches_max_acceleration"] and r["duration"].m_as("s") == pytest.approx(0.4)


def test_a_quantile_at_an_exact_cumulative_share_takes_that_value():
    shares = [0.1 + 0.1 + 0.1 + 0.1 + 0.1 + 0.1 + 0.1 + 0.1, 1.0]  # the first sums to 0.7999999999999999
    assert calc_cdf_quantile([1, 2], shares, 0.8) == 1


def _scenario_results():
    for name in dir(Scenarios):
        scenario = getattr(Scenarios, name)
        for attribute in dir(type(scenario)):
            if name.startswith("_") or not isinstance(getattr(type(scenario), attribute, None), property):
                continue
            try:
                result = getattr(scenario, attribute)
            except (TypeError, ValueError, AttributeError, ZeroDivisionError):
                continue  # an output whose optional input this scenario leaves out
            if isinstance(result, SolverResult):
                yield f"{name}.{attribute}", result


@pytest.mark.filterwarnings("ignore")
def test_every_result_type_survives_json():
    checked = set()
    for source, result in _scenario_results():
        if type(result) in checked:
            continue
        checked.add(type(result))
        text = result.model_dump_json()
        again = type(result).model_validate_json(text).model_dump_json()
        # A whole-number magnitude may come back as a float: "60 ms" and "60.0 ms" are equal.
        whole = re.compile(r'(?<=")(-?\d+)\.0(?= )')
        assert whole.sub(r"\1", again) == whole.sub(r"\1", text), source
    assert len(checked) > 200


def test_a_compressed_model_exactly_on_its_limits_is_accepted():
    # 0.1 + 0.2 evaluates to 0.30000000000000004.
    r = CompressionModel().candidate(
        Models.Language.Llama3_8B, Hardware.Cloud.H100, target_bitwidth=8,
        accuracy_delta=-(0.1 + 0.2), max_accuracy_drop=0.3,
    )
    assert r.feasible


def test_exhaustive_search_ignores_a_cost_of_minus_infinity():
    result = ExhaustiveBackend().compile(lambda x: float("-inf") if x[0] else 3.0, [(0, 1)], 2).solve()
    assert (result.best_configuration["optimal_variable"], result.optimal_value) == (0.0, 3.0)
    assert result.feasible


def test_a_compression_sweep_names_the_candidate_that_fits():
    from mlsysim.solvers import CompressionModel

    # At four bytes a weight, 8.03e9 weights leave 12.21 GB at 62% and 12.05 GB at 62.5%.
    result = CompressionModel().sweep(
        Models.Language.Llama3_8B, Hardware.Cloud.H100,
        [{"method": "pruning", "sparsity_type": "structured", "sparsity": s} for s in (0.62, 0.625)],
        size_limit=Q_("12.1 GB"),
    )
    assert [(c.label, c.feasible) for c in result.candidates] == [
        ("structured pruning 62%", False), ("structured pruning 62.5%", True)]
    assert result.best_candidate_label == "structured pruning 62.5%"


@pytest.mark.parametrize("baseline", ["fp16", "fp32"])
def test_a_recommender_has_one_int8_size(baseline):
    from mlsysim.solvers import CompressionModel

    result = CompressionModel().solve(
        Models.Recommendation.DLRM, Hardware.Cloud.H100, baseline_precision=baseline, target_bitwidth=8
    )
    assert result.compressed_size_gb.m_as("GB") == pytest.approx(25)  # 25e9 entries of one byte


def test_recommender_storage_and_time_use_the_same_weights():
    from mlsysim.solvers import CompressionModel

    # 25e6 entries, 5e9 FLOPs, 383e12 operations/s in both formats, 3.2e12 bytes/s.
    model = Models.Recommendation.DLRM.model_copy(
        update={"embedding_entries": Q_(25e6, "count"), "model_size": Q_(100, "MB"), "inference_flops": Q_(5e9, "flop")}
    )
    result = CompressionModel().solve(
        model, Hardware.Cloud.MI250X, baseline_precision="fp16", target_bitwidth=8)
    assert result.inference_speedup == pytest.approx((25e6 * 2 / 3.2e12) / (5e9 / 383e12))
