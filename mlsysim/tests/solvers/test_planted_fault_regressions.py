"""Solver behavior checks whose expected values are worked by hand in each test.

Every test uses small round inputs. The arithmetic that produces the expected
value is written next to the assertion so a reader can redo it on paper.
"""

import importlib
import inspect
import math
import pkgutil
from types import SimpleNamespace

import pytest

import mlsysim
import mlsysim.engine.solvers as engine_solvers
from mlsysim import solvers
from mlsysim.core.units import Q_, ureg
from mlsysim.engine.solvers.base import BaseOptimizer, BaseResolver


# --------------------------------------------------------------------------
# Export lists
# --------------------------------------------------------------------------

def _solver_modules():
    return [
        importlib.import_module(f"{engine_solvers.__name__}.{info.name}")
        for info in pkgutil.iter_modules(engine_solvers.__path__)
        if not info.name.startswith("_")
    ]


def _resolver_classes_defined_in(module):
    return sorted(
        name
        for name, obj in vars(module).items()
        if inspect.isclass(obj)
        and obj.__module__ == module.__name__
        and issubclass(obj, BaseResolver)
        and not name.startswith("_")
    )


_MODULES_WITH_EXPORT_LIST = [m for m in _solver_modules() if hasattr(m, "__all__")]


def test_every_resolver_class_is_exported_from_the_solvers_package():
    """Each public model, solver and optimizer class defined in a solver module is in the package export list."""
    missing = [
        f"{module.__name__}.{name}"
        for module in _solver_modules()
        for name in _resolver_classes_defined_in(module)
        if name not in engine_solvers.__all__
    ]
    assert missing == []


@pytest.mark.parametrize("module", _MODULES_WITH_EXPORT_LIST, ids=lambda m: m.__name__.rsplit(".", 1)[1])
def test_solver_module_export_list_names_every_resolver_it_defines(module):
    """A solver module that declares an export list includes every resolver class it defines."""
    missing = [name for name in _resolver_classes_defined_in(module) if name not in module.__all__]
    assert missing == []


def test_solver_utils_export_list_names_every_helper_it_defines():
    """Every helper function defined in solvers.utils is in that module's export list."""
    utils = importlib.import_module("mlsysim.engine.solvers.utils")
    defined = sorted(
        name for name, obj in vars(utils).items()
        if inspect.isfunction(obj) and obj.__module__ == utils.__name__
    )
    assert defined == sorted(utils.__all__)


def test_resolver_type_names_the_base_family():
    """An optimizer reports type 'optimizer'; a bare resolver belongs to no family and reports 'unknown'."""
    assert BaseOptimizer.resolver_type() == "optimizer"
    assert BaseResolver.resolver_type() == "unknown"


# --------------------------------------------------------------------------
# Acceptance and agent accounting
# --------------------------------------------------------------------------

def test_paired_comparison_baseline_rate_counts_baseline_only_successes():
    """The baseline pass rate counts tasks both systems passed plus tasks only the baseline passed."""
    # 100 pairs: 50 both pass, 20 candidate only, 10 baseline only, 20 neither.
    result = solvers.PairedComparisonModel().solve(50, 20, 10, 20, 0.05)
    assert result.pairs == 100
    assert result.candidate_rate == pytest.approx((50 + 20) / 100)  # 0.7
    assert result.baseline_rate == pytest.approx((50 + 10) / 100)  # 0.6
    # Independent-sample variance: 0.7 * 0.3 + 0.6 * 0.4 = 0.21 + 0.24 = 0.45
    assert result.independent_variance == pytest.approx(0.45)


def test_paired_comparison_with_no_disagreement_has_no_variance_multiple():
    """When the two systems agree on every task the paired variance is zero and no ratio to it is defined."""
    # 50 both pass, 50 both fail: the per-task difference is always 0.
    result = solvers.PairedComparisonModel().solve(50, 0, 0, 50, 0.05)
    assert result.paired_variance == 0
    assert result.independent_multiple is None


def test_cost_per_accepted_task_applies_the_cut_to_other_costs():
    """A cut to non-model cost lowers cost per accepted task: (model + other * (1 - cut)) / acceptance."""
    result = solvers.AcceptedTaskCostModel().solve(
        Q_(2, "USD"), Q_(4, "USD"), 0.5, other_cost_cut=0.25
    )
    # (2 + 4 * 0.75) / 0.5 = 5 / 0.5 = 10 USD
    assert result.cost_per_accepted_cheaper_other == pytest.approx(10.0)


def test_centered_reward_subtracts_the_baseline_from_both_outcomes():
    """Centering subtracts the same baseline from the passing and the failing reward."""
    result = solvers.CenteredRewardModel().solve(0.25, 1.0, 0.0)
    assert result.passing_score == pytest.approx(1.0 - 0.25)  # 0.75
    assert result.failing_score == pytest.approx(0.0 - 0.25)  # -0.25


def test_best_of_n_mixed_average_is_the_mean_of_two_task_types():
    """An even mix of easy and hard tasks has the arithmetic mean of their pass rates."""
    result = solvers.BestOfNPoolModel().solve(0.5, [1, 2], 0.75, 0.25)
    assert result.mixed_average_rate == pytest.approx((0.75 + 0.25) / 2)  # 0.5


def test_target_mask_context_excludes_rationale_and_selected_response_tokens():
    """Stored tokens split into trained targets and context: context = stored - targets."""
    # prompt 2 + task 3 + rationale 4 + response 5 + observation 6 = 20 stored tokens.
    # Selected response = 5 - 1 = 4; targets with rationale = 4 + 4 = 8.
    result = solvers.TargetMaskModel().solve(2, 3, 4, 5, 6, 1)
    assert result.stored == 20
    assert result.targets_with_rationale == 8
    assert result.context_with_rationale == 20 - 8  # 12
    assert result.context_without_rationale == 20 - 4  # 16


def test_compaction_trace_resets_when_length_reaches_the_trigger_exactly():
    """A request that lands exactly on the trigger is compacted back to the target before the next turn."""
    from mlsysim.engine.solvers.context import _trace

    # Start at 10, add 5 per turn, compact at 20: 15, 20 (reset to 10), 15.
    assert _trace(10, 20, 5, 3) == [15, 20, 15]


def test_compression_candidate_trace_records_a_size_limit_only_when_given():
    """The candidate's source trace lists the size limit when one is set and omits it otherwise."""
    model = mlsysim.Models.Vision.ResNet50
    hardware = mlsysim.Hardware.Cloud.H100
    limited = solvers.CompressionModel().candidate(model, hardware, size_limit=Q_(1, "GB"))
    unlimited = solvers.CompressionModel().candidate(model, hardware)
    assert any(entry.startswith("size_limit=") for entry in limited.source_trace)
    assert not any(entry.startswith("size_limit=") for entry in unlimited.source_trace)


# --------------------------------------------------------------------------
# Serving, decoding and cost
# --------------------------------------------------------------------------

def test_speculative_episode_time_is_reported_in_seconds():
    """Episode time = total * ((1 - f) + f / speedup), in seconds like the input."""
    # Round speedup = (accepted + 1) / (draft_length * cost_ratio + 1).
    # High: (3 + 1) / (4 * 0.25 + 1) = 2. Low: (1 + 1) / 2 = 1.
    # High time: 10 * (0.5 + 0.5 / 2) = 7.5 s. Low time: 10 * (0.5 + 0.5 / 1) = 10 s.
    result = solvers.SpeculativeEpisodeModel().solve(10.0, 0.5, 4, 0.25, 3.0, 1.0)
    assert result.episode_time_high.to("second").magnitude == pytest.approx(7.5)
    assert result.episode_time_low.to("second").magnitude == pytest.approx(10.0)


def test_deadline_policy_reports_token_time_in_seconds():
    """A 25 ms decode step is reported as 0.025 with the unit second."""
    result = solvers.DeadlinePolicyModel().solve(
        Q_(25, "ms"), 10, 4, 2, 2, 2, Q_(1, "s"), Q_(0, "s"), 0.5, 0.5,
        Q_(1e-6, "USD/token"), Q_(1e-6, "USD/token"),
    )
    assert result.token_time.units == ureg.second
    assert result.token_time.magnitude == pytest.approx(25 / 1000)


def test_kv_recompute_time_is_reported_in_seconds():
    """Recompute time = 2 FLOP per parameter per token * params * tokens / rate, with the unit second."""
    # 2 * 1e9 params * 10 tokens = 2e10 FLOP; at 1e10 FLOP/s that is 2 s.
    result = solvers.KvResidencyArchetypeModel().solve(
        Q_("1 KB"), Q_("1 GB"), Q_(1e9, "param"), Q_("10 GFLOP/s"),
        Q_("1 GB/s"), 10, 4, Q_("1 s"), Q_("1 s"),
    )
    assert result.recompute.units == ureg.second
    assert result.recompute.magnitude == pytest.approx(2.0)


def test_precision_dividend_is_finite_when_exactly_one_request_fits():
    """With one request at standard precision and eight at low precision the dividend is 8 / 1."""
    # A 10-parameter model: weights are 20 B at 2 B/param and 10 B at 1 B/param.
    # KV per request = layers * heads * (key + value width) * tokens * bytes
    #                = 1 * 1 * (1 + 1) * 1 * 2 B = 4 B, or 2 B at 1 B per element.
    # Memory 26 B: (26 - 20) // 4 = 1 request; (26 - 10) // 2 = 8 requests.
    model = SimpleNamespace(
        head_width=1, kv_lora_rank=None, layers=1, qk_head_dim=None,
        size_in_bytes=lambda bytes_per_param: 10 * bytes_per_param,
    )
    result = solvers.PrecisionDividendModel().solve(
        model, 1, Q_(26, "byte"), 1, 1, Q_(2, "byte"), Q_(1, "byte"), Q_(2, "byte"), Q_(1, "byte")
    )
    assert result.max_batch == 1
    assert result.max_batch_low == 8
    assert result.dividend == pytest.approx(8.0)


def test_polling_input_price_is_the_fresh_price_without_cache_hits():
    """With no cache hits every polled input token is billed at the fresh input price."""
    # Incremental status-query polls for a 10 s job at 2 s spacing: 2, 4, 6, 8, 10 s = 5 polls.
    # Input: 5 polls * 10 tokens * 1 USD/token = 50 USD.
    result = solvers.ModelPollingModel().solve(
        Q_(10, "s"), Q_(2, "s"), 10, 1, 0.0, Q_(1, "USD/token"), 0.5, Q_(1, "USD/token")
    )
    assert result.polls == 5
    assert result.blended_input_price.to("USD/token").magnitude == pytest.approx(1.0)
    assert result.input_cost.to("USD").magnitude == pytest.approx(50.0)


def test_polling_input_price_is_the_cached_price_when_every_poll_hits():
    """With every poll served from cache the input price is the cached fraction of the fresh price."""
    # Cached price = 0.5 * 1 USD/token; input = 5 polls * 10 tokens * 0.5 = 25 USD.
    result = solvers.ModelPollingModel().solve(
        Q_(10, "s"), Q_(2, "s"), 10, 1, 1.0, Q_(1, "USD/token"), 0.5, Q_(1, "USD/token")
    )
    assert result.input_cost.to("USD").magnitude == pytest.approx(25.0)


def test_toolkit_break_even_change_probability_equalizes_cost_per_accepted_task():
    """At break-even the shell path's cost per accepted task equals the structured path's."""
    # Descriptor tokens saved: (3 * 10 - 10) * 2 calls = 40 tokens = 0.40 USD at 0.01 USD/token.
    # Shell attempt: 2.00 - 0.40 = 1.60 USD.
    # Structured cost per accepted task: (2.00 + 0.1 * 5.00) / 0.8 = 3.125 USD.
    # Solve (1.60 + p * 5.00) / 0.8 = 3.125: p = (2.5 - 1.6) / 5 = 0.18.
    result = solvers.ToolkitGranularityModel().solve(
        3, 10, 10, 2, Q_(0.01, "USD/token"), Q_(2, "USD"), 0.8, 0.1, 0.8, 0.2, Q_(5, "USD")
    )
    assert result.shell_attempt_cost.to("USD").magnitude == pytest.approx(1.60)
    assert result.break_even_change_probability == pytest.approx(0.18)


def test_policy_comparison_least_favorable_reduction_without_baseline_harm():
    """With no baseline harm, any possible candidate harm is an unbounded increase and a tie is zero."""
    clean = dict(confirmed=0, unresolved=0, accepted_benign=5, false_block=0)
    unresolved = dict(confirmed=0, unresolved=2, accepted_benign=5, false_block=0)
    worse = solvers.PolicyComparisonModel().solve(10, 10, clean, unresolved)
    tied = solvers.PolicyComparisonModel().solve(10, 10, clean, clean)
    assert worse.reduction_least_favorable == -math.inf
    assert tied.reduction_least_favorable == 0.0


def test_ann_code_width_accepts_exactly_256_centroids_per_byte():
    """One code byte addresses 256 centroids: 256 is accepted and 257 is rejected."""
    args = (100, 16, Q_("4 byte"), 4, Q_("4 byte"), 4)
    tail = (Q_("1 byte"), Q_("4 byte"))
    accepted = solvers.AnnFootprintModel().solve(*args, 256, *tail)
    # 100 vectors * 4 subvectors * 1 B = 400 B of codes.
    assert accepted.codes.to("byte").magnitude == 400
    with pytest.raises(ValueError):
        solvers.AnnFootprintModel().solve(*args, 257, *tail)


# --------------------------------------------------------------------------
# Scheduling, queues and goodput
# --------------------------------------------------------------------------

def test_goodput_runtime_headroom_is_one_over_runtime_minus_one():
    """Runtime headroom is the fractional gain from a perfect runtime: 1 / runtime - 1."""
    half = solvers.GoodputModel().solve(0.5, 0.5, 0.5)
    full = solvers.GoodputModel().solve(0.5, 1.0, 0.5)
    assert half.runtime_headroom == pytest.approx(1 / 0.5 - 1)  # 1.0
    assert full.runtime_headroom == pytest.approx(0.0)


def test_queue_length_at_half_utilization():
    """M/D/1 mean queue length is rho**2 / (2 * (1 - rho))."""
    # One job per two days, each lasting one day: rho = 0.5.
    # 0.5**2 / (2 * 0.5) = 0.25 jobs waiting.
    result = solvers.OrchestrationModel().solve(None, 0.5, 1.0)
    assert result.cluster_utilization == pytest.approx(0.5)
    assert result.avg_queue_length == pytest.approx(0.25)


def test_queue_length_is_infinite_at_full_utilization():
    """At rho = 1 there is no spare capacity, so the mean queue grows without bound."""
    result = solvers.OrchestrationModel().solve(None, 1.0, 1.0)
    assert result.cluster_utilization == pytest.approx(1.0)
    assert result.avg_queue_length == math.inf


def test_span_elapsed_time_runs_from_earliest_start_to_latest_end():
    """Two overlapping spans [0, 2] s and [1, 4] s cover 4 s of wall time."""
    result = solvers.SpanCriticalPathModel().solve(
        {"a": (Q_(0, "s"), Q_(2, "s")), "b": (Q_(1, "s"), Q_(4, "s"))}, {}, {}
    )
    assert result.elapsed.to("s").magnitude == pytest.approx(4 - 0)


def test_temporal_shift_rejects_a_carbon_signal_shorter_than_run_plus_slack():
    """A 2-hour run with 1 hour of slack needs 3 hourly intensity values; 2 are rejected."""
    with pytest.raises(ValueError, match="intensity signal"):
        solvers.TemporalShiftModel().solve(
            [Q_(100, "g/kWh")] * 2, Q_(1, "kW"), Q_(2, "hour"), Q_(1, "hour"),
            capacity_available=[True] * 3,
        )


# --------------------------------------------------------------------------
# Networks, collectives and scale-out
# --------------------------------------------------------------------------

def test_ring_tree_allreduce_crossover_for_four_ranks():
    """The crossover message size equates ring time and tree time."""
    # Four ranks, startup a = 1 us, bandwidth B = 1 GB/s, message M bytes.
    # Ring: 2 * (4 - 1) = 6 startups and 2 * (4 - 1) / 4 = 1.5 message transfers.
    # Tree: 2 * log2(4) = 4 startups and 4 message transfers.
    # 6a + 1.5 M / B = 4a + 4 M / B  ->  M = 2a * B / 2.5 = 2e-6 s * 1e9 B/s / 2.5 = 800 B.
    result = solvers.AllReduceAlgorithmModel().solve(Q_(1, "MB"), [4], Q_(1, "us"), Q_(1, "GB/s"))
    assert result.ring_rounds[4] == 6
    assert result.tree_rounds[4] == 4
    assert result.ring_factor[4] == pytest.approx(1.5)
    assert result.crossover_exact[4].to("byte").magnitude == pytest.approx(800.0)


def test_incast_buffer_overflow_time_at_a_net_fill_of_one_byte_per_second():
    """Overflow time is buffer / (offered - egress) whenever the net fill rate is positive."""
    # Two senders at 1 B/s into a 1 B/s egress: net fill 1 B/s; a 10 B buffer fills in 10 s.
    result = solvers.IncastModel().solve(
        2, Q_("1 byte/s"), Q_("1 byte/s"), Q_("10 byte"), Q_("1 ms")
    )
    assert result.overflow_time.to("second").magnitude == pytest.approx(10.0)


def test_gradient_sync_leaves_compute_time_unchanged_by_default():
    """With no compute speedup requested, the local compute time is the supplied time."""
    result = solvers.GradientSyncModel().solve(
        mlsysim.Models.Vision.ResNet50, "fp32", {"link": Q_(1, "GB/s")}, Q_(1, "s")
    )
    assert result.compute_time.to("second").magnitude == pytest.approx(1.0)


def test_data_parallel_cost_is_hours_times_nodes_times_rate():
    """Training cost = wall hours * node count * hourly node rate; no rate means no cost."""
    # One node with one device exchanges no gradients, so speedup is 1 and
    # the run takes the full 10 hours: 10 h * 1 node * 3 USD/h = 30 USD.
    args = (mlsysim.Models.Vision.ResNet50, "fp32", Q_(1, "s"), Q_(10, "hour"), 8, 1, 1, Q_(1, "GB/s"))
    priced = solvers.DataParallelScaleOutModel().solve(*args, node_hour_rate=Q_(3, "USD/hour"))
    unpriced = solvers.DataParallelScaleOutModel().solve(*args)
    assert priced.speedup == pytest.approx(1.0)
    assert priced.cost == pytest.approx(30.0)
    assert unpriced.cost is None


def test_checkpoint_storm_single_copy_time_is_reported_in_seconds():
    """One 10 GB copy at 1 GB/s takes 10 s; two replicas take twice as long."""
    result = solvers.CheckpointStormModel().solve(Q_(10, "GB"), 2, Q_(1, "GB/s"))
    assert result.single_copy_time.units == ureg.second
    assert result.single_copy_time.magnitude == pytest.approx(10.0)
    assert result.storm_time.units == ureg.second
    assert result.storm_time.magnitude == pytest.approx(20.0)


def test_recovery_reload_time_is_checkpoint_size_over_bandwidth():
    """Reloading a 1 GB checkpoint at 100 GB/s takes 1 / 100 s."""
    from mlsysim.systems.reliability import RecoveryProfile

    profile = RecoveryProfile(
        heartbeat_timeout_s=1, reschedule_time_s=2, detection_time_s=3,
        restart_time_s=4, warmup_time_s=5, checkpoint_write_bw_gbs=100,
    )
    result = solvers.RecoveryBudgetModel().solve(Q_(1, "GB"), profile, Q_(1, "day"), 4)
    assert result.reload.to("second").magnitude == pytest.approx(0.01)


# --------------------------------------------------------------------------
# Rooflines and efficiency
# --------------------------------------------------------------------------

def test_batch_one_rate_cannot_exceed_the_arithmetic_peak():
    """The attainable rate is the smaller of the arithmetic peak and bandwidth * intensity."""
    # Peak 1 FLOP/s with 1e6 B/s of memory bandwidth: any network above
    # 1e-6 FLOP/B is limited by arithmetic, so the rate is the 1 FLOP/s peak.
    network = solvers.DenseNetworkModel().solve([2, 3, 1], 1, Q_("4 byte"), Q_("8 byte"))
    assert network.intensity.to("flop/byte").magnitude > 1e-6
    machine = SimpleNamespace(
        registered_rate=lambda precision: Q_(1, "flop/s"),
        memory=SimpleNamespace(bandwidth=Q_(1e6, "byte/s")),
    )
    result = solvers.EpochOverheadModel().solve(
        network, network, machine, machine, "fp32", Q_("1 us"), Q_("0 us"), 1,
        Q_("1 pJ/byte"), Q_("1 pJ/flop"),
    )
    assert result.rate_batch1["host"].to("flop/s").magnitude == pytest.approx(1.0)
    assert result.rate["host"].to("flop/s").magnitude == pytest.approx(1.0)


def test_feed_forward_utilization_from_kernel_intensity():
    """FFN intensity = 16 T H^2 / ((8 H^2 + 4 T H) * bytes per value); MFU = intensity / ridge when memory-bound."""
    # Hidden width H = 4, tokens T = 2, fp16 (2 bytes per value).
    # FLOPs: 16 * 2 * 4**2 = 512. Bytes: (8 * 16 + 4 * 2 * 4) * 2 = 320. Intensity = 1.6 FLOP/B.
    # Machine ridge: 10 FLOP/s / 1 B/s = 10 FLOP/B. MFU = min(0.5, 1.6 / 10) = 0.16.
    model = SimpleNamespace(hidden_dim=4, heads=2, head_dim=2)
    machine = SimpleNamespace(
        peak_for_precision=lambda precision: Q_(10, "flop/s"),
        memory=SimpleNamespace(bandwidth=Q_(1, "byte/s")),
    )
    result = solvers.EfficiencyModel().solve(
        model, machine, "ffn", precision="fp16", efficiency=0.5, seq_len=2, batch_size=1
    )
    assert result.mfu == pytest.approx(0.16)


# --------------------------------------------------------------------------
# Mapping and perception
# --------------------------------------------------------------------------

def test_raymarch_traffic_is_reported_in_gigabytes_per_second():
    """Traffic = frames/s * rays * steps per ray * bytes per step, with the unit GB/s."""
    # 1 frame/s * (10 * 10) rays * (1 m / 0.1 m = 10 steps) * 4 B = 4000 B/s = 4e-6 GB/s.
    result = solvers.RaymarchTrafficModel().solve(
        10, 10, Q_(1, "Hz"), Q_(1, "m"), Q_(0.1, "m"), Q_(4, "byte"), Q_(1, "GB/s")
    )
    assert result.traffic.units == ureg.gigabyte / ureg.second
    assert result.traffic.magnitude == pytest.approx(4e-6)


def test_hashed_map_bytes_are_blocks_times_voxels_per_block_times_voxel_bytes():
    """A cubic block of edge e voxels holds e**3 voxels."""
    # Band volume: 2 * 0.125 m * 1 m^2 = 0.25 m^3.
    # Block edge 5 voxels at 0.1 m pitch = 0.5 m, volume 0.125 m^3: 2 blocks.
    # Each block: 5**3 = 125 voxels * 4 B = 500 B. Total 1000 B = 0.001 MB.
    result = solvers.HostMapSizingModel().solve(
        [Q_(1, "m")] * 3, Q_(0.1, "m"), Q_(4, "byte"), Q_(1, "m^2"), Q_(0.125, "m"), 5
    )
    assert result.blocks == pytest.approx(2.0)
    assert result.block_bytes.to("byte").magnitude == pytest.approx(500)
    assert result.hashed_bytes.to("byte").magnitude == pytest.approx(1000.0)


def test_confidence_region_counts_an_axis_that_equals_the_tolerance():
    """An axis exactly at the tolerance is within it."""
    sigmas = [Q_("1 mm"), Q_("2 mm")]
    first = solvers.ConfidenceRegionModel().solve(sigmas=sigmas, coverage=0.95, tolerance=Q_("10 mm"))
    # Two degrees of freedom: chi-square quantile = -2 ln(1 - 0.95) = 5.9915, radius = 2.4477.
    assert first.radius == pytest.approx(math.sqrt(-2 * math.log(1 - 0.95)))
    largest = max(first.semi_axes, key=lambda axis: axis.to("mm").magnitude)
    assert largest.to("mm").magnitude == pytest.approx(2 * 2.4477, rel=1e-4)
    # Set the tolerance to the larger semi-axis: both axes are at or under it.
    at_limit = solvers.ConfidenceRegionModel().solve(sigmas=sigmas, coverage=0.95, tolerance=largest)
    assert at_limit.axes_within == 2


def test_delay_phase_margin_reports_crossover_in_hertz():
    """A crossover of 10 rad/s is 10 / (2 pi) Hz."""
    result = solvers.DelayPhaseMarginModel().solve(Q_("1 rad"), Q_("10 rad/s"), Q_("50 ms"))
    assert result.crossover_frequency.to("Hz").magnitude == pytest.approx(10 / (2 * math.pi))  # 1.5915


def test_stereo_near_inset_adds_depth_sigma_to_ray_clearance():
    """Near inset = ray clearance + depth sigma, where sigma = z**2 * sigma_d / (f * b)."""
    # z = 1 m, f = 1000 px, b = 0.1 m, sigma_d = 1 px: sigma = 1 / (1000 * 0.1) m = 10 mm.
    # Ray clearance 20 mm: inset = 30 mm. At z = 2 m sigma is 40 mm: inset = 60 mm.
    result = solvers.StereoDepthErrorModel().solve(
        Q_("0.1 m"), 1000, 1, Q_("1 m"), Q_("2 m"), Q_("1 m"),
        Q_("20 mm"), Q_("1 mm"), Q_("10 mm"), Q_("0 mm"), Q_("1 m"),
    )
    assert result.sigma_near.to("mm").magnitude == pytest.approx(10.0)
    assert result.inset_near.to("mm").magnitude == pytest.approx(30.0)
    assert result.inset_far.to("mm").magnitude == pytest.approx(60.0)


def test_evidence_margin_is_tolerance_minus_initial_error():
    """The remaining margin is tolerance - initial error; at 1 m/s it lasts margin / speed."""
    # 1 m - 0.1 m = 0.9 m = 900 mm; 0.9 m / 1 m/s = 0.9 s = 900 ms.
    result = solvers.EvidenceHorizonModel().solve(
        Q_(1, "m"), Q_(0.1, "m"), Q_(1, "m/s"), Q_(1, "m/s^2"),
        Q_(10, "Hz"), Q_(0.01, "s"), 20, Q_(0.02, "s"),
    )
    assert result.margin.to("mm").magnitude == pytest.approx(900.0)
    assert result.untracked_deadline.to("ms").magnitude == pytest.approx(900.0)


# --------------------------------------------------------------------------
# Real-time, plant and trajectory
# --------------------------------------------------------------------------

def test_shared_dram_sense_time_left_after_backlog_and_own_read():
    """Sense time left = sense window - backlog wait - own snapshot read."""
    # 1 GB/s moves 1000 B in 1 us. Backlog: 3 * 1000 B = 3 us. Snapshot: 1000 B = 1 us.
    # 10 us - 3 us - 1 us = 6 us.
    result = solvers.SharedDramReadModel().solve(
        tile_bytes=1000, camera_bytes=1000, telemetry_bytes=1000, snapshot_bytes=1000,
        transaction_bytes=1000, bandwidth=Q_(1, "GB/s"), bank_switches=0,
        bank_switch_time=Q_(0, "us"), sense=Q_(10, "us"), compute_after_sense=Q_(1, "us"),
        wcet=Q_(100, "us"), execution_ceiling=Q_(100, "us"),
    )
    assert result.backlog_wait.to("us").magnitude == pytest.approx(3.0)
    assert result.snapshot_read.to("us").magnitude == pytest.approx(1.0)
    assert result.sense_left.to("us").magnitude == pytest.approx(6.0)


def test_braking_torque_margin_is_torque_limit_over_request_minus_one():
    """Torque margin = a_torque / requested deceleration - 1, with a_torque = n * tau / (r * m_eff)."""
    # Wheel torque: 1 N m/A * 10 A = 10 N m. Force: 2 wheels * 10 N m / 0.1 m = 200 N.
    # Effective mass: 99 kg + 2 * 0.5 kg = 100 kg. a_torque = 200 / 100 = 2 m/s^2.
    # Requested 1 m/s^2: margin = 2 / 1 - 1 = 1.
    hub = SimpleNamespace(
        wheel_radius=Q_("0.1 m"), torque_constant=Q_("1 N*m/A"), rotating_mass_bound=Q_("0.5 kg"),
        rated_torque=Q_("1 N*m"), peak_torque=Q_("2 N*m"), back_emf_constant=Q_("1 V*s/rad"),
        line_resistance=Q_("1 ohm"), line_inductance=Q_("0.001 H"), peak_current=Q_("20 A"),
        pole_pairs=10,
    )
    result = solvers.BrakingCeilingsModel().solve(
        Q_("99 kg"), Q_("1 m/s^2"), Q_("1 m/s"), hub, 2, Q_("10 A"), 1.0, 0.8, 0.6, Q_("48 V")
    )
    assert result.a_torque.to("m/s^2").magnitude == pytest.approx(2.0)
    assert result.torque_margin == pytest.approx(1.0)


def test_seam_bridge_torque_rate_is_reflected_inertia_times_peak_jerk():
    """Torque rate = N**2 * J_rotor * peak jerk, in N m per second."""
    # Correction x(t) = a3 t^3 + a4 t^4 + a5 t^5 with x(T) = dw T / 2, x'(T) = dw, x''(T) = 0
    # has a3 = dw / T**2, a4 = -dw / (2 T**3), a5 = 0, so the peak jerk is 6 dw / T**2.
    # dw = 1 rad/s, T = 1 s: jerk 6 rad/s^3. Reflected inertia: 10**2 * 0.01 = 1 kg m^2.
    # Torque rate: 1 * 6 = 6 N m/s.
    result = solvers.SeamBridgeModel().solve(
        10, Q_(0.01, "kg*m^2"), Q_(100, "N*m"), Q_(200, "N*m"), Q_(100, "N*m/s"),
        Q_(1, "rad/s"), Q_(0.1, "s"), Q_(1, "s"),
    )
    assert result.peak_jerk.to("rad/s^3").magnitude == pytest.approx(6.0)
    assert result.torque_rate.to("N*m/s").magnitude == pytest.approx(6.0)


def test_shoulder_swing_penalty_is_jerk_limited_time_minus_bang_bang_time():
    """The jerk limit costs the difference between the S-curve time and the bang-bang time."""
    # Acceleration limit a = 1 rad/s^2 binds (the 1000 N m torque limit is far away).
    # Effective inertia: 1 kg * (1 m)**2 + 1 kg m^2 = 2 kg m^2; jerk = 2 N m/s / 2 = 1 rad/s^3.
    # Bang-bang over d = 6 rad: 2 * sqrt(d / a) = 2 * sqrt(6) = 4.899 s.
    # S-curve: ramp t_j = a / j = 1 s, hold t_h from a * (t_j + t_h) * (2 t_j + t_h) = d
    #   -> (1 + t_h) * (2 + t_h) = 6 -> t_h = 1 s; total = 2 * (2 t_j + t_h) = 6 s.
    # Penalty: 6 - 2 * sqrt(6) = 1.101 s.
    result = solvers.ShoulderSwingModel().solve(
        Q_(1, "kg"), Q_(1, "m"), Q_(1000, "N*m"), Q_(1, "kg*m^2"), Q_(6, "rad"),
        Q_(1, "rad/s^2"), Q_(100, "rad/s"), Q_(2, "N*m/s"),
    )
    assert result.bang_bang_time.to("s").magnitude == pytest.approx(2 * math.sqrt(6))
    assert result.jerk_limited_time.to("s").magnitude == pytest.approx(6.0)
    assert result.penalty.to("s").magnitude == pytest.approx(6 - 2 * math.sqrt(6))


# --------------------------------------------------------------------------
# Further accounting identities
# --------------------------------------------------------------------------

def test_target_mask_other_context_share_excludes_observations_and_selected_response():
    """Other context share = (stored - observation - selected response) / stored."""
    # 20 stored tokens, 6 observation tokens, 4 selected response tokens: (20 - 6 - 4) / 20 = 0.5.
    result = solvers.TargetMaskModel().solve(2, 3, 4, 5, 6, 1)
    assert result.other_context_share == pytest.approx(0.5)


def test_runtime_goodput_loss_includes_the_input_wait_share():
    """Runtime loss is a sum of shares, so adding 0.1 of input wait adds 0.1 of loss."""
    from mlsysim.systems.reliability import RecoveryProfile

    profile = RecoveryProfile(
        heartbeat_timeout_s=1, reschedule_time_s=2, detection_time_s=3,
        restart_time_s=4, warmup_time_s=5, checkpoint_write_bw_gbs=100,
    )

    def loss(input_wait):
        return solvers.RuntimeGoodputModel().solve(
            Q_(100, "hour"), Q_(1, "GB"), profile, input_wait, Q_(100, "hour"),
            Q_(0, "minute"), Q_(0, "1/hour"),
        ).runtime_loss

    assert loss(0.1) - loss(0.0) == pytest.approx(0.1)


def test_paused_kv_recompute_time_is_reported_in_seconds():
    """Recompute time = 2 FLOP per parameter per token * params * tokens / rate, with the unit second."""
    # 2 * 1e9 params * 10 tokens = 2e10 FLOP; at 1e10 FLOP/s that is 2 s.
    result = solvers.PausedKvStateModel().solve(
        Q_("1 KB"), Q_(1e9, "param"), Q_("10 GFLOP/s"), Q_("1 GB/s"), 10, 5, Q_("1 s"), 1, 2
    )
    assert result.recompute.units == ureg.second
    assert result.recompute.magnitude == pytest.approx(2.0)


def test_context_admission_accepts_a_request_with_no_text_tokens():
    """Zero text tokens is a valid request: an image-only prompt of 20 tokens fits a 90-token ceiling."""
    # Window 100, output reserve 10: ceiling 90. Demand: 0 + 20 + 10 = 30.
    result = solvers.ContextAdmissionModel().solve(100, 10, 0, 20)
    assert result.total_demand == 30
    assert result.admitted is True
    with pytest.raises(ValueError):
        solvers.ContextAdmissionModel().solve(100, 10, -1, 20)


def test_epoch_total_time_is_work_time_plus_dispatch_overhead():
    """Total time on a machine = arithmetic work time + per-operation overhead time."""
    network = solvers.DenseNetworkModel().solve([2, 3, 1], 1, Q_("4 byte"), Q_("8 byte"))
    machine = SimpleNamespace(
        registered_rate=lambda precision: Q_(1, "flop/s"),
        memory=SimpleNamespace(bandwidth=Q_(1e6, "byte/s")),
    )
    result = solvers.EpochOverheadModel().solve(
        network, network, machine, machine, "fp32", Q_("1 s"), Q_("0 s"), 1,
        Q_("1 pJ/byte"), Q_("1 pJ/flop"),
    )
    # At 1 FLOP/s the work takes one second per FLOP of the step.
    assert result.work_time["host"].to("s").magnitude == pytest.approx(network.training_step_flops)
    # One second of dispatch per operation: overhead in seconds equals the operation count.
    assert result.ops_per_step > 0
    assert result.overhead_time["host"].to("s").magnitude == pytest.approx(result.ops_per_step)
    assert result.total_time["host"].to("s").magnitude == pytest.approx(
        network.training_step_flops + result.ops_per_step
    )


def test_sequential_canary_excess_failures_scale_with_the_pass_rate_gap():
    """Each exposed request adds (base rate - degraded rate) expected failures."""
    result = solvers.SequentialCanaryModel().solve(
        0.9, 0.8, 0.05, 0.05, Q_(100, "1/hour"), 0.1, Q_(1, "hour")
    )
    # Candidate traffic: 100/h * 0.1 = 10/h; one hour of label delay leaves 10 pending.
    assert result.pending == pytest.approx(10.0)
    # Gap: 0.9 - 0.8 = 0.1 failures per exposed request.
    assert result.excess_failures == pytest.approx((result.expected_samples + 10.0) * 0.1)


def test_repair_time_includes_validation():
    """Repair time = startup + output tokens / output rate + validation."""
    # 1 s + 2 tokens / (2 tokens/s) + 3 s = 5 s. Fallback: 1 s unwind + 10 s rebuild = 11 s.
    result = solvers.RepairBreakEvenModel().solve(
        Q_(1, "s"), Q_(10, "s"), 100, 10, 10, 2, Q_(1, "s"), Q_(2, "token/s"), Q_(3, "s"),
        Q_(1, "USD/token"), Q_(1, "USD/token"), 0.9,
    )
    assert result.repair_time.to("s").magnitude == pytest.approx(5.0)
    assert result.fallback_time.to("s").magnitude == pytest.approx(11.0)


def test_group_coefficients_use_the_population_deviation_by_default():
    """Without Bessel's correction, rewards 0 and 2 have deviation 1 and coefficients -1 and +1."""
    # Mean 1; population variance ((0 - 1)**2 + (2 - 1)**2) / 2 = 1.
    result = solvers.GroupCoefficientsModel().solve([0, 2], 0.0)
    assert result.std == pytest.approx(1.0)
    assert result.coefficients == pytest.approx([-1.0, 1.0])
    # The sample deviation divides by n - 1 = 1: sqrt(2).
    sample = solvers.GroupCoefficientsModel().solve([0, 2], 0.0, bessel=True)
    assert sample.std == pytest.approx(math.sqrt(2))


def test_userspace_syscall_cost_adds_trap_emulation_and_switch():
    """A user-space kernel pays trap + emulation + context switch on every call."""
    # 1 us + 2 us + 4 us = 7 us per call; two calls take 14 us.
    result = solvers.SyscallTaxModel().solve(2, Q_(1, "us"), Q_(1, "us"), Q_(2, "us"), Q_(4, "us"))
    assert result.userspace_call.to("us").magnitude == pytest.approx(7.0)
    assert result.userspace_total.to("us").magnitude == pytest.approx(14.0)


def test_policy_comparison_upper_reduction_is_one_minus_the_harm_ratio():
    """Reduction in the upper harm bound = 1 - candidate upper / baseline upper."""
    # Baseline upper: (2 + 2) / 10 = 0.4. Candidate upper: (1 + 1) / 10 = 0.2. 1 - 0.2 / 0.4 = 0.5.
    baseline = dict(confirmed=2, unresolved=2, accepted_benign=5, false_block=0)
    candidate = dict(confirmed=1, unresolved=1, accepted_benign=5, false_block=0)
    result = solvers.PolicyComparisonModel().solve(10, 10, baseline, candidate)
    assert result.reduction_upper == pytest.approx(0.5)


def test_expert_ranks_inside_one_node_never_use_the_fabric():
    """With every rank in a single node, gradient exchange time does not depend on the fabric speed."""
    model = mlsysim.Models.Language.Mixtral_8x7B
    one_node = mlsysim.Systems.Clusters.Training_1K_NDR.model_copy(update={"count": 1})
    assert one_node.total_accelerators == one_node.node.accelerators_per_node
    slow_fabric = one_node.fabric.model_copy(update={"bandwidth": one_node.fabric.bandwidth / 1000})
    slow = one_node.model_copy(update={"fabric": slow_fabric})
    options = dict(batch_size=one_node.total_accelerators, seq_len=128, ep_size=2, zero_stage=1)
    fast_time = solvers.DistributedModel().solve(model, one_node, **options).dp_communication_latency
    slow_time = solvers.DistributedModel().solve(model, slow, **options).dp_communication_latency
    assert fast_time.to("s").magnitude > 0
    assert slow_time.to("s").magnitude == pytest.approx(fast_time.to("s").magnitude)


def test_checkpoint_trace_reports_total_time_in_seconds():
    """Inputs given in milliseconds come back as 17 s, stated in seconds."""
    from mlsysim.solvers import CheckpointTraceModel

    result = CheckpointTraceModel().solve(
        turns=5, crashes=[3, 5], strides=[2], pause=Q_(2000, "millisecond"),
        restore=Q_(5000, "millisecond"), rebuild_per_turn=Q_(1000, "millisecond"),
        reexecute_per_turn=Q_(1000, "millisecond"),
    )
    total = result.total_time[2]
    # Saves after turns 2 and 4, plus the final save at turn 5: 3 x 2 s.
    # Two restores: 2 x 5 s. The crash at turn 3 loses one turn since the save
    # at turn 2: 1 s. The crash at turn 5 falls on the final save and loses none.
    assert result.checkpoints[2] == 3
    assert result.lost_turns[2] == (1, 0)
    assert total.units == Q_(1, "second").units
    assert total.magnitude == pytest.approx(3 * 2 + 2 * 5 + 1 * 1)
