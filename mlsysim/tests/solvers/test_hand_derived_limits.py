"""Small cases whose answer follows from arithmetic on paper.

A mutation run changed one line of each function below and no test noticed.
Every expected value is derived in the test, not copied from the solver.
"""

import pytest

from mlsysim import Models, Q_, Systems
from mlsysim.physics.motors import calc_periodic_burst_peak_rise
from mlsysim.physics.robotics.assurance import calc_shielded_system_hazard_rate
from mlsysim.physics.robotics.estimation import calc_belief_error_bound
from mlsysim.physics.robotics.stopping import calc_blend_reserve_use
from mlsysim.solvers import (
    LidarSweepAgeModel,
    ModelCallModel,
    NetworkRooflineModel,
    PairedComparisonModel,
    TensorParallelCommModel,
    ThermalBurstModel,
)

LLAMA = Models.Language.Llama3_70B


def test_network_roofline_intensity_and_ridge():
    fleet = Systems.Clusters.Research_256
    result = NetworkRooflineModel().solve(LLAMA, fleet, batch_size=1, seq_len=1)
    # One token costs 6P FLOP. A 256-rank ring moves 2 * 255/256 * 2P bytes of FP16 gradient per rank.
    assert result.arithmetic_intensity.m_as("flop/byte") == pytest.approx(6 / (4 * 255 / 256))
    ridge = 256 * fleet.node.accelerator.peak_for_precision("fp16") / fleet.fabric.bandwidth
    assert f"ridge {ridge.m_as('flop/byte'):.1f} " in result.constraint_trace[0]


def test_tensor_parallel_training_step_has_four_collectives_per_layer():
    # Attention and the MLP each synchronize once forward and once backward.
    result = TensorParallelCommModel().solve(LLAMA, 2, 1, Q_("1 GB/s"), Q_("1 ms"))
    assert result.collectives_per_step == 4 * LLAMA.layers


def test_pairing_gains_nothing_when_outcomes_are_independent():
    # Four equally likely joint outcomes: the two systems' results are uncorrelated.
    result = PairedComparisonModel().solve(1, 1, 1, 1, 0.1)
    assert (result.paired_share, result.independent_multiple) == (1, 1)


def test_a_winding_already_at_its_limit_has_no_burst_time():
    # 1 W through 1 K/W settles 1 K above ambient, exactly at the 301 K limit.
    result = ThermalBurstModel().solve(
        Q_("1 A"), Q_("1 ohm"), Q_("10 J/K"), Q_("1 K/W"), Q_("300 K"), Q_("301 K"), Q_("301 K"), 2, Q_("1 s")
    )
    assert result.hot_cut == 1


def test_a_burst_that_never_stops_reaches_the_steady_rise():
    second = Q_("1 s")
    assert calc_periodic_burst_peak_rise(Q_("1 W"), Q_("1 K/W"), second, second, second) == Q_("1 K")


def test_blend_reserve_at_the_end_of_the_window():
    # 2 m/s, 1 m/s^2, 10 m/s^3, one tick at the end of a 0.1 s blend. The smoothstep integrals
    # at u = 1 are 1/2 and 1/7, so speed falls to 1.95 m/s after 0.2 - 0.01/7 m of travel.
    # A jerk-limited stop covers v^2/(2a) + v*a/(2j).
    def stop(v):
        return v**2 / 2 + v / 20

    use = calc_blend_reserve_use(Q_("2 m/s"), Q_("1 m/s^2"), Q_("10 m/s^3"), Q_("0.1 s"), Q_("0.1 s"))
    assert use.m_as("m") == pytest.approx(0.2 - 0.01 / 7 + stop(1.95) - stop(2))


@pytest.mark.parametrize(
    "impossible",
    [
        lambda: ModelCallModel().solve(Q_("1 ms"), Q_("1 ms"), 1, 1, 2),  # cached prefix longer than the prompt
        lambda: LidarSweepAgeModel().solve(
            Q_("1 rad/s"), Q_("1 ms"), Q_("1 ms"), Q_("1 m"), Q_("1 m"), Q_("1 m/s"), Q_("1 rad/s"), Q_("1 s")
        ),  # an angular speed given as a scan rate
        lambda: calc_shielded_system_hazard_rate(Q_("1/h"), 1, Q_("-1/h")),
        lambda: calc_belief_error_bound(Q_("1 mm"), Q_("-1 mm/s"), Q_("2 s")),
    ],
)
def test_impossible_inputs_raise(impossible):
    with pytest.raises(ValueError):
        impossible()


def test_fast_switching_heats_like_the_average_power():
    # Equal on and off times far below the time constant: 10 W * 2 K/W / 2 = 10 K.
    for tau in ("1.9e7 s", "1e8 s"):
        rise = calc_periodic_burst_peak_rise(Q_("10 W"), Q_("2 K/W"), Q_("1 ns"), Q_("2 ns"), Q_(tau))
        assert rise.m_as("K") == pytest.approx(10)


def test_network_roofline_throughput_counts_sequences():
    from mlsysim import Models, Systems
    from mlsysim.solvers import NetworkRooflineModel

    r = NetworkRooflineModel().solve(Models.Language.Llama3_8B, Systems.Clusters.Research_256, batch_size=512)
    assert (r.throughput * r.latency).m_as("") == pytest.approx(512)


def test_cached_prefill_is_no_faster_than_reading_the_cache():
    from mlsysim import Hardware, Models
    from mlsysim.solvers import ServingModel

    model, gpu = Models.Language.Llama3_8B, Hardware.Cloud.H100
    cached, batch = 32_752, 8
    r = ServingModel().solve(model, gpu, seq_len=cached + 16, batch_size=batch, cached_prefix_len=cached)
    kv = 2 * 32 * 8 * 128 * 2 * batch * cached  # keys and values, 32 layers, 8 heads of 128, FP16
    weights = model.parameters.m_as("count") * 2
    seconds = (kv + weights) / gpu.memory.bandwidth.m_as("byte/s")
    assert r.ttft.m_as("s") == pytest.approx(seconds + gpu.dispatch_tax.m_as("s"))


def test_partial_node_failure_rate_warns():
    from mlsysim.core.units import Q_
    from mlsysim.solvers import SeriesFailureModel

    nic = {"nic": Q_(100_000, "hour")}
    with pytest.warns(UserWarning, match="whole nodes"):
        SeriesFailureModel().solve(12, 8, nic, {"nic": 1})
    assert SeriesFailureModel().solve(16, 8, nic, {"nic": 1}).mtbf.m_as("hour") == pytest.approx(50_000)


def test_zero_exposure_budget_allows_no_reads():
    from mlsysim.physics import calc_injection_exposure, calc_injection_read_budget

    assert calc_injection_read_budget(1e-16, 0) == 0
    for target in (1e-12, 0.19, 0.9999999999999999):
        reads = calc_injection_read_budget(0.1 if target > 0.1 else 1e-14, target)
        q = 0.1 if target > 0.1 else 1e-14
        assert calc_injection_exposure(q, reads) <= target * (1 + 1e-9)


def test_undefined_statistics_name_the_reason():
    from mlsysim.physics import calc_cohens_kappa, calc_cost_per_accepted, calc_two_proportion_z, calc_welch_interval

    for call in (
        lambda: calc_cohens_kappa(1.5, 0.5),
        lambda: calc_cost_per_accepted(1, 0),
        lambda: calc_two_proportion_z(1, 1, 10, 10),
        lambda: calc_welch_interval(1, 0, 10, 1, 0, 10, 0.95),
    ):
        with pytest.raises(ValueError):
            call()


def test_misspelled_or_out_of_range_inputs_raise():
    from mlsysim import Hardware
    from mlsysim.engine.config import load_config
    from mlsysim.solvers import EfficiencyModel

    with pytest.raises(ValueError, match="workload_type"):
        EfficiencyModel().solve(Models.Language.Llama3_8B, Hardware.Cloud.H100, workload_type="pooling")
    good = {"model": "ResNet50", "hardware": "H100"}
    load_config(good)
    for bad in ({"batchsize": 8}, {"batch_size": -3}, {"precision": "zz"}, {"efficiency": -7}):
        with pytest.raises(ValueError):
            load_config({**good, **bad})


def test_h100_pcie_int8_and_fp8_double_its_fp16_rate():
    from mlsysim import Hardware

    card = Hardware.Cloud.H100_PCIe
    fp16 = card.peak_for_precision("fp16").magnitude
    for name in ("fp8", "int8"):
        assert card.peak_for_precision(name).magnitude == pytest.approx(2 * fp16, rel=0.001)


def test_context_beyond_the_model_limit_warns():
    from mlsysim import Hardware
    from mlsysim.solvers import ServingModel

    model = Models.Language.Llama3_8B
    assert model.context_length
    with pytest.warns(UserWarning, match="exceeds"):
        ServingModel().solve(model, Hardware.Cloud.H100, seq_len=model.context_length + 1)


def test_uneven_pipeline_charges_each_layer_once():
    """GPT-2 Small runs 12 layers three times over, so 1 ms per launch adds 36 ms on any stage count."""
    from mlsysim import Models, Systems
    from mlsysim.solvers import DistributedModel

    def step(overhead, stages):
        return DistributedModel().solve(
            Models.Language.GPT2_Small, Systems.Clusters.Lab_64_H100, batch_size=8, pp_size=stages,
            seq_len=128, layer_overhead_ms=overhead).step_latency_total.m_as("ms")

    for stages in (1, 4, 8):
        assert step(1, stages) - step(0, stages) == pytest.approx(36)


def test_small_partial_node_does_not_warn():
    """228 devices are 28.5 nodes; charging 29 would move the failure rate by under 2%."""
    import warnings
    from mlsysim.core.units import Q_
    from mlsysim.solvers import SeriesFailureModel

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        SeriesFailureModel().solve(228, 8, {"nic": Q_(100_000, "hour")}, {"nic": 1})


def test_bidirectional_attention_cannot_reuse_a_prefix():
    from mlsysim import Hardware, Models
    from mlsysim.solvers import ServingModel

    for reuse in ({"cached_prefix_len": 1500}, {"prefill_chunk_tokens": 512}):
        with pytest.raises(ValueError, match="causal"):
            ServingModel().solve(Models.Language.Llama3_8B, Hardware.Cloud.H100, seq_len=3000, causal=False, **reuse)


def test_prefill_with_nobody_decoding_causes_no_gap():
    from mlsysim.core.units import Q_
    from mlsysim.solvers import ChunkedPrefillModel

    r = ChunkedPrefillModel().solve(Q_("1000 param"), Q_("1 GFLOP/s"), Q_("1 ms"), 0, 16, 16)
    assert r.decode_step.m_as("ms") == 0
    assert r.monolithic_gap.m_as("ms") == pytest.approx(1)


def test_counts_at_exact_boundaries_do_not_round_up():
    from mlsysim.core.units import Q_
    from mlsysim.solvers import AdaptationPaybackModel, ChunkReplacementModel, ConformalInsetModel, SamplingModel

    # Three of six equal tokens hold half the mass; 90 of 100 hold nine tenths.
    assert SamplingModel().solve([0.0] * 6, 1.0, 0.5, 0.5).nucleus_size == 3
    assert SamplingModel().solve([0.0] * 100, 1.0, 0.5, 0.9).nucleus_size == 90
    # $3 invested, 120 microdollars saved per task.
    base = dict(steps=2, input_tokens=100, output_tokens=10, input_price=Q_("1 USD/Mtoken"), output_price=Q_("2 USD/Mtoken"))
    payback = AdaptationPaybackModel().solve(base, dict(base, steps=1), *[Q_("1 USD")] * 3, 1000, 100)
    assert payback.breakeven_whole == 25_000
    # 300 us of latency over a 100 us renewal.
    stages = ("0.1 ms", "0.2 ms", "0.1 ms", "0.05 ms", "0.1 ms", "1 ms", "0.1 ms")
    assert ChunkReplacementModel().solve(*map(Q_, stages)).requests_in_flight == 3
    # (1 - alpha) / alpha = 15624 for alpha = 1/15625.
    inset = ConformalInsetModel().solve(0.000064, 15624)
    assert inset.min_count == inset.rank == 15624


def test_target_mask_and_model_call_reject_impossible_counts():
    from mlsysim.core.units import Q_
    from mlsysim.solvers import ModelCallModel, TargetMaskModel

    with pytest.raises(ValueError, match="first token"):
        TargetMaskModel().solve(0, 0, 0, 4, 0, 0)
    with pytest.raises(ValueError, match="output_tokens"):
        ModelCallModel().solve(Q_("1 ms"), Q_("2 ms"), 10, -1, 5)


def test_engine_names_the_registry_when_given_a_string():
    from mlsysim import Engine, Hardware

    with pytest.raises(TypeError, match="Models.Vision.ResNet50"):
        Engine.solve("ResNet50", Hardware.Cloud.H100)


@pytest.mark.parametrize("qps,deadline_s,prompt,reply", [(20, 10, 1500, 300), (5, 5, 6000, 300), (50, 5, 500, 200)])
def test_capacity_plan_holds_on_a_simulated_continuous_batching_server(qps, deadline_s, prompt, reply):
    """Requests take any free slot and run at full-batch speed; the plan's P99 must cover them."""
    import heapq
    import random
    from mlsysim import Hardware, Models
    from mlsysim.solvers import ServingCapacityModel

    plan = ServingCapacityModel().solve(
        Models.Language.Llama3_8B, Hardware.Cloud.H100, qps=qps, target_p99_latency_ms=1000 * deadline_s,
        max_seq_len=prompt + reply, output_tokens=reply, max_batch_size=64)
    run = plan.base_request_latency.m_as("s")
    slots = [0.0] * (plan.required_replicas * plan.active_batch_size)
    rng, now, latency = random.Random(1), 0.0, []
    for _ in range(40_000):
        now += rng.expovariate(qps)
        start = max(heapq.heappop(slots), now)
        heapq.heappush(slots, start + run)
        latency.append(start + run - now)
    simulated = sorted(latency[4_000:])[int(0.99 * 36_000)]
    assert run <= simulated <= plan.estimated_p99_latency.m_as("s") <= deadline_s


def test_capacity_plan_covers_requests_of_unequal_length():
    """The slowest one in a hundred is a long request, not an average one that waited."""
    import heapq
    import math
    import random
    from mlsysim import Hardware, Models
    from mlsysim.physics.memory import calc_capped_exponential_scale
    from mlsysim.solvers import ServingCapacityModel, ServingModel

    model, gpu, cap, mean = Models.Language.Llama3_8B, Hardware.Cloud.H100, 8192, 2000
    plan = ServingCapacityModel().solve(model, gpu, qps=5, target_p99_latency_ms=15_000, max_seq_len=cap,
                                        mean_request_tokens=mean, output_tokens=1)
    assert plan.feasible and plan.tail_request_latency > 3 * plan.base_request_latency
    batch, scale = plan.active_batch_size, calc_capped_exponential_scale(mean, cap)
    run = {n: ServingModel().solve(model, gpu, seq_len=n, batch_size=batch).ttft.m_as("s") for n in range(64, cap + 1, 64)}
    slots = [0.0] * (plan.required_replicas * batch)
    rng, now, latency = random.Random(1), 0.0, []
    for _ in range(40_000):
        now += rng.expovariate(5)
        length = min(cap, rng.expovariate(1 / scale))
        start = max(heapq.heappop(slots), now)
        end = start + run[max(64, 64 * math.ceil(length / 64))]
        heapq.heappush(slots, end)
        latency.append(end - now)
    # The simulation rounds lengths up to 64 tokens, hence the 2%.
    assert sorted(latency)[int(0.99 * 40_000)] <= 1.02 * plan.estimated_p99_latency.m_as("s") <= 1.02 * 15


def test_canary_holds_on_the_failure_that_reaches_the_boundary():
    """Each failure triples the likelihood ratio, and 0.9 / 0.1 = 9 = 3 ** 2."""
    from mlsysim.core.units import Q_
    from mlsysim.solvers import SequentialCanaryModel

    r = SequentialCanaryModel().solve(0.9911, 0.9733, 0.1, 0.1, Q_("1/hour"), 1, Q_("0 h"))
    assert r.failures_to_hold == 2


def test_rare_event_calibration_counts():
    from mlsysim.physics.statistics import calc_split_conformal_min_count

    assert [calc_split_conformal_min_count(a) for a in (0.1, 1e-8, 1e-12)] == [9, 10**8 - 1, 10**12 - 1]


def test_sparsity_speedup_needs_the_exact_pattern_and_labels_name_the_group():
    from mlsysim import Hardware, Models
    from mlsysim.solvers import CompressionModel

    def speedup(sparsity):
        return CompressionModel().solve(Models.Language.Llama3_8B, Hardware.Cloud.H100, method="pruning",
                                        sparsity=sparsity, sparsity_type="n_m").inference_speedup

    assert (speedup(0.46), speedup(0.5)) == (1.0, 2.0)
    sweep = CompressionModel().sweep(Models.Language.Llama3_8B, Hardware.Cloud.H100,
                                     [dict(target_bitwidth=4, group_size=g) for g in (32, 128)])
    assert sweep.best_candidate_label == "INT4 quantization, groups of 128"
    assert sweep.dominated_labels == ["INT4 quantization, groups of 32"]


def test_fixed_replies_bound_the_long_request():
    """Replies are all 512 tokens and prompts average 8, so Markov bounds the P99 prompt by 800."""
    from mlsysim import Hardware, Models
    from mlsysim.solvers import ServingCapacityModel, ServingModel

    model, gpu = Models.Language.Llama3_8B, Hardware.Cloud.H100

    def plan(mean):
        return ServingCapacityModel().solve(model, gpu, qps=0.001, target_p99_latency_ms=60_000, max_seq_len=8192,
                                            mean_request_tokens=mean, output_tokens=512, max_batch_size=1)

    def phase(length):
        return ServingModel().solve(model, gpu, seq_len=length)

    assert plan(520).tail_request_latency <= phase(800).ttft + 511 * phase(800 + 512).itl
    # With no prompt to vary, every request is alike.
    alike = plan(512)
    assert alike.tail_request_latency == alike.base_request_latency


@pytest.mark.parametrize("unit, scale", [("ms", 1.0), ("us", 1000.0), ("s", 0.001)])
def test_a_full_deadline_is_met_in_any_unit(unit, scale):
    from mlsysim.core.units import Q_
    from mlsysim.solvers import ResponseTimeModel

    def meets(wcet):
        return ResponseTimeModel().solve(*(Q_(x * scale, unit) for x in (wcet, 0.2, 0.0, 0.3))).meets_deadline

    assert meets(0.1) and not meets(0.1 + 1e-9)


def test_rank_and_minimum_count_agree_for_rare_events():
    from mlsysim.physics.statistics import calc_split_conformal_min_count, calc_split_conformal_rank

    for alpha in (0.1, 1e-3, 1e-9):
        least = calc_split_conformal_min_count(alpha)
        assert calc_split_conformal_rank(least, alpha) <= least
        assert calc_split_conformal_rank(least - 1, alpha) > least - 1
    assert calc_split_conformal_rank(999_999_000, 1e-9) == 999_999_001


def test_long_dependency_chains_schedule_in_any_order():
    from mlsysim.physics.coordination import calc_earliest_schedule

    parents = {i: [i - 1] for i in range(1, 5000)}
    for order in (range(5000), reversed(range(5000))):
        assert calc_earliest_schedule(dict.fromkeys(order, 1), parents)[1][4999] == 5000
    with pytest.raises(ValueError, match="cycle"):
        calc_earliest_schedule({"a": 1, "b": 1}, {"a": ["b"], "b": ["a"]})


def test_sparse_support_and_scale_width_labels():
    """The L4 lists fp16_sparse, twice its dense rate."""
    from mlsysim import Hardware, Models
    from mlsysim.solvers import CompressionModel

    model, gpu = Models.Language.Llama3_8B, Hardware.Cloud.L4
    pruned = CompressionModel().candidate(model, gpu, method="pruning", sparsity_type="n_m", sparsity=0.5,
                                          baseline_precision="fp16", require_hardware_support=True)
    assert pruned.feasible and pruned.inference_speedup == 2
    sweep = CompressionModel().sweep(model, gpu, [dict(target_bitwidth=4, group_size=64, scale_bits=b) for b in (8, 16)])
    assert not set(sweep.frontier_labels) & set(sweep.dominated_labels)


def test_rare_requests_keep_requests_and_energy_consistent():
    from mlsysim.core.units import Q_
    from mlsysim.labs.experiments.v2_15_experiments import calculate_lifecycle

    x = calculate_lifecycle(horizon=Q_("1 h"), training_it_energy=Q_("0 kWh"), inference_it_energy_per_request=Q_("1 kWh/count"),
                            requests_per_time=Q_("0.4 count/h"), pue=1.0, carbon_intensity=Q_("1 kg/kWh"))
    assert x.inference_requests == pytest.approx(x.inference_facility_energy.m_as("kWh"))


def test_page_count_with_a_fixed_reply():
    """Average the pages of simulated requests whose replies are all 130 tokens."""
    import math
    import random
    from mlsysim import Hardware, Models
    from mlsysim.physics.memory import calc_capped_exponential_scale, calc_expected_paged_kv_tokens
    from mlsysim.solvers import ServingCapacityModel

    rng, reply, cap, page = random.Random(3), 130, 1024, 16
    for mean in (133, 400):
        scale = calc_capped_exponential_scale(mean - reply, cap - reply)
        pages = [math.ceil((reply + min(cap - reply, rng.expovariate(1 / scale))) / page) for _ in range(200_000)]
        allocated, _ = calc_expected_paged_kv_tokens(mean, cap, page, fixed_tokens=reply)
        assert allocated == pytest.approx(page * sum(pages) / len(pages), rel=0.005)
    assert calc_expected_paged_kv_tokens(reply, cap, page, fixed_tokens=reply)[0] == 144

    # Every reply needs nine pages, so no batch may need more than memory holds.
    model, gpu = Models.Language.Llama3_8B, Hardware.Cloud.L4
    plan = ServingCapacityModel().solve(model, gpu, qps=1, target_p99_latency_ms=30_000, max_seq_len=cap,
                                        mean_request_tokens=133, output_tokens=reply, max_batch_size=1024)
    replies = plan.active_batch_size * model.get_kv_cache_size(seq_len=144, batch_size=1, precision="fp16")
    assert model.size_in_bytes("fp16") + replies <= gpu.memory.capacity


def test_ties_count_as_ties():
    from mlsysim.core._rounding import at_most
    from mlsysim.core.units import Q_
    from mlsysim.physics.agents import calc_first_horizon_below
    from mlsysim.physics.coordination import calc_earliest_schedule
    from mlsysim.physics.robotics.control import calc_phase_lag_total
    from mlsysim.solvers import JerkLimitedStopModel, StoppingBudgetModel, TractionLossModel

    assert not at_most(float("inf"), 1.0) and at_most(1.0, float("inf"))
    assert calc_first_horizon_below(0.7, 0.49) == 3  # 0.7 ** 2 equals 0.49, so it is not below it
    for delay in ("1.9 ms", "1900 us", "0.0019 s"):
        lag = calc_phase_lag_total(Q_("10 Hz"), Q_("2 ms"), Q_(delay), phase_allowance=Q_("10.44 deg"))
        assert lag["within_allowance"]
    # Braking at exactly the traction limit is still within it.
    limit = TractionLossModel().solve(0.8, 0.23, Q_("1 m/s**2")).traction_ceiling
    assert TractionLossModel().solve(0.8, 0.23, limit).premise_holds
    # Parents may come from a generator.
    assert calc_earliest_schedule({"a": 2, "b": 3}, {"b": iter(["a"])})[1]["b"] == 5
    # Below the speed that reaches full deceleration, both stopping models give one ramp delay.
    v, a, j = Q_("0.25 m/s"), Q_("2 m/s**2"), Q_("4 m/s**3")
    budget = StoppingBudgetModel().solve(v, Q_("100 ms"), a, jerk=j)
    assert budget.ramp_delay.m_as("ms") == pytest.approx(187.5)
    assert JerkLimitedStopModel().solve(v, a, j).ramp_delay.m_as("ms") == pytest.approx(187.5)


def test_inputs_outside_the_model_are_rejected():
    from mlsysim.core.units import Q_
    from mlsysim.physics.memory import calc_expected_paged_kv_tokens
    from mlsysim.physics.robotics.actuation import calc_passive_compliance_stiffness_bound
    from mlsysim.physics.robotics.perception import calc_octree_depth

    with pytest.raises(ValueError):
        calc_expected_paged_kv_tokens(12, 8, fixed_tokens=12)
    with pytest.raises(ValueError):
        calc_passive_compliance_stiffness_bound(Q_("10 N"), Q_("1 N"), Q_("1 m/s"), Q_("-1 s"), Q_("1 m/s**2"))
    assert calc_octree_depth(Q_("1 m"), Q_("4 m")) == 0


def test_edges_that_used_to_crash():
    from mlsysim.core.units import Q_
    from mlsysim.physics.privacy import calc_membership_tpr_ceiling
    from mlsysim.solvers import KingmanQueueModel, PrunedSearchTreeModel

    assert calc_membership_tpr_ceiling(0.5, 1000) == 1.0
    # Regular arrivals and equal jobs: nobody waits, and load still sets the ratio (3 / 1).
    queue = KingmanQueueModel().solve(Q_("1 s"), 0.0, 0.0, 0.5, 0.75, 1.0)
    assert queue.wait_high.m_as("s") == 0
    assert queue.wait_ratio == pytest.approx(3.0)
    with pytest.raises(ValueError, match="depth"):
        PrunedSearchTreeModel().solve(2, 0.5, 0)


def test_boundary_cases_from_robotics_and_statistics():
    """Each case sits exactly on its limit in decimal arithmetic."""
    from mlsysim import Scenarios
    from mlsysim.core.units import Q_
    from mlsysim.physics.statistics import calc_mcnemar_max_discordant
    from mlsysim.solvers import (
        FrozenTransformModel,
        JerkLimitedStopModel,
        LeaseBudgetModel,
        SpillLimitedStopModel,
        StoppingBudgetModel,
    )

    def solve(cls, values):
        return cls().solve(*map(Q_, values.split()))

    # A lease of 1.8 ms that is renewed after 1.2 + 0.6 ms has already expired.
    assert not solve(
        LeaseBudgetModel, "1m/s 2m/s² 2m 0m 0m 10ms 1.8ms 1ms 1ms 0ms 0ms 1.2ms 0.6ms 10ms"
    ).fits
    # 250 mm of braking and 32 ms at 1 m/s use exactly 282 mm.
    assert solve(
        LeaseBudgetModel, "1m/s 2m/s² 0.282m 0m 0m 30ms 1ms 1ms 0ms 0ms 0ms 0.5ms 0.1ms 10ms"
    ).fits
    # At a = sqrt(v j) the stop is v**1.5 / j**0.5 = 62.5 mm, all the room left after the delay.
    stop = StoppingBudgetModel().solve(
        Q_("0.25 m/s"), Q_("100 ms"), Q_("2 m/s**2"), Q_("0.0875 m"), jerk=Q_("4 m/s**3")
    )
    assert stop.min_deceleration.m_as("m/s**2") == pytest.approx(1.0)
    assert solve(JerkLimitedStopModel, "1.21m/s 1.1m/s² 1m/s³").reaches_deceleration_bound
    assert not solve(
        SpillLimitedStopModel, "1m/s 0.980665m/s² 4m/s³ 10ms 2m 50mm 5mm"
    ).spills_at_free_deceleration
    assert not solve(FrozenTransformModel, "0.1mm/s 3s 0.3mm 1ms 2ms").exceeds_tolerance
    assert calc_mcnemar_max_discordant(27, 3.24) == 225  # 27**2 / 3.24
    latch = Scenarios.LatchScenarioTable.model_copy(update={"demonstrated_speed": Q_("0.35 m/s")})
    assert latch.supported_cell(Q_("0 mm"), Q_("35 cm/s"))


def test_whole_counts_and_rates_in_serving_scenarios():
    from mlsysim import Hardware, Models, Scenarios
    from mlsysim.solvers import ContinuousBatchingModel, ServingCapacityModel

    # The three tenants share 20 units. Two of them split the 12 left over, 0.9 of their share.
    pool = Scenarios.SharedPoolNoisyNeighbor
    unit = pool.kv_pool.units
    tight = pool.variant(kv_pool=20 * unit, swollen_share=8 * unit, base_sequences=10)
    assert tight.other_sequences == 9

    # 1.536e12 operations at 40% of 989 TFLOP/s.
    decode = Scenarios.Gpt2XlChatDecodeBatchesH100
    on_h200 = decode.variant(hardware=Hardware.Cloud.H200)
    assert on_h200.prefill_time.m_as("ms") == pytest.approx(1536e9 / (989e12 * 0.4) * 1e3)
    with pytest.raises(ValueError, match="no registered rate"):
        decode.hardware.registered_rate("int3")

    # 74,065 tokens fill 4,629 pages of 16 and one token of the next, and only 4,629 are free.
    model, gpu = Models.Language.Llama3_8B, Hardware.Cloud.L4
    plan = dict(qps=1, target_p99_latency_ms=1e9, mean_request_tokens=4096, output_tokens=130, max_batch_size=1)
    assert ServingCapacityModel().solve(model, gpu, max_seq_len=74_064, **plan).feasible
    assert not ServingCapacityModel().solve(model, gpu, max_seq_len=74_065, **plan).feasible

    trace = ContinuousBatchingModel().solve(model, gpu, 1024, 130, 1024, fixed_request_tokens=130).constraint_trace[1]
    assert "every request holds 130 tokens" in trace


def test_speed_ceiling_uses_its_own_braking_curve():
    from mlsysim.core.units import Q_
    from mlsysim.solvers import StoppingBudgetModel

    room, delay, a, j = 10.0, 0.1, 2.0, 4.0
    stop = StoppingBudgetModel().solve(
        Q_("0.25 m/s"), Q_(delay, "s"), Q_(a, "m/s**2"), Q_(room, "m"), jerk=Q_(j, "m/s**3")
    )
    # Above a**2 / j the ramps add a / (2 j) = 0.25 s of travel at full speed.
    assert stop.ceiling_lead_time.m_as("s") == pytest.approx(0.35)
    v = stop.speed_ceiling.m_as("m/s")
    assert v * 0.35 + v**2 / (2 * a) == pytest.approx(room)


def test_empty_inputs_give_a_clear_answer():
    import math
    from mlsysim.core.units import Q_
    from mlsysim.solvers import ModelCallModel, PrefixLayoutBillModel, TraceRetentionModel

    with pytest.raises(ValueError, match="prompt_tokens"):
        ModelCallModel().solve(Q_("1 ms"), Q_("1 ms"), 0, 0)
    with pytest.raises(ValueError, match="input_price"):
        PrefixLayoutBillModel().solve(3, 20, 10, 5, 0, Q_(0, "USD/token"), 0.5)
    kept = TraceRetentionModel().solve(0, 0, 7, Q_(1, "day"), Q_(1, "MB"), Q_(1, "day"), 0.5, 0, 0.1)
    assert kept.full_over_tail == math.inf
