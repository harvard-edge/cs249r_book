"""Known answers for solver and physics outputs.

Each docstring works out the expected value from the definition, never from the
package's output.
"""
import math

import pytest

from mlsysim import Engine, Hardware, Models, Systems
from mlsysim.core.units import GB, GiB, Q_, SEC_PER_YEAR_LEAP, labeled_capacity
from mlsysim import physics
from mlsysim.solvers import (
    BatchingOptimizer, CompressionModel, DataMovementEnergyModel, DataStallModel, DistributedModel,
    ServingModel, StorageFootprintModel, StreamVsStageModel, TailLatencyModel, TrainingRunModel,
    WeightStreamingModel,
)
from mlsysim.hardware.types import ComputeCore


def test_interleaved_pipeline_needs_a_microbatch_per_stage():
    """Interleaved 1F1B with p=4 cannot start with m=2 < p microbatches."""
    with pytest.raises(ValueError, match="n_microbatches"):
        physics.calc_pipeline_bubble(4, 2, 2)


def test_odd_torus_diameter():
    """The farthest node on a ring of 5 is 2 hops away, so three dims give 6."""
    assert physics.calc_torus_diameter(5, 3) == 6


def test_tree_allreduce_rounds_levels_up():
    """6 ranks need a 3-level tree; reduce + broadcast send 1 GB 2*3 times at 1 GB/s."""
    t = physics.calc_tree_allreduce_time(Q_(1, "GB"), 6, Q_(1, "GB/s"), Q_(0, "s"))
    assert t.m_as("s") == pytest.approx(6)


def test_double_tree_startup_counts_base_two_levels():
    """With an empty message and unit factors, 8 ranks cost 2*log2(8) = 6 startups."""
    t = physics.calc_double_binary_tree_allreduce_time(
        Q_(0, "byte"), 8, Q_(1, "GB/s"), Q_(1, "s"), latency_factor=1, bandwidth_factor=1)
    assert t.m_as("s") == pytest.approx(6)


def test_vla_bus_efficiency_cannot_exceed_one():
    """A bus cannot deliver more than its rated bandwidth."""
    with pytest.raises(ValueError):
        physics.calc_vla_inference_latency(
            Q_(1e9, "count"), Q_(2, "GB"), 10, 1, Q_(1, "TFLOPs/s"), Q_(100, "GB/s"), bus_efficiency=1.5)


def test_mg1_wait_uses_squared_variation():
    """Pollaczek-Khinchine at rho=1/2, cv=2 is 1 * (1 + 4) / 2 = 2.5."""
    assert physics.calc_mg1_wait_ratio(0.5, 2) == pytest.approx(2.5)


def test_speculation_cannot_accept_more_than_it_drafts():
    """M036."""
    with pytest.raises(ValueError):
        physics.calc_speculative_round_speedup(5, 4, 0.1)


def test_dynamic_power_is_cubic_when_voltage_tracks_clock():
    """P ~ C V^2 f, so 0.8x clock and voltage give 0.8**3 = 0.512."""
    assert physics.calc_dynamic_power_ratio(0.8) == pytest.approx(0.512)


def _spilled_read_s(traffic, footprint, capacity, hbm, link):
    resident = capacity / footprint
    return traffic * resident / hbm + traffic * (1 - resident) / link


def test_engine_spill_crosses_the_host_link():
    """70.6e9 params * 2 B = 141.2 GB on 80 GiB. The resident bytes stream at
    3.35 TB/s and the rest at PCIe Gen5 x16's 64 GB/s."""
    p = Engine.solve(Models.Language.Llama3_70B, Hardware.Cloud.H100)
    w, c = 70.6e9 * 2, 80 * 2**30
    assert p.latency_memory.m_as("s") == pytest.approx(_spilled_read_s(w, w, c, 3.35e12, 64e9), rel=1e-3)


def test_engine_spill_without_a_declared_link_assumes_pcie_gen5():
    """32 GT/s * 16 lanes / 8 bits = 64 GB/s when a node lists no host link."""
    h = Hardware.Cloud.H100.model_copy(update={"interconnect": None})
    p = Engine.solve(Models.Language.Llama3_70B, h)
    w, c = 70.6e9 * 2, 80 * 2**30
    assert p.latency_memory.m_as("s") == pytest.approx(
        _spilled_read_s(w, w, c, 3.35e12, 32e9 * 16 / 8), rel=1e-3)


def test_recompute_work_draws_power():
    """Energy follows hardware-busy time (HFU), which includes recomputed work."""
    p = Engine.solve(Models.Language.Llama3_8B, Hardware.Cloud.H100, batch_size=1, is_training=True,
                     seq_len=2048, activation_recomputation=True)
    assert p.hfu > p.mfu > 0
    expected = 700 * (0.30 + 0.70 * p.hfu) * p.latency.m_as("s")
    assert p.energy.m_as("J") == pytest.approx(expected)


def test_speculative_verification_attends_to_the_draft_tokens():
    """With the target as its own draft and every token accepted, a round makes
    K+1 = 5 tokens from 4 plain steps and one verify, so verify = 5*itl_spec - 4*itl.
    A compute-bound verify costs B*(2P*5 + 4*L*d*5*(S+4)) FLOPs: the 5 queries
    attend to the S prompt tokens plus the 4 drafts."""
    m, h, S, B = Models.Language.GPT3, Hardware.Cloud.H100, 1, 4096
    plain = ServingModel().solve(m, h, seq_len=S, batch_size=B)
    spec = ServingModel().solve(m, h, seq_len=S, batch_size=B, draft_model=m, draft_acceptance_rate=1.0)
    verify = 5 * spec.itl.m_as("s") - 4 * plain.itl.m_as("s")
    P, L, d = m.parameters.m_as("count"), 96, 12288
    flops = B * (2 * P * 5 + 4 * L * d * 5 * (S + 4))
    assert verify == pytest.approx(flops / (989e12 * 0.5), rel=1e-7)


def test_weight_streaming_prefill_rate_counts_every_prompt_token():
    """A pass over all layers handles batch * seq_len prompt tokens."""
    m = Models.Language.Llama3_8B
    r = WeightStreamingModel().solve(m, Hardware.Cloud.Cerebras_CS3, seq_len=128, batch_size=2, phase="prefill")
    layer_s = max(r.layer_compute_time.m_as("s"), r.layer_injection_time.m_as("s"))
    assert r.throughput_tokens_per_sec == pytest.approx(2 * 128 / (layer_s * 32))


def test_general_service_time_halves_the_wait_when_deterministic():
    """(cv^2 + 1)/2 is 1/2 for constant service, so M/D/1 waits half of M/M/1."""
    mm1 = TailLatencyModel().solve(80, 10)
    md1 = TailLatencyModel().solve(80, 10, service_time_cv=0)
    assert md1.p99_latency.m_as("ms") - 10 == pytest.approx((mm1.p99_latency.m_as("ms") - 10) / 2)


def test_slo_ratio_is_wait_over_five_service_times():
    """The documented threshold is five service times (50 ms here)."""
    r = TailLatencyModel().solve(80, 10)
    assert r.slo_headroom_ratio == pytest.approx((r.p99_latency.m_as("ms") - 10) / 50)


def test_batching_picks_the_largest_batch_that_meets_the_deadline():
    """Recompute the choice from the M/M/1 waiting-time formula.

    A server that finishes b requests every T seconds completes one every T/b.
    The wait exceeds t with probability rho * exp(-t * (1 - rho) * b / T).
    """
    m, h, S, qps, sla = Models.Language.Llama3_8B, Hardware.Cloud.H100, 128, 30.0, 1.5

    def p99(b):
        prompt = ServingModel().solve(m, h, seq_len=S, batch_size=b)
        finished = ServingModel().solve(m, h, seq_len=2 * S, batch_size=b)  # prompt and reply
        T = prompt.ttft.m_as("s") + (S - 1) * finished.itl.m_as("s")
        rho = qps * T / b
        if rho >= 1:
            return math.inf
        return T + max(0.0, math.log(rho / 0.01) * T / b / (1 - rho))

    r = BatchingOptimizer().solve(m, h, seq_len=S, sla_latency_ms=1000 * sla, arrival_rate_qps=qps, max_search_batch=256)
    meets = [b for b in range(1, 257) if p99(b) <= sla]
    assert 1 < max(meets) < 256
    assert r.best_batch_size == max(meets)
    assert r.p99_latency.m_as("s") == pytest.approx(p99(max(meets)))


def test_uneven_pipeline_overhead_follows_the_longest_stage():
    """33 layers over 4 stages leave ceil(33/4) = 9 on the longest. A training step
    is charged three forward-equivalents, so 1 ms per layer adds 27 ms."""
    model = Models.Language.Llama3_8B.model_copy(update={"layers": 33})
    kw = dict(model=model, fleet=Systems.Clusters.Research_256, batch_size=256, pp_size=4)
    taxed = DistributedModel().solve(layer_overhead_ms=1.0, **kw).node_profile.latency_overhead
    free = DistributedModel().solve(layer_overhead_ms=0.0, **kw).node_profile.latency_overhead
    assert (taxed - free).m_as("ms") == pytest.approx(9 * 3)


def test_distributed_spill_crosses_the_host_link():
    """The same two-tier read as the single-node engine, never HBM speed for both tiers."""
    r = DistributedModel().solve(Models.Language.Llama3_70B, Systems.Clusters.Research_256, batch_size=256)
    n = r.node_profile
    assert not n.feasible
    spill = n.offload_spill_bytes.m_as("byte")
    foot = n.memory_footprint.m_as("byte")
    hbm = Systems.Clusters.Research_256.node.accelerator.memory.bandwidth.m_as("B/s")
    s = spill / foot
    assert n.offload_effective_bw.m_as("B/s") == pytest.approx(1 / ((1 - s) / hbm + s / 64e9), rel=1e-6)


def test_energy_balance_batch_is_ridge_over_intensity():
    """Bytes cost 10x a FLOP and each weight byte feeds one FLOP, so 10 reuses balance."""
    r = DataMovementEnergyModel().solve(Q_("1 pJ/flop"), Q_("10 pJ/byte"), 2, Q_("2 byte"), Q_("2 byte"))
    assert r.balance_batch == pytest.approx(10)


def test_shard_count_rounds_to_nearest():
    """1100 / 300 = 3.67 shards is reported as 4."""
    r = StorageFootprintModel().solve(Q_(10, "param"), Q_(2, "byte/param"), Q_(1100, "byte"), Q_(20, "byte"),
                                      Q_(4, "s"), Q_(1, "s"), Q_(300, "byte"), 2)
    assert r.shard_count == 4


def test_overlapped_stall_is_a_share_of_the_overlapped_step():
    """4 s of I/O over 1 s of compute idles 3 s of a 4 s step."""
    assert DataStallModel().solve(Q_(1, "s"), Q_(4, "s")).overlapped_stall == pytest.approx(0.75)


def test_staging_pays_egress_once_per_run():
    """Free storage leaves only egress: 10 runs * 1 GB * 2 USD = 20 staged; 3 epochs streamed = 60."""
    r = StreamVsStageModel().solve(Q_(1, "GB"), 3, 10, Q_(0, "USD/GB/day"), Q_(0, "USD/GB/day"),
                                   Q_(2, "USD/GB"), Q_(1, "day"))
    assert (r.stage_cost, r.stream_cost) == (pytest.approx(20), pytest.approx(60))


def test_compute_bound_int8_speedup_is_the_ratio_of_rates():
    """Compute sets both times, so the speedup is INT8 624 TOPS over FP32 19.5 TFLOP/s."""
    r = CompressionModel().solve(Models.Vision.EfficientNetB7, Hardware.Cloud.A100, target_bitwidth=8)
    assert r.compression_ratio == pytest.approx(4)
    assert r.inference_speedup == pytest.approx(624 / 19.5)


def test_training_overheads_compound():
    """10% then 20% overhead is 1.1 * 1.2 = 1.32 times the scaled time."""
    kw = dict(model=Models.Language.Llama3_8B, fleet=Systems.Clusters.Research_256, local_efficiency=0.4,
              scaling_efficiency=0.9, tokens=Q_(1e12, "count"))
    r = TrainingRunModel().solve(overheads={"a": 0.10, "b": 0.20}, **kw)
    last = list(r.stage_times.values())[-1]
    assert (last / (r.compute_time / 0.9)).m_as("dimensionless") == pytest.approx(1.32)


def test_headline_rate_must_equal_its_listed_precision():
    """A 5% disagreement between the two entries for one rate is a data error."""
    with pytest.raises(ValueError, match="peak_flops"):
        ComputeCore(peak_flops=Q_(100, "TFLOPs/s"), peak_precision="fp16",
                    precision_flops={"fp16": Q_(105, "TFLOPs/s")})


def test_labeled_capacity_of_exactly_one_prefix():
    """1 GiB is sold as 1 GB, not 1024 MB."""
    q = labeled_capacity(1 * GiB)
    assert q.magnitude == 1
    assert str(q.units) == str((1 * GB).units)


def test_leap_year_average_seconds():
    """365.25 days * 86,400 s = 31,557,600 s."""
    assert SEC_PER_YEAR_LEAP == 31_557_600


def test_reasoning_step_length_is_the_declared_fifty_tokens():
    """The documented default is 50 tokens per step, so 10 steps generate 500."""
    from mlsysim.solvers import InferenceScalingModel

    r = InferenceScalingModel().solve(Models.Language.Llama3_8B, Hardware.Cloud.H100, reasoning_steps=10)
    assert r.tokens_generated == 500
