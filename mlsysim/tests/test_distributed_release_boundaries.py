"""Independent byte, update-time, and work budgets for public training APIs."""

import pytest

from mlsysim import Models, Systems
from mlsysim.core.units import Q_
from mlsysim.solvers import DistributedModel, ParallelLayoutModel, ParallelismOptimizer, ZeroShardingModel


def small_fleet(*, capacity, nodes=1, fabric_bandwidth=None):
    base = Systems.Clusters.Research_256
    memory = base.node.accelerator.memory.model_copy(update={"capacity": capacity})
    gpu = base.node.accelerator.model_copy(update={"memory": memory})
    node = base.node.model_copy(update={"accelerator": gpu, "accelerators_per_node": 1})
    fabric = base.fabric
    if fabric_bandwidth is not None:
        fabric = fabric.model_copy(update={"bandwidth": fabric_bandwidth})
    return base.model_copy(update={"node": node, "count": nodes, "fabric": fabric})


def test_static_state_screen_uses_requested_precision():
    model = Models.Language.GPT2_Small
    params = model.parameters.m_as("count")
    optimizer = ParallelismOptimizer()
    # INT8: 1 B for each weight and gradient, 12 B for Adam. A 15 B/param
    # budget admits this layout even though it cannot admit 16-bit state.
    fleet = small_fleet(capacity=Q_(15 * params / 0.9, "byte"))
    assert optimizer.solve(model, fleet, 1, precision="int8", seq_len=1).best_config["dp"] == 1
    # FP32 state fits the device, but exceeds the documented static screen.
    fleet = small_fleet(capacity=Q_(20 * params / 0.94, "byte"))
    assert DistributedModel().solve(model, fleet, batch_size=1, precision="fp32", seq_len=1).node_profile.feasible
    with pytest.raises(ValueError, match="90%"):
        optimizer.solve(model, fleet, 1, precision="fp32", seq_len=1)


@pytest.mark.parametrize("kwargs, label", [
    ({"precision": "bad-format"}, "precision"),
    ({"efficiency": 0}, "efficiency"),
    ({"max_tp": 0}, "max_tp"),
    ({"max_pp": -1}, "max_pp"),
])
def test_optimizer_identifies_invalid_request(kwargs, label):
    with pytest.raises(ValueError, match=label):
        ParallelismOptimizer().solve(Models.Language.GPT2_Small, Systems.Clusters.Research_256, 256, **kwargs)


@pytest.mark.parametrize("accumulation", [1, 4])
def test_network_bound_update_pays_full_gradient_sync(accumulation):
    model = Models.Language.GPT2_Small
    fleet = small_fleet(capacity=Q_("80 GiB"), nodes=2, fabric_bandwidth=Q_("10 MB/s"))
    opts = dict(batch_size=8, seq_len=8, gradient_accumulation_steps=accumulation)
    serial = DistributedModel().solve(model, fleet, **opts)
    overlapped = DistributedModel().solve(model, fleet, overlap_comm=True, overlap_efficiency=1, **opts)
    # Two DP ranks: two startups and one complete FP16 gradient payload per rank per update.
    bw = fleet.fabric.bandwidth / fleet.fabric.oversubscription_ratio
    transfer = Q_(model.parameters.m_as("count") * 2, "byte") / bw + 2 * fleet.fabric.latency
    assert serial.dp_communication_latency.m_as("s") == pytest.approx(transfer.m_as("s"))
    assert overlapped.step_latency_total >= transfer
    hidden = serial.step_latency_total - overlapped.step_latency_total
    backward = serial.node_profile.latency_compute * 2 / (3 * accumulation)
    assert hidden.m_as("s") == pytest.approx(min(backward, transfer).m_as("s"))


@pytest.mark.parametrize("dp", [1, 2, 32])
def test_parallel_layout_prices_its_reported_ring_bytes(dp):
    model = Models.Language.GPT2_Small
    bandwidth = Q_("100 GB/s")
    result = ParallelLayoutModel().solve(
        model, 1, 1, dp, 1, 1024, 6, Q_("100 TFLOP/s"), 0.5, bandwidth, 0.75,
    )
    gradient_bytes = model.parameters.m_as("count") * 2
    ring_bytes = 2 * (dp - 1) / dp * gradient_bytes
    assert result.ring_bytes.m_as("byte") == pytest.approx(ring_bytes)
    assert result.allreduce_time.m_as("s") == pytest.approx(ring_bytes / bandwidth.m_as("byte/s"))
    if dp == 1:
        assert result.overlap_share == 0
        assert result.step_time == result.compute_time


def test_bert_distributed_step_uses_whole_sequence_baseline():
    model = Models.Language.BERT_Base
    fleet = small_fleet(capacity=Q_("80 GiB"), nodes=2)
    seq_len = 128
    result = DistributedModel().solve(model, fleet, batch_size=2, seq_len=seq_len, efficiency=0.5)
    # One complete reference sequence per rank, one forward + two backward passes.
    peak = fleet.node.accelerator.peak_for_precision("fp16")
    expected = 3 * model.inference_flops / (0.5 * peak)
    assert result.node_profile.latency_compute.m_as("s") == pytest.approx(expected.m_as("s"))


@pytest.mark.parametrize("ranks", [1, 2, 64])
def test_zero3_moves_only_remote_shards(ranks):
    model = Models.Language.GPT2_Small
    bw = Q_("100 GB/s")
    r = ZeroShardingModel().solve(model, ranks, link_bandwidth=bw)
    # Two full weight gathers and one gradient scatter exchange the shards
    # owned by the other ranks, with one local shard per full tensor.
    per_phase = model.size_in_bytes().m_as("byte") / ranks * (ranks - 1)
    assert r.gather_traffic.m_as("byte") == pytest.approx(3 * per_phase)
    assert r.gather_time.m_as("s") == pytest.approx(3 * per_phase / bw.m_as("byte/s"))
    assert r.traffic_multiple["ZeRO-3"] == (0.0 if ranks == 1 else 1.5)
