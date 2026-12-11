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


@pytest.mark.parametrize("pipeline_stages,microbatches,accumulation,recompute", [
    (1, 1, 1, False), (2, 1, 1, False), (5, 1, 1, False), (5, 4, 2, True),
])
def test_pipeline_critical_path_pays_each_layers_tp_transfers(
    pipeline_stages, microbatches, accumulation, recompute,
):
    model = Models.Language.GPT2_Small
    # Two TP ranks on each node, one pipeline stage per node. Vary only the
    # link bandwidth to isolate link-payload time from compute and startup.
    base = Systems.Clusters.Research_256
    seq_len = 128
    batch = microbatches * accumulation
    congestion = 1.5
    links = [Q_("1 MB/s"), Q_("10 MB/s")]
    times = []
    for link in links:
        node = base.node.model_copy(update={"accelerators_per_node": 2, "intra_node_bw": link})
        fleet = base.model_copy(update={"node": node, "count": pipeline_stages})
        result = DistributedModel().solve(
            model, fleet, batch_size=batch, seq_len=seq_len, tp_size=2, pp_size=pipeline_stages,
            microbatch_count=microbatches, gradient_accumulation_steps=accumulation,
            activation_recomputation=recompute, congestion_factor=congestion,
        )
        times.append(result.step_latency_total.m_as("s"))

    # Follow the first microbatch through every layer; subsequent ones complete
    # at the cadence of the busiest stage. Repeat for each accumulation schedule.
    stage_layers, remainder = divmod(model.layers, pipeline_stages)
    busiest = stage_layers + bool(remainder)
    critical_layers = model.layers + (microbatches - 1) * busiest
    payload = seq_len * model.hidden_dim * 2  # FP16; a two-rank ring moves one payload per rank
    transfers_per_layer = 6 if recompute else 4
    bytes_on_path = accumulation * critical_layers * transfers_per_layer * payload
    slope = 1 / links[0].m_as("byte/s") - 1 / links[1].m_as("byte/s")
    assert times[0] - times[1] == pytest.approx(congestion * bytes_on_path * slope)


@pytest.mark.parametrize("name", ["GPT3", "Mixtral_8x7B", "DeepSeek_V3"])
def test_active_parameters_determine_training_work_but_all_weights_remain_resident(name):
    from mlsysim.solvers import CommunicationIntensityModel, TensorParallelLayerModel, TrainingRunModel

    model = getattr(Models.Language, name).model_copy(update={"context_length": 128})
    tokens = 1024
    active = getattr(model, "active_parameters", model.parameters).m_as("count")
    stored = model.parameters.m_as("count")
    expected_work = 6 * active * tokens
    rate, link = Q_("100 TFLOP/s"), Q_("10 GB/s")
    run = TrainingRunModel().solve(model, Systems.Clusters.Research_256, 0.5, 0.8, {}, tokens=Q_(tokens, "count"))
    layout = ParallelLayoutModel().solve(model, 1, 1, 2, 1, tokens, 6, rate, 0.5, link, 0.5)
    layer = TensorParallelLayerModel().solve(model, 2, tokens, rate, 0.5, {"fabric": link})
    intensity = CommunicationIntensityModel().solve(model, tokens // model.context_length, link, rate)
    assert intensity.flops_per_step.m_as("flop") == pytest.approx(expected_work)
    assert intensity.bytes_per_step.m_as("byte") == pytest.approx(2 * 2 * stored)
    assert run.total_flops.m_as("flop") == pytest.approx(expected_work)
    assert layout.step_flops.m_as("flop") == pytest.approx(expected_work)
    assert layer.layer_flops.m_as("flop") == pytest.approx(2 * active * tokens / model.layers)
    assert layout.state_total.m_as("byte") == pytest.approx(16 * stored)
    assert layout.gradient_bytes.m_as("byte") == pytest.approx(2 * stored)


@pytest.mark.parametrize("name", ["GPT2_Small", "Llama3_8B"])
@pytest.mark.parametrize("precision,width", [("fp16", 2), ("fp32", 4)])
def test_lora_gradient_sync_prices_each_adapter_element_once(name, precision, width):
    model = getattr(Models.Language, name)
    fleet = small_fleet(capacity=Q_("80 GiB"), nodes=2)
    result = DistributedModel().solve(model, fleet, batch_size=2, seq_len=1, precision=precision, is_lora=True)
    # Four adapted matrices (Q, K, V, O) per layer. Each adapter has two
    # rank-16 factors of width H in this model's square-projection approximation.
    trainable = min(model.parameters.m_as("count"), model.layers * 4 * 2 * 16 * model.hidden_dim)
    gradient = Q_(trainable * width, "byte")
    bandwidth = fleet.fabric.bandwidth / fleet.fabric.oversubscription_ratio
    expected = gradient / bandwidth + 2 * fleet.fabric.latency
    assert result.dp_communication_latency.m_as("s") == pytest.approx(expected.m_as("s"))


@pytest.mark.parametrize("tp", [1, 2])
@pytest.mark.parametrize("length,recompute", [(3, False), (57, False), (57, True)])
def test_ssm_partition_preserves_sequence_work_and_activation_io(tp, length, recompute):
    model = Models.StateSpace.Mamba_130M
    base = Systems.Clusters.Research_256
    node = base.node.model_copy(update={"accelerators_per_node": tp})
    fleet = base.model_copy(update={"node": node, "count": 1})
    batch = 2
    profile = DistributedModel().solve(
        model, fleet, batch_size=batch, seq_len=length, tp_size=tp,
        activation_recomputation=recompute,
    ).node_profile
    assert profile.feasible
    passes = 4 if recompute else 3
    ops = batch * length * model.inference_flops.m_as("flop") * passes / tp
    weights = model.parameters.m_as("count") * 2
    activations = batch * length * 2 * model.layers * model.hidden_dim * 2 * passes
    assert (profile.latency_compute * profile.peak_flops_actual).m_as("flop") == pytest.approx(ops)
    assert (profile.latency_memory * profile.peak_bw_actual).m_as("byte") == pytest.approx((weights + activations) / tp)


@pytest.mark.parametrize("ep,tp,pp", [(1, 1, 1), (2, 1, 1), (8, 1, 1), (4, 2, 2)])
def test_shared_moe_attention_adapters_keep_their_bytes_on_expert_ranks(ep, tp, pp):
    model = Models.Language.Mixtral_8x7B
    fleet = small_fleet(capacity=Q_("256 GiB"), nodes=2 * ep * tp * pp)
    opts = dict(batch_size=2, seq_len=2, ep_size=ep, tp_size=tp, pp_size=pp, is_lora=True)
    full = DistributedModel().solve(model, fleet, **opts)
    zero1 = DistributedModel().solve(model, fleet, zero_stage=1, **opts)
    zero2 = DistributedModel().solve(model, fleet, zero_stage=2, **opts)
    local_adapters = model.layers * 4 * 2 * 16 * model.hidden_dim / (tp * pp)
    gradient = Q_(local_adapters * 2, "byte")
    adam = Q_(local_adapters * 12, "byte")
    bw = fleet.fabric.bandwidth / fleet.fabric.oversubscription_ratio
    assert full.dp_communication_latency.m_as("s") == pytest.approx((gradient / bw + 2 * fleet.fabric.latency).m_as("s"))
    # Two DP ranks. ZeRO-1 halves Adam state; ZeRO-2 also halves gradients
    # and their staging buffer with every other memory component fixed.
    assert (full.node_profile.memory_footprint - zero1.node_profile.memory_footprint).m_as("byte") == pytest.approx(adam.m_as("byte") / 2)
    bucket_fraction = 0.05  # TrainingMemoryModel's default gradient staging reserve
    saved_gradients = (zero1.node_profile.memory_footprint - zero2.node_profile.memory_footprint).m_as("byte")
    assert saved_gradients == pytest.approx(gradient.m_as("byte") * (1 + bucket_fraction) / 2)
