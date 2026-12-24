"""Count token bytes and collective startups separately for expert training."""

import math

import pytest

from mlsysim import Models, Systems
from mlsysim.engine.solvers.utils import _intra_node_latency
from mlsysim.solvers import DistributedModel


@pytest.mark.parametrize("layers,pp,microbatches,accumulation,replay", [
    (1, 1, 1, 1, False),
    (32, 1, 1, 1, False),
    (32, 1, 2, 1, False),
    (32, 1, 1, 2, True),
    (31, 2, 2, 2, True),
])
def test_expert_step_counts_dispatch_and_return_per_layer(layers, pp, microbatches, accumulation, replay):
    model = Models.Language.Mixtral_8x7B.model_copy(update={"layers": layers})
    fleet = Systems.Clusters.Training_1K_NDR
    ep, length = model.experts, 128
    batch = fleet.total_accelerators
    result = DistributedModel().solve(
        model, fleet, batch_size=batch, seq_len=length, ep_size=ep, pp_size=pp, zero_stage=1,
        microbatch_count=microbatches, gradient_accumulation_steps=accumulation,
        activation_recomputation=replay, overlap_comm=False,
    )
    # The whole fleet owns batch * length tokens. Pipeline stages see the same tokens.
    tokens_per_sender = batch * length / (fleet.total_accelerators / pp)
    bytes_per_token = model.hidden_dim * 2 * model.active_experts_per_token  # FP16
    remote_bytes = tokens_per_sender * bytes_per_token * (ep - 1) / ep
    # Eight experts fill one eight-accelerator node, so tokens stay on its links.
    transfer = remote_bytes / fleet.node.intra_node_bw.m_as("byte/s")
    startups = (ep - 1) * _intra_node_latency(fleet.node).m_as("s") * microbatches * accumulation
    # Forward and backward each exchange twice. Replay adds one forward.
    layer_time = (transfer + startups) * (6 if replay else 4)
    longest_stage = math.ceil(layers / pp)
    assert result.ep_communication_latency.m_as("s") == pytest.approx(longest_stage * layer_time)
    bubble = result.node_profile.latency.m_as("s") * (pp - 1) / microbatches
    bubble += (layers - longest_stage) * layer_time / microbatches
    assert result.pipeline_bubble_latency.m_as("s") == pytest.approx(bubble)
    serial = result.node_profile.latency + result.dp_communication_latency
    assert result.step_latency_total.m_as("s") == pytest.approx(serial.m_as("s") + longest_stage * layer_time + bubble)


def test_tp_groups_split_the_tokens_across_expert_ranks():
    model = Models.Language.Mixtral_8x7B
    fleet = Systems.Clusters.Training_1K_NDR
    options = dict(batch_size=fleet.total_accelerators, seq_len=128, tp_size=2, pp_size=2, zero_stage=1)
    local = DistributedModel().solve(model, fleet, ep_size=1, **options)
    sharded = DistributedModel().solve(model, fleet, ep_size=model.experts, **options)
    assert local.ep_communication_latency.m_as("s") == 0
    # At fixed fleet and batch size each TP group still reduces the same number of tokens.
    assert sharded.tp_communication_latency.m_as("s") == pytest.approx(local.tp_communication_latency.m_as("s"))


def test_experts_split_across_nodes_use_the_fabric():
    model = Models.Language.Mixtral_8x7B
    fleet = Systems.Clusters.Training_1K_NDR
    faster = fleet.model_copy(update={"fabric": fleet.fabric.model_copy(update={"bandwidth": 2 * fleet.fabric.bandwidth})})
    options = dict(batch_size=fleet.total_accelerators, seq_len=128, ep_size=8, zero_stage=1)
    inside = [DistributedModel().solve(model, f, **options).ep_communication_latency for f in (fleet, faster)]
    across = [DistributedModel().solve(model, f, tp_size=2, **options).ep_communication_latency for f in (fleet, faster)]
    assert inside[0] == inside[1]
    assert across[0] > across[1]


@pytest.mark.parametrize("is_lora", [True, False])
def test_shared_weights_synchronize_across_expert_ranks(is_lora):
    """One node, one replica: experts have no second copy, but attention has eight."""
    model = Models.Language.Mixtral_8x7B
    fleet = Systems.Clusters.Research_256.model_copy(update={"count": 1})
    result = DistributedModel().solve(
        model, fleet, batch_size=8, ep_size=8, seq_len=512, is_lora=is_lora, overlap_comm=False,
    )
    if is_lora:  # rank-16 pairs on four square projections per layer
        copied = model.layers * 4 * 2 * model.hidden_dim * 16
    else:  # total = shared + routed and active = shared + routed * k / E
        total, active = model.parameters.m_as("count"), model.active_parameters.m_as("count")
        routed = (total - active) / (1 - model.active_experts_per_token / model.experts)
        copied = total - routed
    ring_bytes = copied * 2 * 2 * 7 / 8  # FP16, reduce then gather
    link = fleet.node.intra_node_bw.m_as("byte/s")
    expected = ring_bytes / link + 14 * _intra_node_latency(fleet.node).m_as("s")
    assert result.dp_communication_latency.m_as("s") == pytest.approx(expected)
