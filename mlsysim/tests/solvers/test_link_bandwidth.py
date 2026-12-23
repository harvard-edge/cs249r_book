"""Track directional bandwidth from the vendor convention to transfer time."""

import pytest

from mlsysim import Hardware, Models, Q_, Systems
from mlsysim.cli.schemas import MlsysPlanSchema
from mlsysim.solvers import WeightStreamingModel


def test_mi300x_node_uses_one_way_injection_across_all_peers():
    node = Systems.Nodes.Server_8x_MI300X
    # AMD's MI300X platform has a full mesh with one duplex link per peer.
    duplex = (node.accelerators_per_node - 1) * Q_("128 GB/s")
    assert node.intra_node_bw == duplex / 2


def test_nvl72_plan_splits_duplex_rack_bandwidth_across_accelerators():
    rack = Hardware.Cloud.GB200_NVL72
    plan = MlsysPlanSchema.model_validate({
        "version": "1.0",
        "name": "NVLink rack",
        "workload": {"name": "Llama3_8B"},
        "hardware": {"name": "GB200_NVL72", "accelerators": rack.accelerator_count},
    })
    node = plan.fleet_obj.node
    assert node.intra_node_bw == rack.interconnect.bandwidth / (2 * rack.accelerator_count)


def test_weight_injection_time_is_independent_of_bandwidth_convention():
    wafer = Hardware.Cloud.Cerebras_CS3
    model = Models.Language.Llama3_8B
    rate = wafer.interconnect.bandwidth_per_direction
    duplex = wafer.interconnect.model_copy(update={"direction": "bidirectional_total", "bandwidth": 2 * rate})
    device = wafer.model_copy(update={"interconnect": duplex})
    result = WeightStreamingModel().solve(model, device, seq_len=128)
    expected = model.size_in_bytes("fp16") / model.layers / rate
    assert result.layer_injection_time.m_as("ms") == pytest.approx(expected.m_as("ms"))


@pytest.mark.parametrize("length,batch", [(0, 1), (1, 0)])
def test_weight_streaming_requires_a_nonempty_request_and_batch(length, batch):
    with pytest.raises(ValueError, match="seq_len|batch_size"):
        WeightStreamingModel().solve(
            Models.Language.Llama3_8B, Hardware.Cloud.Cerebras_CS3, seq_len=length, batch_size=batch, phase="prefill",
        )


@pytest.mark.parametrize("phase", ["decode", "prefill"])
def test_weight_streaming_knee_counts_linear_work_per_request(phase):
    model, wafer = Models.Language.Llama3_8B, Hardware.Cloud.Cerebras_CS3
    length, efficiency = 128, 0.5
    result = WeightStreamingModel().solve(
        model, wafer, seq_len=length, phase=phase, batch_size=4, efficiency=efficiency,
    )
    tokens_per_request = length if phase == "prefill" else 1
    flops_per_request = 2 * model.effective_compute_parameters.m_as("count") * tokens_per_request
    available = (result.layer_injection_time * model.layers * wafer.peak_for_precision("fp16") * efficiency).m_as("flop")
    # The returned integer is the largest batch whose linear work fits the injection window.
    batch = result.optimal_batch_size
    assert batch * flops_per_request <= available < (batch + 1) * flops_per_request
