"""A stored size describes the file. Training holds one value per parameter."""

import pytest

from mlsysim import Hardware, Systems
from mlsysim.core.units import Q_
from mlsysim.models.types import Workload
from mlsysim.solvers import DistributedModel, SingleNodeModel, TrainingStateModel
from mlsysim.engine.solvers.parallelism import ParallelLayoutModel, ZeroShardingModel

# 1e9 parameters: 2 GB of weights, 2 GB of gradients and 12 GB of Adam state.
MODEL = Workload(
    name="declared", architecture="dense", parameters=Q_(1e9, "count"),
    model_size=Q_(2.5, "GB"), inference_flops=Q_(1e9, "flop"),
)


def test_training_solvers_agree_on_state_and_gradients():
    state = TrainingStateModel().solve(MODEL, 1, 1, Q_(0, "GB"))
    assert state.gradients.m_as("GB") == pytest.approx(2)
    assert state.persistent_state.m_as("GB") == pytest.approx(16)

    zero = ZeroShardingModel().solve(MODEL, 4).stage_state
    assert [zero[k].m_as("GB") for k in ("DDP", "ZeRO-1", "ZeRO-2", "ZeRO-3")] == pytest.approx([16, 7, 5.5, 4])

    layout = ParallelLayoutModel().solve(
        MODEL, 1, 1, 4, 1, 1024, 6, Q_(100, "TFLOP/s"), 0.5, Q_(50, "GB/s"), 0)
    assert layout.gradient_bytes.m_as("GB") == pytest.approx(2)
    assert layout.state_total.m_as("GB") == pytest.approx(16)


@pytest.mark.parametrize("tp_size", [1, 2])
def test_splitting_a_model_conserves_its_training_state(tp_size):
    result = DistributedModel().solve(
        MODEL, Systems.Clusters.Lab_64_H100, batch_size=64, tp_size=tp_size, precision="fp16")
    assert result.node_profile.memory_footprint.m_as("GB") * tp_size == pytest.approx(16)


def test_serving_still_uses_the_declared_size():
    result = SingleNodeModel().solve(MODEL, Hardware.Cloud.H100, precision="fp16")
    assert result.memory_footprint.m_as("GB") == pytest.approx(2.5)
