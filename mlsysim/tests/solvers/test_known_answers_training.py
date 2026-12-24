"""Mixed precision training footprints."""

import pytest

from mlsysim import Q_
from mlsysim.engine.solvers.training import TrainingStateModel
from mlsysim.models.types import Workload


def test_training_state():
    model = Workload(name="Toy", architecture="dense", parameters=Q_(6e9, "count"))
    result = TrainingStateModel().solve(model, 2, 3, Q_(10, "GB"))
    # Each TP rank has 3B parameters at 16 bytes each and 5 GB of activations.
    assert result.tp_total_per_device.m_as("GB") == pytest.approx(48 + 5)
    # Offload leaves four bytes per parameter. Sharded Adam holds two FP32 slots per local billion.
    assert result.tp_offloaded_per_device.m_as("GB") == pytest.approx(12 + 5)
    assert result.zero_weights_and_moments_per_device.m_as("GB") == pytest.approx(6 + 8)
