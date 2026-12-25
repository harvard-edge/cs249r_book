import warnings

import pytest

from mlsysim import Engine, Hardware, Models, Q_, Systems
from mlsysim.solvers import (
    BatchingOptimizer,
    CheckpointModel,
    CompressionModel,
    DataModel,
    ServingCapacityModel,
    ServingModel,
    TopologyModel,
    TrainingMemoryModel,
)


DEVICE = Hardware.Cloud.H100
VISION = Models.Vision.ResNet50
LANGUAGE = Models.Language.Llama3_8B


@pytest.mark.parametrize("nodes", [-8, 0])
def test_topology_requires_nodes(nodes):
    with pytest.raises(ValueError, match="num_nodes"):
        TopologyModel().solve(Systems.Fabrics.InfiniBand_HDR, num_nodes=nodes)


def test_negative_checkpoint_interval():
    with pytest.raises(ValueError, match="checkpoint_interval_hours"):
        CheckpointModel().solve(VISION, DEVICE, checkpoint_interval_hours=-4)


def test_negative_data_demand():
    with pytest.raises(ValueError, match="workload_data_rate"):
        DataModel().solve(Q_("-1 GB/s"), DEVICE)


def test_quantization_cannot_widen_weights():
    with pytest.raises(ValueError, match="target_bitwidth.*fp32"):
        CompressionModel().solve(VISION, DEVICE, baseline_precision="fp32", target_bitwidth=64)


def test_batching_requires_positive_arrival_rate():
    with pytest.raises(ValueError, match="arrival_rate_qps"):
        BatchingOptimizer().solve(LANGUAGE, DEVICE, seq_len=8, sla_latency_ms=10000,
                                  arrival_rate_qps=0, max_search_batch=2)


@pytest.mark.parametrize("model, hardware", [(DEVICE, VISION), (None, DEVICE)])
def test_engine_requires_workload(model, hardware):
    with pytest.raises(TypeError, match="model.*Workload"):
        Engine.solve(model, hardware)


def test_serving_requires_transformer():
    with pytest.raises(TypeError, match="model.*TransformerWorkload"):
        ServingModel().solve(VISION, DEVICE, seq_len=8)


def test_serving_requires_bandwidth_units():
    with pytest.raises(TypeError, match="network_bandwidth.*quantity"):
        ServingModel().solve(LANGUAGE, DEVICE, seq_len=8, network_bandwidth=100)


def test_capacity_requires_numeric_milliseconds():
    with pytest.raises(TypeError, match="target_p99_latency_ms.*number in milliseconds"):
        ServingCapacityModel().solve(LANGUAGE, DEVICE, qps=1, target_p99_latency_ms=Q_(2, "s"))


def test_training_context_warning_matches_engine():
    model = Models.Language.GPT2
    limit = model.context_length
    memory = TrainingMemoryModel()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        memory.solve(model, DEVICE, batch_size=1, seq_len=limit)

    with pytest.warns(UserWarning, match="seq_len.*exceeds") as engine:
        Engine.solve(model, DEVICE, seq_len=limit + 1, is_training=True)
    with pytest.warns(UserWarning, match="seq_len.*exceeds") as training:
        memory.solve(model, DEVICE, batch_size=1, seq_len=limit + 1)
    assert str(training[0].message) == str(engine[0].message)
    assert training[0].filename == engine[0].filename == __file__
