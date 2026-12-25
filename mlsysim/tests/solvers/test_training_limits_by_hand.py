"""Training estimates checked against limits a student can work out by hand."""

import warnings

import pytest

from mlsysim import Engine, Hardware, Models, Systems
from mlsysim.solvers import DistributedModel


def test_cnn_training_memory_counts_one_saved_feature_map_copy_per_image():
    """Backpropagation keeps each layer's output, so memory grows by the feature maps of every image."""
    model, card = Models.Vision.ResNet50, Hardware.Cloud.T4
    bytes_per_value = 2  # FP16
    per_image = model.feature_map_elements.m_as("count") * bytes_per_value
    small = Engine.solve(model, card, batch_size=1, precision="fp16", is_training=True)
    large = Engine.solve(model, card, batch_size=1024, precision="fp16", is_training=True)
    grown = large.memory_footprint.m_as("byte") - small.memory_footprint.m_as("byte")
    assert grown == pytest.approx(1023 * per_image)


def test_cnn_training_batch_that_exceeds_the_card_is_not_feasible():
    """1,024 ResNet-50 images hold about 23 GB of FP16 feature maps, more than a 16 GiB T4."""
    model, card = Models.Vision.ResNet50, Hardware.Cloud.T4
    feature_maps = 1024 * model.feature_map_elements.m_as("count") * 2
    assert feature_maps > card.memory.capacity.m_as("byte")
    result = Engine.solve(model, card, batch_size=1024, precision="fp16", is_training=True)
    assert not result.feasible
    assert any("Memory Wall: FAILED" in line for line in result.constraint_trace)


def test_training_past_the_model_context_warns():
    """BERT-Base reads 512 tokens, so the 2,048-token default must not pass silently."""
    model = Models.Language.BERT_Base
    assert model.context_length == 512
    with pytest.warns(UserWarning, match="exceeds the 512-token context"):
        Engine.solve(model, Hardware.Cloud.A100, batch_size=32, is_training=True)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        Engine.solve(model, Hardware.Cloud.A100, batch_size=32, is_training=True, seq_len=128)


def test_microbatch_slots_without_samples_do_not_shorten_a_pipeline_step():
    """Four samples fill four slots; asking for eight cannot beat the four-slot schedule."""
    fleet = Systems.Clusters.Lab_64_H100.model_copy(update={"count": 1})
    kwargs = dict(batch_size=4, seq_len=128, pp_size=8, tp_size=1)
    filled = DistributedModel().solve(Models.Language.GPT2, fleet, microbatch_count=4, **kwargs)
    with pytest.warns(UserWarning, match="exceeds the 4 sample"):
        padded = DistributedModel().solve(Models.Language.GPT2, fleet, microbatch_count=8, **kwargs)
    assert padded.step_latency_total == filled.step_latency_total
