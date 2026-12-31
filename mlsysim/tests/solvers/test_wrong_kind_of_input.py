"""Inputs of the wrong kind are refused, rather than turned into a plausible number."""

import pytest

from mlsysim import Hardware, Models, Q_, Systems
from mlsysim.core._validation import (
    validate_at_least,
    validate_nonnegative,
    validate_positive,
    validate_range,
)
from mlsysim.engine.solvers._decode import validate_decoder
from mlsysim.models.types import TransformerWorkload
from mlsysim.physics.serving import calc_speculative_expected_tokens
from mlsysim.solvers import (
    ContinuousBatchingModel,
    DecodeBoundModel,
    PrefixRebuildModel,
    TailLatencyModel,
    VlaEvaluationModel,
    WeightStreamingModel,
)


def decode_bound(model):
    return DecodeBoundModel().solve(model, Hardware.Cloud.H100)


def weight_streaming(model):
    return WeightStreamingModel().solve(model, Hardware.Cloud.Cerebras_CS3, seq_len=128)


def prefix_rebuild(model):
    return PrefixRebuildModel().solve(model, Systems.Nodes.DGX_H100, "fp16", 128, 1, 0.5)


def robot_policy(model, action_tokens=4):
    return VlaEvaluationModel().solve(
        model, Hardware.Edge.JetsonAGXOrin, Q_(2, "byte/param"), 8, action_tokens, 0.5, 0.5)


@pytest.mark.parametrize("solve", [decode_bound, weight_streaming, prefix_rebuild])
def test_token_generation_needs_a_model_that_generates_tokens(solve):
    solve(Models.Language.Llama3_8B)
    with pytest.raises(ValueError, match="per-token inference_flops"):
        solve(Models.Language.BERT_Base)
    with pytest.raises(TypeError, match="TransformerWorkload"):
        solve(Models.Vision.ResNet50)


def test_robot_policy_accepts_robot_models_but_not_bert():
    robot_policy(Models.Embodied.OpenVLA_7B)
    with pytest.raises(ValueError, match="per-token inference_flops"):
        robot_policy(Models.Language.BERT_Base)


def test_decode_bound_still_accepts_a_state_space_model():
    assert decode_bound(Models.StateSpace.Mamba_2_8B).memory_time.m_as("ms") > 0


@pytest.mark.parametrize("check", [
    validate_positive,
    validate_nonnegative,
    lambda value, name: validate_range(value, 0.0, 1.0, name),
    lambda value, name: validate_at_least(value, 0, name),
])
def test_true_is_not_a_number(check):
    check(1, "rate")
    with pytest.raises(ValueError, match="rate must be a number, got True"):
        check(True, "rate")


@pytest.mark.parametrize("solve", [
    lambda: ContinuousBatchingModel().solve(
        Models.Language.Llama3_8B, Hardware.Cloud.H100, max_seq_len=128, mean_request_tokens=True),
    lambda: TailLatencyModel().solve(1, True),
    lambda: calc_speculative_expected_tokens(True, 4),
    lambda: robot_policy(Models.Language.Llama3_8B, action_tokens=True),
])
def test_true_is_refused_before_it_is_converted_to_one(solve):
    with pytest.raises(ValueError, match="must be (a number|numbers)"):
        solve()


def test_every_registered_encoder_is_refused_and_every_decoder_is_accepted():
    encoders = {"BERT_Base", "BERT_Large", "DistilBERT"}
    models = {name: getattr(Models.Language, name) for name in dir(Models.Language) if not name.startswith("_")}
    transformers = {name: model for name, model in models.items() if isinstance(model, TransformerWorkload)}
    assert encoders < set(transformers)
    refused = set()
    for name, model in transformers.items():
        try:
            validate_decoder(model)
        except ValueError:
            refused.add(name)
    assert refused == encoders
