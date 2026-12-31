"""Inputs of the wrong kind are refused, rather than turned into a plausible number."""

import inspect

import numpy as np
import pytest

from mlsysim import Hardware, Models, Q_, Systems, solvers
from mlsysim.core._validation import (
    validate_at_least,
    validate_nonnegative,
    validate_positive,
    validate_range,
)
from mlsysim.engine.solvers._decode import validate_decoder
from mlsysim.engine.solvers.base import ForwardModel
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


def solver_classes():
    found = [value for value in vars(solvers).values() if inspect.isclass(value) and hasattr(value, "solve")]
    assert len(found) > 200
    return found


def test_every_solver_checks_its_numbers():
    for solver in solver_classes():
        if not inspect.isabstract(solver):
            assert hasattr(solver.solve, "__wrapped__"), solver.__name__


@pytest.mark.parametrize("value, message", [
    (True, "turns must be a number, got True"),
    (float("nan"), "turns must be finite, got nan"),
    (2.5, "turns must be a whole number, got 2.5"),
    (np.bool_(True), "turns must be a number, got True"),
    (np.float32(2.5), "turns must be a whole number, got 2.5"),
    (Q_("nan GB/s"), "turns must be finite, got nan"),
])
def test_a_count_is_checked_by_position_and_by_name(value, message):
    class Turns(ForwardModel):
        def solve(self, turns: int, share: float = 0.5, verbose: bool = False, label=None):
            return turns, share, verbose, label

    with pytest.raises(ValueError, match=message):
        Turns().solve(value)
    with pytest.raises(ValueError, match=message):
        Turns().solve(turns=value)
    # Whole-valued floats, fractions of a share, flags, and arguments of no declared type still pass.
    assert Turns().solve(8.0, 0.25, True, label=True) == (8.0, 0.25, True, True)


@pytest.mark.parametrize("solve, message", [
    (lambda: solvers.ServingModel().solve(Models.Language.GPT2, Hardware.Cloud.H100, seq_len=2000), "extrapolated"),
    (lambda: solvers.SeriesFailureModel().solve(
        n_devices=9, devices_per_node=8, component_mttf={"nic": Q_(1000, "hour")}, per_node={"nic": 1}), "whole nodes"),
    (lambda: solvers.TrainingMemoryModel().solve(
        Models.Language.GPT2, Hardware.Cloud.H100, batch_size=1, seq_len=2000), "exceeds"),
])
def test_a_warning_names_the_line_that_called_solve(solve, message):
    with pytest.warns(UserWarning, match=message) as caught:
        solve()
    assert [w.filename for w in caught if message in str(w.message)] == [__file__]
