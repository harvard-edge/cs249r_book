"""Keep shared classroom inputs consistent across the public modeling paths."""

import pytest

from mlsysim import Engine, Hardware, Models, Systems
from mlsysim.physics.serving import calc_speculative_expected_tokens
from mlsysim.solvers import DistributedModel, SensitivitySolver, ServingModel, TargetMaskModel, TrainingMemoryModel

MODEL = Models.Language.Llama3_8B
DEVICE = Hardware.Cloud.H100


@pytest.mark.parametrize("invalid", [True, 1.5])
@pytest.mark.parametrize("solver,inputs,fields", [
    (Engine, {"hardware": DEVICE}, "batch_size seq_len dp_size zero_stage"),
    (ServingModel(), {"hardware": DEVICE, "seq_len": 128},
     "batch_size seq_len cached_prefix_len prefill_chunk_tokens"),
    (TrainingMemoryModel(), {"hardware": DEVICE, "batch_size": 8},
     "batch_size seq_len tp_size pp_size dp_size ep_size zero_stage gradient_accumulation_steps pipeline_microbatches"),
    (DistributedModel(), {"fleet": Systems.Clusters.Research_256, "batch_size": 256},
     "batch_size seq_len tp_size pp_size ep_size v_stages microbatch_count zero_stage gradient_accumulation_steps"),
])
def test_counts_cannot_be_boolean_or_fractional(solver, inputs, fields, invalid):
    for field in fields.split():
        with pytest.raises(ValueError, match=field):
            solver.solve(MODEL, **{**inputs, field: invalid})


@pytest.mark.parametrize("field", ["response", "unselected_response"])
@pytest.mark.parametrize("invalid", [True, 1.5, "2"])
def test_target_mask_requires_integer_response_counts(field, invalid):
    counts = {"response": 4, "unselected_response": 0}
    counts[field] = invalid
    with pytest.raises(ValueError, match=f"^{field} must be"):
        TargetMaskModel().solve(prompt=1, task=0, rationale=0, observation=0, **counts)


def test_target_mask_can_leave_just_one_selected_response_token():
    result = TargetMaskModel().solve(1, 0, 0, 4, 0, 3)
    assert result.selected_response == 1
    assert result.dilution_without_rationale == 4


@pytest.mark.parametrize("change", [-100, -101, True, "10", float("inf"), float("nan")])
def test_resource_changes_require_a_positive_finite_multiplier(change):
    with pytest.raises(ValueError, match="perturbation_pct"):
        SensitivitySolver().solve(MODEL, DEVICE, perturbation_pct=change)


def test_bandwidth_sweep_preserves_direction_and_leaves_baseline_unchanged():
    solver = SensitivitySolver()
    old_rate = DEVICE.memory.bandwidth
    slower, same, faster = [
        solver.solve(MODEL, DEVICE, perturbation_pct=delta)
        for delta in (-10, 0, 10)
    ]
    assert slower.sensitivities["memory_bandwidth"] > 0
    assert same.binding_constraint == "none"
    assert not any(same.sensitivities.values())
    assert faster.sensitivities["memory_bandwidth"] < 0
    assert DEVICE.memory.bandwidth == old_rate


@pytest.mark.parametrize("probability", [0.0, 0.73, 1 - 1e-12, 1.0])
@pytest.mark.parametrize("draft_length", [0, 4, 100])
def test_speculation_counts_one_target_token_and_each_surviving_draft(probability, draft_length):
    expected = sum(probability**i for i in range(draft_length + 1))
    assert calc_speculative_expected_tokens(probability, draft_length) == pytest.approx(expected, rel=1e-14)


@pytest.mark.parametrize("probability, length", [(-0.1, 1), (1.1, 1), (0.5, True), (1, 2.5), (0, -1)])
def test_speculation_validates_inputs_even_at_endpoints(probability, length):
    with pytest.raises(ValueError):
        calc_speculative_expected_tokens(probability, length)
