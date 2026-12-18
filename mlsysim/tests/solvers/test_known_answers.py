"""Known-answer checks for calculations that mutation testing showed were unpinned.

Each expected value comes from a closed form on registry inputs or from an
independent solver, never from the output being checked. A mutation audit
(2026-12-10) planted bugs in each calculation below and no existing test
failed; every test here fails on its mutant and passes on the correct code.
"""

import math

import pytest

from mlsysim import Hardware, Models, Systems
from mlsysim.core.units import BYTES_FP16, GB, Q_
from mlsysim.engine.solvers import DistributedModel, EconomicsModel, TrainingMemoryModel
from mlsysim.engine.solvers.economics import PlacementOptimizer
from mlsysim.engine.solvers.utils import _inter_node_latency
from mlsysim.fmt import assert_qty_close
from mlsysim.infrastructure.registry import Infrastructure
from mlsysim.physics import calc_bottleneck


def test_placement_carbon_charge_is_kilograms_over_one_thousand_times_tax():
    """A carbon price in USD per metric ton charges carbon_kg / 1000 * tax."""
    fleet = Systems.Clusters.Research_256
    tax = 100.0
    taxed = PlacementOptimizer().solve(
        fleet, duration_days=1, regions=["US_Avg"], carbon_tax_per_ton=tax, mfu=0.45
    )
    untaxed = PlacementOptimizer().solve(
        fleet, duration_days=1, regions=["US_Avg"], carbon_tax_per_ton=0.0, mfu=0.45
    )
    carbon_kg = (
        EconomicsModel()
        .solve(fleet, duration_days=1, grid=Infrastructure.Grids.US_Avg, mfu=0.45)
        .carbon_footprint_kg
    )
    assert taxed.objective_value - untaxed.objective_value == pytest.approx(
        carbon_kg / 1000 * tax, rel=1e-9
    )
    assert taxed.carbon_footprint == pytest.approx(carbon_kg / 1000, rel=1e-9)


@pytest.mark.parametrize("stage,grad_shards,optimizer_shards", [(0, 1, 1), (1, 1, 8), (2, 8, 8)])
def test_zero_stage_shards_gradients_only_from_stage_two(stage, grad_shards, optimizer_shards):
    """FP16 gradients are P * 2 bytes, divided across DP ranks from ZeRO-2 on."""
    model = Models.Language.Llama3_8B
    params = model.parameters.m_as("count")
    result = TrainingMemoryModel().solve(
        model, Hardware.Cloud.H100, batch_size=16, seq_len=1024, precision="fp16",
        dp_size=8, zero_stage=stage,
    )
    assert result.gradients.m_as("byte") == pytest.approx(params * 2 / grad_shards, rel=1e-9)


def test_zero_stages_strictly_reduce_model_state_memory():
    model = Models.Language.Llama3_8B
    totals = [
        TrainingMemoryModel()
        .solve(model, Hardware.Cloud.H100, batch_size=16, seq_len=1024, precision="fp16",
               dp_size=8, zero_stage=stage)
        .total_memory.m_as("byte")
        for stage in range(4)
    ]
    assert all(later < earlier for earlier, later in zip(totals, totals[1:])), totals


def test_uneven_batch_sizes_activations_for_the_busiest_rank():
    """12 sequences over 8 ranks: the busiest rank holds ceil(12 / 8) = 2.

    Selective recomputation stores 34 * s * b * h bytes per layer at FP16
    (Korthikanti et al. 2022).
    """
    model = Models.Language.Llama3_8B
    result = TrainingMemoryModel().solve(
        model, Hardware.Cloud.H100, batch_size=12, seq_len=1024, precision="fp16",
        dp_size=8, activation_checkpointing="selective",
    )
    per_rank = math.ceil(12 / 8)
    expected = 34 * 1024 * per_rank * model.hidden_dim * model.layers
    assert result.activations.m_as("byte") == pytest.approx(expected, rel=1e-9)


def test_oversubscribed_fabric_halves_the_data_parallel_ring_rate():
    """With TP8 on 8-GPU nodes each DP rank is one node, so the ring runs on the fabric.

    A 2:1 oversubscribed fabric gives each endpoint half its link rate:
    T = 2 (n - 1) / n * S / (B / 2) + 2 (n - 1) * alpha.
    """
    model = Models.Language.Llama3_70B
    fabric = Systems.Fabrics.InfiniBand_NDR_Oversub2to1
    fleet = Systems.Clusters.Training_512_H100.model_copy(update={"fabric": fabric})
    result = DistributedModel().solve(
        model, fleet, batch_size=512, seq_len=4096, tp_size=8, pp_size=2,
        microbatch_count=16, activation_recomputation=True,
    )
    n = result.parallelism["dp"]
    shard = (model.size_in_bytes(BYTES_FP16) / 16).m_as("byte")
    rate = fabric.bandwidth.m_as("byte/s") / 2.0
    alpha = _inter_node_latency(fabric).m_as("s")
    expected = 2 * (n - 1) / n * shard / rate + 2 * (n - 1) * alpha
    assert result.dp_communication_latency.m_as("s") == pytest.approx(expected, rel=1e-9)


def test_quantity_guard_rejects_an_error_just_outside_its_tolerance():
    """Book cells rely on assert_qty_close; it must reject 5e-9 relative error at rel=1e-9."""
    assert_qty_close(Q_(700 * (1 + 5e-10), "GB"), 700, GB, rel=1e-9)
    with pytest.raises(ValueError):
        assert_qty_close(Q_(700 * (1 + 5e-9), "GB"), 700, GB, rel=1e-9)


def test_roofline_tie_at_the_ridge_point_is_compute_bound():
    """The documented tie-break: equal compute and memory time reports Compute."""
    result = calc_bottleneck(Q_(2, "flop"), Q_(2, "byte"), Q_(2, "flop/s"), Q_(2, "byte/s"))
    assert result["bottleneck"] == "Compute"


# ---------------------------------------------------------------------------
# Defects confirmed by the three-model red-team audit (2026-12-10). Each defect
# test failed on the code before its fix; the Engine/TrainingMemoryModel
# equivalence test passed before and guards that agreement.
# ---------------------------------------------------------------------------


def test_checkpoint_sizes_adamw_like_adam_and_rejects_unknown_optimizers():
    """AdamW persists the same two moments as Adam; a typo is an error, not SGD."""
    from mlsysim.engine.solvers.training import CheckpointModel
    from mlsysim.engine import calibration as cal

    model, gpu = Models.Language.GPT3, Hardware.Cloud.H100
    adam = CheckpointModel().solve(model, gpu, optimizer="adam")
    adamw = CheckpointModel().solve(model, gpu, optimizer="AdamW")
    sgd = CheckpointModel().solve(model, gpu, optimizer="sgd")
    expected_adam = model.parameters.to("count").magnitude * cal.CHECKPOINT_BYTES_PER_PARAM_ADAM
    assert adamw.checkpoint_size.to("byte").magnitude == pytest.approx(expected_adam)
    assert adam.checkpoint_size == adamw.checkpoint_size
    assert sgd.checkpoint_size < adam.checkpoint_size
    with pytest.raises(ValueError):
        CheckpointModel().solve(model, gpu, optimizer="adamm")
    # A weights-only checkpoint keeps the FP32 weight layout.
    none = CheckpointModel().solve(model, gpu, optimizer="none")
    assert none.checkpoint_size == sgd.checkpoint_size


def test_integer_only_accelerator_rejects_floating_point_execution():
    """TPU v1 has 8-bit integer MACs only (Jouppi et al. 2017); FP16 must not run at 92 TOPS."""
    from mlsysim.engine.engine import Engine

    tpu = Hardware.Cloud.TPUv1
    with pytest.raises(ValueError, match="does not execute"):
        Engine.solve(Models.Vision.ResNet50, tpu, batch_size=32, precision="fp16")
    assert tpu.peak_for_precision("int8") == Q_(92, "TOPS")
    # 16-bit integer operands run at a quarter of the 8-bit rate.
    assert tpu.peak_for_precision("int16") == Q_(92, "TOPS") / 4


def test_declared_formats_govern_compression_and_sweeps():
    """Compression support and Engine.sweep consult the formats a device declares."""
    from mlsysim.engine.engine import Engine
    from mlsysim.engine.solvers.compression import CompressionModel

    tpu, gpu, model = Hardware.Cloud.TPUv1, Hardware.Cloud.H100, Models.Vision.ResNet50
    fp16 = CompressionModel().candidate(model, tpu, target_bitwidth=16, require_hardware_support=True)
    assert not fp16.hardware_supported and not fp16.feasible
    int8 = CompressionModel().candidate(model, tpu, target_bitwidth=8, require_hardware_support=True)
    assert int8.hardware_supported
    rows = Engine.sweep(model, [gpu, tpu], precisions=["fp16", "int8"])
    assert {(r["hardware"], r["precision"]) for r in rows} == {
        (gpu.name, "fp16"), (gpu.name, "int8"), (tpu.name, "int8")}


def test_unknown_device_power_is_not_zero_energy():
    """A device with no stated power reports NaN energy, never 0 J."""
    from mlsysim.engine.solvers.serving import InferenceScalingModel

    tpu = Hardware.Cloud.TPUv7
    assert tpu.tdp is None
    result = InferenceScalingModel().solve(Models.Language.Llama3_8B, tpu, reasoning_steps=1, precision="bf16")
    assert math.isnan(result.energy_per_query.to("J").magnitude)


def test_quantity_guard_verdict_does_not_depend_on_the_display_unit():
    """2 pJ is not 1 pJ, whether the guard compares in joules, nanojoules, or picojoules."""
    for unit in ("J", "nJ", "pJ"):
        with pytest.raises(ValueError):
            assert_qty_close(Q_(2, "pJ"), Q_(1, "pJ"), unit)
        assert_qty_close(Q_(1, "pJ"), Q_(1, "pJ"), unit)
    with pytest.raises(ValueError):
        assert_qty_close(Q_(1e-12, "J"), 0, "J")
    assert_qty_close(Q_(1e-12, "J"), 0, "J", abs_tol=1e-9)


def test_trainium2_matches_the_aws_per_chip_table():
    """AWS Neuron 'Trainium2 chip components': 667 BF16/FP16 TFLOPS, 1,299 FP8, 181 FP32, 2.9 TB/s, 96 GiB."""
    trn2 = Hardware.Cloud.Trainium2
    assert trn2.compute.peak_flops == Q_(667, "TFLOPs/s")
    assert trn2.peak_for_precision("fp8") == Q_(1299, "TFLOPs/s")
    assert trn2.peak_for_precision("fp32") == Q_(181, "TFLOPs/s")
    assert trn2.memory.bandwidth == Q_(2.9, "TB/s")
    assert trn2.memory.capacity == Q_(96, "GiB")
    assert trn2.peak_for_precision("fp16_sparse") == Q_(2563, "TFLOPs/s")


@pytest.mark.parametrize("recompute, strategy", [(False, "none"), (True, "full")])
def test_engine_and_training_memory_model_agree_under_the_same_checkpointing(recompute, strategy):
    """The two training-memory paths differ only by communication buffers when given the same strategy.

    Their defaults differ (Engine: no checkpointing; TrainingMemoryModel:
    selective), which is a 4x gap for GPT-2 at batch 8; this test pins that the
    equations themselves agree, so only the stated default separates them.
    """
    from mlsysim.engine.engine import Engine

    model, gpu = Models.Language.GPT2, Hardware.Cloud.H100
    engine = Engine.solve(model, gpu, batch_size=8, seq_len=2048, precision="fp16",
                          is_training=True, activation_recomputation=recompute)
    tmm = TrainingMemoryModel().solve(model, gpu, batch_size=8, seq_len=2048, precision="fp16",
                                      activation_checkpointing=strategy)
    assert engine.memory_footprint.to("byte").magnitude == pytest.approx(
        (tmm.total_memory - tmm.communication_buffers).to("byte").magnitude, rel=1e-9
    )


def test_distributed_dp_overlap_bounded_by_final_microbatch_backward():
    """Under pipeline parallelism, DP AllReduce can overlap only the final contributing microbatch's backward compute."""
    from mlsysim import Systems
    from mlsysim.solvers import DistributedModel

    fleet = Systems.Clusters.Training_1K_NDR
    model = Models.Language.GPT3
    kwargs = dict(
        batch_size=1536,
        precision="fp16",
        efficiency=0.45,
        tp_size=8,
        pp_size=8,
        microbatch_count=96,
        gradient_accumulation_steps=1,
        seq_len=2048,
        activation_recomputation=False,
    )
    no_ov = DistributedModel().solve(model, fleet, overlap_comm=False, **kwargs)
    with_ov = DistributedModel().solve(model, fleet, overlap_comm=True, overlap_efficiency=0.85, **kwargs)

    # Without activation recomputation, backward is (3 - 1) / 3 = 2/3 of local compute,
    # and only 1 of the 96 microbatches can overlap the single end-of-step DP AllReduce.
    expected_window_s = with_ov.node_profile.latency_compute.to("s").magnitude * (2 / 3) / 96
    hidden_s = (no_ov.step_latency_total - with_ov.step_latency_total).to("s").magnitude
    dp_s = with_ov.dp_communication_latency.to("s").magnitude
    assert expected_window_s < dp_s * 0.85
    assert hidden_s == pytest.approx(expected_window_s, rel=1e-9)

    # Uneven split: batch_size=48 across 16 DP replicas -> local_batch=3 split
    # across 2 microbatches as [2, 1]. The final contributing slot holds 1
    # sequence (1/3 of local backward compute), not the average 1.5 sequences.
    uneven_kwargs = {**kwargs, "batch_size": 48, "microbatch_count": 2}
    uneven_no_ov = DistributedModel().solve(model, fleet, overlap_comm=False, **uneven_kwargs)
    uneven_with_ov = DistributedModel().solve(
        model, fleet, overlap_comm=True, overlap_efficiency=0.85, **uneven_kwargs
    )
    uneven_expected_s = uneven_with_ov.node_profile.latency_compute.to("s").magnitude * (2 / 3) * (1 / 3)
    uneven_hidden_s = (uneven_no_ov.step_latency_total - uneven_with_ov.step_latency_total).to("s").magnitude
    assert uneven_expected_s < uneven_with_ov.dp_communication_latency.to("s").magnitude * 0.85
    assert uneven_hidden_s == pytest.approx(uneven_expected_s, rel=1e-9)
    assert uneven_hidden_s == pytest.approx(expected_window_s, rel=1e-9)

    # Empty trailing slots: local_batch=3 across 5 launches -> [1, 1, 1, 0, 0].
    # The final contributing slot holds 1 sequence (1/3 of local backward compute).
    empty_kwargs = {**kwargs, "batch_size": 48, "microbatch_count": 5}
    empty_no_ov = DistributedModel().solve(model, fleet, overlap_comm=False, **empty_kwargs)
    empty_with_ov = DistributedModel().solve(
        model, fleet, overlap_comm=True, overlap_efficiency=0.85, **empty_kwargs
    )
    empty_expected_s = empty_with_ov.node_profile.latency_compute.to("s").magnitude * (2 / 3) * (1 / 3)
    empty_hidden_s = (empty_no_ov.step_latency_total - empty_with_ov.step_latency_total).to("s").magnitude
    assert empty_expected_s < empty_with_ov.dp_communication_latency.to("s").magnitude * 0.85
    assert empty_hidden_s == pytest.approx(empty_expected_s, rel=1e-9)

    # Empty trailing accumulation microstep: local_batch=3 across 4 accumulation
    # microsteps of 1 pipeline microbatch each -> [1, 1, 1, 0]. All three
    # nonempty microsteps do backward work; only the third (last nonempty) slot
    # supplies the overlap window (1/3 of local backward compute).
    ga_empty_kwargs = {**kwargs, "batch_size": 48, "microbatch_count": 1, "gradient_accumulation_steps": 4}
    ga_no_ov = DistributedModel().solve(model, fleet, overlap_comm=False, **ga_empty_kwargs)
    ga_with_ov = DistributedModel().solve(
        model, fleet, overlap_comm=True, overlap_efficiency=0.85, **ga_empty_kwargs
    )
    ga_expected_s = ga_with_ov.node_profile.latency_compute.to("s").magnitude * (2 / 3) * (1 / 3)
    ga_hidden_s = (ga_no_ov.step_latency_total - ga_with_ov.step_latency_total).to("s").magnitude
    assert ga_expected_s < ga_with_ov.dp_communication_latency.to("s").magnitude * 0.85
    assert ga_hidden_s == pytest.approx(ga_expected_s, rel=1e-9)
