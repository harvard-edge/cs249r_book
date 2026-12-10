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
