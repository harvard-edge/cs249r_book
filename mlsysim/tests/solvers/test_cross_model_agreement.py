"""Solvers that price the same physical case must agree, and each must match a hand derivation.

Expected values are derived here from registry inputs, never copied from solver output.
"""

import copy
import json
import math
import pickle
import warnings

import pytest

from mlsysim import Hardware, Models, Q_, Systems
from mlsysim.solvers import (
    BatchingOptimizer,
    CheckpointModel,
    CompressionModel,
    DistributedModel,
    EconomicsModel,
    EfficiencyModel,
    MoERoutingModel,
    NetworkRooflineModel,
    PlacementOptimizer,
    ReliabilityModel,
    ServingCapacityModel,
    ServingModel,
    SingleNodeModel,
    TrainingMemoryModel,
)
from mlsysim.systems.types import Fleet

H100 = Hardware.Cloud.H100
LLAMA_8B = Models.Language.Llama3_8B


# --- Serving -------------------------------------------------------------------------------


@pytest.mark.parametrize("utilization", [0.3, 0.6, 0.8])
def test_batching_optimizer_and_capacity_model_report_one_p99(utilization):
    # 512 tokens in, 512 out: prefill covers the prompt, and the cache ends at 1,024.
    seq_len, batch = 512, 16
    prompt, full = (ServingModel().solve(LLAMA_8B, H100, seq_len=n, batch_size=batch) for n in (512, 1024))
    request_s = (prompt.ttft + (seq_len - 1) * full.itl).m_as("s")
    qps = utilization * batch / request_s
    capacity = ServingCapacityModel().solve(
        LLAMA_8B, H100, qps=qps, target_p99_latency_ms=1e9, max_seq_len=2 * seq_len,
        output_tokens=seq_len, max_batch_size=batch, max_replicas=1,
    )
    best = BatchingOptimizer().solve(
        LLAMA_8B, H100, seq_len=seq_len, sla_latency_ms=1e9, arrival_rate_qps=qps, max_search_batch=batch,
    )
    assert best.best_batch_size == batch
    assert best.p99_latency.m_as("ms") == pytest.approx(capacity.estimated_p99_latency.m_as("ms"))
    assert best.p99_latency.m_as("s") >= request_s


def test_infeasible_batching_never_reports_a_zero_latency():
    result = BatchingOptimizer().solve(LLAMA_8B, H100, seq_len=512, sla_latency_ms=1e-3, arrival_rate_qps=1, max_search_batch=4)
    assert not result.is_feasible
    assert math.isinf(result.p99_latency.m_as("ms")) and result.slo_headroom_ratio is None


def test_capacity_rejects_a_request_that_outgrows_one_replica():
    weights = LLAMA_8B.parameters.m_as("count") * 2
    kv_per_token = 2 * LLAMA_8B.layers * LLAMA_8B.kv_heads * (LLAMA_8B.hidden_dim // LLAMA_8B.heads) * 2
    capacity = Q_(weights + 4096 * kv_per_token, "byte")  # weights and exactly 4,096 tokens
    chip = H100.model_copy(update={"memory": H100.memory.model_copy(update={"capacity": capacity})})
    options = dict(qps=0.1, target_p99_latency_ms=1e6, mean_request_tokens=1024, output_tokens=256, max_batch_size=1)
    assert ServingCapacityModel().solve(LLAMA_8B, chip, max_seq_len=4096, **options).feasible
    too_long = ServingCapacityModel().solve(LLAMA_8B, chip, max_seq_len=4097, **options)
    assert not too_long.feasible and too_long.bottleneck == "Memory"


@pytest.mark.parametrize("lengths", [dict(max_seq_len=128), dict(max_seq_len=8192, mean_request_tokens=1024)])
def test_capacity_rejects_an_output_longer_than_the_request(lengths):
    with pytest.raises(ValueError, match="output_tokens"):
        ServingCapacityModel().solve(LLAMA_8B, H100, qps=1, target_p99_latency_ms=1e6, output_tokens=4096, **lengths)


# --- Compression ---------------------------------------------------------------------------


@pytest.mark.parametrize("model", [Models.Vision.ResNet50, Models.Vision.MobileNetV2, LLAMA_8B], ids=lambda m: m.name)
@pytest.mark.parametrize("base,base_bits", [("fp32", 32), ("fp16", 16)])
def test_quantization_speedup_is_the_ratio_of_two_roofline_times(model, base, base_bits):
    ops = model.lower(Q_(2, "byte")).total_ops

    def seconds(key, bits):
        weights = model.parameters.m_as("count") * bits / 8 * Q_(1, "byte")
        return max((ops / H100.peak_for_precision(key)).m_as("s"), (weights / H100.memory.bandwidth).m_as("s"))

    result = CompressionModel().solve(model, H100, target_bitwidth=8, baseline_precision=base)
    assert result.inference_speedup == pytest.approx(seconds(base, base_bits) / seconds("int8", 8), rel=1e-6)


@pytest.mark.parametrize("bad", [{"method": "quantize"}, {"method": "pruning", "sparsity": 0.5, "sparsity_type": "blocky"}])
def test_misspelled_compression_options_raise(bad):
    with pytest.raises(ValueError, match="must be one of"):
        CompressionModel().solve(LLAMA_8B, H100, **bad)


# --- Diffusion inference -------------------------------------------------------------------


def test_diffusion_schedule_reads_weights_once_per_step():
    many = Models.GenerativeVision.StableDiffusion_v1_5
    one = many.model_copy(update={"denoising_steps": 1})
    solve = SingleNodeModel().solve
    full, step = solve(many, H100), solve(one, H100)
    assert full.latency_memory.m_as("s") == pytest.approx(many.denoising_steps * step.latency_memory.m_as("s"))
    assert full.latency_compute.m_as("s") == pytest.approx(many.denoising_steps * step.latency_compute.m_as("s"))
    assert full.memory_footprint.m_as("byte") == pytest.approx(step.memory_footprint.m_as("byte"))
    # 338.7 GMACs per U-Net evaluation (Kim et al. 2023, Table 2) at two FLOPs per MAC.
    assert one.inference_flops.m_as("flop") == pytest.approx(2 * 338.7e9)


def test_every_roofline_solver_counts_the_diffusion_weight_reads():
    chip = Hardware.Cloud.L4
    # 8.6 GFLOP per step over 1.72 GB of weights: 5 FLOP/byte, bandwidth-bound on any GPU.
    model = Models.GenerativeVision.StableDiffusion_v1_5.model_copy(update={"inference_flops": Q_(8.6e9, "flop")})
    intensity = 8.6e9 / (model.parameters.m_as("count") * 2)
    ridge = chip.compute.peak_flops.m_as("flop/s") / chip.memory.bandwidth.m_as("byte/s")
    assert EfficiencyModel().solve(model, chip, "conv").mfu == pytest.approx(intensity / ridge)
    halved = CompressionModel().solve(model, chip, target_bitwidth=8, baseline_precision="fp16")
    assert halved.inference_speedup == pytest.approx(2.0)


# --- Fleet communication -------------------------------------------------------------------


@pytest.mark.parametrize("ep", [2, 8])
def test_moe_dispatch_message_matches_the_distributed_model(ep):
    model, fleet = Models.Language.Mixtral_8x7B, Systems.Clusters.Training_512_H100
    dp = fleet.total_accelerators // ep  # one sequence per replica
    step = DistributedModel().solve(model, fleet, batch_size=dp, ep_size=ep, seq_len=2048)
    routed = MoERoutingModel().solve(model, batch_size=1, seq_len=2048, ep_size=ep, fleet=fleet)
    # Dispatch and return, forward and backward, in every layer.
    assert routed.all_to_all_latency.m_as("s") == pytest.approx(
        step.ep_communication_latency.m_as("s") / (4 * model.layers), rel=0.02
    )


def test_network_roofline_verdict_depends_on_the_batch():
    fleet, model = Systems.Clusters.Research_256, Models.Language.Llama3_70B
    n, params = fleet.total_accelerators, model.parameters.m_as("count")
    for batch, expected in ((n, None), (4096 * n, "Compute")):
        result = NetworkRooflineModel().solve(model, fleet, batch_size=batch, seq_len=2048)
        compute = 6 * params * batch * 2048 / (n * H100.peak_for_precision("fp16").m_as("flop/s") * 0.5)
        port = fleet.fabric.bandwidth.m_as("byte/s") / fleet.fabric.oversubscription_ratio
        sync = 2 * (n - 1) / n * params * 2 / port
        assert result.latency_compute.m_as("s") == pytest.approx(compute)
        assert result.latency_memory.m_as("s") == pytest.approx(sync)
        if expected:
            assert result.bottleneck == expected


def test_network_roofline_has_no_sync_on_one_device():
    node = Systems.Nodes.DGX_H100.model_copy(update={"accelerators_per_node": 1, "nics_per_node": 1})
    lone = Fleet(name="one device", node=node, count=1, fabric=Systems.Fabrics.InfiniBand_NDR)
    result = NetworkRooflineModel().solve(LLAMA_8B, lone)
    assert result.latency_memory.m_as("s") == 0 and result.bottleneck == "Compute"


def test_sequence_parallelism_shards_the_pipeline_buffer():
    def buffers(tp):
        options = dict(batch_size=8, seq_len=2048, tp_size=tp, pp_size=2)
        return TrainingMemoryModel().solve(LLAMA_8B, H100, **options).communication_buffers.m_as("byte")

    assert buffers(1) == pytest.approx(8 * buffers(8))


def test_routing_imbalance_is_capped_at_the_expert_count():
    model, fleet = Models.Language.Mixtral_8x7B, Systems.Clusters.Research_256
    def step(imbalance):
        return DistributedModel().solve(
            model, fleet, 256, seq_len=128, ep_size=8, moe_routing_imbalance_factor=imbalance
        ).ep_communication_latency.m_as("s")

    ceiling = model.experts / model.active_experts_per_token
    assert step(ceiling + 1) == pytest.approx(step(ceiling))
    assert step(ceiling) > step(ceiling - 1)


def test_unpriced_collectives_cost_exactly_zero():
    with pytest.warns(UserWarning, match="hidden_dim"):
        step = DistributedModel().solve(Models.Vision.ResNet50, Systems.Clusters.Research_256, 256, tp_size=2)
    assert step.tp_communication_latency.m_as("s") == 0


# --- Reliability, cost, storage ------------------------------------------------------------


def test_declared_fleet_mtbf_replaces_the_component_estimate():
    fleet = Systems.Clusters.Research_256.model_copy(update={"mtbf_hours": Q_(100, "hour")})
    result = ReliabilityModel().solve(fleet, job_duration_hours=50)
    assert result.failure_probability == pytest.approx(1 - math.exp(-0.5))


def test_unpriced_hardware_is_reported_not_costed_at_zero_silently():
    chip = H100.model_copy(update={"unit_cost": None})
    node = Systems.Nodes.DGX_H100.model_copy(update={"accelerator": chip})
    fleet = Systems.Clusters.Research_256.model_copy(update={"node": node})
    with pytest.warns(UserWarning, match="no unit_cost"):
        result = EconomicsModel().solve(fleet, duration_days=30)
    assert "CapEx" in result.constraint_trace[0]


def test_unknown_region_raises():
    with pytest.raises(ValueError, match="Atlantis"):
        PlacementOptimizer().solve(Systems.Clusters.Research_256, 30, regions=["Quebec", "Atlantis"])


def test_storage_fallback_is_reported():
    chip = H100.model_copy(update={"storage": None})
    with pytest.warns(UserWarning, match="no storage bandwidth"):
        assert CheckpointModel().solve(LLAMA_8B, chip).constraint_trace


@pytest.mark.parametrize("bad", [{"n_writers": 0}, {"n_writers": 0.5}, {"filesystem_limit_gbs": -5}])
def test_checkpoint_rejects_impossible_writers(bad):
    with pytest.raises((TypeError, ValueError)):
        CheckpointModel().solve(LLAMA_8B, H100, **bad)


def test_checkpoint_stall_cannot_exceed_the_interval():
    result = CheckpointModel().solve(LLAMA_8B, H100, checkpoint_interval_hours=1 / 3600)
    assert result.mfu_penalty_pct == 1.0 and "does not finish" in result.constraint_trace[-1]


# --- Search --------------------------------------------------------------------------------


def test_design_search_ranks_quantities_across_units():
    from mlsysim.engine.dse import DSE

    times = {1: Q_(1, "s"), 2: Q_(900, "ms"), 3: Q_(2, "s")}
    best = DSE(space={"n": [1, 2, 3]}, objective="minimize: time").search(lambda p: {"time": times[p["n"]]})
    assert best["best_params"] == {"n": 2}


def test_design_search_names_the_first_failure():
    from mlsysim.engine.dse import DSE

    def broken(_):
        raise RuntimeError("no such fabric")

    with pytest.raises(ValueError, match="No valid configurations") as caught:
        DSE(space={"n": [1]}, objective="minimize: time").search(broken)
    assert "no such fabric" in str(caught.value.__cause__)


def test_pipeline_warns_about_an_input_no_stage_accepts():
    from mlsysim.engine.pipeline import Pipeline

    pipe = Pipeline([SingleNodeModel()])
    with pytest.warns(UserWarning, match="batchsize"):
        pipe.run(model=LLAMA_8B, hardware=H100, batchsize=8)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        pipe.run(model=LLAMA_8B, hardware=H100, batch_size=8)


# --- Registry objects ----------------------------------------------------------------------


def test_sourced_values_and_fleets_copy_and_pickle():
    value = Systems.SwitchFabric.NdrSwitchPorts
    for clone in (copy.copy(value), copy.deepcopy(value), pickle.loads(pickle.dumps(value))):
        assert clone == value and clone.name == value.name and clone.provenance == value.provenance
    fleet = Systems.Clusters.Meta_Llama3_16K_H100
    assert pickle.loads(pickle.dumps(fleet)).total_accelerators == 16_384
    assert Systems.Fabrics.InfiniBand_GXDR is Systems.Fabrics.InfiniBand_GDR


def test_declared_precision_rates_do_not_fall_back_to_fp16():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        fp8 = Hardware.Cloud.MI325X.peak_for_precision("fp8").m_as("Tflop/s")
        assert fp8 == pytest.approx(2 * Hardware.Cloud.MI325X.compute.peak_flops.m_as("Tflop/s"), rel=1e-3)
        # HGX B300 lists 3 POPS of sparse INT8 for eight GPUs; dense is half.
        assert Hardware.Cloud.B300.peak_for_precision("int8").m_as("Tflop/s") == pytest.approx(3000 / 8 / 2)


def test_dse_limits_do_not_depend_on_candidate_order():
    from mlsysim.engine.dse import DSE

    def seconds(p):
        return {"t": Q_("1 s") if p["x"] == 1 else Q_("900 ms")}

    for order in ([1, 2], [2, 1]):
        assert DSE({"x": order}, "maximize: t", ["t <= 950 ms"]).search(seconds)["best_params"] == {"x": 2}
        with pytest.raises(ValueError, match="write the unit"):
            DSE({"x": order}, "maximize: t", ["t <= 950"]).search(seconds)


def test_thermal_schedule_adds_no_extra_cooling_step():
    from mlsysim.solvers import ThermalBurstModel

    burst = ThermalBurstModel().solve(
        Q_("1 A"), Q_("1 ohm"), Q_("1 J/K"), Q_("1 K/W"), Q_(25, "degC"), Q_(27, "degC"), Q_(26, "degC"), 2, Q_("0.1 s")
    )
    # 4 W against a 1 W average is a duty of 1/4, so 0.1 s on needs 0.3 s off.
    assert burst.off_time_scheduled.m_as("s") == pytest.approx(0.3)
    peak = 298.15 + 4 * (1 - math.exp(-0.1)) / (1 - math.exp(-0.4))
    assert burst.periodic_peak.m_as("K") == pytest.approx(peak)


def test_an_integral_bit_width_means_one_format():
    speedups = {
        CompressionModel().solve(Models.Vision.ResNet50, Hardware.Cloud.H100, target_bitwidth=b).inference_speedup
        for b in (8, 8.0)
    }
    assert len(speedups) == 1


def test_error_bound_rejects_a_negative_allowance():
    from mlsysim.physics.robotics.estimation import calc_belief_error_bound

    with pytest.raises(ValueError):
        calc_belief_error_bound(Q_("1 m"), Q_("1 m/s"), Q_("3 s"), Q_("-2 m/s**2"))


def test_pipeline_warns_about_an_input_that_only_names_an_output():
    from mlsysim.engine.pipeline import Pipeline
    from mlsysim.solvers import FailureIntervalModel

    with pytest.warns(UserWarning, match="expected_failures"):
        Pipeline([FailureIntervalModel()]).run(
            component_mtbf=Q_(100, "h"), n_components=10, run_duration=Q_(20, "h"), expected_failures=9
        )


def test_dse_limit_holds_at_the_boundary_in_any_unit():
    from mlsysim.engine.dse import DSE

    def run(p):
        return {"t": [Q_("350 ms"), Q_("0.3 s")][p["i"]], "rate": [100, 10][p["i"]]}

    for limit in ("t <= 0.35 s", "t <= 350 ms", "t == 0.35 s"):
        assert DSE({"i": [0, 1]}, "maximize: rate", [limit]).search(run)["best_objective"] == 100
    assert DSE({"i": [0, 1]}, "maximize: rate", ["t < 0.35 s"]).search(run)["best_objective"] == 10


def test_dse_compares_large_whole_numbers_exactly():
    from mlsysim.engine.dse import DSE

    grid = {"x": [10**12 - 1, 10**12, 10**12 + 1]}
    for limit, best in (("x == 1000000000000", 10**12), ("x > 1000000000000", 10**12 + 1)):
        assert DSE(grid, "minimize: x", [limit]).search(lambda p: p)["best_objective"] == best


def test_capacity_charges_prefill_for_the_prompt_only():
    # 2,048 tokens per request, 256 of them generated: the prompt is 1,792.
    plan = ServingCapacityModel().solve(LLAMA_8B, H100, 20, 5000, max_seq_len=2048, output_tokens=256)
    prompt = ServingModel().solve(LLAMA_8B, H100, seq_len=1792, batch_size=plan.active_batch_size)
    full = ServingModel().solve(LLAMA_8B, H100, seq_len=2048, batch_size=plan.active_batch_size)
    assert plan.ttft == prompt.ttft
    assert plan.itl == full.itl
    assert plan.base_request_latency.m_as("ms") == pytest.approx((prompt.ttft + 255 * full.itl).m_as("ms"))
    assert plan.required_replicas == 3


def test_an_unknown_topology_is_an_error():
    from mlsysim.solvers import TopologyModel

    with pytest.raises(ValueError, match="torus_3d"):
        TopologyModel().solve(Systems.Fabrics.InfiniBand_HDR, "torus", 216)
