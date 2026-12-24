"""
Comprehensive solver test suite for mlsysim.

Tests physics-level correctness of all solvers: SingleNode, Serving,
Sustainability, Data, Scaling, Orchestration, Compression, and
verifies constants module backward compatibility.
"""

import math
import pytest

# All tests in this file are solver-level correctness tests
pytestmark = pytest.mark.solver

from mlsysim.core.units import BYTES_FP16, Q_
from mlsysim.hardware.registry import Hardware
from mlsysim.models.registry import Models
from mlsysim.systems.registry import Systems
from mlsysim.infrastructure.registry import Infrastructure, Grids
from mlsysim.engine.solvers import (
    SingleNodeModel,
    ServingModel,
    TrainingMemoryModel,
    ServingCapacityModel,
    MoERoutingModel,
    SustainabilityModel,
    DataModel,
    ScalingModel,
    OrchestrationModel,
    CompressionModel,
    DistributedModel,
    NetworkRooflineModel,
    ReliabilityModel,
    EconomicsModel,
    EfficiencyModel,
    TransformationModel,
    TopologyModel,
    InferenceScalingModel,
    SensitivitySolver,
    SynthesisSolver,
    ResponsibleEngineeringModel,
    CheckpointModel,
    ContinuousBatchingModel,
    WeightStreamingModel,
    TailLatencyModel,
)
from mlsysim.models.types import SparseTransformerWorkload
from mlsysim.physics import calc_activation_memory, calc_pipeline_bubble
from mlsysim.systems.types import NetworkFabric
from mlsysim.engine.engine import Engine, PerformanceProfile
from mlsysim.core.units import ureg, Q_
from mlsysim.core.exceptions import OOMError

# ======================================================================
# 1. SingleNodeModel
# ======================================================================

class TestSingleNodeModel:
    """Tests for roofline-based single-node performance modeling."""

    @pytest.mark.smoke
    def test_resnet_high_batch_is_compute_bound(self):
        """ResNet-50 at large batch should be compute-bound (high arithmetic intensity)."""
        resnet = Models.Vision.ResNet50
        a100 = Hardware.Cloud.A100
        perf = SingleNodeModel().solve(resnet, a100, batch_size=256)
        assert perf.feasible is True
        assert perf.bottleneck == "Compute"

    def test_llm_batch1_is_memory_bound(self):
        """A large LLM at batch 1 should be memory-bound (weight streaming dominates)."""
        gpt3 = Models.Language.GPT3
        h100 = Hardware.Cloud.H100
        perf = SingleNodeModel().solve(gpt3, h100, batch_size=1, raise_errors=False)
        # GPT-3 175B at FP16 = 350 GB, H100 has 80 GiB => infeasible,
        # but the bottleneck analysis still runs.
        # Use a model that fits: Llama3_8B
        llama = Models.Language.Llama3_8B
        perf = SingleNodeModel().solve(llama, h100, batch_size=1)
        assert perf.feasible is True
        assert perf.bottleneck == "Memory"

    def test_oom_detection_huge_model_tiny_hardware(self):
        """GPT-4 on ESP32 must be infeasible."""
        gpt4 = Models.Language.GPT4
        esp32 = Hardware.Tiny.ESP32_S3
        perf = SingleNodeModel().solve(gpt4, esp32, batch_size=1, raise_errors=False)
        assert perf.feasible is False

    def test_oom_raises_when_requested(self):
        """OOMError should be raised when raise_errors=True."""
        gpt4 = Models.Language.GPT4
        esp32 = Hardware.Tiny.ESP32_S3
        with pytest.raises(OOMError):
            SingleNodeModel().solve(gpt4, esp32, batch_size=1, raise_errors=True)

    def test_precision_switching_affects_latency(self):
        """FP32 inference should be slower than FP16 on the same hardware."""
        resnet = Models.Vision.ResNet50
        a100 = Hardware.Cloud.A100
        perf_fp16 = SingleNodeModel().solve(resnet, a100, batch_size=1, precision="fp16")
        perf_fp32 = SingleNodeModel().solve(resnet, a100, batch_size=1, precision="fp32")
        assert perf_fp32.latency > perf_fp16.latency

    def test_precision_switching_changes_peak_flops(self):
        """Peak flops under FP32 should be lower than FP16 tensor core."""
        resnet = Models.Vision.ResNet50
        a100 = Hardware.Cloud.A100
        perf_fp16 = SingleNodeModel().solve(resnet, a100, batch_size=1, precision="fp16")
        perf_fp32 = SingleNodeModel().solve(resnet, a100, batch_size=1, precision="fp32")
        assert perf_fp32.peak_flops_actual < perf_fp16.peak_flops_actual

    def test_throughput_increases_with_batch_size(self):
        """Throughput (samples/s) should increase with larger batch sizes."""
        resnet = Models.Vision.ResNet50
        a100 = Hardware.Cloud.A100
        perf_b1 = SingleNodeModel().solve(resnet, a100, batch_size=1)
        perf_b64 = SingleNodeModel().solve(resnet, a100, batch_size=64)
        assert perf_b64.throughput > perf_b1.throughput

    def test_small_model_on_big_hardware_is_feasible(self):
        """MobileNetV2 on H100 should trivially fit."""
        mobile = Models.Vision.MobileNetV2
        h100 = Hardware.Cloud.H100
        perf = SingleNodeModel().solve(mobile, h100, batch_size=1)
        assert perf.feasible is True
        assert perf.latency.magnitude > 0

    def test_performance_profile_has_all_fields(self):
        """PerformanceProfile should contain all required fields."""
        resnet = Models.Vision.ResNet50
        a100 = Hardware.Cloud.A100
        perf = SingleNodeModel().solve(resnet, a100, batch_size=1)
        assert hasattr(perf, "latency")
        assert hasattr(perf, "throughput")
        assert hasattr(perf, "bottleneck")
        assert hasattr(perf, "mfu")
        assert hasattr(perf, "hfu")
        assert hasattr(perf, "energy")
        assert hasattr(perf, "memory_footprint")
        assert hasattr(perf, "feasible")

# ======================================================================
# 2. ServingModel
# ======================================================================

class TestServingModel:
    """Tests for two-phase LLM serving (prefill + decode)."""

    @pytest.mark.smoke
    def test_prefill_is_compute_bound(self):
        """Half the compute doubles the time to the first token; memory bandwidth does not move it."""
        llama = Models.Language.Llama3_8B
        h100 = Hardware.Cloud.H100
        half_compute, full = (
            ServingModel().solve(llama, h100, seq_len=2048, batch_size=1, efficiency=e).ttft.m_as("ms")
            for e in (0.25, 0.5)
        )
        dispatch = h100.dispatch_tax.m_as("ms")
        assert half_compute - dispatch == pytest.approx(2 * (full - dispatch))
        fast_memory = h100.model_copy(
            update={"memory": h100.memory.model_copy(update={"bandwidth": 2 * h100.memory.bandwidth})}
        )
        faster = ServingModel().solve(llama, fast_memory, seq_len=2048, batch_size=1, efficiency=0.5)
        assert faster.ttft.m_as("ms") == pytest.approx(full)

    def test_decode_is_memory_bound(self):
        """Inter-token latency (decode) should be limited by memory bandwidth."""
        llama = Models.Language.Llama3_8B
        h100 = Hardware.Cloud.H100
        result = ServingModel().solve(llama, h100, seq_len=2048, batch_size=1)
        # ITL is model_bytes / memory_bw => memory-bandwidth limited
        assert result.itl.magnitude > 0
        # Decode should be slower than zero but finite
        itl_ms = result.itl.to("ms").magnitude
        assert 0 < itl_ms < 1000

    def test_kv_cache_grows_with_sequence_length(self):
        """KV cache should increase with longer sequences."""
        llama = Models.Language.Llama3_8B
        h100 = Hardware.Cloud.H100
        result_short = ServingModel().solve(llama, h100, seq_len=512, batch_size=1)
        result_long = ServingModel().solve(llama, h100, seq_len=4096, batch_size=1)
        kv_short = result_short.kv_cache_size.to("GB").magnitude
        kv_long = result_long.kv_cache_size.to("GB").magnitude
        assert kv_long > kv_short

    def test_kv_cache_grows_with_batch_size(self):
        """KV cache should scale linearly with batch size."""
        llama = Models.Language.Llama3_8B
        h100 = Hardware.Cloud.H100
        result_b1 = ServingModel().solve(llama, h100, seq_len=2048, batch_size=1)
        result_b4 = ServingModel().solve(llama, h100, seq_len=2048, batch_size=4)
        kv_b1 = result_b1.kv_cache_size.to("GB").magnitude
        kv_b4 = result_b4.kv_cache_size.to("GB").magnitude
        assert kv_b4 == pytest.approx(kv_b1 * 4, rel=0.01)

    def test_feasibility_model_too_large(self):
        """GPT-3 175B in FP16 = ~350 GB; should not fit on a single H100 (80 GiB)."""
        gpt3 = Models.Language.GPT3
        h100 = Hardware.Cloud.H100
        result = ServingModel().solve(gpt3, h100, seq_len=2048, batch_size=1)
        assert result.feasible is False

    def test_feasibility_model_fits(self):
        """Llama-3.1-8B in FP16 ~ 16 GB; should fit on H100."""
        llama = Models.Language.Llama3_8B
        h100 = Hardware.Cloud.H100
        result = ServingModel().solve(llama, h100, seq_len=2048, batch_size=1)
        assert result.feasible is True

    def test_memory_utilization_bounded(self):
        """Memory utilization for a feasible model should be between 0 and 1."""
        llama = Models.Language.Llama3_8B
        h100 = Hardware.Cloud.H100
        result = ServingModel().solve(llama, h100, seq_len=2048, batch_size=1)
        assert 0 < result.memory_utilization < 1.0

    def test_int8_reduces_model_size(self):
        """INT8 serving should halve the model weights vs FP16."""
        llama = Models.Language.Llama3_8B
        h100 = Hardware.Cloud.H100
        result_fp16 = ServingModel().solve(llama, h100, seq_len=2048, batch_size=1, precision="fp16")
        result_int8 = ServingModel().solve(llama, h100, seq_len=2048, batch_size=1, precision="int8")
        fp16_size = result_fp16.model_weights_size.to("GB").magnitude
        int8_size = result_int8.model_weights_size.to("GB").magnitude
        assert int8_size == pytest.approx(fp16_size / 2, rel=0.01)

    def test_prefill_chunking_is_optional(self):
        """Default serving analysis should remain unchunked."""
        llama = Models.Language.Llama3_8B
        h100 = Hardware.Cloud.H100
        result = ServingModel().solve(llama, h100, seq_len=2048, batch_size=1)
        assert result.prefill_chunks == 1
        assert result.prefill_chunk_time is None
        assert result.decode_stall_bound is None

    def test_prefill_chunking_bounds_decode_stall(self):
        """Chunked prefills reduce the largest prefill stall while preserving total work."""
        llama = Models.Language.Llama3_8B
        h100 = Hardware.Cloud.H100
        solver = ServingModel()

        single_chunk = solver.solve(llama, h100, seq_len=4096, batch_size=1, prefill_chunk_tokens=4096)
        chunked = solver.solve(llama, h100, seq_len=4096, batch_size=1, prefill_chunk_tokens=512)

        assert single_chunk.prefill_chunks == 1
        assert chunked.prefill_chunks == 8
        assert chunked.prefill_chunk_time is not None
        assert single_chunk.prefill_chunk_time is not None
        assert chunked.decode_stall_bound == chunked.prefill_chunk_time
        assert chunked.prefill_chunk_time < single_chunk.prefill_chunk_time
        assert chunked.ttft >= single_chunk.ttft

    def test_prefill_chunking_reports_slowest_chunk_not_average(self):
        """For a partial final chunk, the stall bound should be the slowest full chunk."""
        llama = Models.Language.Llama3_8B
        h100 = Hardware.Cloud.H100
        baseline = ServingModel().solve(llama, h100, seq_len=4097, batch_size=1)
        chunked = ServingModel().solve(llama, h100, seq_len=4097, batch_size=1, prefill_chunk_tokens=512)

        average_chunk_time = ((baseline.ttft - h100.dispatch_tax) / chunked.prefill_chunks) + h100.dispatch_tax
        assert chunked.prefill_chunks == 9
        assert chunked.prefill_chunk_time is not None
        assert chunked.prefill_chunk_time > average_chunk_time

    def test_prefill_chunking_rejects_non_positive_size(self):
        """Chunk sizes must be positive."""
        llama = Models.Language.Llama3_8B
        h100 = Hardware.Cloud.H100
        with pytest.raises(ValueError, match="prefill_chunk_tokens"):
            ServingModel().solve(llama, h100, seq_len=2048, batch_size=1, prefill_chunk_tokens=0)

    @pytest.mark.parametrize(
        "kwargs, message",
        [
            ({"seq_len": 0}, "seq_len"),
            ({"batch_size": 0}, "batch_size"),
            ({"efficiency": 0.0}, "efficiency"),
            ({"efficiency": 1.5}, "efficiency"),
            ({"cached_prefix_len": -1}, "cached_prefix_len"),
            ({"draft_acceptance_rate": 1.5}, "draft_acceptance_rate"),
            ({"precision": "float7"}, "precision"),
            ({"network_bandwidth": Q_("0 GB/s")}, "network_bandwidth"),
        ],
    )
    def test_serving_rejects_invalid_inputs(self, kwargs, message):
        """Serving inputs should fail early with clear validation errors."""
        llama = Models.Language.Llama3_8B
        h100 = Hardware.Cloud.H100
        params = {"seq_len": 2048, "batch_size": 1}
        params.update(kwargs)
        with pytest.raises(ValueError, match=message):
            ServingModel().solve(llama, h100, **params)

class TestTrainingMemoryModel:
    """Tests for per-accelerator training memory accounting."""

    def test_training_memory_breakdown_sums_to_total(self):
        llama = Models.Language.Llama3_8B
        h100 = Hardware.Cloud.H100
        result = TrainingMemoryModel().solve(llama, h100, batch_size=8, seq_len=1024)

        total = (
            result.weights
            + result.gradients
            + result.optimizer_state
            + result.activations
            + result.communication_buffers
        )
        assert result.total_memory.to("GB").magnitude == pytest.approx(total.to("GB").magnitude)
        assert result.weights.to("GB").magnitude > 0
        assert result.optimizer_state.to("GB").magnitude > result.gradients.to("GB").magnitude

    def test_training_memory_activation_uses_precision_bytes(self):
        llama = Models.Language.Llama3_8B
        h100 = Hardware.Cloud.H100
        result = TrainingMemoryModel().solve(
            llama,
            h100,
            batch_size=8,
            seq_len=1024,
            precision="fp16",
            activation_checkpointing="selective",
        )
        expected = calc_activation_memory(
            n_layers=llama.layers,
            seq_len=1024,
            batch_size=8,
            hidden_dim=llama.hidden_dim,
            precision_bytes=2,
            strategy="selective",
        ).to("GB")

        assert result.activations.to("GB").magnitude == pytest.approx(expected.magnitude)

    @pytest.mark.parametrize("samples, microbatches, largest, live", [
        (12, 3, 4, 8),  # two stages can retain two of three equal microbatches
        (11, 4, 3, 6),  # microbatches of 3, 3, 3, 2 samples
        (5, 1, 5, 5),   # a single microbatch holds the entire local batch
    ])
    def test_pipeline_buffers_and_live_activations(self, samples, microbatches, largest, live):
        model = Models.Language.GPT2_Small
        seq_len = 128
        memory = TrainingMemoryModel().solve(
            model, Hardware.Cloud.H100, batch_size=samples, seq_len=seq_len,
            pp_size=2, pipeline_microbatches=microbatches, communication_buffer_fraction=0,
            activation_checkpointing="full",
        )
        # One FP16 hidden tensor crosses the boundary in each direction.
        boundary_bytes = 2 * largest * seq_len * model.hidden_dim * 2
        assert memory.communication_buffers.m_as("byte") == pytest.approx(boundary_bytes)
        # Full recomputation retains one FP16 hidden tensor per layer per live sample.
        assert memory.activations.m_as("byte") == pytest.approx(
            math.ceil(model.layers / 2) * live * seq_len * model.hidden_dim * 2
        )
        fleet = Systems.Clusters.Research_256
        result = DistributedModel().solve(
            model, fleet, batch_size=samples * (fleet.total_accelerators // 2),
            seq_len=seq_len, pp_size=2, microbatch_count=microbatches,
            activation_recomputation=True,
        )
        # DistributedModel includes the default gradient staging buffer.
        expected_total = memory.total_memory + 0.05 * memory.gradients
        assert result.node_profile.memory_footprint.m_as("byte") == pytest.approx(expected_total.m_as("byte"))

    def test_zero_stage_reduces_model_state_memory(self):
        llama = Models.Language.Llama3_8B
        h100 = Hardware.Cloud.H100
        baseline = TrainingMemoryModel().solve(llama, h100, batch_size=8, seq_len=1024, dp_size=8, zero_stage=0)
        zero3 = TrainingMemoryModel().solve(llama, h100, batch_size=8, seq_len=1024, dp_size=8, zero_stage=3)

        assert zero3.weights < baseline.weights
        assert zero3.gradients < baseline.gradients
        assert zero3.optimizer_state < baseline.optimizer_state
        assert zero3.total_memory < baseline.total_memory

    def test_activation_checkpointing_reduces_activations(self):
        llama = Models.Language.Llama3_8B
        h100 = Hardware.Cloud.H100
        none = TrainingMemoryModel().solve(
            llama, h100, batch_size=8, seq_len=2048, activation_checkpointing="none"
        )
        full = TrainingMemoryModel().solve(
            llama, h100, batch_size=8, seq_len=2048, activation_checkpointing="full"
        )

        assert full.activations < none.activations
        assert full.total_memory < none.total_memory

    def test_training_memory_rejects_invalid_options(self):
        llama = Models.Language.Llama3_8B
        h100 = Hardware.Cloud.H100
        with pytest.raises(ValueError, match="zero_stage"):
            TrainingMemoryModel().solve(llama, h100, batch_size=8, zero_stage=4)
        with pytest.raises(ValueError, match="optimizer"):
            TrainingMemoryModel().solve(llama, h100, batch_size=8, optimizer="mystery")
        with pytest.raises(ValueError, match="precision"):
            TrainingMemoryModel().solve(llama, h100, batch_size=8, precision="fp6")

class TestServingCapacityModel:
    """Tests for serving capacity planning."""

    def test_capacity_planner_finds_required_replicas(self):
        llama = Models.Language.Llama3_8B
        h100 = Hardware.Cloud.H100
        result = ServingCapacityModel().solve(
            llama,
            h100,
            qps=5.0,
            target_p99_latency_ms=2_000,
            max_seq_len=512,
            output_tokens=32,
            max_batch_size=8,
            max_replicas=64,
        )

        assert result.feasible is True
        assert result.required_replicas >= 1
        assert result.qps_capacity >= result.qps_target
        assert result.estimated_p99_latency <= result.target_p99_latency

    def test_capacity_replicas_increase_with_qps(self):
        llama = Models.Language.Llama3_8B
        h100 = Hardware.Cloud.H100
        low = ServingCapacityModel().solve(
            llama, h100, qps=1.0, target_p99_latency_ms=2_000, max_seq_len=512, output_tokens=32, max_replicas=64
        )
        high = ServingCapacityModel().solve(
            llama, h100, qps=20.0, target_p99_latency_ms=2_000, max_seq_len=512, output_tokens=32, max_replicas=64
        )

        assert high.required_replicas >= low.required_replicas
        assert high.qps_capacity >= high.qps_target

    def test_capacity_planner_reports_infeasible_model(self):
        gpt3 = Models.Language.GPT3
        h100 = Hardware.Cloud.H100
        result = ServingCapacityModel().solve(
            gpt3,
            h100,
            qps=1.0,
            target_p99_latency_ms=10_000,
            max_seq_len=512,
            output_tokens=16,
            max_batch_size=1,
            max_replicas=4,
        )

        assert result.feasible is False
        assert result.bottleneck == "Memory"

    def test_shorter_requests_raise_per_replica_capacity(self):
        """Paged concurrency and QPS capacity grow when requests fill less than the context."""
        llama = Models.Language.Llama3_8B
        h100 = Hardware.Cloud.H100
        common = dict(
            qps=1.0, target_p99_latency_ms=600_000, max_seq_len=8192,
            output_tokens=256, max_batch_size=4096, max_replicas=8,
        )
        full = ServingCapacityModel().solve(llama, h100, **common)
        short = ServingCapacityModel().solve(llama, h100, mean_request_tokens=2048, **common)

        assert full.active_batch_size == 65
        assert short.active_batch_size == 259
        assert short.per_replica_qps_capacity > full.per_replica_qps_capacity
        # Base latency is evaluated at the mean length, so the larger paged batch
        # must still pass ServingModel's memory check.
        assert short.bottleneck != "Memory"

class TestMoERoutingModel:
    """Tests for MoE routing imbalance modeling."""

    def _toy_moe(self):
        return SparseTransformerWorkload(
            name="Toy MoE",
            architecture="Sparse Transformer",
            parameters=64e9 * ureg.count,
            active_parameters=8e9 * ureg.count,
            experts=8,
            active_experts_per_token=2,
            layers=32,
            hidden_dim=4096,
            heads=32,
        )

    def test_moe_imbalance_increases_effective_active_parameters(self):
        moe = self._toy_moe()
        balanced = MoERoutingModel().solve(moe, batch_size=4, seq_len=1024)
        imbalanced = MoERoutingModel().solve(
            moe, batch_size=4, seq_len=1024, routing_imbalance_factor=1.5
        )

        assert imbalanced.effective_active_experts > balanced.effective_active_experts
        assert imbalanced.effective_active_parameters > balanced.effective_active_parameters
        assert imbalanced.token_dispatch_bytes.to("MB").magnitude == pytest.approx(0.0)

    @pytest.mark.parametrize("shared", [0, 149])
    @pytest.mark.parametrize("top_k,gamma", [(1, 1), (2, 1.25), (2, 2), (2, 7), (4, 7)])
    def test_routing_counts_shared_weights_once(self, shared, top_k, gamma):
        expert_size, experts = 53, 4
        active = shared + top_k * expert_size
        total = shared + experts * expert_size
        model = SparseTransformerWorkload(
            name="Four equal experts", architecture="Sparse Transformer",
            parameters=total * ureg.count, active_parameters=active * ureg.count,
            experts=experts, active_experts_per_token=top_k, layers=1, heads=1, hidden_dim=16,
        )
        batch, length, ranks = 3, 5, 2
        result = MoERoutingModel().solve(
            model, batch, length, ep_size=ranks, routing_imbalance_factor=gamma,
        )
        effective = min(top_k * gamma, experts)
        expected = shared + effective * expert_size
        assert result.effective_active_experts == effective
        assert result.effective_active_parameters.m_as("count") == pytest.approx(expected)
        assert result.active_parameter_multiplier == pytest.approx(expected / active)
        remote_bytes = batch * length * model.hidden_dim * 2 * effective * (ranks - 1) / ranks
        assert result.token_dispatch_bytes.m_as("byte") == pytest.approx(remote_bytes)

    def test_moe_routing_reports_ep_all_to_all_latency(self):
        moe = self._toy_moe()
        result = MoERoutingModel().solve(
            moe,
            batch_size=4,
            seq_len=1024,
            ep_size=8,
            routing_imbalance_factor=1.25,
            fleet=Systems.Clusters.Research_256,
        )

        assert result.all_to_all_latency is not None
        assert result.all_to_all_latency.to("ms").magnitude > 0
        assert result.token_dispatch_bytes.to("MB").magnitude > 0

    def test_distributed_model_accounts_for_moe_imbalance(self):
        moe = self._toy_moe()
        fleet = Systems.Clusters.Research_256
        balanced = DistributedModel().solve(
            moe, fleet, batch_size=64, seq_len=512, tp_size=1, pp_size=1, ep_size=8
        )
        imbalanced = DistributedModel().solve(
            moe,
            fleet,
            batch_size=64,
            seq_len=512,
            tp_size=1,
            pp_size=1,
            ep_size=8,
            moe_routing_imbalance_factor=1.5,
        )

        assert imbalanced.ep_communication_latency > balanced.ep_communication_latency
        assert imbalanced.step_latency_total > balanced.step_latency_total

# ======================================================================
# 3. SustainabilityModel
# ======================================================================

class TestSustainabilityModel:
    """Tests for energy, carbon, and water footprint modeling."""

    @pytest.mark.smoke
    def test_pue_multiplier_effect(self):
        """Higher PUE should increase total energy relative to IT energy."""
        fleet = Systems.Clusters.Research_256
        solver = SustainabilityModel()
        result = solver.solve(fleet, duration_days=1, datacenter=Infrastructure.Grids.Quebec)
        it_energy = result.it_energy_kwh.magnitude
        total_energy = result.total_energy_kwh.magnitude
        pue = result.pue
        assert pue > 1.0
        assert total_energy == pytest.approx(it_energy * pue, rel=0.01)

    def test_carbon_quebec_less_than_poland(self):
        """Quebec (hydro, 20 gCO2/kWh) should emit far less carbon than Poland (coal, 820 gCO2/kWh)."""
        fleet = Systems.Clusters.Research_256
        solver = SustainabilityModel()
        result_quebec = solver.solve(fleet, duration_days=30, datacenter=Infrastructure.Grids.Quebec)
        result_poland = solver.solve(fleet, duration_days=30, datacenter=Infrastructure.Grids.Poland)
        assert result_quebec.carbon_footprint_kg < result_poland.carbon_footprint_kg
        # Quebec should be roughly 41x less (20/820), allow wide margin
        ratio = result_poland.carbon_footprint_kg / result_quebec.carbon_footprint_kg
        assert ratio > 10  # At least 10x difference

    def test_water_usage_calculation(self):
        """Water usage should be non-negative and scale with energy."""
        fleet = Systems.Clusters.Research_256
        solver = SustainabilityModel()
        result = solver.solve(fleet, duration_days=30, datacenter=Infrastructure.Grids.US_Avg)
        assert result.water_usage_liters >= 0

    def test_water_liquid_cooling_near_zero(self):
        """Liquid-cooled datacenter (WUE=0) should have zero water usage."""
        fleet = Systems.Clusters.Research_256
        solver = SustainabilityModel()
        result = solver.solve(fleet, duration_days=30, datacenter=Infrastructure.Grids.Quebec)
        # Quebec uses liquid cooling (WUE=0.0)
        assert result.water_usage_liters == pytest.approx(0.0, abs=0.01)

    def test_energy_increases_with_duration(self):
        """Longer operation should consume more energy."""
        fleet = Systems.Clusters.Research_256
        solver = SustainabilityModel()
        result_1d = solver.solve(fleet, duration_days=1, datacenter=Infrastructure.Grids.Quebec)
        result_30d = solver.solve(fleet, duration_days=30, datacenter=Infrastructure.Grids.Quebec)
        assert result_30d.total_energy_kwh.magnitude > result_1d.total_energy_kwh.magnitude

    def test_energy_positive(self):
        """Energy consumption should always be positive for non-zero duration."""
        fleet = Systems.Clusters.Research_256
        solver = SustainabilityModel()
        result = solver.solve(fleet, duration_days=1, datacenter=Infrastructure.Grids.Quebec)
        assert result.it_energy_kwh.magnitude > 0
        assert result.total_energy_kwh.magnitude > 0

# ======================================================================
# 4. DataModel
# ======================================================================

class TestDataModel:
    """Tests for data pipeline stall detection."""

    @pytest.mark.smoke
    def test_stall_when_demand_exceeds_supply(self):
        """Pipeline should stall when data demand > hardware supply."""
        h100 = Hardware.Cloud.H100
        # Demand far exceeds NVMe bandwidth (7 GB/s)
        huge_demand = Q_("100 GB/s")
        solver = DataModel()
        result = solver.solve(huge_demand, h100)
        assert result.is_stalled is True
        assert result.utilization > 1.0

    def test_no_stall_when_supply_adequate(self):
        """Pipeline should not stall when supply easily meets demand."""
        h100 = Hardware.Cloud.H100
        modest_demand = Q_("1 GB/s")
        solver = DataModel()
        result = solver.solve(modest_demand, h100)
        assert result.is_stalled is False
        assert result.utilization < 1.0

    def test_margin_positive_when_no_stall(self):
        """Margin (supply - demand) should be positive when not stalled."""
        h100 = Hardware.Cloud.H100
        modest_demand = Q_("1 GB/s")
        solver = DataModel()
        result = solver.solve(modest_demand, h100)
        assert result.margin.magnitude > 0

    def test_margin_negative_when_stalled(self):
        """Margin should be negative when demand exceeds supply."""
        h100 = Hardware.Cloud.H100
        huge_demand = Q_("100 GB/s")
        solver = DataModel()
        result = solver.solve(huge_demand, h100)
        assert result.margin.magnitude < 0

    def test_bottleneck_identified(self):
        """Solver should identify whether storage or interconnect is the bottleneck."""
        h100 = Hardware.Cloud.H100
        demand = Q_("1 GB/s")
        solver = DataModel()
        result = solver.solve(demand, h100)
        assert result.bottleneck in ["Storage", "Interconnect"]

    def test_missing_storage_does_not_zero_valid_interconnect(self):
        """Absent storage metadata should not erase a modeled I/O path."""
        a100 = Hardware.Cloud.A100  # has PCIe interconnect but no StorageHierarchy
        demand = Q_("1 GB/s")
        solver = DataModel()
        result = solver.solve(demand, a100)
        assert result.bottleneck == "Interconnect"
        assert result.supply_bw.magnitude > 0
        assert result.is_stalled is False

    def test_no_modeled_data_path_reports_unknown_stall(self):
        """If neither storage nor interconnect is modeled, report unknown zero supply."""
        jetson = Hardware.Edge.JetsonOrinNX
        demand = Q_("1 GB/s")
        solver = DataModel()
        result = solver.solve(demand, jetson)
        assert result.bottleneck == "Unknown"
        assert result.supply_bw.magnitude == 0
        assert result.is_stalled is True

# ======================================================================
# 5. ScalingModel
# ======================================================================

class TestScalingModel:
    """Tests for Chinchilla scaling law analysis."""

    @pytest.mark.smoke
    def test_chinchilla_optimal_d_approx_20p(self):
        """Chinchilla-optimal training: D ~ 20P (tokens_per_parameter ~ 20)."""
        solver = ScalingModel()
        # Give a compute budget that implies a specific P
        # C = 6 * P * D = 6 * P * 20P = 120 * P^2
        # For P = 1e9 (1B params): C = 120 * 1e18 = 1.2e20 flops
        budget = Q_(1.2e20, "flop")
        result = solver.solve(budget)
        tpp = result.tokens_per_parameter
        assert tpp == pytest.approx(20, rel=0.01)

    def test_compute_budget_decomposition(self):
        """Optimal P and D should reconstruct original C via C = 6PD."""
        solver = ScalingModel()
        budget = Q_(1.2e20, "flop")
        result = solver.solve(budget)
        p = result.optimal_parameters.magnitude
        d = result.optimal_tokens.magnitude
        reconstructed_c = 6 * p * d
        assert reconstructed_c == pytest.approx(budget.magnitude, rel=0.01)

    def test_larger_budget_yields_larger_model(self):
        """More compute should yield a larger optimal model."""
        solver = ScalingModel()
        result_small = solver.solve(Q_(1e18, "flop"))
        result_large = solver.solve(Q_(1e22, "flop"))
        p_small = result_small.optimal_parameters.magnitude
        p_large = result_large.optimal_parameters.magnitude
        assert p_large > p_small

    def test_target_model_size_override(self):
        """When target_model_size is given, the solver calculates required tokens."""
        solver = ScalingModel()
        budget = Q_(1.2e20, "flop")
        target = Q_(1e9, ureg.count)  # 1B params
        result = solver.solve(budget, target_model_size=target)
        p = result.optimal_parameters.magnitude
        assert p == pytest.approx(1e9, rel=0.01)
        # D = C / (6 * P) = 1.2e20 / 6e9 = 2e10
        d = result.optimal_tokens.magnitude
        assert d == pytest.approx(2e10, rel=0.01)

# ======================================================================
# 6. OrchestrationModel
# ======================================================================

class TestOrchestrationModel:
    """Tests for cluster queueing and wait time modeling."""

    @pytest.mark.smoke
    def test_wait_time_increases_with_utilization(self):
        """Higher arrival rate (higher rho) should increase wait time."""
        fleet = Systems.Clusters.Research_256
        solver = OrchestrationModel()
        result_low = solver.solve(fleet, arrival_rate_jobs_per_day=0.1, avg_job_duration_days=2.0)
        result_high = solver.solve(fleet, arrival_rate_jobs_per_day=0.4, avg_job_duration_days=2.0)
        wait_low = result_low.avg_wait_time_days.magnitude
        wait_high = result_high.avg_wait_time_days.magnitude
        assert wait_high > wait_low

    def test_instability_when_rho_ge_1(self):
        """When rho >= 1, the queue is unstable (infinite wait time)."""
        fleet = Systems.Clusters.Research_256
        solver = OrchestrationModel()
        # rho = lambda / mu = lambda * duration = 1.0 * 2.0 = 2.0 >= 1
        result = solver.solve(fleet, arrival_rate_jobs_per_day=1.0, avg_job_duration_days=2.0)
        assert result.is_stable is False
        assert result.avg_wait_time_days.magnitude == float("inf")

    def test_stable_queue(self):
        """When rho < 1, the queue should be stable with finite wait time."""
        fleet = Systems.Clusters.Research_256
        solver = OrchestrationModel()
        # rho = 0.1 * 2.0 = 0.2 < 1
        result = solver.solve(fleet, arrival_rate_jobs_per_day=0.1, avg_job_duration_days=2.0)
        assert result.is_stable is True
        assert result.avg_wait_time_days.magnitude < float("inf")
        assert result.avg_wait_time_days.magnitude >= 0

    def test_utilization_calculation(self):
        """Utilization rho = lambda * avg_duration."""
        fleet = Systems.Clusters.Research_256
        solver = OrchestrationModel()
        lam = 0.3
        dur = 2.0
        result = solver.solve(fleet, arrival_rate_jobs_per_day=lam, avg_job_duration_days=dur)
        assert result.cluster_utilization == pytest.approx(lam * dur, rel=0.01)

    def test_queue_length_finite_when_stable(self):
        """Average queue length should be finite when rho < 1."""
        fleet = Systems.Clusters.Research_256
        solver = OrchestrationModel()
        result = solver.solve(fleet, arrival_rate_jobs_per_day=0.2, avg_job_duration_days=2.0)
        assert result.avg_queue_length < float("inf")
        assert result.avg_queue_length >= 0

# ======================================================================
# 7. CompressionModel
# ======================================================================

class TestCompressionModel:
    """Tests for quantization and pruning trade-off analysis."""

    @pytest.mark.smoke
    def test_int4_compression_ratio_is_4x_vs_explicit_fp16_baseline(self):
        """INT4 against an FP16/BF16 baseline is 4x (16/4), as practice quotes it."""
        llama = Models.Language.Llama3_8B
        h100 = Hardware.Cloud.H100
        result = CompressionModel().solve(
            llama, h100, method="quantization", target_bitwidth=4, baseline_precision="fp16"
        )
        assert result.baseline_precision == "fp16"
        assert result.compression_ratio == pytest.approx(4.0)
        assert result.memory_savings_pct == pytest.approx(75.0)
        # original size is the FP16 artifact: 2 bytes/param
        expected_fp16_gb = llama.size_in_bytes(BYTES_FP16).to("GB").magnitude
        assert result.original_size_gb.to("GB").magnitude == pytest.approx(expected_fp16_gb)

    def test_int8_compression_ratio_is_2x_vs_explicit_fp16_baseline(self):
        """INT8 against an FP16 baseline is 2x (16/8)."""
        result = CompressionModel().solve(
            Models.Vision.ResNet50, Hardware.Cloud.A100, method="quantization",
            target_bitwidth=8, baseline_precision="fp16",
        )
        assert result.compression_ratio == pytest.approx(2.0)

    @pytest.mark.parametrize("bits, expected", [(16, 2.0), (8, 4.0), (4, 8.0)])
    def test_default_baseline_is_fp32(self, bits, expected):
        """The default baseline is FP32, so existing results are unchanged: 32/b."""
        result = CompressionModel().solve(
            Models.Vision.ResNet50, Hardware.Cloud.A100, method="quantization",
            target_bitwidth=bits,
        )
        assert result.baseline_precision == "fp32"
        assert result.compression_ratio == pytest.approx(expected)

    def test_baseline_precision_resolves_through_precision_map(self):
        """Aliases share the map's storage width (bf16 == fp16) and unknown keys raise."""
        solver = CompressionModel()
        args = (Models.Vision.ResNet50, Hardware.Cloud.A100)
        bf16 = solver.solve(*args, target_bitwidth=4, baseline_precision="BF16")
        assert bf16.baseline_precision == "bf16"
        assert bf16.compression_ratio == pytest.approx(4.0)
        with pytest.raises(ValueError):
            solver.solve(*args, target_bitwidth=4, baseline_precision="fp12")

    def test_memory_bound_speedup_tracks_baseline_ratio(self):
        """Batch-1 LLM decode is memory-bound: speedup equals the baseline-relative ratio."""
        llama = Models.Language.Llama3_8B
        h100 = Hardware.Cloud.H100
        fp16 = CompressionModel().solve(llama, h100, target_bitwidth=4, baseline_precision="fp16")
        fp32 = CompressionModel().solve(llama, h100, target_bitwidth=4)
        assert fp16.inference_speedup == pytest.approx(4.0)
        assert fp32.inference_speedup == pytest.approx(8.0)

    @pytest.mark.parametrize("bitwidth", [8, 4, 2])
    def test_accuracy_delta_defaults_to_zero_without_empirical_input(self, bitwidth):
        """CompressionModel must not fabricate task-blind accuracy drops when accuracy_delta is omitted."""
        solver = CompressionModel()
        result = solver.solve(Models.Vision.ResNet50, Hardware.Cloud.A100, method="quantization", target_bitwidth=bitwidth)
        assert result.estimated_accuracy_delta == pytest.approx(0.0)

    def test_explicit_accuracy_delta_passthrough_for_quantization(self):
        """Caller-supplied empirical accuracy_delta is preserved verbatim."""
        resnet = Models.Vision.ResNet50
        a100 = Hardware.Cloud.A100
        solver = CompressionModel()
        result_8 = solver.solve(resnet, a100, method="quantization", target_bitwidth=8, accuracy_delta=-0.004)
        result_4 = solver.solve(resnet, a100, method="quantization", target_bitwidth=4, accuracy_delta=-0.018)
        assert result_8.estimated_accuracy_delta == pytest.approx(-0.004)
        assert result_4.estimated_accuracy_delta == pytest.approx(-0.018)
        assert abs(result_4.estimated_accuracy_delta) > abs(result_8.estimated_accuracy_delta)

    def test_group_quantization_metadata_overhead(self):
        """4-bit group-128 quantization with FP16 scales uses 4.125 bits/weight (3.8788x from FP16)."""
        llama = Models.Language.Llama3_8B
        h100 = Hardware.Cloud.H100
        solver = CompressionModel()
        grouped = solver.solve(
            llama, h100, method="quantization", target_bitwidth=4,
            baseline_precision="fp16", group_size=128, scale_bits=16,
        )
        assert grouped.compression_ratio == pytest.approx(16.0 / 4.125)
        assert grouped.inference_speedup == pytest.approx(16.0 / 4.125)

    def test_pruning_explicit_accuracy_delta_passthrough(self):
        """Pruning preserves caller-supplied empirical accuracy_delta and defaults to 0.0."""
        resnet = Models.Vision.ResNet50
        a100 = Hardware.Cloud.A100
        solver = CompressionModel()
        zero = solver.solve(resnet, a100, method="pruning", sparsity=0.0)
        high = solver.solve(resnet, a100, method="pruning", sparsity=0.9, accuracy_delta=-0.035)
        assert zero.estimated_accuracy_delta == pytest.approx(0.0)
        assert high.estimated_accuracy_delta == pytest.approx(-0.035)

    def test_compressed_size_less_than_original(self):
        """Compressed model should always be smaller than original."""
        resnet = Models.Vision.ResNet50
        a100 = Hardware.Cloud.A100
        solver = CompressionModel()
        result = solver.solve(resnet, a100, method="quantization", target_bitwidth=8)
        orig = result.original_size_gb.magnitude
        comp = result.compressed_size_gb.magnitude
        assert comp < orig

    def test_memory_savings_percentage(self):
        """INT8 saves 75% of the default FP32 artifact (1 - 1/4) and 50% of an FP16 one (1 - 1/2)."""
        resnet = Models.Vision.ResNet50
        a100 = Hardware.Cloud.A100
        solver = CompressionModel()
        result = solver.solve(resnet, a100, method="quantization", target_bitwidth=8)
        assert result.memory_savings_pct == pytest.approx(75.0, rel=0.01)
        fp16 = solver.solve(resnet, a100, method="quantization", target_bitwidth=8, baseline_precision="fp16")
        assert fp16.memory_savings_pct == pytest.approx(50.0, rel=0.01)

# ======================================================================
# 8. Constants & Module Import Tests
# ======================================================================

    def test_constants_and_registry_import(self):
        """Units from constants.py; reliability and literature from registries."""
        from mlsysim.core.units import (
            ureg, Q_,
            BYTES_FP16, BYTES_FP32, BYTES_INT8, BYTES_INT4,
        )
        from mlsysim.core.provenance import scalar_value
        from mlsysim.literature.registry import Literature
        from mlsysim.systems.reliability import Reliability

        assert BYTES_FP16.magnitude == 2
        assert BYTES_FP32.magnitude == 4
        assert BYTES_INT8.magnitude == 1
        assert BYTES_INT4.magnitude == 0.5
        assert scalar_value(Reliability.Gpu.mttf_hours) == 50_000
        assert scalar_value(Literature.Chinchilla.TokensPerParam) == 20

    def test_unit_conversions(self):
        """Basic unit conversions should work correctly."""
        val = Q_("1 TB")
        gb_val = val.to("GB")
        assert gb_val.magnitude == pytest.approx(1000, rel=0.01)

    def test_flop_unit_scaling(self):
        """TFLOP -> flop conversion should scale correctly."""
        val = Q_("1 TFLOPs")
        flop_val = val.to("flop")
        assert flop_val.magnitude == pytest.approx(1e12, rel=0.01)

# ======================================================================
# 9. Engine (direct usage)
# ======================================================================

class TestEngine:
    """Tests for the core Engine.solve() static method."""

    @pytest.mark.smoke
    def test_engine_returns_performance_profile(self):
        """Engine.solve should return a PerformanceProfile instance."""
        resnet = Models.Vision.ResNet50
        a100 = Hardware.Cloud.A100
        result = Engine.solve(resnet, a100, batch_size=1)
        assert isinstance(result, PerformanceProfile)

    def test_engine_energy_positive(self):
        """Energy estimate should be positive for hardware with TDP."""
        resnet = Models.Vision.ResNet50
        a100 = Hardware.Cloud.A100
        result = Engine.solve(resnet, a100, batch_size=1)
        assert result.energy.magnitude > 0

    def test_engine_mfu_bounded(self):
        """MFU should be between 0 and 1."""
        resnet = Models.Vision.ResNet50
        a100 = Hardware.Cloud.A100
        result = Engine.solve(resnet, a100, batch_size=64)
        assert 0 <= result.mfu <= 1.0

    def test_engine_hfu_bounded(self):
        """HFU should be between 0 and 1."""
        resnet = Models.Vision.ResNet50
        a100 = Hardware.Cloud.A100
        result = Engine.solve(resnet, a100, batch_size=64)
        assert 0 <= result.hfu <= 1.0

    def test_engine_efficiency_scales_flops(self):
        """Higher efficiency should yield lower latency (faster)."""
        resnet = Models.Vision.ResNet50
        a100 = Hardware.Cloud.A100
        result_low = Engine.solve(resnet, a100, batch_size=64, efficiency=0.2)
        result_high = Engine.solve(resnet, a100, batch_size=64, efficiency=0.8)
        assert result_high.latency < result_low.latency

    def test_engine_summary_string(self):
        """PerformanceProfile.summary() should return a non-empty string."""
        resnet = Models.Vision.ResNet50
        a100 = Hardware.Cloud.A100
        result = Engine.solve(resnet, a100, batch_size=1)
        summary = result.summary()
        assert isinstance(summary, str)
        assert len(summary) > 0
        assert "Bottleneck" in summary

# ======================================================================
# 10. DistributedModel (additional coverage)
# ======================================================================

class TestDistributedModel:
    """Tests for distributed training performance modeling."""

    @pytest.mark.smoke
    def test_scaling_efficiency_between_0_and_1(self):
        """Scaling efficiency must be in (0, 1]."""
        solver = DistributedModel()
        gpt3 = Models.Language.GPT3
        cluster = Systems.Clusters.Research_256
        result = solver.solve(gpt3, cluster, batch_size=256)
        assert 0 < result.scaling_efficiency <= 1.0

    def test_communication_latency_positive(self):
        """Communication latency should be positive for multi-node clusters."""
        solver = DistributedModel()
        gpt3 = Models.Language.GPT3
        cluster = Systems.Clusters.Research_256
        result = solver.solve(gpt3, cluster, batch_size=256)
        assert result.communication_latency.magnitude > 0

    def test_underfilled_batch_warns_idle_ranks(self):
        """When global batch size is less than DP ranks, a UserWarning is issued."""
        solver = DistributedModel()
        gpt3 = Models.Language.GPT3
        cluster = Systems.Clusters.Research_256
        with pytest.warns(UserWarning, match="some ranks will be idle"):
            result = solver.solve(gpt3, cluster, batch_size=32)
        assert result.scaling_efficiency > 0

    @pytest.mark.parametrize("batch_size", [32, 257, 512])
    def test_data_parallel_step_conserves_global_samples(self, batch_size):
        from contextlib import nullcontext

        model = Models.Language.GPT2_Small
        fleet = Systems.Clusters.Research_256
        dp = fleet.total_accelerators
        step = DistributedModel()
        warning = pytest.warns(UserWarning, match="idle") if batch_size < dp else nullcontext()
        with warning:
            result = step.solve(model, fleet, batch_size=batch_size)
        full = step.solve(model, fleet, batch_size=math.ceil(batch_size / dp) * dp)

        # Synchronous replicas wait for the rank with the longest local batch.
        assert result.node_profile.latency == full.node_profile.latency
        assert result.step_latency_total == full.step_latency_total
        counted = (result.effective_throughput * result.step_latency_total).to_base_units()
        assert counted.magnitude == pytest.approx(batch_size)
        ideal_rate = dp * full.node_profile.throughput
        assert result.scaling_efficiency == pytest.approx((result.effective_throughput / ideal_rate).magnitude)

    def test_optimizer_mfu_counts_useful_global_flops(self):
        from mlsysim.solvers import ParallelismOptimizer

        model = Models.Language.GPT2_Small
        fleet = Systems.Clusters.Research_256
        batch_size = fleet.total_accelerators * 2
        seq_len = 128
        result = ParallelismOptimizer().solve(
            model, fleet, batch_size=batch_size, seq_len=seq_len,
            max_tp=2, max_pp=2, activation_recomputation=True,
        )
        useful_work = 3 * model.inference_flops * seq_len * batch_size
        cluster_peak = fleet.node.accelerator.compute.peak_flops * fleet.total_accelerators
        for candidate in result.top_candidates:
            expected = (useful_work / (cluster_peak * candidate["step_time"])).to_base_units()
            assert candidate["mfu"] == pytest.approx(expected.magnitude)
        assert result.best_step_time == min(c["step_time"] for c in result.top_candidates)

    def test_pipeline_layout_requires_one_transformer_layer_per_stage(self):
        with pytest.raises(ValueError, match="layer"):
            DistributedModel().solve(
                Models.Language.GPT2_Small, Systems.Clusters.Research_256, batch_size=256, pp_size=32,
            )

    @pytest.mark.parametrize("recompute, collectives, passes", [(False, 4, 3), (True, 6, 4)])
    def test_tp_collectives_and_launches_per_microbatch(self, recompute, collectives, passes):
        """Each stage repeats its local layer operations for each microbatch."""
        from mlsysim.engine.solvers.utils import _intra_node_latency

        model = Models.Language.Llama3_8B
        cluster = Systems.Clusters.Research_256
        result = DistributedModel().solve(
            model, cluster, batch_size=1024, seq_len=2048, precision="fp16",
            tp_size=8, pp_size=4, microbatch_count=16,
            activation_recomputation=recompute, layer_overhead_ms=0.01,
        )
        local_batch = 1024 // result.parallelism["dp"]
        activation = local_batch * 2048 * model.hidden_dim * BYTES_FP16
        # Each microbatch pays startup; the sum of its payloads is unchanged.
        ring_rounds = 2 * (8 - 1)
        startups = 16 * _intra_node_latency(cluster.node)
        wire_time = activation / (8 * cluster.node.intra_node_bw)
        collective_time_across_microbatches = ring_rounds * (startups + wire_time)
        # Stages run concurrently, so a step's wall-clock TP communication
        # covers one stage's layers, not the whole model's.
        layers_per_stage = math.ceil(model.layers / 4)
        expected = (collective_time_across_microbatches * collectives * layers_per_stage).m_as("ms")
        assert result.tp_communication_latency.m_as("ms") == pytest.approx(expected)
        expected_launch_ms = 16 * layers_per_stage * passes * 0.01
        assert result.node_profile.latency_overhead.m_as("ms") == pytest.approx(
            expected_launch_ms + cluster.node.accelerator.dispatch_tax.m_as("ms")
        )

    def test_replica_step_shares_compute_across_model_parallel_group(self):
        """A sharded 70B step is priced as compute on the TP x PP group, not offload on one GPU."""
        model = Models.Language.Llama3_70B
        cluster = Systems.Clusters.Training_512_H100
        kw = dict(batch_size=512, seq_len=4096, tp_size=8, pp_size=2,
                  microbatch_count=16, activation_recomputation=True)
        slow = DistributedModel().solve(model, cluster, efficiency=0.40, **kw)
        fast = DistributedModel().solve(model, cluster, efficiency=0.50, **kw)

        node = slow.node_profile
        assert node.feasible is True
        assert node.offload_effective_bw is None
        assert node.memory_footprint < cluster.node.accelerator.memory.capacity
        # Full recomputation: 4x forward FLOPs per token over the replica's 16 GPUs.
        local_batch = 512 // slow.parallelism["dp"]
        step_flops = 4 * model.inference_flops * 4096 * local_batch
        replica_flops = cluster.node.accelerator.compute.peak_flops * 0.40 * 16
        assert node.latency_compute.m_as("s") == pytest.approx((step_flops / replica_flops).m_as("s"))
        # Compute-bound, so a higher efficiency must shorten the step.
        assert fast.node_profile.latency < node.latency

    def test_dp_ring_crosses_fabric_when_each_node_holds_one_rank(self):
        """TP=8 on 8-GPU nodes puts one DP rank per node: a fabric ring over a TP x PP gradient shard."""
        from mlsysim.engine.solvers.utils import _inter_node_latency
        from mlsysim.physics import calc_ring_allreduce_time

        model = Models.Language.Llama3_70B
        cluster = Systems.Clusters.Training_512_H100
        result = DistributedModel().solve(
            model, cluster, batch_size=512, seq_len=4096, tp_size=8, pp_size=2,
            microbatch_count=16, activation_recomputation=True,
        )
        dp = result.parallelism["dp"]
        shard = model.size_in_bytes(BYTES_FP16) / (8 * 2)
        fabric = cluster.fabric
        expected = calc_ring_allreduce_time(
            shard, dp, fabric.bandwidth / fabric.oversubscription_ratio, _inter_node_latency(fabric)
        )
        assert result.dp_communication_latency.m_as("ms") == pytest.approx(expected.m_as("ms"))

    def test_pipeline_bubble_is_additive_idle_time(self):
        """A balanced stage stays busy during its local work and in-layer collectives."""
        result = DistributedModel().solve(
            Models.Language.Llama3_8B, Systems.Clusters.Research_256,
            batch_size=1024, seq_len=2048, tp_size=8, pp_size=4, microbatch_count=16,
        )
        b = result.bubble_fraction
        assert b == pytest.approx(3 / (16 + 3))
        expected = (result.node_profile.latency + result.tp_communication_latency) * b / (1 - b)
        assert result.pipeline_bubble_latency.m_as("ms") == pytest.approx(expected.m_as("ms"))

    def test_pipeline_parallelism_creates_bubble(self):
        """PP > 1 should introduce a non-zero pipeline bubble."""
        solver = DistributedModel()
        gpt3 = Models.Language.GPT3
        cluster = Systems.Clusters.Research_256
        result = solver.solve(gpt3, cluster, batch_size=256, pp_size=4, microbatch_count=8)
        assert result.pipeline_bubble_latency.magnitude > 0
        assert result.bubble_fraction > 0

    def test_no_pipeline_bubble_when_pp_1(self):
        """PP = 1 should have zero pipeline bubble."""
        solver = DistributedModel()
        gpt3 = Models.Language.GPT3
        cluster = Systems.Clusters.Research_256
        result = solver.solve(gpt3, cluster, batch_size=256, pp_size=1)
        assert result.pipeline_bubble_latency.magnitude == 0
        assert result.bubble_fraction == 0

    def test_parallelism_must_divide_total_accelerators(self):
        solver = DistributedModel()
        cluster = Systems.Clusters.Research_256
        with pytest.raises(ValueError, match="divide total accelerators"):
            solver.solve(Models.Language.Llama3_8B, cluster, batch_size=32, tp_size=3)

# ======================================================================
# 11. NetworkRooflineModel
# ======================================================================

class TestNetworkRooflineModel:
    """Tests for fleet-level network roofline bounds."""

    def test_returns_valid_performance_profile(self):
        solver = NetworkRooflineModel()
        result = solver.solve(Models.Language.Llama3_8B, Systems.Clusters.Research_256)
        assert result.feasible is True
        assert result.latency.magnitude > 0
        assert result.throughput.magnitude > 0
        assert result.bottleneck in {"Compute", "Network"}
        assert result.peak_flops_actual.magnitude > 0
        assert result.peak_bw_actual.magnitude > 0

# ======================================================================
# 12. ReliabilityModel (additional coverage)
# ======================================================================

class TestReliabilityModel:
    """Tests for MTBF and checkpointing analysis."""

    @pytest.mark.smoke
    def test_failure_probability_positive(self):
        """Failure probability should be > 0 for long jobs on large clusters."""
        solver = ReliabilityModel()
        cluster = Systems.Clusters.Frontier_8K
        result = solver.solve(cluster, job_duration_hours=100.0)
        assert result.failure_probability > 0

    def test_redundant_psus_drop_out_of_series_sum(self):
        """DGX H100 PSUs are 4+2 redundant (pc.DGX_H100_USER_GUIDE_POWER), so the node
        MTBF is GPU 8/50k + NIC 8/150k only: 4,687.5 h, and 1/128 of that at 1,024 GPUs."""
        result = ReliabilityModel().solve(Systems.Clusters.Training_1K, 720)
        assert result.fleet_mtbf.m_as("hour") == pytest.approx(4687.5 / 128, rel=1e-3)

    def test_redundant_psus_drop_out_for_dgx_a100_fleet(self):
        """DGX A100 PSUs are 3+3 redundant (pc.DGX_A100_USER_GUIDE_POWER), so the
        128-node A100 tier has fleet MTBF 4,687.5 h / 128 = 36.62 h (was 33.48 h)."""
        result = ReliabilityModel().solve(Systems.Clusters.Training_1K_A100, 720)
        assert result.fleet_mtbf.m_as("hour") == pytest.approx(4687.5 / 128, rel=1e-3)

    def test_larger_cluster_higher_failure_prob(self):
        """Larger cluster should have higher failure probability for the same job."""
        solver = ReliabilityModel()
        small = Systems.Clusters.Research_256
        large = Systems.Clusters.Frontier_8K
        result_small = solver.solve(small, job_duration_hours=100.0)
        result_large = solver.solve(large, job_duration_hours=100.0)
        assert result_large.failure_probability > result_small.failure_probability

    def test_optimal_checkpoint_interval_positive(self):
        """Young-Daly optimal checkpoint interval should be positive."""
        solver = ReliabilityModel()
        cluster = Systems.Clusters.Research_256
        result = solver.solve(cluster, job_duration_hours=100.0)
        assert result.optimal_checkpoint_interval.magnitude > 0

# ======================================================================
# 12. EconomicsModel (additional coverage)
# ======================================================================

class TestEconomicsModel:
    """Tests for total cost of ownership analysis."""

    @pytest.mark.smoke
    def test_tco_positive(self):
        """TCO should be positive."""
        solver = EconomicsModel()
        cluster = Systems.Clusters.Research_256
        result = solver.solve(cluster, duration_days=30, grid=Infrastructure.Grids.Quebec)
        assert result.tco_usd > 0

    def test_capex_dominates_short_term(self):
        """For short durations, CapEx should dominate over OpEx."""
        solver = EconomicsModel()
        cluster = Systems.Clusters.Research_256
        result = solver.solve(cluster, duration_days=1, grid=Infrastructure.Grids.Quebec)
        assert result.capex_usd > result.total_opex_usd

    def test_tco_is_sum_of_parts(self):
        """TCO = CapEx + OpEx_energy + OpEx_maintenance."""
        solver = EconomicsModel()
        cluster = Systems.Clusters.Research_256
        result = solver.solve(cluster, duration_days=30, grid=Infrastructure.Grids.Quebec)
        expected = result.capex_usd + result.opex_energy_usd + result.opex_maintenance_usd
        assert result.tco_usd == pytest.approx(expected, rel=0.001)

    def test_missing_unit_cost_does_not_default_to_h100_price(self):
        """Unpriced hardware should not silently inherit datacenter GPU CapEx."""
        from mlsysim.systems.types import Node, Fleet
        from mlsysim.systems.registry import Fabrics

        node = Node(
            name="ESP32 node",
            accelerator=Hardware.Tiny.ESP32_S3,
            accelerators_per_node=1,
            intra_node_bw=Q_("1 GB/s"),
        )
        fleet = Fleet(name="ESP32 fleet", node=node, count=1, fabric=Fabrics.Ethernet_10G)
        result = EconomicsModel().solve(fleet, duration_days=365, grid=Infrastructure.Grids.Quebec)

        assert Hardware.Tiny.ESP32_S3.unit_cost is None
        assert result.capex_usd == 0
        assert result.opex_maintenance_usd == 0
        assert result.tco_usd == pytest.approx(result.opex_energy_usd)

    def test_iowa_region_registered_for_examples(self):
        """Placement examples reference Iowa, so it must resolve in the grid registry."""
        assert Infrastructure.Grids.Iowa.name.startswith("Iowa")

# ======================================================================
# 13. EfficiencyModel
# ======================================================================

class TestEfficiencyModel:
    """Tests for MFU estimation by workload type."""

    @pytest.mark.smoke
    def test_ffn_mfu_higher_than_attention(self):
        """FFN layers (compute-dense GEMM) should achieve higher MFU than standard attention."""
        resnet = Models.Vision.ResNet50
        h100 = Hardware.Cloud.H100
        solver = EfficiencyModel()
        result_ffn = solver.solve(resnet, h100, workload_type="ffn")
        result_attn = solver.solve(resnet, h100, workload_type="attention", use_flash_attention=False)
        assert result_ffn.mfu > result_attn.mfu

    def test_flash_attention_boosts_mfu(self):
        """FlashAttention should yield higher MFU than standard attention."""
        resnet = Models.Vision.ResNet50
        h100 = Hardware.Cloud.H100
        solver = EfficiencyModel()
        result_std = solver.solve(resnet, h100, workload_type="attention", use_flash_attention=False)
        result_flash = solver.solve(resnet, h100, workload_type="attention", use_flash_attention=True)
        assert result_flash.mfu > result_std.mfu

    @pytest.mark.parametrize("wtype", ["ffn", "attention", "conv"])
    def test_efficiency_above_one_raises(self, wtype):
        """An efficiency above 1 is an input error, not a value to clamp."""
        with pytest.raises(ValueError, match="efficiency"):
            EfficiencyModel().solve(Models.Vision.ResNet50, Hardware.Cloud.H100, workload_type=wtype, efficiency=2.0)

    @pytest.mark.parametrize("wtype", ["ffn", "attention", "conv"])
    @pytest.mark.parametrize("eff", [0.1, 0.5, 1.0])
    def test_mfu_bounded_zero_one(self, wtype, eff):
        """MFU stays in [0, 1] for all workload types and efficiency levels."""
        solver = EfficiencyModel()
        result = solver.solve(Models.Vision.ResNet50, Hardware.Cloud.H100, workload_type=wtype, efficiency=eff)
        assert 0.0 <= result.mfu <= 1.0

    def test_achievable_flops_positive(self):
        """Achievable FLOPS should always be positive."""
        resnet = Models.Vision.ResNet50
        h100 = Hardware.Cloud.H100
        solver = EfficiencyModel()
        result = solver.solve(resnet, h100, workload_type="ffn")
        assert result.achievable_flops.magnitude > 0

    def test_overhead_breakdown_present(self):
        """Overhead breakdown should contain expected keys."""
        resnet = Models.Vision.ResNet50
        h100 = Hardware.Cloud.H100
        solver = EfficiencyModel()
        result = solver.solve(resnet, h100, workload_type="ffn")
        assert "occupancy_loss" in result.overhead_breakdown
        assert "memory_stall" in result.overhead_breakdown

# ======================================================================
# 14. TransformationModel
# ======================================================================

class TestTransformationModel:
    """Tests for CPU preprocessing bottleneck detection."""

    @pytest.mark.smoke
    def test_cpu_bottleneck_detected(self):
        """When CPU preprocessing is slow, it should be flagged as a bottleneck."""
        solver = TransformationModel()
        result = solver.solve(
            batch_size=256,
            sample_size_bytes=Q_("500 KB"),
            cpu_throughput=Q_("0.5 GB/s"),
            accelerator_step_time=Q_("10 ms"),
        )
        assert result.is_bottleneck is True

    def test_no_bottleneck_fast_cpu(self):
        """When CPU is fast enough, no bottleneck should be detected."""
        solver = TransformationModel()
        result = solver.solve(
            batch_size=32,
            sample_size_bytes=Q_("100 KB"),
            cpu_throughput=Q_("10 GB/s"),
            accelerator_step_time=Q_("50 ms"),
        )
        assert result.is_bottleneck is False

    def test_accelerator_utilization_bounded(self):
        """Accelerator utilization should be in (0, 1]."""
        solver = TransformationModel()
        result = solver.solve(
            batch_size=64,
            sample_size_bytes=Q_("500 KB"),
            cpu_throughput=Q_("2 GB/s"),
            accelerator_step_time=Q_("50 ms"),
        )
        assert 0 < result.accelerator_utilization <= 1.0

    def test_utilization_drops_when_cpu_slow(self):
        """Accelerator utilization should decrease when CPU preprocessing is slow."""
        solver = TransformationModel()
        result_fast = solver.solve(
            batch_size=64,
            sample_size_bytes=Q_("500 KB"),
            cpu_throughput=Q_("20 GB/s"),
            accelerator_step_time=Q_("50 ms"),
        )
        result_slow = solver.solve(
            batch_size=64,
            sample_size_bytes=Q_("500 KB"),
            cpu_throughput=Q_("0.5 GB/s"),
            accelerator_step_time=Q_("50 ms"),
        )
        assert result_fast.accelerator_utilization > result_slow.accelerator_utilization

# ======================================================================
# 15. TopologyModel
# ======================================================================

class TestTopologyModel:
    """Tests for network topology bisection bandwidth modeling."""

    def _make_fabric(self):
        """Helper to create a simple InfiniBand fabric."""
        return NetworkFabric(
            name="IB-400G",
            bandwidth=Q_("400 Gbit/s").to("GB/s"),
            oversubscription_ratio=1.0,
        )

    @pytest.mark.smoke
    def test_fat_tree_beta_is_one(self):
        """Fat-tree should have full bisection bandwidth (beta = 1.0)."""
        solver = TopologyModel()
        result = solver.solve(self._make_fabric(), topology="fat_tree", num_nodes=64)
        assert result.bisection_bw_fraction == pytest.approx(1.0)

    @pytest.mark.parametrize("topology, side, dims", [("ring", 8, 1), ("ring", 64, 1), ("torus_3d", 4, 3), ("torus_3d", 8, 3)])
    def test_bisection_counts_the_links_an_even_split_cuts(self, topology, side, dims):
        """Build the network, split it in half, and count the links between the halves."""
        from itertools import product

        cut = 0
        for node in product(range(side), repeat=dims):
            for axis in range(dims):
                neighbor = list(node)
                neighbor[axis] = (neighbor[axis] + 1) % side
                cut += (node[0] < side // 2) != (neighbor[0] < side // 2)
        fabric, nodes = self._make_fabric(), side**dims
        result = TopologyModel().solve(fabric, topology=topology, num_nodes=nodes)
        assert result.bisection_bw.m_as("GB/s") == pytest.approx(cut * fabric.bandwidth.m_as("GB/s"))
        assert result.bisection_bw_fraction == pytest.approx(cut / (nodes / 2))
        assert result.effective_bw <= fabric.bandwidth

    def test_ring_beta_decreases_with_n(self):
        """Ring bisection bandwidth fraction should decrease as N grows."""
        solver = TopologyModel()
        fabric = self._make_fabric()
        result_small = solver.solve(fabric, topology="ring", num_nodes=16)
        result_large = solver.solve(fabric, topology="ring", num_nodes=256)
        assert result_large.bisection_bw_fraction < result_small.bisection_bw_fraction

    @pytest.mark.parametrize("topo", ["fat_tree", "ring", "torus_3d", "dragonfly"])
    def test_effective_bw_positive(self, topo):
        """Effective bandwidth should always be positive."""
        solver = TopologyModel()
        result = solver.solve(self._make_fabric(), topology=topo, num_nodes=64)
        assert result.effective_bw.magnitude > 0

    def test_oversubscription_reduces_bw(self):
        """Higher oversubscription should reduce effective bandwidth."""
        solver = TopologyModel()
        fabric_1x = NetworkFabric(name="IB", bandwidth=Q_("400 Gbit/s").to("GB/s"), oversubscription_ratio=1.0)
        fabric_3x = NetworkFabric(name="IB", bandwidth=Q_("400 Gbit/s").to("GB/s"), oversubscription_ratio=3.0)
        result_1x = solver.solve(fabric_1x, topology="fat_tree", num_nodes=64)
        result_3x = solver.solve(fabric_3x, topology="fat_tree", num_nodes=64)
        assert result_1x.effective_bw.magnitude > result_3x.effective_bw.magnitude

# ======================================================================
# 16. InferenceScalingModel
# ======================================================================

class TestInferenceScalingModel:
    """Tests for inference-time reasoning cost modeling."""

    @pytest.mark.smoke
    def test_total_time_greater_than_ttft(self):
        """Total reasoning time must exceed TTFT (there is decode work after prefill)."""
        solver = InferenceScalingModel()
        llama = Models.Language.Llama3_8B
        h100 = Hardware.Cloud.H100
        result = solver.solve(llama, h100, reasoning_steps=8, context_length=2048)
        total = result.total_reasoning_time.to("ms").magnitude
        ttft = result.ttft.to("ms").magnitude
        assert total > ttft

    def test_more_steps_more_time(self):
        """More reasoning steps should increase total reasoning time."""
        solver = InferenceScalingModel()
        llama = Models.Language.Llama3_8B
        h100 = Hardware.Cloud.H100
        result_few = solver.solve(llama, h100, reasoning_steps=2, context_length=2048)
        result_many = solver.solve(llama, h100, reasoning_steps=16, context_length=2048)
        t_few = result_few.total_reasoning_time.to("ms").magnitude
        t_many = result_many.total_reasoning_time.to("ms").magnitude
        assert t_many > t_few

    def test_feasibility_passthrough(self):
        """Feasibility should be passed through from the ServingModel."""
        solver = InferenceScalingModel()
        # Llama3_8B fits on H100
        result_fit = solver.solve(Models.Language.Llama3_8B, Hardware.Cloud.H100, reasoning_steps=4)
        assert result_fit.feasible is True
        # GPT-3 175B does not fit on a single H100
        result_nofit = solver.solve(Models.Language.GPT3, Hardware.Cloud.H100, reasoning_steps=4)
        assert result_nofit.feasible is False

    def test_tokens_generated_correct(self):
        """tokens_generated should equal reasoning_steps * tokens_per_step."""
        solver = InferenceScalingModel()
        from mlsysim.engine import calibration

        TOKENS_PER_REASONING_STEP = calibration.TOKENS_PER_REASONING_STEP
        llama = Models.Language.Llama3_8B
        h100 = Hardware.Cloud.H100
        steps = 5
        result = solver.solve(llama, h100, reasoning_steps=steps)
        assert result.tokens_generated == steps * TOKENS_PER_REASONING_STEP

# ======================================================================
# 17. SensitivitySolver
# ======================================================================

class TestSensitivitySolver:
    """Tests for numerical sensitivity analysis."""

    @pytest.mark.smoke
    def test_binding_constraint_identified(self):
        """Solver should identify a binding constraint from the sensitivity dict."""
        solver = SensitivitySolver()
        resnet = Models.Vision.ResNet50
        a100 = Hardware.Cloud.A100
        result = solver.solve(resnet, a100, precision="fp16")
        assert result.binding_constraint in ["peak_flops", "memory_bandwidth", "memory_capacity"]

    def test_sensitivities_have_correct_keys(self):
        """Sensitivity dict should contain all three hardware parameters."""
        solver = SensitivitySolver()
        resnet = Models.Vision.ResNet50
        a100 = Hardware.Cloud.A100
        result = solver.solve(resnet, a100)
        sens = result.sensitivities
        assert "peak_flops" in sens
        assert "memory_bandwidth" in sens
        assert "memory_capacity" in sens

    def test_sensitivity_signs(self):
        """Increasing peak_flops or memory_bandwidth should not increase latency (sensitivity <= 0)."""
        solver = SensitivitySolver()
        resnet = Models.Vision.ResNet50
        a100 = Hardware.Cloud.A100
        result = solver.solve(resnet, a100)
        sens = result.sensitivities
        # More FLOPS or BW => same or lower latency => sensitivity <= 0
        assert sens["peak_flops"] <= 0.0 + 1e-9
        assert sens["memory_bandwidth"] <= 0.0 + 1e-9

    def test_baseline_latency_positive(self):
        """Baseline latency should be positive."""
        solver = SensitivitySolver()
        resnet = Models.Vision.ResNet50
        a100 = Hardware.Cloud.A100
        result = solver.solve(resnet, a100)
        assert result.baseline_latency.magnitude > 0

    def test_tiny_hardware_sensitivity_preserves_memory_hierarchy(self):
        """Perturbations should not drop SRAM/flash fields from TinyML hardware."""
        solver = SensitivitySolver()
        tiny_model = Models.Tiny.WakeVision
        esp32 = Hardware.Tiny.ESP32_S3
        baseline = SingleNodeModel().solve(tiny_model, esp32, precision="fp16")
        result = solver.solve(tiny_model, esp32, precision="fp16")

        assert esp32.memory.sram_bandwidth is not None
        assert baseline.peak_bw_actual == esp32.memory.sram_bandwidth
        assert result.sensitivities["memory_bandwidth"] <= 0.0 + 1e-9

    def test_infeasible_baseline_is_flagged_not_silently_zero(self):
        """Llama-3 70B FP16 (~141 GB) cannot fit one H100: flag it and bind on capacity."""
        result = SensitivitySolver().solve(
            Models.Language.Llama3_70B, Hardware.Cloud.H100, precision="fp16"
        )
        assert result.feasible is False
        assert result.binding_constraint == "memory_capacity"
        assert any("Memory Wall: FAILED" in line for line in result.constraint_trace)
        assert any("infeasible baseline" in line for line in result.constraint_trace)

    def test_feasible_baseline_reports_feasible_and_binding_trace(self):
        """Llama-3 8B batch-1 decode on H100 fits and is bandwidth-bound."""
        result = SensitivitySolver().solve(
            Models.Language.Llama3_8B, Hardware.Cloud.H100, precision="fp16"
        )
        assert result.feasible is True
        assert result.binding_constraint == "memory_bandwidth"
        assert result.constraint_trace and "memory_bandwidth is binding" in result.constraint_trace[0]

# ======================================================================
# 18. SynthesisSolver
# ======================================================================

class TestSynthesisSolver:
    """Tests for inverse Roofline hardware synthesis."""

    @pytest.mark.smoke
    def test_required_bw_positive(self):
        """Required bandwidth should always be positive."""
        solver = SynthesisSolver()
        resnet = Models.Vision.ResNet50
        result = solver.solve(resnet, target_latency=Q_("10 ms"))
        assert result.required_bw.magnitude > 0

    def test_required_memory_gte_model_size(self):
        """Required memory must be at least the model weight size."""
        solver = SynthesisSolver()
        resnet = Models.Vision.ResNet50
        result = solver.solve(resnet, target_latency=Q_("10 ms"))
        assert result.required_memory.to("GB").magnitude >= result.model_size.to("GB").magnitude - 1e-9

    def test_tighter_sla_requires_more_bw(self):
        """A tighter latency SLA should require higher bandwidth."""
        solver = SynthesisSolver()
        resnet = Models.Vision.ResNet50
        result_loose = solver.solve(resnet, target_latency=Q_("100 ms"))
        result_tight = solver.solve(resnet, target_latency=Q_("1 ms"))
        assert result_tight.required_bw.magnitude > result_loose.required_bw.magnitude

    def test_required_flops_positive(self):
        """Required FLOPS should always be positive."""
        solver = SynthesisSolver()
        resnet = Models.Vision.ResNet50
        result = solver.solve(resnet, target_latency=Q_("10 ms"))
        assert result.required_flops.magnitude > 0

    def test_compute_memory_ratio_positive(self):
        """Compute-to-memory ratio should be positive."""
        solver = SynthesisSolver()
        resnet = Models.Vision.ResNet50
        result = solver.solve(resnet, target_latency=Q_("10 ms"))
        assert result.compute_memory_ratio.magnitude > 0

# ======================================================================
# 19. ResponsibleEngineeringModel
# ======================================================================

class TestResponsibleEngineeringModel:
    """Tests for DP-SGD and fairness overhead modeling."""

    @pytest.mark.parametrize("unit", ["kg", "second/token", "hour/dollar", "second*byte"])
    def test_training_duration_requires_time_units(self, unit):
        with pytest.raises(ValueError, match="base_training_time"):
            ResponsibleEngineeringModel().solve(base_training_time=Q_(1, unit))

    @pytest.mark.smoke
    def test_dp_slowdown_reflects_clipping_overhead(self):
        """DP-SGD step slowdown equals 1 + clipping_step_overhead (independent of epsilon)."""
        solver = ResponsibleEngineeringModel()
        default_res = solver.solve(base_training_time=Q_("10 day"), epsilon=1.0)
        assert default_res.dp_slowdown_factor == pytest.approx(1.0)
        clipped = solver.solve(base_training_time=Q_("10 day"), epsilon=1.0, clipping_step_overhead=0.35)
        assert clipped.dp_slowdown_factor == pytest.approx(1.35)

    def test_lower_epsilon_higher_noise_multiplier(self):
        """Lower epsilon (stronger privacy) scales Gaussian noise multiplier sigma inversely."""
        solver = ResponsibleEngineeringModel()
        result_loose = solver.solve(base_training_time=Q_("10 day"), epsilon=10.0)
        result_strict = solver.solve(base_training_time=Q_("10 day"), epsilon=0.1)
        assert result_strict.noise_multiplier == pytest.approx(100.0 * result_loose.noise_multiplier)

    def test_effective_time_scales_with_clipping_overhead(self):
        """Effective training time equals base_training_time * (1 + clipping_step_overhead)."""
        solver = ResponsibleEngineeringModel()
        base = Q_("10 day")
        result = solver.solve(base_training_time=base, epsilon=1.0, clipping_step_overhead=0.25)
        assert result.effective_training_time.m_as("day") == pytest.approx(12.5)

    def test_fairness_data_ratio_scales_with_prevalence(self):
        """Rarer subgroups should require more additional data."""
        solver = ResponsibleEngineeringModel()
        result_common = solver.solve(base_training_time=Q_("10 day"), min_subgroup_prevalence=0.1)
        result_rare = solver.solve(base_training_time=Q_("10 day"), min_subgroup_prevalence=0.001)
        assert result_rare.additional_data_requirement > result_common.additional_data_requirement

    def test_privacy_cost_ratio_equals_slowdown(self):
        """privacy_cost_ratio should equal dp_slowdown_factor."""
        solver = ResponsibleEngineeringModel()
        result = solver.solve(base_training_time=Q_("10 day"), epsilon=1.0)
        assert result.privacy_cost_ratio == result.dp_slowdown_factor

# ======================================================================
# 20. CheckpointModel
# ======================================================================

class TestCheckpointModel:
    """Tests for checkpoint I/O penalty modeling."""

    @pytest.mark.smoke
    def test_checkpoint_size_scales_with_parameters(self):
        """Larger models should produce larger checkpoints."""
        solver = CheckpointModel()
        small = Models.Vision.ResNet50
        large = Models.Language.Llama3_8B
        res_small = solver.solve(small, Hardware.Cloud.A100)
        res_large = solver.solve(large, Hardware.Cloud.A100)
        assert res_large.checkpoint_size > res_small.checkpoint_size

    def test_adam_checkpoint_larger_than_sgd(self):
        """Adam requires 14 bytes/param (master + momentum + variance + weights), SGD requires 4."""
        solver = CheckpointModel()
        model = Models.Vision.ResNet50
        hw = Hardware.Cloud.A100
        res_adam = solver.solve(model, hw, optimizer="adam")
        res_sgd = solver.solve(model, hw, optimizer="sgd")
        assert res_adam.checkpoint_size > res_sgd.checkpoint_size

    def test_write_time_positive(self):
        """Checkpoint write time must be positive for any non-trivial model."""
        solver = CheckpointModel()
        result = solver.solve(Models.Language.GPT3, Hardware.Cloud.H100)
        assert result.write_time_seconds.magnitude > 0

    def test_mfu_penalty_bounded(self):
        """MFU penalty should be between 0 and 1 for reasonable intervals."""
        solver = CheckpointModel()
        result = solver.solve(Models.Vision.ResNet50, Hardware.Cloud.A100, checkpoint_interval_hours=4.0)
        assert 0.0 <= result.mfu_penalty_pct <= 1.0

    def test_shorter_interval_higher_penalty(self):
        """Checkpointing more frequently should incur a higher MFU penalty."""
        solver = CheckpointModel()
        model = Models.Language.GPT3
        hw = Hardware.Cloud.H100
        res_long = solver.solve(model, hw, checkpoint_interval_hours=8.0)
        res_short = solver.solve(model, hw, checkpoint_interval_hours=1.0)
        assert res_short.mfu_penalty_pct > res_long.mfu_penalty_pct

    def test_storage_bottleneck_flag(self):
        """Very large models should trigger the storage bottleneck flag (write > 60s)."""
        solver = CheckpointModel()
        result = solver.solve(Models.Language.GPT3, Hardware.Cloud.H100)
        # GPT-3 is 175B params * 14 bytes/param = 2.45TB; at 1 GB/s default = ~2450s
        assert result.storage_bottleneck is True

# ======================================================================
# 21. ContinuousBatchingModel
# ======================================================================

class TestContinuousBatchingModel:
    """Tests for static max-length KV reservation vs PagedAttention."""

    @pytest.mark.smoke
    def test_feasible_small_model_large_gpu(self):
        """A small LLM on a large GPU should be feasible."""
        solver = ContinuousBatchingModel()
        result = solver.solve(
            Models.Language.Llama3_8B, Hardware.Cloud.H100,
            max_seq_len=1024, max_batch_size=32, page_size=16,
        )
        assert result.feasible is True
        assert result.throughput_tokens_per_sec > 0

    def test_infeasible_huge_model_tiny_gpu(self):
        """A model that does not fit in memory should return feasible=False."""
        solver = ContinuousBatchingModel()
        result = solver.solve(
            Models.Language.GPT3, Hardware.Cloud.T4,
            max_seq_len=2048, max_batch_size=1, page_size=16,
        )
        assert result.feasible is False
        assert result.throughput_tokens_per_sec == 0.0
        assert result.static_max_active_requests == 0

    def test_max_active_requests_bounded_by_memory(self):
        """Active requests cannot exceed what KV cache memory allows."""
        solver = ContinuousBatchingModel()
        result = solver.solve(
            Models.Language.Llama3_8B, Hardware.Cloud.H100,
            max_seq_len=1024, max_batch_size=256, page_size=16,
        )
        assert result.max_active_requests <= 256
        assert result.max_active_requests >= 1

    def test_fragmentation_is_a_fraction(self):
        """Internal fragmentation is a fraction of the allocated KV tokens."""
        result = ContinuousBatchingModel().solve(
            Models.Language.Llama3_8B, Hardware.Cloud.H100,
            max_seq_len=512, mean_request_tokens=300, max_batch_size=16, page_size=16,
        )
        assert 0.0 <= result.paged_internal_fragmentation < 1.0
        assert 0.0 <= result.static_internal_fragmentation < 1.0

    def test_speedup_vs_static_at_least_one(self):
        """When memory binds, paging admits at least as many requests as static reservation."""
        result = ContinuousBatchingModel().solve(
            Models.Language.Llama3_8B, Hardware.Cloud.H100,
            max_seq_len=1024, mean_request_tokens=256, max_batch_size=4096, page_size=16,
        )
        assert result.max_active_requests >= result.static_max_active_requests
        assert result.speedup_vs_static >= 1.0

    def test_smaller_page_size_less_fragmentation(self):
        """Smaller pages reduce internal fragmentation."""
        solver = ContinuousBatchingModel()
        model = Models.Language.Llama3_8B
        hw = Hardware.Cloud.H100
        res_large = solver.solve(model, hw, max_seq_len=1024, mean_request_tokens=512, max_batch_size=16, page_size=64)
        res_small = solver.solve(model, hw, max_seq_len=1024, mean_request_tokens=512, max_batch_size=16, page_size=4)
        assert res_small.paged_internal_fragmentation < res_large.paged_internal_fragmentation

    def test_page_size_matters_when_context_divides_evenly(self):
        """Regression: at a 4096-token context, pages of 16/64/2048 once all reported 0% waste."""
        solver = ContinuousBatchingModel()
        results = [
            solver.solve(
                Models.Language.Llama3_8B, Hardware.Cloud.H100, max_seq_len=4096,
                mean_request_tokens=1024, max_batch_size=4096, page_size=page,
            )
            for page in (16, 64, 2048)
        ]
        fragmentation = [r.paged_internal_fragmentation for r in results]
        capacity = [r.max_active_requests for r in results]
        assert 0.0 < fragmentation[0] < fragmentation[1] < fragmentation[2]
        assert capacity[0] >= capacity[1] > capacity[2]

    def test_fixed_length_requests_make_allocators_coincide(self):
        """With every request filling the context, static and paged admit the same batch."""
        solver = ContinuousBatchingModel()
        for page in (16, 64, 2048):
            result = solver.solve(
                Models.Language.Llama3_8B, Hardware.Cloud.H100,
                max_seq_len=4096, max_batch_size=4096, page_size=page,
            )
            assert result.max_active_requests == result.static_max_active_requests
            assert result.paged_internal_fragmentation == pytest.approx(0.0, abs=1e-12)
            assert result.static_internal_fragmentation == pytest.approx(0.0)
            assert result.speedup_vs_static == pytest.approx(1.0)

    def test_static_waste_is_one_minus_mean_over_max(self):
        """Static reservation leaves 1 - mean/max of every slot unused."""
        result = ContinuousBatchingModel().solve(
            Models.Language.Llama3_8B, Hardware.Cloud.H100,
            max_seq_len=8192, mean_request_tokens=2048, max_batch_size=4096,
        )
        assert result.static_internal_fragmentation == pytest.approx(0.75)

    def test_reference_llama3_8b_h100_8k_context(self):
        """Matches the KV-cache tutorial allocators: 65 static vs 259 paged users."""
        result = ContinuousBatchingModel().solve(
            Models.Language.Llama3_8B, Hardware.Cloud.H100,
            max_seq_len=8192, mean_request_tokens=2048, max_batch_size=4096, page_size=16,
        )
        assert result.static_max_active_requests == 65
        assert result.max_active_requests == 259
        assert result.paged_internal_fragmentation == pytest.approx(0.0038, abs=5e-4)
        # Both allocation policies must use the same serving-step accounting.
        # Paging changes admitted concurrency, not the cost model or layer tax.
        paged_step = ServingModel().solve(Models.Language.Llama3_8B, Hardware.Cloud.H100,
                                         seq_len=2048, batch_size=result.max_active_requests)
        static_step = ServingModel().solve(Models.Language.Llama3_8B, Hardware.Cloud.H100,
                                          seq_len=2048, batch_size=result.static_max_active_requests)
        expected_gain = ((result.max_active_requests / paged_step.itl)
                         / (result.static_max_active_requests / static_step.itl)).to("").magnitude
        assert result.speedup_vs_static == pytest.approx(expected_gain)

    def test_batch_cap_binding_both_allocators_removes_advantage(self):
        """If the scheduler cap binds before memory, allocation policy cannot help."""
        result = ContinuousBatchingModel().solve(
            Models.Language.Llama3_8B, Hardware.Cloud.H100,
            max_seq_len=8192, mean_request_tokens=2048, max_batch_size=16,
        )
        assert result.max_active_requests == result.static_max_active_requests == 16
        assert result.speedup_vs_static == pytest.approx(1.0)

    def test_rejects_mean_longer_than_context(self):
        with pytest.raises(ValueError, match="mean_request_tokens"):
            ContinuousBatchingModel().solve(
                Models.Language.Llama3_8B, Hardware.Cloud.H100,
                max_seq_len=1024, mean_request_tokens=2048,
            )

# ======================================================================
# 22. WeightStreamingModel
# ======================================================================

class TestWeightStreamingModel:
    """Tests for Cerebras-style wafer-scale weight streaming inference."""

    @pytest.mark.smoke
    def test_feasible_small_batch(self):
        """Small batch on Cerebras CS-3 should be feasible."""
        solver = WeightStreamingModel()
        result = solver.solve(
            Models.Language.Llama3_8B, Hardware.Cloud.Cerebras_CS3,
            seq_len=512, batch_size=1,
        )
        assert result.feasible is True
        assert result.throughput_tokens_per_sec > 0

    def test_batch_that_exactly_fills_wafer_is_feasible(self):
        """A KV cache plus 10% headroom equal to capacity fits; one more sequence does not.

        Regression (2026-12-18): rounding the requirement through decimal GB
        before comparing with the binary 44 GiB rejected batch 128 below.
        """
        from mlsysim.models.types import TransformerWorkload  # noqa: PLC0415
        model = TransformerWorkload(
            name="180B", architecture="Transformer", parameters=Q_("180e9 param"),
            layers=80, hidden_dim=14848, heads=232, kv_heads=8,
        )
        cs3 = Hardware.Cloud.Cerebras_CS3
        kv = model.get_kv_cache_size(2048, 128, 2).to("byte").magnitude
        assert 11 * kv == 10 * cs3.memory.capacity.to("byte").magnitude

        def solve(batch_size):
            return WeightStreamingModel().solve(
                model, cs3, seq_len=2048, batch_size=batch_size, precision="fp16",
                efficiency=0.4, compute_precision=cs3.compute.peak_precision,
            )

        assert solve(128).feasible is True
        assert solve(129).feasible is False

    def test_explicit_compute_precision_must_be_registered(self):
        """A misspelled compute_precision raises instead of falling back to another rate."""
        with pytest.raises(ValueError, match="names no rate"):
            WeightStreamingModel().solve(
                Models.Language.Llama3_8B, Hardware.Cloud.Cerebras_CS3,
                seq_len=128, compute_precision="fp16_sparze",
            )

    def test_zero_parameter_model_is_rejected(self):
        """The crossover divides by linear work, so a weightless model raises."""
        from mlsysim.models.types import TransformerWorkload  # noqa: PLC0415
        empty = TransformerWorkload(
            name="empty", architecture="Transformer", parameters=Q_("0 param"),
            layers=2, hidden_dim=64, heads=4,
        )
        with pytest.raises(ValueError, match="no linear work"):
            WeightStreamingModel().solve(empty, Hardware.Cloud.Cerebras_CS3, seq_len=16)

    @pytest.mark.parametrize("rate", [0.0, -5.0, float("inf"), float("nan")])
    def test_hand_built_device_without_a_positive_rate_is_rejected(self, rate):
        """model_copy skips validation; the solver still refuses a bad rate (Codex re-audit N11)."""
        from mlsysim.hardware.types import ComputeCore  # noqa: PLC0415
        bad = ComputeCore.model_construct(
            peak_flops=Q_(rate, "TFLOPs/s"), precision_flops={}, peak_precision="fp16",
            supported_precisions=None,
        )
        device = Hardware.Cloud.Cerebras_CS3.model_copy(update={"compute": bad})
        with pytest.raises(ValueError, match="finite positive"):
            WeightStreamingModel().solve(
                Models.Language.Llama3_8B, device, seq_len=128, compute_precision="fp16"
            )

    @pytest.mark.parametrize("rate", ["1e-320 TFLOPs/s", "1e308 TFLOPs/s"])
    def test_extreme_finite_rate_is_refused(self, rate):
        """Finite but extreme rates overflow the model; it raises (Codex second re-audit F11)."""
        from mlsysim.hardware.types import ComputeCore  # noqa: PLC0415
        device = Hardware.Cloud.Cerebras_CS3.model_copy(
            update={"compute": ComputeCore(peak_precision="fp16", peak_flops=rate)}
        )
        with pytest.raises(ValueError, match="overflows"):
            WeightStreamingModel().solve(
                Models.Language.Llama3_8B, device, seq_len=128, compute_precision="fp16"
            )

    def test_bottleneck_is_valid_string(self):
        """Bottleneck must be one of the two known regimes."""
        solver = WeightStreamingModel()
        result = solver.solve(
            Models.Language.Llama3_8B, Hardware.Cloud.Cerebras_CS3,
            seq_len=512, batch_size=1,
        )
        assert result.bottleneck in ("Compute-Bound", "Interconnect-Bandwidth-Bound")

    def test_optimal_batch_size_positive(self):
        """Optimal batch size must be at least 1."""
        solver = WeightStreamingModel()
        result = solver.solve(
            Models.Language.Llama3_8B, Hardware.Cloud.Cerebras_CS3,
            seq_len=512, batch_size=1,
        )
        assert result.optimal_batch_size >= 1

    def test_memory_utilization_bounded(self):
        """Wafer memory utilization must be in [0, 1] when feasible."""
        solver = WeightStreamingModel()
        result = solver.solve(
            Models.Language.Llama3_8B, Hardware.Cloud.Cerebras_CS3,
            seq_len=512, batch_size=1,
        )
        assert 0.0 <= result.wafer_memory_utilization <= 1.0

    def test_memory_utilization_is_a_unit_free_ratio(self):
        """Required GB over GiB capacity must be reduced before reading the magnitude."""
        from mlsysim.core.units import Q_

        model, wafer = Models.Language.Llama3_8B, Hardware.Cloud.Cerebras_CS3
        result = WeightStreamingModel().solve(model, wafer, seq_len=8192, batch_size=512)
        kv_heads = model.kv_heads or model.heads
        head_dim = model.hidden_dim // model.heads
        kv_bytes = 8192 * kv_heads * head_dim * 2 * 2 * model.layers * 512  # K and V, FP16
        expected = (Q_(kv_bytes * 1.1, "byte") / wafer.memory.capacity).to("dimensionless").magnitude
        assert result.feasible is False
        assert result.wafer_memory_utilization == pytest.approx(expected)

    def test_infeasible_when_sram_overflows(self):
        """Huge batch * long sequence should overflow 44GB on-wafer SRAM."""
        solver = WeightStreamingModel()
        result = solver.solve(
            Models.Language.Llama3_8B, Hardware.Cloud.Cerebras_CS3,
            seq_len=8192, batch_size=512,
        )
        # With 8192 seq_len * 512 batch * 32 heads * 128 head_dim * 32 layers * 2 (K+V) * 2 bytes
        # = massive KV cache that should exceed 44GB SRAM
        assert result.feasible is False
        assert result.throughput_tokens_per_sec == 0.0

    def test_layer_times_positive(self):
        """Both layer compute and injection times must be positive."""
        solver = WeightStreamingModel()
        result = solver.solve(
            Models.Language.Llama3_8B, Hardware.Cloud.Cerebras_CS3,
            seq_len=512, batch_size=1,
        )
        assert result.layer_compute_time.magnitude > 0
        assert result.layer_injection_time.magnitude > 0

# ======================================================================
# 23. TailLatencyModel
# ======================================================================

class TestTailLatencyModel:
    """Tests for M/M/c queueing tail latency analysis."""

    @pytest.mark.smoke
    def test_p99_exceeds_p50(self):
        """P99 latency must always exceed P50."""
        solver = TailLatencyModel()
        result = solver.solve(arrival_rate_qps=50.0, service_latency_ms=10.0, num_replicas=1)
        assert result.p99_latency > result.p50_latency

    def test_stable_at_low_utilization(self):
        """Low arrival rate relative to capacity should be stable (rho < 1)."""
        solver = TailLatencyModel()
        result = solver.solve(arrival_rate_qps=10.0, service_latency_ms=10.0, num_replicas=2)
        # 2 replicas can serve 200 qps; 10 qps is 5% utilization
        assert result.is_stable is True
        assert result.queue_utilization < 1.0

    def test_unstable_at_overload(self):
        """Arrival rate exceeding service capacity should be unstable (rho >= 1)."""
        solver = TailLatencyModel()
        # 1 replica serving at 100qps (10ms/req), arrival at 150qps => rho=1.5
        result = solver.solve(arrival_rate_qps=150.0, service_latency_ms=10.0, num_replicas=1)
        assert result.is_stable is False
        assert result.queue_utilization >= 1.0

    def test_more_replicas_lower_latency(self):
        """Adding replicas should reduce tail latency."""
        solver = TailLatencyModel()
        res_1 = solver.solve(arrival_rate_qps=80.0, service_latency_ms=10.0, num_replicas=1)
        res_4 = solver.solve(arrival_rate_qps=80.0, service_latency_ms=10.0, num_replicas=4)
        assert res_4.p99_latency < res_1.p99_latency

    def test_slo_headroom_ratio_nonnegative(self):
        """SLO headroom ratio must be >= 0. Values > 1.0 indicate SLO violation."""
        solver = TailLatencyModel()
        result = solver.solve(arrival_rate_qps=50.0, service_latency_ms=10.0, num_replicas=1)
        assert result.slo_headroom_ratio >= 0.0

    @pytest.mark.parametrize("replicas", [1, 2, 4, 8, 16])
    def test_utilization_decreases_with_replicas(self, replicas):
        """Queue utilization should decrease as replicas increase (fixed arrival rate)."""
        solver = TailLatencyModel()
        result = solver.solve(arrival_rate_qps=50.0, service_latency_ms=10.0, num_replicas=replicas)
        expected_rho = 50.0 / (replicas * 100.0)  # service_rate = 1000/10 = 100 qps per replica
        assert result.queue_utilization == pytest.approx(expected_rho, rel=0.01)

# ======================================================================
# 24. Boundary Condition Tests
# ======================================================================

class TestBoundaryConditions:
    """Edge cases and boundary conditions for solvers and formulas."""

    def test_pipeline_bubble_v_zero_guarded(self):
        """calc_pipeline_bubble rejects v_stages < 1 with a clear ValueError.

        v_stages=0 is not a physical schedule (interleaved pipelining requires
        at least one virtual stage per device); the old behavior silently
        degenerated to a 100% bubble. Guards added in the 2026-06-06 audit
        make the invalid input loud instead. n_stages=1 + n_microbatches=0
        (the old 0/0 path) is likewise rejected.
        """
        with pytest.raises(ValueError):
            calc_pipeline_bubble(n_stages=4, n_microbatches=4, v_stages=0)
        with pytest.raises(ValueError):
            calc_pipeline_bubble(n_stages=1, n_microbatches=0)

    def test_pipeline_bubble_single_stage_is_zero(self):
        """With P=1 (single stage), the bubble fraction should be 0."""
        result = calc_pipeline_bubble(n_stages=1, n_microbatches=8, v_stages=1)
        assert result == pytest.approx(0.0)

    def test_ring_beta_decreases_monotonically(self):
        """Ring topology beta = 4/N should strictly decrease with N."""
        solver = TopologyModel()
        fabric = NetworkFabric(
            name="IB-400G",
            bandwidth=Q_("400 Gbit/s").to("GB/s"),
            oversubscription_ratio=1.0,
        )
        prev_beta = float("inf")
        for n in [4, 8, 16, 32, 64, 128, 256]:
            result = solver.solve(fabric, topology="ring", num_nodes=n)
            beta = result.bisection_bw_fraction
            assert beta < prev_beta, f"Ring beta did not decrease at N={n}"
            prev_beta = beta

    def test_compression_rejects_pruning_every_weight(self):
        """Sparsity 0.999 gives 1000x. At 1 nothing is left to run."""
        solve = CompressionModel().solve
        resnet, a100 = Models.Vision.ResNet50, Hardware.Cloud.A100
        assert solve(resnet, a100, method="pruning", sparsity=0.999).compression_ratio == pytest.approx(1000)
        with pytest.raises(ValueError, match="no model"):
            solve(resnet, a100, method="pruning", sparsity=1.0)

# ======================================================================
# Phase 3 Feature Tests (v0.1.0 additions)
# ======================================================================

class TestCompressionInferenceSpeedup:
    """Tests for the inference_speedup field added in Phase 3."""

    def test_quantization_has_speedup(self):
        """INT8 quantization should report inference speedup > 1."""
        resnet = Models.Vision.ResNet50
        a100 = Hardware.Cloud.A100
        result = CompressionModel().solve(resnet, a100, method="quantization", target_bitwidth=8)
        assert hasattr(result, "inference_speedup")
        assert result.inference_speedup >= 1.0

    def test_unstructured_pruning_no_compute_speedup(self):
        """Unstructured pruning should have inference_speedup = 1.0 (storage only)."""
        resnet = Models.Vision.ResNet50
        a100 = Hardware.Cloud.A100
        result = CompressionModel().solve(resnet, a100, method="pruning", sparsity=0.5, sparsity_type="unstructured")
        assert result.inference_speedup == pytest.approx(1.0)

    def test_structured_pruning_has_compute_speedup(self):
        """Structured pruning should yield inference speedup > 1."""
        resnet = Models.Vision.ResNet50
        a100 = Hardware.Cloud.A100
        result = CompressionModel().solve(resnet, a100, method="pruning", sparsity=0.5, sparsity_type="structured")
        assert result.inference_speedup > 1.0

    def test_fp8_quantization(self):
        """FP8 quantization (8-bit) yields 4x over the default FP32 baseline, 2x over an explicit FP16 one."""
        resnet = Models.Vision.ResNet50
        a100 = Hardware.Cloud.A100
        result = CompressionModel().solve(resnet, a100, method="quantization", target_bitwidth=8)
        assert result.compression_ratio == pytest.approx(4.0)  # 32/8
        fp16 = CompressionModel().solve(
            resnet, a100, method="quantization", target_bitwidth=8, baseline_precision="fp16"
        )
        assert fp16.compression_ratio == pytest.approx(2.0)  # 16/8

class TestReliabilityGoodput:
    """Tests for goodput_ratio added in Phase 3."""

    def test_goodput_ratio_exists(self):
        """ReliabilityResult should have goodput_ratio field."""
        fleet = Systems.Clusters.Research_256
        result = ReliabilityModel().solve(fleet, job_duration_hours=24 * 14)
        assert hasattr(result, "goodput_ratio")

    def test_goodput_ratio_bounded(self):
        """Goodput ratio should be between 0 and 1."""
        fleet = Systems.Clusters.Research_256
        result = ReliabilityModel().solve(fleet, job_duration_hours=24 * 14)
        assert 0.0 <= result.goodput_ratio <= 1.0

class TestEconomicsAmortization:
    """Tests for CapEx amortization added in Phase 1F."""

    def test_longer_duration_higher_capex(self):
        """Longer duration should show higher amortized CapEx."""
        fleet = Systems.Clusters.Research_256
        solver = EconomicsModel()
        short = solver.solve(fleet, duration_days=30)
        long = solver.solve(fleet, duration_days=365)
        assert long.capex_usd > short.capex_usd

    def test_infrastructure_multiplier(self):
        """infrastructure_multiplier > 1 should increase TCO."""
        fleet = Systems.Clusters.Research_256
        solver = EconomicsModel()
        base = solver.solve(fleet, duration_days=365, infrastructure_multiplier=1.0)
        full = solver.solve(fleet, duration_days=365, infrastructure_multiplier=2.5)
        assert full.tco_usd > base.tco_usd

class TestSustainabilityEmbodied:
    """Tests for embodied carbon added in Phase 3."""

    def test_embodied_carbon_increases_total(self):
        """Adding embodied carbon should increase total carbon footprint."""
        fleet = Systems.Clusters.Research_256
        solver = SustainabilityModel()
        without = solver.solve(fleet, duration_days=365, datacenter=Infrastructure.Grids.Quebec)
        with_embodied = solver.solve(fleet, duration_days=365, datacenter=Infrastructure.Grids.Quebec, embodied_carbon_per_device=150)
        assert with_embodied.carbon_footprint_kg > without.carbon_footprint_kg
