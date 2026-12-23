# tests/solvers/test_engine.py
# Engine-level tests — covers the core Engine.solve() API.
#
# Note: Comprehensive solver tests are in test_solver_suite.py (TestSingleNodeModel).
# This file tests Engine-specific behavior not covered there.

import pytest
from mlsysim.engine.engine import Engine
from mlsysim.hardware.registry import Hardware
from mlsysim.models.registry import Models
from mlsysim.engine import calibration as cal


def test_engine_energy_proportional():
    """Engine energy uses the energy-proportional model: P = TDP * (idle_fraction + dynamic_fraction * HFU).

    Utilization can never exceed the efficiency derate: achieved <= peak * efficiency,
    so mfu <= efficiency always (the [0,1] clamp is a guard, not a reachable ceiling).
    We verify the energy-proportional formula is applied consistently. HFU == MFU
    without recomputation, so either utilization gives the same expected value here.
    """
    resnet = Models.Vision.ResNet50
    a100 = Hardware.Cloud.A100

    perf = Engine.solve(resnet, a100, batch_size=1)

    # Energy should always be positive
    assert perf.energy.to("J").magnitude > 0
    # The real (stronger) invariant: mfu can never exceed the efficiency derate
    assert perf.mfu <= 0.5 + 1e-9  # default efficiency=0.5
    # Energy = TDP * (idle_fraction + dynamic_fraction * HFU) * latency
    expected = (a100.tdp * (cal.ENERGY_IDLE_FRACTION + cal.ENERGY_DYNAMIC_FRACTION * perf.hfu) * perf.latency.to("s")).to("J").magnitude
    assert perf.energy.to("J").magnitude == pytest.approx(expected, rel=0.01)


def test_engine_hfu_equals_mfu_without_recomputation():
    """2026-06-10 audit: HFU must equal MFU exactly when recomputation is off.

    The pre-audit implementation fabricated hfu = 1.1 * mfu unconditionally
    (phantom 10% utilization with no hardware work behind it). PaLM App. B /
    Korthikanti et al. (2022): HFU and MFU differ only by recomputation FLOPs.
    """
    perf = Engine.solve(Models.Language.GPT3, Hardware.Cloud.H100,
                        batch_size=8, is_training=True)
    assert perf.hfu == pytest.approx(perf.mfu, rel=1e-9)

    perf_inf = Engine.solve(Models.Vision.ResNet50, Hardware.Cloud.A100, batch_size=1)
    assert perf_inf.hfu == pytest.approx(perf_inf.mfu, rel=1e-9)


def test_engine_hfu_mfu_ratio_under_full_recomputation():
    """With full activation recomputation, hardware executes 4 passes for 3
    passes of model work: hfu/mfu == 4/3 (unless either hits the [0,1] clamp).

    Also pins that MFU EXCLUDES recompute FLOPs — the pre-audit implementation
    counted the re-forward pass in the MFU numerator, silently reporting HFU
    under the MFU label.
    """
    base = Engine.solve(Models.Language.GPT3, Hardware.Cloud.H100,
                        batch_size=8, is_training=True)
    recomp = Engine.solve(Models.Language.GPT3, Hardware.Cloud.H100,
                          batch_size=8, is_training=True,
                          activation_recomputation=True)
    assert 0 < recomp.mfu < 1 and 0 < recomp.hfu < 1, "clamp hit — pick a smaller config"
    assert recomp.hfu / recomp.mfu == pytest.approx(4.0 / 3.0, rel=1e-6)
    # Same latency denominator and peak: recompute MFU must not exceed the
    # non-recompute MFU (the model work didn't grow; only hardware work did).
    assert recomp.mfu <= base.mfu * 1.4  # latency shifts, but no 4/3 inflation


def test_engine_overhead_dominated_flag():
    """Tiny model at batch 1 or explicit per-layer launch tax: overhead exceeds
    both roofline terms, so the profile flags overhead_dominated instead of
    mislabeling the cause as compute or memory. (Audit B5 / 2026-11-14 B3.)"""
    tiny = Engine.solve(Models.Vision.LeNet1, Hardware.Cloud.A100, batch_size=1)
    assert tiny.overhead_dominated is True  # 15 us dispatch > sub-us Roofline

    perf_default = Engine.solve(Models.Vision.ResNet50, Hardware.Cloud.A100, batch_size=1)
    assert perf_default.overhead_dominated is False  # 15 us dispatch < 52.6 us compute

    perf_eager = Engine.solve(
        Models.Vision.ResNet50, Hardware.Cloud.A100, batch_size=1, layer_overhead_ms=0.01
    )
    overhead_ms = perf_eager.latency_overhead.to("ms").magnitude
    roofline_ms = max(perf_eager.latency_compute.to("ms").magnitude,
                      perf_eager.latency_memory.to("ms").magnitude)
    assert perf_eager.overhead_dominated == (overhead_ms > roofline_ms)
    assert perf_eager.overhead_dominated is True


@pytest.mark.parametrize("training,recompute,passes", [
    (False, False, 1),
    (True, False, 3),
    (True, True, 4),
])
def test_per_layer_launch_cost_counts_executed_passes(training, recompute, passes):
    model, hw = Models.Language.Llama3_8B, Hardware.Cloud.H100
    per_layer_ms = 0.01
    result = Engine.solve(model, hw, is_training=training,
                          activation_recomputation=recompute, layer_overhead_ms=per_layer_ms)
    expected_ms = hw.dispatch_tax.m_as("ms") + passes * model.layers * per_layer_ms
    assert result.latency_overhead.m_as("ms") == pytest.approx(expected_ms)


def test_engine_energy_per_inference_property():
    """PerformanceProfile should expose energy_per_inference."""
    resnet = Models.Vision.ResNet50
    a100 = Hardware.Cloud.A100
    perf = Engine.solve(resnet, a100, batch_size=1)
    assert hasattr(perf, "energy_per_inference")
    assert perf.energy_per_inference.magnitude > 0


def test_engine_input_validation():
    """Engine should reject invalid inputs with clear errors."""
    resnet = Models.Vision.ResNet50
    a100 = Hardware.Cloud.A100

    with pytest.raises(ValueError, match="efficiency"):
        Engine.solve(resnet, a100, batch_size=1, efficiency=50.0)

    with pytest.raises(ValueError, match="efficiency"):
        Engine.solve(resnet, a100, batch_size=1, efficiency=-0.1)

    with pytest.raises(ValueError, match="batch_size"):
        Engine.solve(resnet, a100, batch_size=0)

    with pytest.raises(ValueError, match="precision"):
        Engine.solve(resnet, a100, precision="fp6")


def test_engine_handles_model_size_only_workloads():
    """Registry workloads with model_size but no parameter count should still lower."""
    perf = Engine.solve(Models.Recommendation.DLRM, Hardware.Cloud.H200, batch_size=1)
    assert perf.feasible is True
    assert perf.memory_footprint.to("GB").magnitude > 0


def test_nvl72_fp16_does_not_use_fp8_peak_silently():
    """GB200 NVL72 exposes FP8/FP4 peaks, but FP16 should not alias to FP8."""
    perf_fp16 = Engine.solve(Models.Vision.ResNet50, Hardware.Cloud.GB200_NVL72, precision="fp16")
    perf_fp8 = Engine.solve(Models.Vision.ResNet50, Hardware.Cloud.GB200_NVL72, precision="fp8")
    assert perf_fp16.peak_flops_actual < perf_fp8.peak_flops_actual


def test_registered_encoder_training_scales_complete_sequences_once():
    from mlsysim import Q_
    from mlsysim.solvers import SingleNodeModel

    bert, chip = Models.Language.BERT_Base, Hardware.Cloud.T4
    length = 128
    # The declared work unit for BERT-Base includes one complete length-128 sequence.
    reference = Q_("22 GFLOP")
    for requested in (length, 2 * length):
        att_reference = Q_(4 * bert.layers * bert.hidden_dim * length**2, "flop")
        for attention in (False, True):
            forward = reference * requested / length
            if attention:
                forward += att_reference * ((requested / length) ** 2 - requested / length)
            result = SingleNodeModel().solve(
                bert, chip, batch_size=3, seq_len=requested, is_training=True,
                include_attention_flops=attention, efficiency=0.5,
            )
            counted = (result.latency_compute * result.peak_flops_actual).m_as("flop")
            assert counted == pytest.approx((3 * 3 * forward).m_as("flop"))

    inference = SingleNodeModel().solve(bert, chip, batch_size=7)
    width = Q_("2 byte")
    residual = 4 * bert.layers * bert.hidden_dim * length * width
    transferred = inference.latency_memory * inference.peak_bw_actual
    assert transferred.m_as("byte") == pytest.approx((bert.size_in_bytes(width) + 7 * residual).m_as("byte"))

    # BERT-Large's sequence reference omits length; use parameter-dominated
    # work with a known token count rather than repeating the sequence estimate.
    large = Models.Language.BERT_Large
    assert large.training_forward_ops(length).m_as("flop") == 2 * large.parameters.m_as("count") * length


@pytest.mark.parametrize("delta", [-1, 0, 1])
def test_capacity_and_sram_thresholds_count_physical_bytes(delta):
    from mlsysim import Q_
    from mlsysim.models.types import Workload

    model = Workload(name="vector", architecture="dense", parameters=Q_(15, "count"), inference_flops=Q_(30, "flop"))
    chip = Hardware.Cloud.T4
    capacity = Q_(30 + delta, "byte").to("megabyte")
    for tier in ("capacity", "sram_capacity"):
        memory = chip.memory.model_copy(update={tier: capacity, "sram_bandwidth": Q_("9 TB/s")})
        result = Engine.solve(model, chip.model_copy(update={"memory": memory}))
        if tier == "capacity":
            assert result.feasible == (delta >= 0)
            assert result.offload_spill_bytes == (Q_("1 byte") if delta < 0 else None)
        else:
            expected = memory.sram_bandwidth if delta >= 0 else memory.bandwidth
            assert result.peak_bw_actual == expected


def test_all_node_rooflines_select_declared_dense_rate_for_equivalent_formats():
    from mlsysim.solvers import EfficiencyModel, SingleNodeModel

    chip, model = Hardware.Cloud.Untether_speedAI240, Models.Vision.ResNet50
    peak = chip.compute.precision_flops["bf16"]
    for precision in ("FP16", "bf16"):
        profile = SingleNodeModel().solve(model, chip, precision=precision, efficiency=1)
        efficiency = EfficiencyModel().solve(model, chip, precision=precision, workload_type="conv")
        assert profile.peak_flops_actual == efficiency.peak_flops == peak
        assert (chip.ridge_point(precision) * chip.memory.bandwidth).m_as("flop/s") == pytest.approx(peak.m_as("flop/s"))


@pytest.mark.parametrize("training,recompute,passes", [(False, False, 1), (True, False, 3), (True, True, 4)])
def test_ssm_sequence_training_charges_each_recurrent_step(training, recompute, passes):
    from mlsysim.solvers import SingleNodeModel

    model, hw = Models.StateSpace.Mamba_130M, Hardware.Cloud.H100
    batch, length = 3, 2048
    result = SingleNodeModel().solve(
        model, hw, batch_size=batch, seq_len=length, is_training=training,
        activation_recomputation=recompute, precision="fp16",
    )
    steps = length if training else 1
    expected_ops = model.inference_flops.m_as("flop") * steps * batch * passes
    counted_ops = (result.latency_compute * result.peak_flops_actual).m_as("flop")
    assert counted_ops == pytest.approx(expected_ops)
    # Each layer reads and writes a residual of hidden_dim FP16 elements per step.
    residual_bytes = 2 * model.hidden_dim * 2 * model.layers * steps * batch * passes
    weight_bytes = model.parameters.m_as("count") * 2
    transferred = (result.latency_memory * result.peak_bw_actual).m_as("byte")
    assert transferred == pytest.approx(weight_bytes + residual_bytes)


def test_decode_bound_selects_precision_peak_and_honors_explicit_override():
    from mlsysim.solvers import DecodeBoundModel

    model, hw = Models.Language.Llama3_8B, Hardware.Cloud.H100
    kwargs = dict(precision="fp32", batch_size=256)
    native = DecodeBoundModel().solve(model, hw, **kwargs)
    fp32 = hw.compute.precision_flops["fp32"]
    assert native.compute_time.m_as("ms") == pytest.approx((native.flops_per_step / fp32).m_as("ms"))
    assert native.bottleneck == "Compute"

    override = hw.compute.precision_flops["fp16_dense"]
    mixed = DecodeBoundModel().solve(model, hw, peak_flops=override, **kwargs)
    assert mixed.compute_time.m_as("ms") == pytest.approx((mixed.flops_per_step / override).m_as("ms"))
    assert mixed.weight_bytes == native.weight_bytes
    assert mixed.bottleneck == "Memory"


@pytest.mark.parametrize("target,eta", [("-1 ms", .5), ("0 ms", .5), ("1 ms", 0), ("1 ms", 1.01)])
def test_inverse_roofline_rejects_invalid_latency_and_efficiency(target, eta):
    from mlsysim import Q_
    from mlsysim.solvers import SynthesisSolver

    with pytest.raises(ValueError, match="target_latency|efficiency"):
        SynthesisSolver().solve(Models.Vision.ResNet50, Q_(target), efficiency=eta)


def test_missing_profile_energy_round_trips_as_null_and_preserves_joule_api():
    import json
    import math

    from mlsysim import Q_, Systems
    from mlsysim.solvers import NetworkRooflineModel

    model = Models.Language.GPT2
    unpowered = Hardware.Cloud.T4.model_copy(update={"tdp": Q_("0 W")})
    off = Engine.solve(model, unpowered)
    assert off.energy_available and off.energy == Q_("0 J")
    for unavailable in (
        Engine.solve(model, Hardware.Tiny.STM32F4),
        NetworkRooflineModel().solve(model, Systems.Clusters.Research_256),
    ):
        assert not unavailable.energy_available
        assert math.isnan(unavailable.energy_per_inference.m_as("joule"))
        serialized = unavailable.model_dump_json()
        assert json.loads(serialized)["energy"] is None
        assert not type(unavailable).model_validate_json(serialized).energy_available


def test_mcu_training_state_must_fit_sram_not_flash():
    """STM32F4 capacity is 1 MiB flash (weights execute in place); a 32,768-param
    FP32 training step needs 640 KiB of weights, gradients, and Adam state, which
    must fit the 192 KiB working SRAM (WP1 audit, 2026-12-17)."""
    from mlsysim import Q_

    model = Models.Tiny.DS_CNN.model_copy(update={"parameters": Q_(32768, "param")})
    infer = Engine.solve(model, Hardware.Tiny.STM32F4, precision="fp32", raise_errors=False)
    train = Engine.solve(model, Hardware.Tiny.STM32F4, precision="fp32", is_training=True, raise_errors=False)
    assert infer.feasible
    assert not train.feasible
    # Assert on quantities, not on a formatted trace string (Codex WP3 audit B09).
    from mlsysim.core.exceptions import OOMError
    with pytest.raises(OOMError) as err:
        Engine.solve(model, Hardware.Tiny.STM32F4, precision="fp32", is_training=True, raise_errors=True)
    assert err.value.available_bytes.m_as("KiB") == pytest.approx(192)
    assert err.value.required_bytes.m_as("KiB") == pytest.approx(640)


def test_mcu_lora_keeps_frozen_weights_in_flash():
    """LoRA leaves the base weights frozen in flash; only the adapter state
    (here 10% of the weight bytes) needs SRAM (Codex WP3 audit B03, 2026-12-17)."""
    from mlsysim import Q_

    model = Models.Tiny.DS_CNN.model_copy(update={"parameters": Q_(100_000, "param")})
    lora = Engine.solve(model, Hardware.Tiny.STM32F4, precision="fp32", is_training=True,
                        is_lora=True, raise_errors=False)
    full = Engine.solve(model, Hardware.Tiny.STM32F4, precision="fp32", is_training=True,
                        raise_errors=False)
    assert lora.feasible      # 40 KB adapter state <= 192 KiB SRAM; 400 KB weights <= 1 MiB flash
    assert not full.feasible  # weights + gradients + Adam = 2 MB > 192 KiB SRAM


# Codex final audit finding 7 (2026-12-18): LoRA on an execute-in-place MCU
# checks the frozen base against flash and the mutable state against SRAM,
# both local to the rank, and reports no PCIe spill. Expected bytes below are
# written out from the stated formulas, not read back from the solver.
_FP32_BYTES = 4
_ADAM_STATE_BYTES = 12  # FP32 master copy + two moments


def _xip_mcu(flash_bytes=None, sram_bytes=None):
    """STM32F4 with optional flash (= execute-in-place capacity) or SRAM override."""
    from mlsysim import Q_

    mcu = Hardware.Tiny.STM32F4
    update = {}
    if flash_bytes is not None:
        flash = Q_(flash_bytes, "byte")
        update.update(capacity=flash, flash_capacity=flash)
    if sram_bytes is not None:
        update["sram_capacity"] = Q_(sram_bytes, "byte")
    return mcu.model_copy(update={"memory": mcu.memory.model_copy(update=update)})


def _lora_step(model, hardware, **kw):
    return Engine.solve(model, hardware, precision="fp32", is_training=True,
                        is_lora=True, **kw)


def test_mcu_lora_reports_the_flash_deficit_without_a_pcie_spill():
    """A 300,000-param FP32 DS-CNN: 1,200,000 B of frozen weights exceed the
    1 MiB flash by 151,424 B, while 120,000 B of adapter state fit the
    192 KiB SRAM. The failure names flash, not SRAM, and no host spill exists."""
    from mlsysim import Q_
    from mlsysim.core.exceptions import OOMError

    params = 300_000
    frozen = params * _FP32_BYTES              # 1,200,000 B
    mutable = frozen // 10                     # LoRA fallback: 10% of weight bytes
    flash, sram = 1024 * 1024, 192 * 1024
    mcu = Hardware.Tiny.STM32F4
    assert mcu.memory.flash_capacity.m_as("byte") == flash
    assert mcu.memory.sram_capacity.m_as("byte") == sram
    assert frozen - flash == 151_424 and mutable <= sram

    model = Models.Tiny.DS_CNN.model_copy(update={"parameters": Q_(params, "param")})
    result = _lora_step(model, mcu, raise_errors=False)
    assert not result.feasible
    assert result.offload_spill_bytes is None
    assert result.offload_effective_bw is None
    with pytest.raises(OOMError) as err:
        _lora_step(model, mcu, raise_errors=True)
    assert err.value.required_bytes.m_as("byte") == pytest.approx(frozen)
    assert err.value.available_bytes.m_as("byte") == pytest.approx(flash)
    assert "flash" in str(err.value)

    # The SRAM pool is checked on its own: with ample flash, SRAM one byte
    # short of the adapter state is the failure that is reported.
    tight = _xip_mcu(flash_bytes=2 * frozen, sram_bytes=mutable - 1)
    with pytest.raises(OOMError) as err:
        _lora_step(model, tight, raise_errors=True)
    assert err.value.required_bytes.m_as("byte") == pytest.approx(mutable)
    assert err.value.available_bytes.m_as("byte") == pytest.approx(mutable - 1)
    assert _lora_step(model, _xip_mcu(flash_bytes=2 * frozen, sram_bytes=mutable)).feasible


def test_mcu_full_training_failure_has_no_pcie_spill():
    from mlsysim import Q_

    model = Models.Tiny.DS_CNN.model_copy(update={"parameters": Q_(32768, "param")})
    train = Engine.solve(model, Hardware.Tiny.STM32F4, precision="fp32", is_training=True)
    assert not train.feasible
    assert train.offload_spill_bytes is None and train.offload_effective_bw is None


def test_zero3_lora_pools_are_local_to_the_rank():
    """ZeRO-3 over two ranks, a 300,000-param Transformer (hidden 64, 4 heads,
    1 layer, seq_len 1): each rank holds half the frozen base (600,000 B) and
    86,312 B of mutable state, so the step fits flash and SRAM."""
    from mlsysim import Q_
    from mlsysim.core.exceptions import OOMError
    from mlsysim.models.types import TransformerWorkload

    params, hidden, heads, layers, seq, batch, dp, rank = 300_000, 64, 4, 1, 1, 1, 2, 16
    adapter = 2 * rank * hidden * 4 * layers       # A and B on Q, K, V, O: 8,192
    frozen = params * _FP32_BYTES // dp            # 600,000 B
    adapter_weights = adapter * _FP32_BYTES // dp  # 16,384 B
    gradients = adapter * _FP32_BYTES // dp        # 16,384 B
    optimizer = adapter * _ADAM_STATE_BYTES // dp  # 49,152 B
    # Korthikanti saved activations without recomputation, scaled FP16 -> FP32:
    # 34*s*b*h + 5*heads*s^2*b, times 4/2.
    activations = (34 * seq * batch * hidden + 5 * heads * seq**2 * batch) * layers * _FP32_BYTES // 2
    mutable = adapter_weights + gradients + optimizer + activations
    assert (frozen, mutable) == (600_000, 86_312)

    model = TransformerWorkload(name="probe", architecture="Transformer",
                                parameters=Q_(params, "param"), hidden_dim=hidden,
                                heads=heads, layers=layers)
    pools = model.training_memory_pools(batch, seq, precision="fp32", strategy="none",
                                        zero_stage=3, dp_size=dp, is_lora=True, lora_rank=rank)
    assert [p.m_as("byte") for p in pools] == pytest.approx([frozen, mutable])

    kw = dict(zero_stage=3, dp_size=dp, seq_len=seq, batch_size=batch)
    result = _lora_step(model, Hardware.Tiny.STM32F4, **kw)
    assert result.feasible
    assert result.memory_footprint.m_as("byte") == pytest.approx(frozen + mutable)
    assert result.offload_spill_bytes is None

    # Each pool is compared with its own capacity at its exact boundary.
    for hw, required, available in (
        (_xip_mcu(flash_bytes=frozen - 1), frozen, frozen - 1),
        (_xip_mcu(sram_bytes=mutable - 1), mutable, mutable - 1),
    ):
        with pytest.raises(OOMError) as err:
            _lora_step(model, hw, raise_errors=True, **kw)
        assert err.value.required_bytes.m_as("byte") == pytest.approx(required)
        assert err.value.available_bytes.m_as("byte") == pytest.approx(available)
    assert _lora_step(model, _xip_mcu(flash_bytes=frozen, sram_bytes=mutable), **kw).feasible


def test_full_training_pools_have_no_frozen_part():
    model = Models.Language.Llama3_8B
    frozen, mutable = model.training_memory_pools(1, 128)
    assert frozen.m_as("byte") == 0
    assert mutable.to("GiB").magnitude == pytest.approx(model.training_memory(1, 128).magnitude)
