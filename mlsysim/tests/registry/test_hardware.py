import pytest
from pydantic import ValidationError
from mlsysim.hardware import Hardware, HardwareNode
from mlsysim.core.units import Q_, ureg

def test_hardware_registry():
    a100 = Hardware.Cloud.A100
    assert a100.name == "NVIDIA A100"
    assert a100.release_year == 2020
    assert a100.compute.peak_flops.magnitude == 312.0  # Dense FP16 Tensor Core

    # Check ridge point calculation
    ridge = a100.ridge_point()
    assert "flop/B" in str(ridge.units) or "flop / byte" in str(ridge.units)
    assert 100 < ridge.magnitude < 200  # ~153 flop/byte (312 TFLOPS / 2.039 TB/s)

@pytest.mark.parametrize("precision", ["fp8", "int4", "unlisted"])
def test_ridge_point_missing_rate_falls_back_to_peak(precision):
    hw = Hardware.Cloud.A100
    with pytest.warns(UserWarning, match="using the headline peak_flops"):
        ridge = hw.ridge_point(precision)
    assert ridge == (hw.compute.peak_flops / hw.memory.bandwidth).to("flop/byte")


def test_ridge_point_alias_prefers_requested_rate():
    hw = Hardware.Cloud.H100
    rates = {"FP16": Q_(80, "TFLOPs/s"), "BF16": Q_(60, "TFLOPs/s")}
    hw = hw.model_copy(update={"compute": hw.compute.model_copy(update={"precision_flops": rates})})
    assert hw.ridge_point("Float16") == (rates["FP16"] / hw.memory.bandwidth).to("flop/byte")
    assert hw.ridge_point("BFloat16") == (rates["BF16"] / hw.memory.bandwidth).to("flop/byte")


def test_hardware_validation():
    # Should raise error on invalid quantity string
    with pytest.raises(ValidationError):
        HardwareNode(
            name="Broken",
            release_year=2025,
            compute={"peak_flops": "not a number"},
            memory={"capacity": "10 GiB", "bandwidth": "100 GB/s"}
        )

def test_json_serialization():
    a100 = Hardware.Cloud.A100
    json_data = a100.model_dump_json()
    assert "NVIDIA A100" in json_data
    assert "312" in json_data  # FP16 Tensor Core peak


def test_tpuv4_is_not_alias_to_tpuv5p():
    assert Hardware.Cloud.TPUv4.name == "Google TPU v4"
    assert Hardware.Cloud.TPUv4 is not Hardware.Cloud.TPUv5p
    assert Hardware.Cloud.TPUv4.compute.peak_flops == (275 * ureg.TFLOPs / ureg.second)


def test_tpuv5p_vmem_capacity():
    assert Hardware.Cloud.TPUv5p.memory.sram_capacity == (128 * ureg.MiB)


def test_nvlink_on_cloud_gpus():
    """NVLink bandwidth lives on HardwareNode, not loose constants."""
    from mlsysim.core.units import GB, second

    assert Hardware.Cloud.V100.nvlink.name == "NVLink 2.0"
    assert Hardware.Cloud.V100.nvlink.bandwidth.m_as(GB / second) == 300.0
    assert Hardware.Cloud.A100.nvlink.bandwidth.m_as(GB / second) == 600.0
    assert Hardware.Cloud.H100.nvlink.bandwidth.m_as(GB / second) == 900.0
    assert Hardware.Cloud.B200.nvlink.bandwidth.m_as(GB / second) == 1800.0


def test_lab_track_hardware_profiles():
    """Canonical lab tracks have MLSysIM-owned hardware profiles."""
    oura = Hardware.Tiny.OuraRing
    robotaxi = Hardware.Edge.RoboTaxi

    assert oura.name == "Oura Ring 4 (wearable reference profile)"
    assert oura.memory.sram_capacity.to("KiB").magnitude == pytest.approx(512)
    assert oura.memory.flash_capacity.to("MiB").magnitude == pytest.approx(2)
    assert oura.battery_capacity.to("Wh").magnitude == pytest.approx(0.06)
    assert oura.metadata.provenance.kind.value == "estimate"

    assert robotaxi.name == "RoboTaxi Reference Compute (NVIDIA DRIVE AGX Orin class)"
    assert robotaxi.compute.precision_flops["int8"].to("TOPS").magnitude == pytest.approx(254)
    assert robotaxi.memory.capacity.to("GiB").magnitude == pytest.approx(32)
    assert robotaxi.tdp.to("W").magnitude == pytest.approx(60)
    assert robotaxi.metadata.provenance.kind.value == "estimate"


def test_h100_die_area_is_registry_backed():
    assert Hardware.Cloud.H100.die_area is not None
    assert Hardware.Cloud.H100.die_area.m_as("mm^2") == pytest.approx(814.0)


def test_h100_unit_cost_range_is_registry_backed():
    assert Hardware.Cloud.H100.unit_cost is not None
    assert Hardware.Cloud.H100.unit_cost_max is not None
    assert Hardware.Cloud.H100.unit_cost.m_as("USD") == pytest.approx(25_000)
    assert Hardware.Cloud.H100.unit_cost_max.m_as("USD") == pytest.approx(30_000)


def test_memory_tech_bandwidth_tiers():
    """Memory-interface bandwidth tiers live in Hardware.Tech.Memory."""
    from mlsysim.core.units import GB, second

    # One 64-bit channel moves 8 bytes per transfer at 3,200 million transfers a second.
    assert Hardware.Tech.Memory.DDR4_3200.bandwidth.m_as(GB / second) == pytest.approx(3200e6 * 8 / 1e9)
    assert Hardware.Tech.Memory.HBM2.bandwidth.m_as(GB / second) == pytest.approx(900)
    assert Hardware.Tech.Memory.HBM3.bandwidth.m_as(GB / second) == pytest.approx(1600)
    assert Hardware.Tech.Memory.GDDR6X.bandwidth.m_as(GB / second) == pytest.approx(760)


def test_interconnect_direction_convention():
    """2026-06-10 audit (findings_provenance.md M1/M2): NVLink datasheet
    figures are bidirectional totals; PCIe figures are per-direction. The
    schema must declare the convention and the per-direction accessor must
    halve only the bidirectional entries."""
    from mlsysim.hardware.registry import Hardware
    from mlsysim.core.units import ureg

    h100 = Hardware.Cloud.H100
    assert h100.nvlink.direction == "bidirectional_total"
    assert h100.nvlink.bandwidth.m_as("GB/s") == 900.0
    assert h100.nvlink.bandwidth_per_direction.m_as("GB/s") == 450.0
    # PCIe stays per-direction: accessor is the identity
    assert h100.interconnect.direction == "per_direction"
    assert h100.interconnect.bandwidth_per_direction == h100.interconnect.bandwidth
    # All NVLink-family entries are tagged
    for dev in ("V100", "A100", "H200", "B200", "TPUv5p"):
        nv = getattr(Hardware.Cloud, dev).nvlink
        assert nv.direction == "bidirectional_total", dev
    # TPU v3/v4 ICI come from Jouppi et al. 2023 Table 4, stored one way
    for dev in ("TPUv3", "TPUv4"):
        assert getattr(Hardware.Cloud, dev).nvlink.direction == "per_direction", dev


def _all_hardware_nodes():
    """Every HardwareNode across the accelerator categories (Tech holds
    tech-classes, not nodes, so it is excluded)."""
    nodes = []
    for cat in ("Cloud", "Edge", "Mobile", "Tiny", "Workstation"):
        reg = getattr(Hardware, cat, None)
        if reg is None:
            continue
        for attr in dir(reg):
            if attr.startswith("_"):
                continue
            obj = getattr(reg, attr)
            if isinstance(obj, HardwareNode):
                nodes.append(obj)
    return nodes


def test_precision_keys_use_canonical_vocabulary():
    """Guard against the 'canonical precision aliased away' trap (F1, 2026-06).

    Engine.solve maps a user precision through resolve_precision() to a
    PRECISION_MAP key, looks that key up in compute.precision_flops, and falls
    through to peak_flops (the FP16 dense rate) when the key is absent. That
    fall-through is correct ONLY for fp16/bf16 (peak == FP16 dense); for any
    other precision it silently substitutes the FP16 rate.

    H100/H200 once stored FP32 under 'fp32_cuda' (not 'fp32'), so
    Engine.solve(..., precision='fp32') used 989 TFLOP/s instead of the stored
    67 — a ~15x overestimate, reachable by no precision string. This fails if a
    chip stores an off-vocabulary alias of a canonical precision (e.g.
    'fp32_cuda') without also exposing the canonical key. Genuinely-extra labels
    that are NOT a PRECISION_MAP precision (fp16_sparse, fp4, fp4_sparse) are
    unreachable-but-harmless and intentionally not flagged."""
    from mlsysim.core.units import PRECISION_MAP
    safe_fallthrough = {"fp16", "bf16"}  # correctly fall through to FP16 peak
    offenders = []
    for node in _all_hardware_nodes():
        pf = getattr(node.compute, "precision_flops", None) or {}
        keys = set(pf)
        for p in PRECISION_MAP:
            if p in safe_fallthrough:
                continue
            aliases = sorted(k for k in keys if k != p and k.startswith(p))
            if aliases and p not in keys:
                offenders.append(f"{node.name}: stores {aliases} but no reachable '{p}' key")
    assert not offenders, (
        "Off-vocabulary precision aliases shadow a canonical PRECISION_MAP key, "
        "so Engine.solve silently falls through to the FP16 peak:\n  "
        + "\n  ".join(offenders)
    )


def test_h100_h200_fp32_resolves_to_cuda_core_rate_not_fp16_peak():
    """Regression for F1: precision='fp32' on H100/H200 must reach the stored
    non-tensor FP32 rate (67 TFLOP/s), not fall through to peak_flops (989)."""
    from mlsysim.core.units import resolve_precision
    key, _ = resolve_precision("fp32")
    for dev in ("H100", "H200"):
        node = getattr(Hardware.Cloud, dev)
        pf = node.compute.precision_flops
        assert key in pf, f"{dev}: '{key}' is not a precision_flops key"
        assert pf[key].m_as("TFLOP/s") == pytest.approx(67.0), dev
        assert pf[key].m_as("TFLOP/s") != node.compute.peak_flops.m_as("TFLOP/s"), dev


def test_t4_fp32_and_int4_resolve_to_datasheet_rates_not_fp16_peak():
    """The T4 stored only int8, so precision='fp32' fell through to peak_flops
    (65 TFLOP/s, the FP16 tensor-core rate): FP32 modelled 8x too fast on the
    GPU students get on Colab and Kaggle. The datasheet gives FP32 8.1 TFLOPS
    and INT4 260 TOPS."""
    from mlsysim.core.units import resolve_precision
    t4 = Hardware.Cloud.T4
    pf = t4.compute.precision_flops
    fp32, _ = resolve_precision("fp32")
    int4, _ = resolve_precision("int4")
    assert pf[fp32].m_as("TFLOP/s") == pytest.approx(8.1)
    assert pf[int4].m_as("TOPS") == pytest.approx(260)
    assert pf["int8"].m_as("TOPS") == pytest.approx(130)
    assert t4.compute.peak_flops.m_as("TFLOP/s") == pytest.approx(65.0)


def test_t4_fp32_roofline_uses_cuda_core_rate():
    """A compute-bound FP32 workload on the T4 must be limited by 8.1 TFLOP/s,
    not by the 65 TFLOP/s FP16 peak, and the solve must not warn about a
    missing precision."""
    import warnings
    from mlsysim.engine.engine import Engine
    from mlsysim.models.registry import Models
    t4 = Hardware.Cloud.T4
    model = Models.Vision.ResNet50
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        fp32 = Engine.solve(model, t4, batch_size=256, precision="fp32")
    assert not [w for w in caught if "precision_flops" in str(w.message)]
    fp16 = Engine.solve(model, t4, batch_size=256, precision="fp16")
    ratio = fp32.latency.m_as("ms") / fp16.latency.m_as("ms")
    assert ratio > 2.0, ratio


def test_orin_fp16_roofline_is_not_aggregate_sparse_int8():
    """Jetson AGX Orin peak_flops is dense FP16 (43 TFLOP/s); int8 is dense aggregate (137.5 TOPS)
    and int8_sparse retains the 2:4 structured-sparse GPU+DLA rating (275 TOPS)."""
    orin = Hardware.Edge.JetsonAGXOrin
    fp16 = orin.compute.precision_flops["fp16"]
    assert orin.compute.peak_flops.to("TFLOPs/s").magnitude == pytest.approx(43)
    assert fp16.to("TFLOPs/s").magnitude == pytest.approx(43)
    assert orin.compute.precision_flops["int8"].to("TOPS").magnitude == pytest.approx(137.5)
    assert orin.compute.precision_flops["int8_sparse"].to("TOPS").magnitude == pytest.approx(275)
    ridge = (fp16 / orin.memory.bandwidth).to("flop/byte")
    assert ridge.magnitude == pytest.approx(210.7843137254902)
    assert orin.ridge_point().to("flop/byte").magnitude == pytest.approx(ridge.magnitude)


def test_esp32_s3_sram_matches_datasheet_512kib():
    """ESP32-S3 has 512 KiB internal SRAM (520 KiB was the 2016 ESP32)."""
    esp = Hardware.Tiny.ESP32_S3
    assert esp.memory.sram_capacity.to("KiB").magnitude == pytest.approx(512)


def test_tpu_v3_matches_jouppi_2020_table3():
    """TPU v3 is the per-chip figure from Jouppi et al. (2020), CACM 63(7),
    Table 3: 123 TFLOP/s (16b), 450 W TDP, 32 GiB HBM at 900 GB/s. The old
    105 TFLOP/s was a quarter of the 4-chip Cloud TPU v3 board rating."""
    v3 = Hardware.Cloud.TPUv3
    assert v3.compute.peak_flops.m_as("TFLOPs/s") == pytest.approx(123.0)
    assert v3.compute.precision_flops["bf16"].m_as("TFLOPs/s") == pytest.approx(123.0)
    assert v3.tdp.m_as("W") == pytest.approx(450)
    assert v3.memory.bandwidth.m_as("GB/s") == pytest.approx(900)
    assert v3.memory.capacity.m_as("GiB") == pytest.approx(32)
    assert v3.ridge_point().m_as("flop/byte") == pytest.approx(136.67, rel=1e-3)
    assert v3.metadata.provenance.url == "https://doi.org/10.1145/3360307"


def test_tpu_v3_ici_and_year():
    """TPU v3 ICI is "4 links @ 70 GB/s" one way (Jouppi et al. 2023, ISCA,
    Table 4), the same table and convention as TPU v4. Jouppi et al. 2020
    Table 3 gives 4 x 656 Gbit/s = 328 GB/s, the raw line rate. TPU v3 was
    announced and deployed in 2018."""
    v3 = Hardware.Cloud.TPUv3
    assert v3.release_year == 2018
    assert v3.nvlink.name == "ICI"
    assert v3.nvlink.direction == "per_direction"
    assert v3.nvlink.bandwidth_per_direction.m_as("GB/s") == pytest.approx(280.0)
    assert v3.nvlink.bandwidth_per_direction < Hardware.Cloud.TPUv4.nvlink.bandwidth_per_direction


def test_tpu_v2_matches_jouppi_2020_table3():
    """TPU v2 is the per-chip figure from Jouppi et al. (2020), CACM 63(7),
    Table 3: 46 TFLOP/s (bf16), 280 W TDP, 16 GiB HBM at 700 GB/s. The old
    45 TFLOP/s was the Hot Chips pod figure (11.5 PFLOP/s) divided by 256."""
    v2 = Hardware.Cloud.TPUv2
    assert v2.compute.peak_flops.m_as("TFLOPs/s") == pytest.approx(46.0)
    assert v2.compute.precision_flops["bf16"].m_as("TFLOPs/s") == pytest.approx(46.0)
    assert v2.tdp.m_as("W") == pytest.approx(280)
    assert v2.memory.bandwidth.m_as("GB/s") == pytest.approx(700)
    assert v2.memory.capacity.m_as("GiB") == pytest.approx(16)
    # Table 3 ICI "4 x 496" Gbits/s per chip, per direction (added 2026-12-18).
    assert v2.nvlink.direction == "per_direction"
    assert v2.nvlink.bandwidth_per_direction.m_as("Gbit/s") == pytest.approx(4 * 496)
    assert v2.ridge_point().m_as("flop/byte") == pytest.approx(65.71, rel=1e-3)
    assert v2.metadata.provenance.url == "https://doi.org/10.1145/3360307"
    assert v2.release_year == 2017
    assert Hardware.Cloud.TPUv1.release_year == 2015
    assert Hardware.Cloud.TPUv1.release_year < v2.release_year
    assert v2.compute.peak_flops < Hardware.Cloud.TPUv3.compute.peak_flops


# substituted_rate (2026-12-20): a declared substitution silences only its own
# fallback warning, and only when the fallback is exactly the declared rate.
def test_substituted_rate_silences_only_the_declared_fallback():
    import warnings

    hw = Hardware.Cloud.H100
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        with hw.substituted_rate("int4", uses="fp16") as rate:
            assert hw.peak_for_precision("int4") == rate == hw.peak_for_precision("fp16", strict=True)
    with hw.substituted_rate("int4", uses="fp16"):
        with pytest.warns(UserWarning, match="Precision 'unlisted'"):
            hw.peak_for_precision("unlisted")  # a different substitution still warns


@pytest.mark.parametrize(
    "precision, uses, why",
    [("fp16", "fp16", "registers its own"), ("int4", "fp4", "registers no"), (None, "fp16", "registers its own")],
)
def test_substituted_rate_rejects_a_wrong_declaration(precision, uses, why):
    with pytest.raises(ValueError, match=why):
        with Hardware.Cloud.H100.substituted_rate(precision, uses=uses):
            pass


def test_substituted_rate_rejects_a_rate_other_than_the_fallback():
    # The A100 falls back to its FP16 headline for INT4, not to its INT8 rate.
    hw = Hardware.Cloud.A100
    assert hw.peak_for_precision("int8", strict=True) is not None
    with pytest.raises(ValueError, match="not the declared int8 rate"):
        with hw.substituted_rate("int4", uses="int8"):
            pass


def test_substituted_rate_none_declares_nothing():
    with Hardware.Cloud.H100.substituted_rate("int4", uses=None) as rate:
        assert rate is None


def test_facts_added_for_the_book():
    from mlsysim import Literature, Systems
    from mlsysim.physics import calc_interface_bandwidth

    memory = Hardware.Tech.Memory

    def stack(tier):
        return calc_interface_bandwidth(tier.interface_width, tier.pin_data_rate).m_as("GB/s")

    assert stack(memory.HBM1_Stack) == pytest.approx(128)
    assert stack(memory.HBM3E_Stack) == pytest.approx(1177.6)
    assert memory.HBM4_Stack.interface_width == 2 * memory.HBM3E_Stack.interface_width
    assert Hardware.Cloud.A100_PCIe.tdp.m_as("W") == 300
    assert Hardware.Cloud.TPUv4.compute.core_count == Hardware.Cloud.B200.compute_die_count == 2
    assert Systems.Nodes.DGX_H100.rack_units == 8
    assert float(Literature.Benchmarks.ResNet50ImageNetTop1) == 0.7613
