"""Every device declares the numeric format of its headline peak rate.

Added 2026-12-17 (SSOT audit decision D2). Without the declaration, consumers
guessed: Jetson Orin NX's sparse INT8 TOPS and MI300X's sparse FP16 were taught
as dense rates, and phone NPU INT8 TOPS answered FP16 requests silently.
"""
import pytest

from pydantic import ValidationError

from mlsysim import Hardware
from mlsysim.hardware.types import COMPUTE_FORMATS as FORMATS
from mlsysim.hardware.types import ComputeCore, HardwareNode, normalize_compute_key


def _devices():
    out = []
    for group in ("Cloud", "Edge", "Mobile", "Tiny", "Workstation"):
        reg = getattr(Hardware, group)
        for name in dir(reg):
            node = getattr(reg, name)
            if isinstance(node, HardwareNode):
                out.append((f"{group}.{name}", node))
    return out


DEVICES = _devices()


def test_registry_has_devices():
    assert len(DEVICES) >= 50


@pytest.mark.parametrize("path,node", DEVICES, ids=[p for p, _ in DEVICES])
def test_peak_precision_is_declared_and_consistent(path, node):
    declared = node.compute.peak_precision
    assert declared, f"{path} must declare compute.peak_precision"
    base = declared.removesuffix("_sparse")
    assert base in FORMATS, f"{path}: unknown format {declared!r}"
    # When the device also lists the headline format, the two rates must agree.
    rates = {k.lower(): v for k, v in node.compute.precision_flops.items()}
    for key in (declared, f"{base}_dense" if not declared.endswith("_sparse") else declared):
        if key in rates:
            assert rates[key].to(node.compute.peak_flops.units).magnitude == pytest.approx(
                node.compute.peak_flops.magnitude, rel=1e-6
            ), f"{path}: precision_flops[{key!r}] disagrees with peak_flops"


def test_headline_format_answers_its_own_request_without_warning(recwarn):
    # A17 Pro's 35 TOPS is INT8: asking for INT8 returns it silently,
    # asking for FP16 returns it with a warning (different format).
    phone = Hardware.Mobile.iPhone15Pro
    assert phone.peak_for_precision("int8") == phone.compute.peak_flops
    assert not recwarn.list
    with pytest.warns(UserWarning):
        phone.peak_for_precision("fp16")


def test_sparse_only_headline_is_labeled():
    assert Hardware.Cloud.Cerebras_CS3.compute.peak_precision == "fp16_sparse"


@pytest.mark.parametrize("path,node", DEVICES, ids=[p for p, _ in DEVICES])
def test_headline_and_its_dense_alias_answer_without_warning(path, node, recwarn):
    # Every device answers a request for its own headline format, and the
    # "<fmt>_dense" spelling of a dense headline, with the headline rate and no
    # fallback warning (WP1 audit 2026-12-17: fp16_dense warned on 20 devices).
    declared = node.compute.peak_precision
    rate = node.peak_for_precision(declared)
    assert rate.to(node.compute.peak_flops.units).magnitude == pytest.approx(node.compute.peak_flops.magnitude)
    if not declared.endswith("_sparse"):
        assert node.peak_for_precision(f"{declared}_dense") == rate
    assert not [w for w in recwarn.list if "not found" in str(w.message)]


@pytest.mark.parametrize(
    "device,precision,expected_tflops",
    [
        # Independently sourced rates (vendor datasheets, checked 2026-12-17).
        ("Cloud.MI300X", "fp16", 1307.0),       # AMD: 1,307.4 dense
        ("Cloud.MI300X", "bf16_sparse", 2615.0),  # AMD: 2,614.9 with sparsity
        ("Cloud.MI300X", "fp8", 2615.0),        # AMD: 2,614.9 dense
        ("Cloud.Trainium2", "bf16", 667.0),     # AWS Neuron chip table
        ("Cloud.Trainium2", "fp8", 1299.0),
        ("Cloud.Trainium2", "fp8_sparse", 2563.0),
        ("Cloud.DMatrix_Corsair", "mxint8", 2400.0),  # d-Matrix white paper p. 7
        ("Cloud.Gaudi3", "bf16", 1678.0),       # Intel white paper p. 11
        ("Cloud.Gaudi3", "fp8", 1678.0),
    ],
)
def test_sourced_rates(device, precision, expected_tflops, recwarn):
    group, name = device.split(".")
    node = getattr(getattr(Hardware, group), name)
    assert node.peak_for_precision(precision).m_as("TFLOPs/s") == pytest.approx(expected_tflops)
    assert not [w for w in recwarn.list if "not found" in str(w.message)]


def test_fallback_warning_names_the_returned_format():
    with pytest.warns(UserWarning, match="int8 rate"):
        Hardware.Mobile.iPhone15Pro.peak_for_precision("fp16")


def test_corsair_headline_is_mxint8_not_fp8():
    assert Hardware.Cloud.DMatrix_Corsair.compute.peak_precision == "mxint8"


# --- Resolver order and strict semantics (2026-12-17, Codex WP3 audit B01/B02) ---

def _node(rates, headline="fp16", supported=None):
    """A device whose 16-bit formats run at different rates, so a proxy would be visible."""
    return HardwareNode(
        name="Unequal16",
        release_year=2025,
        compute={"peak_flops": rates[headline], "peak_precision": headline,
                 "precision_flops": rates, "supported_precisions": supported},
        memory={"capacity": "16 GiB", "bandwidth": "1 TB/s"},
    )


def test_dense_alias_finds_its_own_format_before_the_other_16_bit_rate():
    node = _node({"fp16": "10 TFLOPs/s", "bf16": "5 TFLOPs/s"})
    for strict in (False, True):
        assert node.peak_for_precision("bf16_dense", strict=strict).m_as("TFLOPs/s") == 5
        assert node.peak_for_precision("fp16_dense", strict=strict).m_as("TFLOPs/s") == 10


def test_strict_never_proxies_falls_back_or_raises():
    node = _node({"fp16": "10 TFLOPs/s"}, supported=["fp16"])
    assert node.peak_for_precision("bf16", strict=True) is None      # no 16-bit proxy
    assert node.peak_for_precision("int8", strict=True) is None      # unsupported: None, not ValueError
    assert Hardware.Cloud.B200.peak_for_precision("int4", strict=True) is None
    assert Hardware.Cloud.TPUv1.peak_for_precision("fp16", strict=True) is None


def test_non_strict_16_bit_proxy_warns_on_request():
    node = _node({"fp16": "10 TFLOPs/s"})
    with pytest.warns(UserWarning, match="fp16 rate as a proxy"):
        assert node.peak_for_precision("bf16", warn_on_fallback=True).m_as("TFLOPs/s") == 10


def test_unsupported_format_still_raises_without_strict():
    with pytest.raises(ValueError):
        Hardware.Cloud.TPUv1.peak_for_precision("fp16")


def test_peak_precision_rejects_unknown_format():
    _node({"fp16": "10 TFLOPs/s"})  # a known format builds
    with pytest.raises(ValidationError):
        HardwareNode(name="Typo", release_year=2025,
                     compute={"peak_flops": "1 TFLOPs/s", "peak_precision": "not-a-format"},
                     memory={"capacity": "1 GiB", "bandwidth": "1 GB/s"})


def test_apple_formats_are_marked_as_assumptions():
    assert Hardware.Mobile.iPhone15Pro.compute.peak_precision_assumed
    assert Hardware.Mobile.AppleM2.compute.peak_precision_assumed
    assert not Hardware.Cloud.H100.compute.peak_precision_assumed


# --- One key set for validator, resolver and tests (2026-12-18, Codex final audit finding 9) ---

@pytest.mark.parametrize("path,node", DEVICES, ids=[p for p, _ in DEVICES])
def test_strict_resolver_finds_every_rate_the_validator_accepted(path, node, recwarn):
    # Every registered key, in any accepted spelling, and the headline format
    # answer a strict request with their own rate.
    compute = node.compute
    expected = {normalize_compute_key(k): v for k, v in compute.precision_flops.items()}
    expected.setdefault(compute.peak_precision, compute.peak_flops)
    for key, rate in expected.items():
        spellings = {key, key.upper()} | ({f"{key}_dense"} if not key.endswith("_sparse") else set())
        for spelling in spellings:
            assert node.peak_for_precision(spelling, strict=True) == rate, (path, spelling)
    assert not [w for w in recwarn.list if "not found" in str(w.message)]


def _core(**kw):
    return ComputeCore(**{"peak_flops": "10 TFLOPs/s", "peak_precision": "fp16", **kw})


def test_dense_headline_is_stored_canonically_and_found_by_strict_lookup():
    node = HardwareNode(name="DenseHeadline", release_year=2025,
                        compute=_core(peak_precision="fp16_dense"),
                        memory={"capacity": "16 GiB", "bandwidth": "1 TB/s"})
    assert node.compute.peak_precision == "fp16"
    assert node.peak_for_precision("fp16", strict=True).m_as("TFLOPs/s") == 10
    assert node.peak_for_precision("fp16_dense", strict=True).m_as("TFLOPs/s") == 10


@pytest.mark.parametrize("rates", [{"fp16": "5 TFLOPs/s"}, {"fp16_dense": "5 TFLOPs/s"}, {"FP16": "5 TFLOPs/s"}])
def test_headline_conflicting_with_its_own_format_entry_is_rejected(rates):
    with pytest.raises(ValidationError, match="declared as the fp16 rate"):
        _core(precision_flops=rates)
    _core(precision_flops={k: "10 TFLOPs/s" for k in rates})  # agreeing rates build


@pytest.mark.parametrize("rates", [
    {"fp16": "10 TFLOPs/s", "fp16_dense": "10 TFLOPs/s"},
    {"bf16": "10 TFLOPs/s", "BF16": "5 TFLOPs/s"},
])
def test_one_format_named_twice_is_rejected(rates):
    with pytest.raises(ValidationError, match="twice"):
        _core(precision_flops=rates)


def test_unknown_rate_key_is_rejected():
    with pytest.raises(ValidationError, match="not a known compute format"):
        _core(precision_flops={"fp16_sparze": "20 TFLOPs/s"})


def test_declared_rates_must_be_supported_formats():
    _core(precision_flops={"fp16_sparse": "20 TFLOPs/s"}, supported_precisions=["fp16"])
    with pytest.raises(ValidationError, match="outside supported_precisions"):
        _core(supported_precisions=["int8"])
    with pytest.raises(ValidationError, match="outside supported_precisions"):
        _core(precision_flops={"int8": "20 TOPS"}, supported_precisions=["fp16"])
    with pytest.raises(ValidationError, match="supported_precisions"):
        _core(supported_precisions=["fp16", "fp61"])


# Codex re-audit 2026-12-18, N9-N11.
def test_supported_sparse_rate_is_found_by_strict_lookup():
    core = _core(peak_precision="fp16_sparse", precision_flops={}, supported_precisions=["fp16"])
    node = Hardware.Cloud.Cerebras_CS3.model_copy(update={"compute": core})
    assert node.peak_for_precision("fp16_sparse", strict=True) == core.peak_flops


@pytest.mark.parametrize("name", ["fp16_sparse_dense", "fp16_dense_sparse", "fp16_sparse_sparse"])
def test_compound_suffix_is_not_a_format(name):
    from mlsysim.hardware.types import canonical_compute_key
    with pytest.raises(ValueError, match="not a known compute format"):
        canonical_compute_key(name)
    assert Hardware.Cloud.Cerebras_CS3.peak_for_precision(name, strict=True) is None


def test_alias_takes_a_suffix():
    assert normalize_compute_key("float16_dense") == "fp16"
    assert normalize_compute_key("bfloat16_sparse") == "bf16_sparse"


@pytest.mark.parametrize("rate", ["0 TFLOPs/s", "-5 TFLOPs/s", "inf TFLOPs/s", "nan TFLOPs/s"])
def test_compute_rates_must_be_finite_and_positive(rate):
    with pytest.raises(ValidationError, match="finite positive"):
        _core(peak_flops=rate)
    with pytest.raises(ValidationError, match="finite positive"):
        _core(precision_flops={"int8": rate.replace("TFLOPs/s", "TOPS")})
