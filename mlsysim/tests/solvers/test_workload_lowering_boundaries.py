import math

import pytest

from mlsysim import Engine, Hardware, Models, Q_
from mlsysim.models.types import Workload


@pytest.mark.parametrize("model", [
    Models.Tiny.AnomalyDetector, Models.Language.GPT2, Models.Language.Mixtral_8x7B,
    Models.Vision.ResNet50, Models.StateSpace.Mamba_130M,
    Models.GenerativeVision.StableDiffusion_v1_5, Models.Embodied.OpenVLA_7B,
])
def test_declared_zero_forward_work_survives_each_family_lowering(model):
    zero = model.model_copy(update={"inference_flops": Q_("0 flop")})
    graph = zero.lower()
    assert graph.total_ops == Q_("0 flop")
    assert graph.weight_bytes == model.size_in_bytes()
    assert Engine.solve(zero, Hardware.Cloud.H100).latency_compute == Q_("0 ms")


def test_reference_footprint_uses_physical_element_width_on_both_public_paths():
    model = Workload(name="fixed", architecture="lookup", parameters=Q_("100 param"), model_size=Q_("250 byte"))
    for precision in ("fp16", "FP16", "BF16", Q_("16 bit"), Q_("2 byte")):
        assert model.size_in_bytes(precision) == model.lower(precision).weight_bytes == model.model_size
    assert model.lower("int4").weight_bytes == Q_("50 byte")
    assert Engine.solve(model, Hardware.Cloud.H100, precision="FP16").memory_footprint == model.model_size


@pytest.mark.parametrize("precision", [
    Q_("-2 byte"), Q_("0 byte"), Q_("inf byte"), Q_("nan byte"), Q_("1 second"), Q_("2 count"), "unknown",
])
def test_invalid_storage_width_fails_for_lowering_cache_and_activation_traffic(precision):
    # Include a size-only model whose fixed footprint would otherwise bypass validation.
    for model in (Models.Recommendation.DLRM, Models.Language.Llama3_8B, Models.Vision.ResNet50,
                  Models.Language.DeepSeek_V3, Models.StateSpace.Mamba_130M):
        with pytest.raises(ValueError, match="precision"):
            model.size_in_bytes(precision)
        with pytest.raises(ValueError, match="precision"):
            model.lower(precision)
        with pytest.raises(ValueError, match="precision"):
            model.activation_traffic_bytes(precision)
    with pytest.raises(ValueError, match="precision"):
        Models.Language.DeepSeek_V3.get_kv_cache_size(4, 1, precision)
    with pytest.raises(ValueError, match="precision"):
        Models.StateSpace.Mamba_130M.get_state_cache_size(1, precision)


@pytest.mark.parametrize("magnitude", [-1, float("nan"), float("inf")])
@pytest.mark.parametrize("field,unit", [("parameters", "param"), ("model_size", "byte"), ("inference_flops", "flop")])
def test_workload_quantities_require_finite_nonnegative_facts(field, unit, magnitude):
    with pytest.raises(ValueError, match=field):
        Workload(name="invalid", architecture="generic", **{field: Q_(magnitude, unit)})


@pytest.mark.parametrize("work,expected_intensity", [(0, 0), (5, math.inf)])
def test_explicit_no_weight_workloads_have_defined_demand(work, expected_intensity):
    for spec in ({"parameters": Q_("0 param")}, {"model_size": Q_("0 byte")}):
        model = Workload(name="no weights", architecture="generic", inference_flops=Q_(work, "flop"), **spec)
        graph = model.lower()
        assert graph.arithmetic_intensity.m_as("flop/byte") == expected_intensity
        profile = Engine.solve(model, Hardware.Cloud.H100)
        assert profile.feasible and profile.memory_footprint == Q_("0 byte")
        assert (profile.latency_compute * profile.peak_flops_actual).m_as("flop") == pytest.approx(work)


@pytest.mark.parametrize("model", [Models.Language.Llama3_8B, Models.Language.DeepSeek_V3])
def test_numeric_cache_element_width_matches_equivalent_data_quantity(model):
    for width in (2, 0.5):
        assert model.get_kv_cache_size(8, 3, width) == model.get_kv_cache_size(8, 3, Q_(width, "byte"))
    with pytest.raises(ValueError):
        model.get_kv_cache_size(8, 3, -1)
