"""Models imported from a Hugging Face config keep their shape."""

import io
import json
import math
import ssl
import urllib.error
import warnings
from unittest.mock import patch
import pytest
from pydantic import ValidationError
from typer.testing import CliRunner
import mlsysim
from mlsysim import Hardware, Infrastructure, Models, Sensors, Systems
from mlsysim.cli.main import app
from mlsysim.cli.schemas import MlsysPlanSchema, _resolve_hardware
from mlsysim.core.optimization.exhaustive_backend import ExhaustiveBackend
from mlsysim.core.optimization.scipy_backend import ScipyBackend
from mlsysim.core.types import require_unit_family
from mlsysim.core.units import Q_, ureg
from mlsysim.engine import results as engine_results
from mlsysim.engine import solvers as engine_solvers
from mlsysim.fmt import (
    fmt_eur,
    fmt_inertia,
    fmt_memory,
    fmt_params,
    fmt_power_rate,
    fmt_pp,
    fmt_specific_heat,
    fmt_stiffness,
    fmt_tokens,
    fmt_torque,
    fmt_usd_range,
    fmt_volume,
)
from mlsysim.models.importer import import_hf_model
from mlsysim.models.types import SparseTransformerWorkload, TransformerWorkload
from mlsysim.physics import (
    calc_activation_memory,
    calc_binomial_tail,
    calc_bottleneck,
    calc_coolant_mass_flow,
    calc_fleet_tco,
    calc_float_spacing,
    calc_littles_law_occupancy,
    calc_poisson_tail,
    calc_queue_latency_mmc,
    calc_ring_attention_min_chunk,
    calc_sigmoid,
    calc_thermal_expansion,
)
from mlsysim.solvers import SamplingModel, StoppingBudgetModel


def _mock_urlopen_json(payload: dict):
    body = json.dumps(payload).encode("utf-8")

    class _Resp(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.close()

    return _Resp(body)


def test_hf_importer_gpt2_moe_head_dim_and_tls_safety():
    # 1. GPT-2 style 2-matrix GELU FFN + tied embeddings
    gpt2_cfg = {
        "model_type": "gpt2",
        "n_layer": 12,
        "n_embd": 768,
        "n_head": 12,
        "n_inner": 3072,
        "vocab_size": 50257,
        "n_positions": 1024,
        "activation_function": "gelu_new",
    }
    with patch("urllib.request.urlopen", return_value=_mock_urlopen_json(gpt2_cfg)):
        w_gpt2 = import_hf_model("openai-community/gpt2")
    assert isinstance(w_gpt2, TransformerWorkload)
    assert w_gpt2.vocab_size == 50257
    assert w_gpt2.context_length == 1024
    expected_gpt2 = 12 * (4 * 768**2 + 2 * 768 * 3072) + 50257 * 768
    assert math.isclose(w_gpt2.parameters.m_as("count"), expected_gpt2, rel_tol=1e-9)

    # 2. MoE config -> SparseTransformerWorkload
    mixtral_cfg = {
        "model_type": "mixtral",
        "num_hidden_layers": 32,
        "hidden_size": 4096,
        "num_attention_heads": 32,
        "num_key_value_heads": 8,
        "intermediate_size": 14336,
        "num_local_experts": 8,
        "num_experts_per_tok": 2,
        "vocab_size": 32000,
        "tie_word_embeddings": False,
        "hidden_act": "silu",
    }
    with patch("urllib.request.urlopen", return_value=_mock_urlopen_json(mixtral_cfg)):
        w_moe = import_hf_model("mistralai/Mixtral-8x7B-v0.1")
    assert isinstance(w_moe, SparseTransformerWorkload)
    assert w_moe.experts == 8
    assert w_moe.active_experts_per_token == 2
    assert w_moe.active_parameters.m_as("count") < w_moe.parameters.m_as("count")

    # 3. TLS certificate verification failure must raise ValueError, never disable SSL verification
    cert_err = urllib.error.URLError(ssl.SSLCertVerificationError(1, "CERTIFICATE_VERIFY_FAILED"))
    with patch("urllib.request.urlopen", side_effect=cert_err) as mocked:
        with pytest.raises(ValueError, match="TLS certificate verification failed"):
            import_hf_model("meta-llama/Llama-3-8B")
        assert mocked.call_count == 1
