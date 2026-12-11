"""Cross-check the offline Hugging Face importer against DeepSeek's published configuration."""

import hashlib
import json
from importlib.resources import files

import pytest
from typer.testing import CliRunner

from mlsysim import Models, Q_
from mlsysim.cli.main import app
from mlsysim.models import import_hf_model, importer
from mlsysim.models.types import SparseTransformerWorkload
from mlsysim.physics.agents import calc_kv_cache_bytes_per_token
from mlsysim.solvers import KvAdmissionModel, PrecisionDividendModel


@pytest.fixture
def published_config():
    # https://huggingface.co/deepseek-ai/DeepSeek-V3/raw/e815299b0bcbac849fa540c768ef21845365c9eb/config.json
    snapshot = files("mlsysim.models").joinpath("deepseek_v3_config.json").read_bytes()
    assert hashlib.sha256(snapshot).hexdigest() == "cbf0b95dc614de208a109bb5fd4e7eed11385e9c68411d2c17db5319443035d9"
    return json.loads(snapshot)


def test_published_mla_config_preserves_serving_geometry(monkeypatch, published_config):
    published_config["_name_or_path"] = "mirror/decoder"
    monkeypatch.setattr(importer, "fetch_hf_config", lambda _: published_config)
    model = import_hf_model("mirror/decoder", name="Offline decoder")
    assert isinstance(model, SparseTransformerWorkload)
    assert model.name == "Offline decoder"
    assert model.context_length == published_config["max_position_embeddings"]
    assert model.vocab_size == published_config["vocab_size"]
    assert (model.parameters, model.active_parameters) == (
        Models.Language.DeepSeek_V3.parameters, Models.Language.DeepSeek_V3.active_parameters,
    )
    assert model.lower().total_ops == 2 * model.active_parameters.m_as("param") * Q_("1 flop")

    # Every token keeps a single latent KV vector and a single rotary key per layer.
    layers = published_config["num_hidden_layers"]
    width = Q_("2 byte")
    per_token = layers * (published_config["kv_lora_rank"] + published_config["qk_rope_head_dim"]) * width
    context, batch = 256, 3
    assert model.get_kv_cache_size(context, batch, width) == context * batch * per_token
    assert calc_kv_cache_bytes_per_token(model) == per_token
    admission = KvAdmissionModel().solve(model, 32, Q_("80 GB"), width, Q_("4 GB"), context, width)
    assert admission.kv_per_token == per_token
    assert admission.kv_per_request.m_as("byte") == pytest.approx(context * per_token.m_as("byte"))
    with pytest.raises(ValueError, match="expanded KV"):
        PrecisionDividendModel().solve(model, 32, Q_("80 GB"), context, model.heads, *(width,) * 4)

    # Expanded QK and probability-times-V use different per-head widths.
    qk = published_config["qk_nope_head_dim"] + published_config["qk_rope_head_dim"]
    value = published_config["v_head_dim"]
    assert (model.qk_head_dim, model.head_width) == (qk, value)
    work = 2 * layers * published_config["num_attention_heads"] * context * batch * (qk + value)
    assert model.attention_matmul_flops(1, context, batch).m_as("flop") == work

    result = CliRunner().invoke(app, [
        "serve", "hf://mirror/decoder", "GB200_NVL72", "--seq-len", str(context),
        "--batch-size", str(batch), "-o", "json",
    ])
    assert result.exit_code == 0, result.stdout
    assert json.loads(result.stdout)["kv_cache_gb"] == pytest.approx((context * batch * per_token).m_as("GB"))


def test_cache_only_audit_config_names_missing_parameter_fields(monkeypatch, published_config):
    audit_keys = (
        "num_hidden_layers", "hidden_size", "num_attention_heads", "n_routed_experts",
        "num_experts_per_tok", "kv_lora_rank", "qk_rope_head_dim",
    )
    incomplete = {key: published_config[key] for key in audit_keys}
    monkeypatch.setattr(importer, "fetch_hf_config", lambda _: incomplete)
    with pytest.raises(ValueError, match="missing fields") as error:
        import_hf_model("deepseek-ai/DeepSeek-V3")
    for field in ("qk_nope_head_dim", "v_head_dim", "n_shared_experts", "moe_intermediate_size"):
        assert field in str(error.value)


@pytest.mark.parametrize(("field", "replacement"), [
    ("first_k_dense_replace", 4), ("n_shared_experts", 2), ("moe_intermediate_size", 4096),
    ("vocab_size", 32000), ("tie_word_embeddings", True), ("q_lora_rank", None),
    ("qk_nope_head_dim", 256), ("v_head_dim", 64), ("extra_attention_layers", 2),
])
def test_recognized_name_cannot_override_changed_mla_model(monkeypatch, published_config, field, replacement):
    published_config[field] = replacement
    monkeypatch.setattr(importer, "fetch_hf_config", lambda _: published_config)
    with pytest.raises(ValueError, match=f"different or unrecognized fields: {field}"):
        import_hf_model("deepseek-ai/DeepSeek-V3")


def test_missing_latent_rank_does_not_fall_back_to_dense_attention(monkeypatch, published_config):
    del published_config["kv_lora_rank"]
    monkeypatch.setattr(importer, "fetch_hf_config", lambda _: published_config)
    with pytest.raises(ValueError, match="missing fields: kv_lora_rank"):
        import_hf_model("mirror/decoder")
