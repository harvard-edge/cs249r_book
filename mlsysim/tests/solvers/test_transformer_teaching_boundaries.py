"""Cross-check the student-facing cache, serving and training calculations."""

import pytest

from mlsysim import Hardware, Models
from mlsysim.models.types import TransformerWorkload
from mlsysim.solvers import ContinuousBatchingModel, ServingModel, TrainingMemoryModel


@pytest.mark.parametrize("changes", [
    {"heads": 0}, {"kv_heads": 0}, {"head_dim": 0},
    {"kv_heads": 5}, {"hidden_dim": 4097},
])
def test_invalid_head_geometry_is_not_silently_rounded(changes):
    fields = dict(name="Example", architecture="Transformer", layers=4,
                  parameters=Models.Language.Llama3_8B.parameters,
                  heads=32, kv_heads=8, hidden_dim=4096)
    with pytest.raises(ValueError):
        TransformerWorkload(**(fields | changes))


def test_explicit_projection_width_and_latent_cache_are_preserved():
    palm = Models.Language.PaLM_540B
    assert palm.head_width == palm.head_dim
    assert palm.head_width * palm.heads != palm.hidden_dim
    mla = Models.Language.DeepSeek_V3
    cache = mla.get_kv_cache_size(seq_len=1, batch_size=1, precision="fp16")
    assert cache.m_as("byte") == 2 * mla.layers * (mla.kv_lora_rank + mla.qk_rope_head_dim)


@pytest.mark.parametrize("draft", [False, True])
def test_sequence_cost_is_not_a_decode_token_cost(draft):
    encoder = Models.Language.BERT_Base
    with pytest.raises(ValueError, match="per-token"):
        ServingModel().solve(
            Models.Language.GPT2 if draft else encoder, Hardware.Cloud.H100,
            seq_len=128, draft_model=encoder if draft else None,
        )


@pytest.mark.parametrize("encoder", [Models.Language.BERT_Base, Models.Language.BERT_Large], ids=lambda m: m.name)
def test_continuous_batching_rejects_whole_sequence_flops(encoder):
    # The reference length is 128 for BERT-Base and unknown for BERT-Large.
    with pytest.raises(ValueError, match="per-token"):
        ContinuousBatchingModel().solve(encoder, Hardware.Cloud.H100, max_seq_len=128, max_batch_size=32)


def test_continuous_batching_requires_a_transformer_workload():
    # T5 has separate encoder and decoder stacks and is registered as a plain Workload.
    with pytest.raises(TypeError, match="TransformerWorkload"):
        ContinuousBatchingModel().solve(Models.Language.T5_11B, Hardware.Cloud.H100, max_seq_len=128)


@pytest.mark.parametrize("stage", range(4))
@pytest.mark.parametrize("rank", [8, 16, 32])
def test_adapters_add_weights_while_partial_training_reuses_them(stage, rank):
    model = Models.Language.GPT2
    adapters = model.layers * 4 * 2 * model.hidden_dim * rank
    base = model.parameters.m_as("count")
    opts = dict(batch_size=2, seq_len=16, zero_stage=stage, dp_size=2)
    solver = TrainingMemoryModel()
    device = Hardware.Cloud.H100
    partial = solver.solve(model, device, **opts, trainable_fraction=adapters / base)
    lora = solver.solve(model, device, **opts, lora_rank=rank)
    assert (lora.weights - partial.weights).m_as("byte") == pytest.approx(2 * adapters / (2 if stage >= 3 else 1))
    assert lora.gradients.m_as("byte") == pytest.approx(2 * adapters / (2 if stage >= 2 else 1))
    assert lora.optimizer_state.m_as("byte") == pytest.approx(12 * adapters / (2 if stage >= 1 else 1))
    # The workload takes local samples. The solver takes the global batch.
    local_opts = dict(opts, batch_size=opts["batch_size"] // opts["dp_size"])
    local = model.training_memory(**local_opts, is_lora=True, lora_rank=rank)
    assert local.m_as("byte") == pytest.approx((lora.total_memory - lora.communication_buffers).m_as("byte"))


def test_ambiguous_trainable_subset_and_adapters_rejected():
    with pytest.raises(ValueError, match="trainable_fraction"):
        TrainingMemoryModel().solve(Models.Language.GPT2, Hardware.Cloud.H100, batch_size=1,
                                    trainable_fraction=0.3, lora_rank=8)
