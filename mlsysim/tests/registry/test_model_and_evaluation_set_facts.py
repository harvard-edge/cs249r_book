"""Published facts for open models, robot policies, and evaluation sets.

Each expected value is read from the source named in the entry's provenance,
so a typing error in the registry fails here.
"""

import pytest
from pydantic import ValidationError

from mlsysim import Datasets, Embodied, Hardware, Literature, Models, Systems
from mlsysim.models.types import EmbodiedWorkload

@pytest.mark.parametrize("key", ["OPT_175B", "BLOOM_176B", "MT_NLG_530B", "GPT_J_6B"])
def test_decoder_parameters_follow_from_shape(key):
    # A decoder with a 4x feed-forward layer holds about 12 * layers * hidden^2 weights.
    m = getattr(Models.Language, key)
    assert 12 * m.layers * m.hidden_dim**2 == pytest.approx(m.parameters.m_as("param"), rel=0.08)


def test_llama2_7b_exact_parameters_from_config():
    # Meta Llama-2-7b-hf config.json and llama/model.py. The projections
    # have no biases, the embedding tables are untied and RoPE has no weights.
    model = Models.Language.Llama2_7B
    layers, width, intermediate, vocab = 32, 4096, 11008, 32000
    assert (model.layers, model.hidden_dim, model.heads, model.head_width) == (layers, width, 32, 128)
    assert model.kv_width == width
    attention = 4 * width**2
    swiglu = 3 * width * intermediate
    norms = (2 * layers + 1) * width
    tables = 2 * vocab * width
    assert model.exact_parameters.m_as("param") == layers * (attention + swiglu) + norms + tables
    assert model.parameters.m_as("param") == 7_000_000_000


def test_mistral_context_grew_between_versions():
    lang = Models.Language
    assert (lang.Mistral_7B.context_length, lang.Mistral_7B_Instruct_v0_2.context_length) == (8192, 32768)


def test_t5_11b_size():
    assert Models.Language.T5_11B.parameters.m_as("param") == 11e9


def test_distilbert_keeps_half_of_bert_base_layers():
    assert Models.Language.DistilBERT.layers == 12 // 2


def test_robot_policies():
    e = Models.Embodied
    assert e.RT2_PaLI_X_55B.parameters.m_as("param") == 55e9
    assert e.RT2_PaLI_X_5B.parameters.m_as("param") == 5e9
    assert (e.Pi0.parameters.m_as("param"), e.Pi0.action_chunk_horizon) == (3.3e9, 50)
    assert (e.GR00T_N1_2B.action_chunk_horizon, e.GR00T_N1_2B.action_rate.m_as("Hz")) == (16, 120)
    assert (e.Helix_System1.parameters.m_as("param"), e.Helix_System1.action_rate.m_as("Hz")) == (80e6, 200)
    assert e.Helix_System2.parameters.m_as("param") == 7e9


def test_action_rate_must_be_a_rate():
    from mlsysim.core.units import Q_
    with pytest.raises((ValidationError, ValueError)):
        EmbodiedWorkload(name="x", architecture="vla", parameters=Q_(1, "param"), action_rate=Q_(5, "ms"))


def test_evaluation_sets():
    assert Datasets.SWEBenchVerified.test_examples.m_as("count") == 500
    assert Datasets.SWEBenchLite.test_examples.m_as("count") == 300
    assert Datasets.HumanEval.test_examples.m_as("count") == 164
    assert (Datasets.MMLU.tasks, Datasets.MMLU.test_examples.m_as("count")) == (57, 14079)


def test_dataset_details():
    sc = Datasets.SpeechCommandsV2
    splits = sum(getattr(sc, f).m_as("count") for f in ("training_examples", "validation_examples", "test_examples"))
    assert sc.full_examples.m_as("count") == 105829 > splits
    assert Datasets.BridgeDataV2.sample_rate.m_as("Hz") == 5
    assert Datasets.OpenXEmbodiment.source_datasets == 60


def test_machine_details():
    pod = Systems.Pods.TPUv4_4096
    assert pod.chips_per_cube == 4**3 and pod.chips // pod.chips_per_cube == 64
    assert Hardware.Cloud.P100.memory.hbm_stacks == 4
    arm = Embodied.Manipulator.Franka_Research_3
    assert (arm.dofs, arm.payload_capacity.m_as("kg"), arm.mass.m_as("kg")) == (7, 3, 18.3)


def test_notable_model_compute_doubles_in_six_months():
    r = Literature.TrainingRuns
    assert float(r.NotableModelComputeDoublingMonths) == 6 > float(r.AiComputeDoublingMonths)
