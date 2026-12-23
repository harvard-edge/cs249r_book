"""Active-parameter work, resident weights, and prompt scheduling in public scenarios."""

import pytest

from mlsysim import Models, Q_, Scenarios
from mlsysim.solvers import ChunkedPrefillModel


@pytest.fixture(params=["dense", "routed"])
def workload_and_executed(request):
    if request.param == "dense":
        workload = Models.Language.GPT2
        return workload, workload.parameters.m_as("count")
    workload = Models.Language.Mixtral_8x7B
    return workload, workload.active_parameters.m_as("count")


def test_training_scenarios_count_executed_parameters(workload_and_executed):
    workload, executed = workload_and_executed
    # One forward product and two backward products per weight, each a multiply and an add.
    per_token = (1 + 2) * 2 * executed
    tokens, step_tokens = 37, 5
    unrecorded = workload.model_copy(update={"training_ops": None, "training_tokens": Q_(tokens, "count")})
    published = Scenarios.Gpt3PublishedRun.variant(workload=unrecorded)
    assert published.training_operations.m_as("flop") == pytest.approx(per_token * tokens)

    # A recorded budget can differ from the estimate for the stated token count.
    budget = Q_(per_token * tokens * 2, "flop")
    recorded = unrecorded.model_copy(update={"training_ops": budget})
    assert published.variant(workload=recorded).training_operations == budget
    run = Scenarios.Gpt3TrainingTime1KA100.variant(workload=recorded, tokens_per_step=step_tokens)
    assert run.training_tokens.m_as("count") == pytest.approx(2 * tokens)
    assert run.step_operations.m_as("flop") == pytest.approx(per_token * step_tokens)
    assert run.steps == pytest.approx(2 * tokens / step_tokens)

    corpus = Scenarios.Gpt2XlWebTextCorpus.variant(run=run, flops_per_param_token=6)
    assert corpus.tokens_processed.m_as("count") == pytest.approx(2 * tokens)
    assert corpus.parameters == workload.parameters.m_as("count")

    triage = Scenarios.RepairAgentFailureTriage.variant(workload=workload).result
    assert triage.training_flops.m_as("flop") == pytest.approx(per_token * triage.training_tokens.m_as("count"))
    assert triage.residual_flops.m_as("flop") == pytest.approx(per_token * triage.residual_tokens.m_as("count"))

    mfu = Scenarios.Llama2_70BFleetMfu128.variant(workload=workload)
    assert mfu.node_useful_work.m_as("flop") == pytest.approx(per_token * mfu.node_tokens)
    assert mfu.fleet_useful_work.m_as("flop") == pytest.approx(per_token * mfu.fleet_tokens)
    block = Scenarios.Gpt2XlBlockFullWindow.variant(workload=workload, batch_size=3, context_tokens=7)
    assert block.six_p_step_flops.m_as("flop") == pytest.approx(per_token * 3 * 7)
    activations = Scenarios.Gpt2XlBatch32Activations.variant(workload=workload)
    assert block.training_to_forward == activations.forward_equivalents == 3
    assert activations.recompute_overhead == pytest.approx(1 / 3)


@pytest.mark.parametrize(
    "precision,rate_key,bytes_per_weight",
    [
        ("fp32", "fp32", 4),
        ("fp16", "fp16_dense", 2),
        ("fp8", "fp8", 1),
    ],
)
def test_prefix_rebuild_projected_attention_precision_and_resident_weights(precision, rate_key, bytes_per_weight):
    model = Models.Language.DeepSeek_V3
    case = Scenarios.InvariantPrefixRebuildDgxH100.variant(workload=model, precision=precision)
    result = case.result
    node = case.node
    active = model.active_parameters.m_as("count")
    total = model.parameters.m_as("count")
    # In the causal half-square approximation the two products use distinct
    # projected widths. The MLA cache stores compressed latents separately.
    pairs = case.prefix_tokens**2 / 2
    attention = 2 * model.layers * model.heads * (model.qk_head_dim + model.head_dim) * pairs
    linear = 2 * active * case.prefix_tokens
    rate = (
        node.accelerators_per_node
        * node.accelerator.compute.precision_flops[rate_key].m_as("flop/s")
        * case.utilization
    )
    bandwidth = node.accelerators_per_node * node.accelerator.memory.bandwidth.m_as("byte/s")
    assert result.n_params == total
    assert result.sustained_rate.m_as("flop/s") == pytest.approx(rate)
    assert result.linear_ops.m_as("flop") == pytest.approx(linear)
    assert result.attention_ops.m_as("flop") == pytest.approx(attention)
    assert result.rebuild_time.m_as("s") == pytest.approx((linear + attention) / rate)
    assert result.suffix_ops_time.m_as("s") == pytest.approx(2 * active * case.suffix_tokens / rate)
    assert result.weight_read_time.m_as("s") == pytest.approx(total * bytes_per_weight / bandwidth)


def test_chunking_and_kv_resume_use_executed_parameters(workload_and_executed):
    model, executed = workload_and_executed
    prefill = Scenarios.InvariantPrefixRebuildDgxH100.variant(workload=model)
    node = prefill.node
    rate = (
        node.accelerators_per_node
        * node.accelerator.compute.precision_flops["fp16_dense"].m_as("flop/s")
        * prefill.utilization
    )
    weight_read = (
        model.parameters.m_as("count")
        * 2
        / (node.accelerators_per_node * node.accelerator.memory.bandwidth.m_as("byte/s"))
    )
    case = Scenarios.ChunkedPrefillAmongDecodes.variant(prefill=prefill)
    assert case.result.monolithic_prefill.m_as("s") == pytest.approx(
        max(weight_read, 2 * executed * case.prompt_tokens / rate)
    )
    paused = Scenarios.RepairToolWaitPausedState.variant(prefill=prefill)
    assert paused.result.recompute.m_as("s") == pytest.approx(2 * executed * paused.context_tokens / rate)
    resident = Scenarios.RepairAgentResidency.variant(paused=paused)
    assert resident.result.recompute.m_as("s") == pytest.approx(2 * executed * resident.context_tokens / rate)


@pytest.mark.parametrize("prompt,chunk", [(16, 8), (9, 8), (3, 8)])
def test_prompt_intervals_charge_the_actual_tokens_and_one_weight_read(prompt, chunk):
    # One second per token and a four-second weight-read floor in each iteration.
    times = [max(4, 1 + min(chunk, prompt - start)) for start in range(0, prompt, chunk)]
    result = ChunkedPrefillModel().solve(Q_(1, "param"), Q_(2, "flop/s"), Q_(4, "s"), 1, prompt, chunk)
    scenario = Scenarios.LongPromptChunkedPrefill.variant(prompt_tokens=prompt, chunk_tokens=chunk)
    assert result.chunks == scenario.iterations == len(times)
    assert result.chunked_done.m_as("s") == pytest.approx(sum(times))
    assert result.chunked_iteration.m_as("s") == pytest.approx(max(times))
