"""Count output events, occupied bytes, and completed batches independently."""

import math

import pytest

from mlsysim import Hardware, Models
from mlsysim.core.units import Q_
from mlsysim.solvers import (
    BatchingOptimizer, ContinuousBatchingModel, InferenceScalingModel,
    ServingCapacityModel, ServingModel, TailLatencyModel,
)


@pytest.mark.parametrize("output_tokens", [1, 3])
@pytest.mark.parametrize("batch", [1, 4])
def test_replica_completions_include_prefill_and_only_inter_token_gaps(output_tokens, batch):
    model, device = Models.Language.Llama3_8B, Hardware.Cloud.H100
    context = 8192
    phase = ServingModel().solve(model, device, seq_len=context, batch_size=batch)
    prompt = ServingModel().solve(model, device, seq_len=context - output_tokens, batch_size=batch)
    # The first output arrives at TTFT. Count intervals between subsequent arrivals.
    arrivals = [prompt.ttft.m_as("ms") + i * phase.itl.m_as("ms") for i in range(output_tokens)]
    per_replica = batch * 1000 / arrivals[-1]
    result = ServingCapacityModel().solve(
        model, device, qps=per_replica * 1.5, target_p99_latency_ms=1e6,
        max_seq_len=context, output_tokens=output_tokens, max_batch_size=batch, max_replicas=2,
    )
    assert result.base_request_latency.m_as("ms") == pytest.approx(arrivals[-1])
    assert result.per_replica_qps_capacity == pytest.approx(per_replica)
    assert result.feasible and result.required_replicas == 2


def test_intrinsic_latency_miss_is_identified_at_negligible_arrival_rate():
    result = ServingCapacityModel().solve(
        Models.Language.Llama3_8B, Hardware.Cloud.H100, qps=0.01, target_p99_latency_ms=1,
        max_seq_len=8192, output_tokens=1, max_batch_size=1, max_replicas=1,
    )
    assert result.ttft > result.target_p99_latency
    assert result.queue_wait_p99.m_as("ms") == 0
    assert not result.feasible and result.bottleneck == "Base Latency"


@pytest.mark.parametrize("delta", [-1, 0, 1])
@pytest.mark.parametrize("unit", ["byte", "GB", "GiB"])
def test_paged_admission_at_the_last_byte(delta, unit):
    model, base = Models.Language.Llama3_8B, Hardware.Cloud.H100
    length = 16
    weights = int(model.parameters.m_as("count")) * 2
    kv = 2 * model.layers * model.kv_heads * model.head_width * length * 2
    capacity = Q_(weights + kv + delta, "byte").to(unit)
    hardware = base.model_copy(update={"memory": base.memory.model_copy(update={"capacity": capacity})})
    result = ContinuousBatchingModel().solve(model, hardware, max_seq_len=length, page_size=length)
    expected = int(delta >= 0)
    assert (result.static_max_active_requests, result.max_active_requests) == (expected, expected)
    assert result.feasible == bool(expected)
    if not expected:
        assert result.throughput_tokens_per_sec == 0
        assert math.isinf(result.itl.m_as("ms"))
        capacity_plan = ServingCapacityModel().solve(
            model, hardware, qps=1, target_p99_latency_ms=1000, max_seq_len=length,
            output_tokens=1, max_replicas=1,
        )
        assert not capacity_plan.feasible and capacity_plan.bottleneck == "Memory"
        assert capacity_plan.active_batch_size == 0


def test_batch_optimizer_can_emit_a_single_output_at_ttft():
    model, device = Models.Language.Llama3_8B, Hardware.Cloud.H100
    phase = ServingModel().solve(model, device, seq_len=1)
    result = BatchingOptimizer().solve(
        model, device, seq_len=1, sla_latency_ms=phase.ttft.m_as("ms") * 1.01,
        arrival_rate_qps=0.01, max_search_batch=1,
    )
    assert result.is_feasible
    assert result.p99_latency.m_as("ms") == pytest.approx(phase.ttft.m_as("ms"))


def test_reasoning_cost_accounts_for_first_token_and_rejects_negative_steps():
    model, device = Models.Language.Llama3_8B, Hardware.Cloud.H100
    result = InferenceScalingModel().solve(model, device, reasoning_steps=1)
    events = [result.ttft + i * result.itl for i in range(result.tokens_generated)]
    assert result.total_reasoning_time.m_as("ms") == pytest.approx(events[-1].m_as("ms"))
    assert result.energy_per_query.m_as("J") == pytest.approx(device.tdp.m_as("W") * events[-1].m_as("s"))
    with pytest.raises(ValueError, match="reasoning_steps"):
        InferenceScalingModel().solve(model, device, reasoning_steps=-1)


def test_overloaded_queue_has_unbounded_wait_relative_to_a_finite_slo():
    result = TailLatencyModel().solve(arrival_rate_qps=10, service_latency_ms=100)
    assert not result.is_stable
    assert math.isinf(result.p99_latency.m_as("ms"))
    assert math.isinf(result.slo_headroom_ratio)


def test_decimal_gb_capacity_from_spec_and_fractional_byte_elements():
    from mlsysim.physics.memory import calc_kv_resident_fit

    model, device = Models.Language.Llama3_8B, Hardware.Cloud.H100
    length, batch = 16, 3
    weights = int(model.parameters.m_as("count")) * 2
    kv = 2 * model.layers * model.kv_heads * model.head_width * length * batch * 2
    for delta in (-1, 0, 1):
        # Enter the decimal GB from a spec directly. Converting this particular
        # exact fit through binary floating point yields one ULP below an integer byte.
        capacity = Q_((weights + kv + delta) / 1e9, "GB")
        hardware = device.model_copy(update={"memory": device.memory.model_copy(update={"capacity": capacity})})
        serving = ServingModel().solve(model, hardware, length, batch_size=batch)
        paged = ContinuousBatchingModel().solve(model, hardware, max_seq_len=length, page_size=length, max_batch_size=batch)
        assert serving.feasible == (delta >= 0)
        assert paged.max_active_requests == (batch if delta >= 0 else batch - 1)
    assert calc_kv_resident_fit(Q_(2.5, "byte"), Q_(0.5, "byte")) == 5
    assert calc_kv_resident_fit(Q_(1.75, "byte"), Q_(1, "byte")) == 1


def test_a_nonzero_chance_of_a_second_page_exceeds_a_one_page_pool():
    model, device = Models.Language.Llama3_8B, Hardware.Cloud.H100
    page = 64
    weights = int(model.parameters.m_as("count")) * 2
    page_bytes = 2 * model.layers * model.kv_heads * model.head_width * page * 2
    capacity = Q_(weights + page_bytes, "byte")
    hardware = device.model_copy(update={"memory": device.memory.model_copy(update={"capacity": capacity})})
    # Under the capped exponential, the chance of needing a second page is
    # small but positive. Expected allocation is therefore more than one page.
    result = ContinuousBatchingModel().solve(
        model, hardware, max_seq_len=2 * page, mean_request_tokens=3, page_size=page,
    )
    assert result.max_active_requests == 0 and not result.feasible


def test_chat_case_pricing_counts_prompt_tokens_then_subsequent_output_intervals():
    from mlsysim import Scenarios

    scenario = Scenarios.Llama3_8BInt4ChatServiceH100.model_copy(update={"decode_tokens": 1})
    prompt_only = ServingModel().solve(
        scenario.workload, scenario.hardware, scenario.prompt_tokens,
        precision=scenario.precision, efficiency=scenario.prefill_efficiency,
    )
    assert scenario.decode_time.m_as("s") == 0
    assert scenario.request_time.m_as("ms") == pytest.approx(prompt_only.ttft.m_as("ms"))
    # Lose one byte from a whole-request reserve. Even the final token must fit.
    boundary = scenario.model_copy(update={"kv_reserve": scenario.kv_per_request - Q_(1, "byte")})
    assert boundary.kv_capacity_tokens == scenario.total_tokens - 1
    assert boundary.resident_requests == 0


@pytest.mark.parametrize("precision,bpp", [("fp16", 2), ("int8", 1), ("int4", 0.5)])
@pytest.mark.parametrize("length,cached,chunk", [(1, 0, None), (8192, 8191, None), (38, 0, 16)])
def test_prefill_reads_the_weights_once_per_pass_across_a_batch(precision, bpp, length, cached, chunk):
    model, hardware = Models.Language.Llama3_8B, Hardware.Cloud.H100
    bytes_per_pass = model.parameters.m_as("param") * bpp
    read_ms = bytes_per_pass / hardware.memory.bandwidth.m_as("byte/s") * 1000
    passes = math.ceil((length - cached) / (chunk or length))
    per_pass_ms = read_ms + hardware.dispatch_tax.m_as("ms")
    # Each pass also reads the keys and values of the tokens before it.
    kv_token_bytes = 2 * model.layers * model.kv_heads * model.head_width * bpp
    earlier = [cached + i * (chunk or length) for i in range(passes)]
    kv_ms = [n * kv_token_bytes / hardware.memory.bandwidth.m_as("byte/s") * 1000 for n in earlier]
    for batch in (1, 2):
        result = ServingModel().solve(
            model, hardware, seq_len=length, batch_size=batch, cached_prefix_len=cached,
            prefill_chunk_tokens=chunk, precision=precision,
        )
        assert result.ttft.m_as("ms") == pytest.approx(passes * per_pass_ms + batch * sum(kv_ms))
        if chunk is not None:
            assert result.decode_stall_bound.m_as("ms") == pytest.approx(per_pass_ms + batch * kv_ms[-1])
        if not cached and not chunk:
            batching = ContinuousBatchingModel().solve(
                model, hardware, max_seq_len=length, max_batch_size=batch, precision=precision,
            )
            assert batching.ttft.m_as("ms") == pytest.approx(per_pass_ms)


def test_sparse_prefill_reads_an_active_set_and_keeps_all_experts_resident():
    model, hardware = Models.Language.Mixtral_8x7B, Hardware.Cloud.H200
    result = ServingModel().solve(model, hardware, seq_len=1)
    bandwidth = hardware.memory.bandwidth.m_as("byte/s")
    expected = 2 * model.active_parameters.m_as("param") / bandwidth
    assert result.ttft.m_as("s") == pytest.approx(expected + hardware.dispatch_tax.m_as("s"))
    assert result.model_weights_size.m_as("byte") == pytest.approx(2 * model.parameters.m_as("param"))


def test_prefill_uses_declared_dense_footprint_and_prefill_device_bandwidth():
    model = Models.Language.GPT2_Small.model_copy(update={"model_size": Q_(1, "GB")})
    prefill, decode = Hardware.Cloud.A100, Hardware.Cloud.H100
    net = Q_(1, "GB/s")
    result = ServingModel().solve(model, prefill, seq_len=1, decode_hardware=decode, network_bandwidth=net)
    bytes_per_cache_token = 2 * model.layers * (model.kv_heads or model.heads) * model.head_width * 2
    expected = (1e9 / prefill.memory.bandwidth.m_as("byte/s") + prefill.dispatch_tax.m_as("s")
                + bytes_per_cache_token / net.m_as("byte/s"))
    assert result.ttft.m_as("s") == pytest.approx(expected)


def test_mixed_bound_chunks_sum_each_roofline_with_a_short_remainder():
    model, hardware = Models.Language.Llama3_8B, Hardware.Cloud.H100
    # The long first chunk is compute-bound, the one-token tail is bandwidth-bound.
    chunk, length, cached = 256, 270, 13
    rate = hardware.compute.peak_flops.m_as("flop/s") * 0.5
    weight_time = 2 * model.parameters.m_as("param") / hardware.memory.bandwidth.m_as("byte/s")
    expected_times = []
    for start in range(cached, length, chunk):
        stop = min(start + chunk, length)
        # Integrate the model's continuous causal triangular work for each new position.
        key_sum = sum(position + 0.5 for position in range(start, stop))
        ops = 2 * model.parameters.m_as("param") * (stop - start)
        ops += 4 * model.layers * model.heads * model.head_width * key_sum
        kv_time = start * 2 * model.layers * model.kv_heads * model.head_width * 2 / hardware.memory.bandwidth.m_as("byte/s")
        expected_times.append(max(ops / rate, weight_time + kv_time) + hardware.dispatch_tax.m_as("s"))
    assert expected_times[0] > expected_times[1]
    result = ServingModel().solve(model, hardware, length, cached_prefix_len=cached, prefill_chunk_tokens=chunk)
    assert result.ttft.m_as("s") == pytest.approx(sum(expected_times))
    assert result.prefill_chunk_time.m_as("s") == pytest.approx(max(expected_times))


@pytest.mark.parametrize("name,bad", [
    ("sla_latency_ms", math.nan), ("sla_latency_ms", 0), ("arrival_rate_qps", -1),
    ("arrival_rate_qps", math.inf), ("max_search_batch", 2.5), ("max_search_batch", 0),
    ("num_replicas", True), ("num_replicas", 1.5),
])
def test_batch_optimizer_rejects_invalid_queue_or_search_inputs(name, bad):
    inputs = dict(seq_len=1, sla_latency_ms=100, arrival_rate_qps=1, num_replicas=1, max_search_batch=1)
    inputs[name] = bad
    with pytest.raises(ValueError, match=name):
        BatchingOptimizer().solve(Models.Language.Llama3_8B, Hardware.Cloud.H100, **inputs)


@pytest.mark.parametrize("qps,target_ms,cap,replica_limit", [
    (0.01, 150, 1, 4), (0.01, 150, 8, 4), (5, 250, 8, 4),
    (10, 550, 8, 4), (10, 550, 8, 1), (100, 1000, 8, 2), (0.01, 50, 8, 4),
])
def test_serving_planner_minimizes_replicas_over_admissible_batches(qps, target_ms, cap, replica_limit):
    model, hardware = Models.Language.Llama3_8B, Hardware.Cloud.H100
    length = 2048
    prompt = length - 1  # the request's one output token comes from prefill
    params = model.parameters.m_as("count")
    # A one-output request ends at prefill. Count dense linear operations and
    # the two causal attention products, then compare to one read of all weights.
    ops = 2 * params * prompt + 2 * model.layers * model.heads * model.head_width * prompt**2
    compute_s = ops / (0.5 * hardware.compute.peak_flops.m_as("flop/s"))
    read_s = 2 * params / hardware.memory.bandwidth.m_as("byte/s")
    candidates = []
    for batch in range(1, cap + 1):
        base = max(batch * compute_s, read_s) + hardware.dispatch_tax.m_as("s")
        rate = batch / base
        load = qps / rate
        for replicas in range(1, replica_limit + 1):
            if load >= replicas:
                continue
            # Sum the birth-death probabilities through the finite prefix and
            # geometric tail directly. The queue solver uses an Erlang-B recurrence.
            tail = load**replicas / (math.factorial(replicas) * (1 - load / replicas))
            prefix = sum(load**i / math.factorial(i) for i in range(replicas))
            p_wait = tail / (prefix + tail)
            wait = max(0, math.log(p_wait / 0.01) / (replicas * rate - qps))
            p99 = base + wait
            if p99 <= target_ms / 1000:
                candidates.append((replicas, -batch, p99, rate))

    result = ServingCapacityModel().solve(
        model, hardware, qps=qps, target_p99_latency_ms=target_ms,
        max_seq_len=length, output_tokens=1, max_batch_size=cap, max_replicas=replica_limit,
    )
    assert result.feasible == bool(candidates)
    if candidates:
        replicas, neg_batch, p99, rate = min(candidates)
        assert (result.required_replicas, result.active_batch_size) == (replicas, -neg_batch)
        assert result.estimated_p99_latency.m_as("s") == pytest.approx(p99)
        assert result.per_replica_qps_capacity == pytest.approx(rate)
    else:
        assert result.required_replicas == replica_limit
        assert result.estimated_p99_latency.m_as("ms") > target_ms
