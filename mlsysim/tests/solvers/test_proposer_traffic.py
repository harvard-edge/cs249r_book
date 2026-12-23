"""Traffic and latency must charge the same backbone passes."""

import pytest

from mlsysim import Scenarios


@pytest.mark.parametrize("parallel", [False, True])
def test_intent_weight_streams_include_prefill_and_only_sequential_decode_steps(parallel):
    scenario = Scenarios.WarehouseProposerTraffic
    reference = scenario.machine
    machine = type(reference).model_validate(dict(reference, intent_parallel_decode=parallel))
    traffic = scenario.variant(machine=machine).result

    passes = 1 if parallel else machine.intent_model.action_dim
    traffic_per_pass = machine.intent_weight_memory * machine.intent_rate
    decode_traffic = (passes - 1) * traffic_per_pass
    assert traffic.sweeps_per_evaluation == passes
    assert traffic.intent_traffic == (passes * traffic_per_pass).to("GB/s")
    assert traffic.proposer_traffic == traffic.intent_traffic + traffic.chunk_traffic
    assert traffic.decode_duty == pytest.approx((decode_traffic / traffic.sustained_bandwidth).m_as(""))
