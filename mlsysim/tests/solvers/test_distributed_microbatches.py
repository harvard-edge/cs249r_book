"""What splitting a batch into microbatches costs in memory traffic."""

import pytest

from mlsysim import Hardware, Models, Systems
from mlsysim.solvers import DistributedModel, ServingModel


@pytest.mark.parametrize("split", [{"microbatch_count": 16}, {"microbatch_count": 8, "gradient_accumulation_steps": 2}])
def test_every_microbatch_reads_the_weights_again(split):
    # Eight stages each hold 8.03e9 / 8 parameters of 2 bytes and read them at 3.35 TB/s.
    fleet = Systems.Clusters.Lab_64_H100.model_copy(update={"count": 1})
    solve = lambda **k: DistributedModel().solve(  # noqa: E731
        Models.Language.Llama3_8B, fleet, batch_size=16, pp_size=8, seq_len=16, **k
    ).node_profile.latency_memory.m_as("ms")
    one_read = 8.03e9 / 8 * 2 / 3.35e12 * 1e3
    assert solve(**split) - solve() == pytest.approx(15 * one_read, rel=1e-6)
    # Sixteen samples fill sixteen slots. The other sixteen slots read nothing.
    assert solve(microbatch_count=32) == pytest.approx(solve(microbatch_count=16))


def test_prefill_on_another_device_does_not_stall_decode():
    result = ServingModel().solve(
        Models.Language.GPT2, Hardware.Cloud.H100, seq_len=512, batch_size=4,
        decode_hardware=Hardware.Cloud.A100, prefill_chunk_tokens=256,
    )
    assert result.prefill_chunk_time.magnitude > 0
    assert result.decode_stall_bound.magnitude == 0
