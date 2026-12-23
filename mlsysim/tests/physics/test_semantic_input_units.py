"""A bit, a count, and an event rate carry distinct modeling information."""

import pytest

from mlsysim import Q_
from mlsysim.physics import (
    calc_bottleneck,
    calc_checkpoint_size,
    calc_double_binary_tree_allreduce_time,
    calc_hierarchical_allreduce_time,
    calc_kv_cache_size,
    calc_mla_cache_size,
    calc_paged_kv_cache_size,
    calc_queue_latency_mmc,
    calc_ring_allreduce_time,
    calc_transformer_decode_flops,
    calc_transformer_training_flops,
    model_memory,
)
from mlsysim.physics.quantities import memory_from_params, token_throughput, transfer_time


@pytest.mark.parametrize("rate", [Q_("1 Hz"), Q_("1 USD/s"), Q_("1 count/s")])
def test_only_data_rates_can_transport_bytes(rate):
    with pytest.raises(ValueError, match="bandwidth_bytes_s"):
        calc_ring_allreduce_time(Q_("1 GB"), 2, rate, 0)
    with pytest.raises(ValueError, match="device_bw"):
        calc_bottleneck(1, 1, 1, rate)


def test_counts_and_payloads_are_distinct():
    with pytest.raises(ValueError, match="message_bytes"):
        calc_ring_allreduce_time(Q_("1 param"), 2, Q_("1 GB/s"), 0)
    with pytest.raises(ValueError, match="arrival_rate_hz"):
        calc_queue_latency_mmc(Q_("1 MB/s"), Q_("1 GB/s"), 1)


def test_quantity_helpers_validate_before_converting():
    with pytest.raises(ValueError, match="bandwidth"):
        transfer_time(Q_("1 GB"), Q_("1 Hz"))
    with pytest.raises(ValueError, match="params"):
        memory_from_params(Q_("1 GB"), Q_("2 byte"))
    with pytest.raises(ValueError, match="tokens"):
        token_throughput(Q_("1 USD"), Q_("1 second"))
    with pytest.raises(TypeError, match="Quantity"):
        memory_from_params(3, Q_("2 byte"))
    assert memory_from_params(Q_("3 Bparam"), Q_("2 byte")) == calc_checkpoint_size(Q_("3 Bparam"), 2)


@pytest.mark.parametrize("size,rate", [(-1, 1), (1, 0)])
def test_quantity_helpers_enforce_physical_domains(size, rate):
    with pytest.raises(ValueError):
        transfer_time(Q_(size, "byte"), Q_(rate, "GB/s"))
    with pytest.raises(ValueError):
        token_throughput(Q_(size, "token"), Q_(rate, "s"))


def test_collective_phases_cannot_subtract_time():
    with pytest.raises(ValueError, match="message_bytes"):
        calc_double_binary_tree_allreduce_time(-1, 2, 1, 0)
    with pytest.raises(ValueError, match="message_bytes"):
        calc_hierarchical_allreduce_time(-1, 1, 2, 1, 1)
    with pytest.raises(ValueError, match="intra_node_lat"):
        calc_hierarchical_allreduce_time(0, 1, 2, 1, 1, intra_node_lat=Q_("-1 ms"))


def test_scaled_rates_retain_their_time_and_information_units():
    size = Q_("3 GB")
    for rate in (Q_("8 Gbps"), Q_("1 GB/s"), Q_("1000 MB/s")):
        # With two ranks, the two phases together send one complete message.
        assert calc_ring_allreduce_time(size, 2, rate, 0) == size / rate
    assert calc_queue_latency_mmc(Q_("60 count/min"), Q_("2 Hz"), 1) == calc_queue_latency_mmc(1, 2, 1)


@pytest.mark.parametrize("params", [Q_("1 GB"), Q_("1 USD"), -1])
def test_parameter_counts_cannot_be_storage_money_or_negative(params):
    with pytest.raises(ValueError, match="params"):
        calc_transformer_decode_flops(params)
    with pytest.raises(ValueError, match="params"):
        calc_transformer_training_flops(params, 10)
    with pytest.raises(ValueError, match="params"):
        model_memory(params, 2)
    with pytest.raises(ValueError, match="params"):
        calc_checkpoint_size(params)


@pytest.mark.parametrize("tokens", [Q_("1 GB"), -1])
def test_token_count_domain(tokens):
    with pytest.raises(ValueError, match="n_tokens"):
        calc_transformer_decode_flops(1, tokens)
    with pytest.raises(ValueError, match="n_tokens"):
        calc_transformer_training_flops(1, tokens)


@pytest.mark.parametrize("width", [2, Q_("2 byte"), Q_("2 byte/param"), Q_("16 bit/count")])
def test_parameter_widths_with_and_without_explicit_denominators(width):
    params = Q_("3 Bparam")
    expected = params.m_as("param") * Q_("2 byte")
    assert calc_checkpoint_size(params, width) == expected
    assert model_memory(params, width, unit="byte") == expected.magnitude
    assert model_memory(Q_(3), width, unit="byte") == model_memory(3, 2, unit="byte")


@pytest.mark.parametrize("width", [Q_("1 param"), Q_("1 byte/USD"), -1])
def test_invalid_parameter_widths(width):
    with pytest.raises(ValueError, match="bytes_per_param"):
        model_memory(3, width)
    with pytest.raises(ValueError, match="bytes_per_param"):
        calc_checkpoint_size(3, width)


@pytest.mark.parametrize("width", [-2, Q_("0 byte"), float("nan")])
def test_cache_width_must_be_positive_even_for_an_empty_sequence(width):
    with pytest.raises(ValueError, match="bytes_per_elem"):
        calc_kv_cache_size(1, 1, 1, 0, 1, width)
    with pytest.raises(ValueError, match="kv_precision_bytes"):
        calc_kv_cache_size(1, 1, 1, 0, 1, kv_precision_bytes=width)
    with pytest.raises(ValueError, match="bytes_per_elem"):
        calc_paged_kv_cache_size(1, 1, 1, 0, 1, bytes_per_elem=width)
    with pytest.raises(ValueError, match="bytes_per_elem"):
        calc_mla_cache_size(1, 1, 1, 0, 1, width)
