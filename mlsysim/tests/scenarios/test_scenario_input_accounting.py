"""Constructed variants check how scenario inputs enter the accounting."""

import math

import pytest

from mlsysim import Q_, Scenarios


def test_variant_rejects_unknown_fields_instead_of_ignoring_typos():
    case = Scenarios.Gpt3StorageFootprint
    with pytest.raises(ValueError, match="save_intervl"):
        case.variant(save_intervl=Q_("1 hour"))


@pytest.mark.parametrize("batch_size", [1, 8])
def test_per_inference_energies_account_for_every_item_in_the_batch(batch_size):
    case = Scenarios.RadioUploadVsMobileNetV2
    run = case.local_run.variant(batch_size=batch_size)
    batch_joules = run.result.energy.m_as("J")
    tiers = Scenarios.EnergyPerInferenceTiers.variant(runs={"local": run})
    local = case.variant(local_run=run)
    for energy in (tiers.energies["local"], local.device_energy):
        assert energy.m_as("J") * batch_size == pytest.approx(batch_joules)


def _duplex(hardware):
    """Describe the same symmetric link by its aggregate rate."""
    link = hardware.interconnect
    assert link.direction == "per_direction"
    duplex = link.model_copy(update={"direction": "bidirectional_total", "bandwidth": 2 * link.bandwidth})
    return hardware.model_copy(update={"interconnect": duplex})


def test_epoch_transfer_time_uses_one_way_bandwidth():
    case = Scenarios.ResNet50HalfCoresetEpochH100
    assert case.variant(hardware=_duplex(case.hardware)).link_time == case.link_time


def test_embedding_lookup_rate_uses_one_way_bandwidth():
    case = Scenarios.CriteoShapedRequestOnH100
    assert case.variant(hardware=_duplex(case.hardware)).host_rate == case.host_rate


def test_paused_cache_counts_each_host_link_in_one_direction():
    case = Scenarios.RepairToolWaitPausedState
    node = case.prefill.node
    duplex = node.model_copy(update={"accelerator": _duplex(node.accelerator)})
    assert case.variant(prefill=case.prefill.variant(node=duplex)).link == case.link


@pytest.mark.parametrize("delta_seconds", [-1, 0, 1])
def test_checkpoints_count_only_complete_intervals(delta_seconds):
    duration = Q_(7, "day")
    interval = Q_(10, "minute")
    seconds = duration.m_as("s") + delta_seconds
    run = duration if delta_seconds == 0 else Q_(seconds, "s")
    case = Scenarios.Gpt3StorageFootprint.variant(run_duration=run, save_interval=interval)
    assert case.result.saves == seconds // interval.m_as("s")


@pytest.mark.parametrize("tail_us", [2099, 2100, 2101])
def test_prefetch_covers_any_fractional_compute_window(tail_us):
    window_us = 700
    case = Scenarios.PrefetchDepthByTier.variant(
        compute_time=Q_(window_us / 1000, "ms"),
        tail_latencies={"p99": Q_(tail_us / 1000, "ms")},
    )
    assert case.result.depths["p99"] == (tail_us + window_us - 1) // window_us


@pytest.mark.parametrize("step", [0, -1, 0.5])
def test_crossover_rejects_invalid_device_steps_before_iteration(monkeypatch, step):
    case = Scenarios.Llama2_70BRuntimeGoodput128

    def unexpected_iteration(self, n_devices):
        pytest.fail("Device search started with an invalid step")

    monkeypatch.setattr(type(case), "at", unexpected_iteration)
    with pytest.raises(ValueError, match="step"):
        case.crossover(step)


@pytest.mark.parametrize("batch_size", [0, 6, 12, 32])
@pytest.mark.parametrize("units", ["ms", "s", "h"])
def test_decode_batch_fits_its_own_step_time_but_not_a_smaller_budget(batch_size, units):
    case = Scenarios.Gpt2XlChatDecodeBatchesH100
    t = case.step_time(batch_size).to(units)
    assert case.max_batch_within(t) == batch_size
    assert case.max_batch_within(Q_(math.nextafter(t.magnitude, -math.inf), units)) == max(0, batch_size - 1)


@pytest.mark.parametrize("batch_size", [3, 6, 12])
@pytest.mark.parametrize("units", ["GB", "byte"])
def test_decode_batch_fits_its_own_step_bytes_but_not_a_smaller_budget(batch_size, units):
    case = Scenarios.Gpt2XlChatDecodeBatchesH100

    def capacity_limit(capacity):
        memory = case.hardware.memory.model_copy(update={"capacity": capacity})
        return case.variant(hardware=case.hardware.model_copy(update={"memory": memory})).max_batch_in_memory

    size = case.step_bytes(batch_size).to(units)
    assert capacity_limit(size) == batch_size
    assert capacity_limit(Q_(math.nextafter(size.magnitude, -math.inf), units)) == batch_size - 1


def test_window_counts_respect_a_one_float_change_to_the_declared_duration():
    duration = Q_(7, "day")
    interval = Q_(10, "minute")
    case = Scenarios.Gpt3StorageFootprint.variant(run_duration=duration, save_interval=interval)
    shorter = case.variant(run_duration=Q_(math.nextafter(duration.magnitude, 0), "day"))
    assert shorter.result.saves == case.result.saves - 1

    tail = 2.1
    prefetch = Scenarios.PrefetchDepthByTier.variant(
        compute_time=Q_(0.7, "ms"),
        tail_latencies={"at": Q_(tail, "ms"), "over": Q_(math.nextafter(tail, math.inf), "ms")},
    )
    depths = prefetch.result.depths
    assert depths["over"] == depths["at"] + 1
