"""Small cases whose answer follows from arithmetic on paper.

A mutation run changed one line of each function below and no test noticed.
Every expected value is derived in the test, not copied from the solver.
"""

import pytest

from mlsysim import Models, Q_, Systems
from mlsysim.physics.motors import calc_periodic_burst_peak_rise
from mlsysim.physics.robotics.assurance import calc_shielded_system_hazard_rate
from mlsysim.physics.robotics.estimation import calc_belief_error_bound
from mlsysim.physics.robotics.stopping import calc_blend_reserve_use
from mlsysim.solvers import (
    LidarSweepAgeModel,
    ModelCallModel,
    NetworkRooflineModel,
    PairedComparisonModel,
    TensorParallelCommModel,
    ThermalBurstModel,
)

LLAMA = Models.Language.Llama3_70B


def test_network_roofline_intensity_and_ridge():
    fleet = Systems.Clusters.Research_256
    result = NetworkRooflineModel().solve(LLAMA, fleet, batch_size=1, seq_len=1)
    # One token costs 6P FLOP. A 256-rank ring moves 2 * 255/256 * 2P bytes of FP16 gradient per rank.
    assert result.arithmetic_intensity.m_as("flop/byte") == pytest.approx(6 / (4 * 255 / 256))
    ridge = 256 * fleet.node.accelerator.peak_for_precision("fp16") / fleet.fabric.bandwidth
    assert f"ridge {ridge.m_as('flop/byte'):.1f} " in result.constraint_trace[0]


def test_tensor_parallel_training_step_has_four_collectives_per_layer():
    # Attention and the MLP each synchronize once forward and once backward.
    result = TensorParallelCommModel().solve(LLAMA, 2, 1, Q_("1 GB/s"), Q_("1 ms"))
    assert result.collectives_per_step == 4 * LLAMA.layers


def test_pairing_gains_nothing_when_outcomes_are_independent():
    # Four equally likely joint outcomes: the two systems' results are uncorrelated.
    result = PairedComparisonModel().solve(1, 1, 1, 1, 0.1)
    assert (result.paired_share, result.independent_multiple) == (1, 1)


def test_a_winding_already_at_its_limit_has_no_burst_time():
    # 1 W through 1 K/W settles 1 K above ambient, exactly at the 301 K limit.
    result = ThermalBurstModel().solve(
        Q_("1 A"), Q_("1 ohm"), Q_("10 J/K"), Q_("1 K/W"), Q_("300 K"), Q_("301 K"), Q_("301 K"), 2, Q_("1 s")
    )
    assert result.hot_cut == 1


def test_a_burst_that_never_stops_reaches_the_steady_rise():
    second = Q_("1 s")
    assert calc_periodic_burst_peak_rise(Q_("1 W"), Q_("1 K/W"), second, second, second) == Q_("1 K")


def test_blend_reserve_at_the_end_of_the_window():
    # 2 m/s, 1 m/s^2, 10 m/s^3, one tick at the end of a 0.1 s blend. The smoothstep integrals
    # at u = 1 are 1/2 and 1/7, so speed falls to 1.95 m/s after 0.2 - 0.01/7 m of travel.
    # A jerk-limited stop covers v^2/(2a) + v*a/(2j).
    def stop(v):
        return v**2 / 2 + v / 20

    use = calc_blend_reserve_use(Q_("2 m/s"), Q_("1 m/s^2"), Q_("10 m/s^3"), Q_("0.1 s"), Q_("0.1 s"))
    assert use.m_as("m") == pytest.approx(0.2 - 0.01 / 7 + stop(1.95) - stop(2))


@pytest.mark.parametrize(
    "impossible",
    [
        lambda: ModelCallModel().solve(Q_("1 ms"), Q_("1 ms"), 1, 1, 2),  # cached prefix longer than the prompt
        lambda: LidarSweepAgeModel().solve(
            Q_("1 rad/s"), Q_("1 ms"), Q_("1 ms"), Q_("1 m"), Q_("1 m"), Q_("1 m/s"), Q_("1 rad/s"), Q_("1 s")
        ),  # an angular speed given as a scan rate
        lambda: calc_shielded_system_hazard_rate(Q_("1/h"), 1, Q_("-1/h")),
        lambda: calc_belief_error_bound(Q_("1 mm"), Q_("-1 mm/s"), Q_("2 s")),
    ],
)
def test_impossible_inputs_raise(impossible):
    with pytest.raises(ValueError):
        impossible()


def test_fast_switching_heats_like_the_average_power():
    # Equal on and off times far below the time constant: 10 W * 2 K/W / 2 = 10 K.
    for tau in ("1.9e7 s", "1e8 s"):
        rise = calc_periodic_burst_peak_rise(Q_("10 W"), Q_("2 K/W"), Q_("1 ns"), Q_("2 ns"), Q_(tau))
        assert rise.m_as("K") == pytest.approx(10)


def test_network_roofline_throughput_counts_sequences():
    from mlsysim import Models, Systems
    from mlsysim.solvers import NetworkRooflineModel

    r = NetworkRooflineModel().solve(Models.Language.Llama3_8B, Systems.Clusters.Research_256, batch_size=512)
    assert (r.throughput * r.latency).m_as("") == pytest.approx(512)


def test_cached_prefill_is_no_faster_than_reading_the_cache():
    from mlsysim import Hardware, Models
    from mlsysim.solvers import ServingModel

    model, gpu = Models.Language.Llama3_8B, Hardware.Cloud.H100
    cached, batch = 32_752, 8
    r = ServingModel().solve(model, gpu, seq_len=cached + 16, batch_size=batch, cached_prefix_len=cached)
    kv = 2 * 32 * 8 * 128 * 2 * batch * cached  # keys and values, 32 layers, 8 heads of 128, FP16
    weights = model.parameters.m_as("count") * 2
    seconds = (kv + weights) / gpu.memory.bandwidth.m_as("byte/s")
    assert r.ttft.m_as("s") == pytest.approx(seconds + gpu.dispatch_tax.m_as("s"))


def test_partial_node_failure_rate_warns():
    from mlsysim.core.units import Q_
    from mlsysim.solvers import SeriesFailureModel

    nic = {"nic": Q_(100_000, "hour")}
    with pytest.warns(UserWarning, match="whole nodes"):
        SeriesFailureModel().solve(12, 8, nic, {"nic": 1})
    assert SeriesFailureModel().solve(16, 8, nic, {"nic": 1}).mtbf.m_as("hour") == pytest.approx(50_000)


def test_zero_exposure_budget_allows_no_reads():
    from mlsysim.physics import calc_injection_exposure, calc_injection_read_budget

    assert calc_injection_read_budget(1e-16, 0) == 0
    for target in (1e-12, 0.19, 0.9999999999999999):
        reads = calc_injection_read_budget(0.1 if target > 0.1 else 1e-14, target)
        q = 0.1 if target > 0.1 else 1e-14
        assert calc_injection_exposure(q, reads) <= target * (1 + 1e-9)


def test_undefined_statistics_name_the_reason():
    from mlsysim.physics import calc_cohens_kappa, calc_cost_per_accepted, calc_two_proportion_z, calc_welch_interval

    for call in (
        lambda: calc_cohens_kappa(1.5, 0.5),
        lambda: calc_cost_per_accepted(1, 0),
        lambda: calc_two_proportion_z(1, 1, 10, 10),
        lambda: calc_welch_interval(1, 0, 10, 1, 0, 10, 0.95),
    ):
        with pytest.raises(ValueError):
            call()


def test_misspelled_or_out_of_range_inputs_raise():
    from mlsysim import Hardware
    from mlsysim.engine.config import load_config
    from mlsysim.solvers import EfficiencyModel

    with pytest.raises(ValueError, match="workload_type"):
        EfficiencyModel().solve(Models.Language.Llama3_8B, Hardware.Cloud.H100, workload_type="pooling")
    good = {"model": "ResNet50", "hardware": "H100"}
    load_config(good)
    for bad in ({"batchsize": 8}, {"batch_size": -3}, {"precision": "zz"}, {"efficiency": -7}):
        with pytest.raises(ValueError):
            load_config({**good, **bad})


def test_h100_pcie_int8_and_fp8_double_its_fp16_rate():
    from mlsysim import Hardware

    card = Hardware.Cloud.H100_PCIe
    fp16 = card.peak_for_precision("fp16").magnitude
    for name in ("fp8", "int8"):
        assert card.peak_for_precision(name).magnitude == pytest.approx(2 * fp16, rel=0.001)


def test_context_beyond_the_model_limit_warns():
    from mlsysim import Hardware
    from mlsysim.solvers import ServingModel

    model = Models.Language.Llama3_8B
    assert model.context_length
    with pytest.warns(UserWarning, match="exceeds"):
        ServingModel().solve(model, Hardware.Cloud.H100, seq_len=model.context_length + 1)
