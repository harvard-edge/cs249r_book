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
