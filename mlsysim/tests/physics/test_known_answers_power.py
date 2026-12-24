
from pytest import approx

import mlsysim.physics.power as power
from mlsysim.core.units import Q_


def test_inductive_droop():
    # Six nanohenries gaining ten amps requires sixty volt-nanoseconds.
    drop = power.calc_inductive_droop(Q_(6, "nH"), Q_(10, "A"), Q_(4, "ns"))
    assert drop.to("V").magnitude == approx(60 / 4)
