
from pytest import approx

import mlsysim.physics.economics as economics
from mlsysim.core.units import Q_


def test_payback_period():
    # Two years recover 800 dollars and six months recover the remaining 200.
    period = economics.calc_payback_period(Q_(1000, "dollar"), Q_(400, "dollar/year"))
    assert period.to("year").magnitude == approx(2.5)
