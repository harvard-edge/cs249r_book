"""Electrical and thermal balances."""

import pytest

from mlsysim import Q_
from mlsysim.engine.solvers.facility import CoolantFlowModel, PowerTransientModel


def test_power_transient():
    # 200 W at 10 V adds 20 A. At 5 A/us, each nH drops 5 mV.
    result = PowerTransientModel().solve(
        Q_(280, "W"), Q_(80, "W"), Q_(10, "V"), Q_(3, "nH"), {"fast": Q_(4, "us"), "slow": Q_(8, "us")}, 50, Q_(2, "ms")
    )
    assert result.droop["fast"].m_as("mV") == pytest.approx(15)
    assert result.droop_share["slow"] == pytest.approx(0.0075 / 10)
    # The fleet adds 10 kW in two milliseconds.
    assert result.ramp_rate.m_as("MW/s") == pytest.approx(5)


def test_coolant_flow():
    # Each kg of air carries 10050 J. Three kg occupy 2.5 cubic meters.
    result = CoolantFlowModel().solve(Q_(30150, "W"), Q_(10, "K"), "air")
    assert result.mass_flow.m_as("kg/s") == pytest.approx(3)
    assert result.volume_flow.m_as("liter/s") == pytest.approx(2500)
