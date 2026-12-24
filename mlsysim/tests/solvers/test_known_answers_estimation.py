"""Independent examples for estimation."""

import pytest

from mlsysim import Q_
from mlsysim.engine.solvers.estimation import (
    EpochGapModel,
    FreeSpaceExpiryModel,
    FrozenTransformModel,
    SensorBiasDriftModel,
)


def test_free_space_expiry():
    result = FreeSpaceExpiryModel().solve(
        Q_(250, "mm"),
        Q_(40, "mm"),
        Q_(20, "mm"),
        Q_(30, "mm"),
        Q_(2, "m/s"),
        Q_(25, "ms"),
        Q_(20, "ms"),
        Q_(3, "m/s"),
        Q_(6, "m/s**2"),
        Q_(50, "ms"),
        Q_(80, "ms"),
    )
    # 200 mm buys 100 ms ahead, leaving 75 ms. Side clearance is exhausted. Stopping takes 550 ms including delay.
    assert result.frames_bridged == pytest.approx(3.75)
    assert result.horizon_abreast.m_as("ms") == pytest.approx(0)
    assert result.walker_intrusion.m_as("m") == pytest.approx(1.1)


def test_epoch_gap():
    result = EpochGapModel().solve(Q_(25, "ms"), Q_(8, "ms"), Q_(3, "m/s"))
    # Reversed timestamps still span 17 ms at three mm per ms.
    assert result.travel.m_as("mm") == pytest.approx(51)


def test_sensor_bias_drift():
    result = SensorBiasDriftModel().solve(Q_(50, "mm"), Q_(3, "mm/s"), Q_(4, "s"))
    # Twelve of the fifty millimeters come from accumulated bias.
    assert result.true_value.m_as("mm") == pytest.approx(38)
    assert result.lost_share == pytest.approx(12 / 50)


def test_frozen_transform():
    result = FrozenTransformModel().solve(Q_(3, "m/s"), Q_(20, "ms"), Q_(40, "mm"), Q_(4, "ms"), Q_(7, "ms"))
    # Five apparently fresh updates each hide 12 mm of travel.
    assert result.error.m_as("mm") == pytest.approx(60)
    assert result.passes_freshness is True
    assert result.exceeds_tolerance is True
