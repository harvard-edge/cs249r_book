
from pytest import approx

import mlsysim.physics.serving as serving
from mlsysim.core.units import Q_


def test_batch_knee():
    # Two and a half requests fill the five millisecond fixed interval.
    assert serving.calc_batch_knee(Q_(5, "ms"), Q_(2000, "us")) == approx(2.5)


def test_batch_throughput_share():
    # Three completions in eleven ms versus a ceiling of five in ten ms.
    assert serving.calc_batch_throughput_share(3, Q_(5, "ms"), Q_(2, "ms")) == approx((3 / 11) / (5 / 10))


def test_padding_waste_fraction():
    # Padding adds six and three empty slots across three rows of eight.
    assert serving.calc_padding_waste_fraction([2, 5, 8]) == approx((6 + 3) / 24)
