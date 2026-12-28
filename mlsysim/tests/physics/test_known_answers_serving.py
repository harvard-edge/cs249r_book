
from pytest import approx, mark, raises

import mlsysim.physics.serving as serving
from mlsysim.core.units import Q_


def test_batch_knee():
    # Two and a half requests fill the five millisecond fixed interval.
    assert serving.calc_batch_knee(Q_(5, "ms"), Q_(2000, "us")) == approx(2.5)


def test_batch_throughput_share():
    # Three completions in eleven ms versus a ceiling of five in ten ms.
    assert serving.calc_batch_throughput_share(3, Q_(5, "ms"), Q_(2, "ms")) == approx((3 / 11) / (5 / 10))


def test_prefix_hit_rate_weights_tokens():
    requests = [(8192, 4096), (32768, 0)]
    assert serving.calc_prefix_hit_rate(requests) == approx(0.1)
    assert serving.calc_prefix_hit_rate([(0, 0), (5, 5)]) == 1


@mark.parametrize("requests", [[], [(0, 0)], [(4, 5)], [(1, -1)], [(1.5, 1)]])
def test_prefix_hit_rate_rejects_invalid_counts(requests):
    with raises(ValueError):
        serving.calc_prefix_hit_rate(requests)


def test_padding_waste_fraction():
    # Padding adds six and three empty slots across three rows of eight.
    assert serving.calc_padding_waste_fraction([2, 5, 8]) == approx((6 + 3) / 24)
