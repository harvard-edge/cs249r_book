import math

from pytest import approx

import mlsysim.physics.neural as subject


def test_calc_dense_params():
    # Five hidden neurons store four scalars each and two outputs store six each.
    assert subject.calc_dense_params([3, 5, 2]) == 5 * 4 + 2 * 6


def test_calc_dense_macs():
    # Count incoming edges once per neuron, excluding bias additions.
    assert subject.calc_dense_macs([3, 5, 2]) == sum([3] * 5 + [5] * 2)


def test_calc_sigmoid_slope():
    # At odds 3:1 the Bernoulli variance is 3/16.
    assert subject.calc_sigmoid_slope(math.log(3)) == approx(3 / 16)


def test_calc_cross_entropy():
    # An eighth carries three bits of surprise, converted to nats.
    assert subject.calc_cross_entropy(0.125) == approx(3 * math.log(2))


def test_calc_relu():
    # Rectification clips the negative half and preserves the positive half.
    assert [subject.calc_relu(x) for x in (-4, 2.5)] == [0, 2.5]
