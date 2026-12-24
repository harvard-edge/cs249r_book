from pytest import approx

import mlsysim.physics.layers as subject


def test_calc_receptive_field():
    # Trace all input offsets through three five-tap filters.
    offsets = {a + b + c for a in range(5) for b in range(5) for c in range(5)}
    assert subject.calc_receptive_field(3, 5) == len(offsets)


def test_calc_layers_for_receptive_field():
    # Widths grow through 5, 9, 13. Ten needs the third layer.
    assert subject.calc_layers_for_receptive_field(10, 5) == 3
    assert subject.calc_layers_for_receptive_field(9, 5) == 2


def test_calc_separable_cost_fraction():
    # Per input channel, one nine-tap filter and five mixes replace five filters.
    assert subject.calc_separable_cost_fraction(3, 5) == approx((9 + 5) / 45)


def test_calc_gradient_product():
    # Three halvings leave an eighth.
    assert subject.calc_gradient_product(0.5, 3) == 0.125
