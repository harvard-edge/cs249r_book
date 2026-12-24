import math

from pytest import approx

import mlsysim.physics.fine_tuning as subject


def test_calc_preference_pair():
    # Preferred odds fall from 2 to 1/2. Squaring the relative odds gives 1:16.
    pair = subject.calc_preference_pair(math.log(0.2), math.log(0.6), math.log(0.4), math.log(0.3), 2)
    assert pair[3:] == approx((1 / 17, math.log(17), 16 / 17, 32 / 17))
