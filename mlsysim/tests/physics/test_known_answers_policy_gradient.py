"""Independent examples for policy gradient."""

import pytest

from mlsysim.physics.policy_gradient import calc_ratio_clip_room


def test_calc_ratio_clip_room():
    result = calc_ratio_clip_room(0.4, 0.15)
    # Forty outcomes per hundred may gain six more.
    assert result == pytest.approx((0.46, 0.06))
