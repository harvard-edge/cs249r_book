import numpy as np
from pytest import approx

import mlsysim.physics.robotics.kinematics as subject
from mlsysim import Q_


def test_calc_two_link_singular_values():
    # Horizontal 3 m arm and vertical 2 m forearm. Rotate each lever by 90 degrees.
    expected = np.linalg.svd([[-2, -2], [3, 0]], compute_uv=False)
    axes = subject.calc_two_link_singular_values(Q_(3, "m"), Q_(200, "cm"), Q_(90, "degree"))
    assert [x.m_as("m") for x in axes] == approx(expected)
