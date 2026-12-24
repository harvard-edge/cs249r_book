from pytest import approx

import mlsysim.physics.robotics.assurance as subject


def test_calc_rule_of_three_bound():
    # Three possible failures among 60 trials give five percent.
    assert subject.calc_rule_of_three_bound(60) == approx(0.05)


def test_calc_rule_of_three_trials():
    # Eight failures per hundred allow three in 37.5 trials before rounding.
    assert subject.calc_rule_of_three_trials(0.92) == approx(37.5)
