"""Independent examples for fine tuning."""

import math

import pytest

from mlsysim.engine.solvers.fine_tuning import PreferencePairModel


def test_preference_pair():
    result = PreferencePairModel().solve(-2, -5, -6, -4, 0.4)
    # The relative odds improve by exp(5), giving scaled odds exp(2) versus even odds initially.
    assert result.loss == pytest.approx(math.log1p(math.exp(-2)))
    assert result.initial_loss == pytest.approx(math.log(2))
