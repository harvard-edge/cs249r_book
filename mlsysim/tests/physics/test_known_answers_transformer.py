import math

from pytest import approx

import mlsysim.physics.transformer as subject
from mlsysim import Q_


def test_calc_attention_crossover():
    # Four 6x6 maps and two 6x18 maps cost 360 MACs per token, each key costs 12.
    assert subject.calc_attention_crossover(6, 3, 4) == 360 / 12


def test_calc_online_softmax():
    # Exponentials are proportional to 2, 3, 7. Normalize against the last maximum.
    rows = subject.calc_online_softmax([math.log(x) for x in (2, 3, 7)], [5, -4, 6], 2)
    assert rows[-1]["sum"] == approx(12 / 7)
    assert rows[-1]["output"] == approx((10 - 12 + 42) / 7)
    assert rows[-1]["rescale"] == approx(3 / 7)


def test_calc_score_matrix_intensity():
    # Eight MACs per score, with a two-byte write and read.
    assert subject.calc_score_matrix_intensity(8, Q_(2, "byte")).m_as("flop/byte") == approx(16 / 4)
