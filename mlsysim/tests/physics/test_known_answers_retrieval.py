import math
import statistics
from itertools import product

from pytest import approx

import mlsysim.physics.retrieval as retrieval
from mlsysim.core.units import Q_


def test_bm25_idf():
    # Smoothed matching mass is 2.5 out of 10.
    assert retrieval.calc_bm25_idf(9, 2) == approx(math.log(10 / 2.5))


def test_bm25_length_normalizer():
    # Triple length adds two quarter penalties to the baseline.
    assert retrieval.calc_bm25_length_normalizer(60, 20, 2, 0.25) == approx(2 * 1.5)


def test_bm25_term_score():
    # Frequency four reaches four sevenths of the ceiling of fifteen.
    assert retrieval.calc_bm25_term_score(5, 4, 60, 20, 2, 0.25) == approx(15 * 4 / 7)


def test_vectors_in_budget():
    # The link delivers 60 bytes, with 16 bytes per vector.
    args = (8, Q_(2, "byte"))
    assert retrieval.calc_vectors_in_budget(Q_(3, "ms"), Q_(20, "kB/s"), *args) == approx(60 / 16)


def test_bandwidth_fit_through_origin():
    # At half a second per byte the residuals +2 and -1 are orthogonal to (8,16).
    assert retrieval.calc_bandwidth_fit_through_origin([8, 16], [6, 7]) == approx(2)


def test_word_overlap():
    # Red and blue are shared. Gold, gray and pink occur on one side each.
    assert retrieval.calc_word_overlap("Red, red blue gold", "BLUE! red gray pink") == (2, 5, 3, 4)


def test_lsh_candidate_probability():
    # Enumerate two bands of three independent fair matches.
    hits = sum(all(row[:3]) or all(row[3:]) for row in product([False, True], repeat=6))
    assert retrieval.calc_lsh_candidate_probability(0.5, 2, 3) == approx(hits / 64)


def test_lsh_threshold():
    # A quarter similarity matches both rows once in sixteen bands.
    assert retrieval.calc_lsh_threshold(16, 2) == approx(0.25)


def test_minhash_standard_error():
    # Four hashes with one matching outcome among four equally likely choices.
    samples = [row.count(2) / 4 for row in product(range(4), repeat=4)]
    assert retrieval.calc_minhash_standard_error(0.25, 4) == approx(statistics.pstdev(samples))
