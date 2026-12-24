"""Independent examples for retrieval."""

import math
from types import SimpleNamespace

import pytest

from mlsysim import Q_
from mlsysim.engine.solvers.retrieval import AnnFootprintModel, Bm25PairModel, ExactScanFloorModel


def test_bm25_pair():
    result = Bm25PairModel().solve(99, 12, 100, 50, 2, 200, 3, 2, 0.5)
    # Smoothed prevalence is one eighth. Half and double length give saturation weights 6/3.5 and 9/6.
    assert result.short_score == pytest.approx(math.log(8) * 12 / 7)
    assert result.long_score == pytest.approx(math.log(8) * 1.5)


def test_exact_scan_floor():
    host = SimpleNamespace(
        memory=SimpleNamespace(bandwidth=Q_(20, "byte/ms")), compute=SimpleNamespace(peak_flops=Q_(500, "flop/ms"))
    )
    result = ExactScanFloorModel().solve(host, 100, 8, Q_(2, "byte"), 3, 25, Q_(5, "ms"))
    # A 20 byte/ms stream reads 1600 bytes in 80 ms. A 100 byte budget fits six rows plus four bytes.
    assert result.stream_time.m_as("ms") == pytest.approx(80)
    assert result.budget_vectors == pytest.approx(6.25)
    assert result.filtered_time.m_as("ms") == pytest.approx(20)
    host.memory.bandwidth = Q_(40, "byte/ms")
    faster = ExactScanFloorModel().solve(host, 100, 8, Q_(2, "byte"))
    assert faster.stream_time < result.stream_time


def test_ann_footprint():
    result = AnnFootprintModel().solve(10, 24, Q_(4, "byte"), 3, Q_(8, "byte"), 6, 32, Q_(2, "byte"), Q_(4, "byte"))
    # Each row has 96 raw and 24 link bytes or 12 code bytes. Six tables each need 128 bytes.
    assert result.graph_total.m_as("byte") == pytest.approx(1200)
    assert result.compression == pytest.approx(8)
    assert result.lookup_table.m_as("byte") == pytest.approx(768)
