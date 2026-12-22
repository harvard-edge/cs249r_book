"""Shared format and trend facts that several chapters read (added 2026-12-20).

Before these entries existed, chapters typed the same values separately (TF32's
19 bits, FP4's 4 bits, the 45 nm Horowitz node, Moore's two-year cadence, Gopher's
280 billion parameters), so one chapter could drift from another unnoticed.
"""

import re

import pytest

from mlsysim import Hardware, Literature, Models
from mlsysim.core.units import (
    BYTES_FP16,
    BYTES_FP32,
    BYTES_FP64,
    FLOAT_FORMAT_BITS,
    FP4_FORMAT_BITS,
    FP8_FORMAT_BITS,
    float_format_width,
)


@pytest.mark.parametrize(
    "layout, bits",
    [
        (FLOAT_FORMAT_BITS["fp64"], 64),
        (FLOAT_FORMAT_BITS["fp32"], 32),
        (FLOAT_FORMAT_BITS["tf32"], 19),
        (FLOAT_FORMAT_BITS["bf16"], 16),
        (FLOAT_FORMAT_BITS["fp16"], 16),
        (FP8_FORMAT_BITS["e4m3"], 8),
        (FP8_FORMAT_BITS["e5m2"], 8),
        (FP4_FORMAT_BITS["e2m1"], 4),
    ],
)
def test_float_format_width_adds_the_sign_bit(layout, bits):
    assert float_format_width(layout) == bits


def test_storage_widths_agree_with_layouts():
    # TF32 is the exception: 19 compute bits held in 32-bit storage.
    assert BYTES_FP64.m_as("byte") * 8 == float_format_width(FLOAT_FORMAT_BITS["fp64"])
    assert BYTES_FP32.m_as("byte") * 8 == float_format_width(FLOAT_FORMAT_BITS["fp32"])
    assert BYTES_FP16.m_as("byte") * 8 == float_format_width(FLOAT_FORMAT_BITS["fp16"])
    assert float_format_width(FLOAT_FORMAT_BITS["tf32"]) < BYTES_FP32.m_as("byte") * 8


def test_op_energy_process_node_matches_its_name():
    for name in dir(Hardware.Tech.Op):
        entry = getattr(Hardware.Tech.Op, name)
        if not hasattr(entry, "energy"):
            continue
        node = re.search(r"\((\d+) nm\)", entry.name)
        assert node, entry.name
        assert entry.process_node.m_as("nm") == int(node.group(1)), entry.name


def test_horowitz_entries_are_45_nm():
    assert Hardware.Tech.Op.FlopFp32.process_node.m_as("nm") == 45
    assert Hardware.Tech.Op.AddInt8.process_node.m_as("nm") == 45


def test_transistors_per_chip_double_every_two_years():
    period = Hardware.Tech.Trend.TransistorsPerChip.doubling_period
    assert period.m_as("year") == 2
    assert period.m_as("month") == pytest.approx(24)


def test_ai_compute_doubling_months():
    assert Literature.TrainingRuns.AiComputeDoublingMonths == pytest.approx(3.4)


def test_gopher_specification():
    gopher = Models.Language.Gopher_280B
    assert gopher.parameters.m_as("param") == 280e9
    assert gopher.training_tokens.m_as("count") == 300e9
    assert gopher.layers == 80
    assert gopher.hidden_dim == 16384
    assert gopher.heads == 128
    assert gopher.release_year == 2021
    assert gopher.inference_flops.m_as("flop") == 2 * gopher.parameters.m_as("param")
