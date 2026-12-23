"""Percent signs in tables."""

from binder.topics.math.format import percent_symbols


def test_percent_becomes_a_symbol_in_tables_only():
    text = "It is 5 percent.\n\n| A | B |\n|---|---|\n| 5 percent | 3–4 Percent |\n"
    fixed = text.replace("| 5 percent | 3–4 Percent |", "| 5% | 3–4% |")
    assert percent_symbols(text) == fixed
    assert percent_symbols(fixed) == fixed


def test_line_endings_code_and_other_words_stay():
    text = "| A |\r\n|---|\r\n| 5 percentage points |\r\n\r\n```\n| 5 percent |\n```\n"
    assert percent_symbols(text) == text
