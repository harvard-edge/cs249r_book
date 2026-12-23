"""Aligning pipe tables."""

from binder.topics.tables.format import align_tables

RAGGED = "| **A** | N | C |\n|:--|--:|:-:|\n| long cell | 1 | x |\n| b |"
ALIGNED = (
    "| **A**     |   N |  C  |\n"
    "|:----------|----:|:---:|\n"
    "| long cell |   1 |  x  |\n"
    "| b         |     |     |"
)


def test_columns_line_up_and_missing_cells_are_added():
    assert align_tables(f"Text\n\n{RAGGED}\n\nMore") == (f"Text\n\n{ALIGNED}\n\nMore", 1)


def test_an_aligned_table_is_left_alone():
    assert align_tables(ALIGNED) == (ALIGNED, 0)


def test_code_blocks_and_rows_without_a_separator_are_left_alone():
    text = f"```\n{RAGGED}\n```\n\n| not | a table |\n"
    assert align_tables(text) == (text, 0)
