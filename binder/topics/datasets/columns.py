"""A dataset's rows, and the ``# Columns:`` lines that describe them."""

from __future__ import annotations

import csv
import datetime as dt
import math
import re
from typing import Any, Iterator

from binder.topics.check import Finding
from binder.topics.datasets.files import Dataset, placeholder, word_count

_NOT_A_UNIT = {"unit", "units", "value", "values", "?"}


def rows(dataset: Dataset) -> list[tuple[int, list[str]]]:
    """Return the column names and every row after them, each with its line number."""
    lines = dataset.page.file.read_text(encoding="utf-8").splitlines()[len(dataset.notes) :]
    reader = csv.reader(lines)
    return [(len(dataset.notes) + reader.line_num, row) for row in reader]


def column_problems(dataset: Dataset) -> Iterator[Finding]:
    """Report a table with gaps, and columns that are described wrongly or not at all."""
    table = rows(dataset)
    gaps = list(_gaps(dataset, table))
    yield from gaps
    for line in dataset.series.malformed_column_lines:
        yield _finding(
            dataset,
            next(i for i, note in enumerate(dataset.notes, 1) if note.endswith(line)),
            "series_invalid_column_spec",
            f"has the column line {line!r}, not 'name: type [unit] — description'.",
        )
    for column in dataset.series.column_schema:
        yield from _description_problems(dataset, column)
    if not dataset.field("Columns") or dataset.series.malformed_column_lines:
        return

    described = [column.name for column in dataset.series.column_schema]
    if described != list(dataset.series.columns):
        yield _finding(
            dataset,
            dataset.line_of("Columns"),
            "series_column_mismatch",
            f"describes the columns {described} but has {list(dataset.series.columns)}.",
        )
    elif not gaps:
        yield from _type_problems(dataset, table)


def _gaps(dataset: Dataset, table: list[tuple[int, list[str]]]) -> Iterator[Finding]:
    """Report missing rows, names, and cells."""
    header_line = len(dataset.notes) + 1
    if len(table) < 2 or not table[0][1]:
        yield _finding(dataset, header_line, "series_empty_rows", "has no rows of data.")
        return
    names = table[0][1]
    if len(set(names)) < len(names) or not all(name.strip() for name in names):
        yield _finding(
            dataset,
            header_line,
            "series_empty_rows",
            f"has blank or repeated column names: {names}.",
        )
        return
    for line, row in table[1:]:
        if len(row) != len(names):
            yield _finding(
                dataset,
                line,
                "series_ragged_row",
                f"has a row with {len(row)} cells under {len(names)} column names.",
            )
            return
    for index, name in enumerate(names):
        if not any(row[index].strip() for _, row in table[1:]):
            yield _finding(
                dataset, header_line, "series_empty_column", f"has nothing in column {name!r}."
            )


def _description_problems(dataset: Dataset, column: Any) -> Iterator[Finding]:
    """Report an unknown type, a unit that is not one, or a description that says nothing."""
    line = dataset.line_of_column(column.name)
    if column.type not in _TYPES:
        yield _finding(
            dataset,
            line,
            "series_invalid_column_spec",
            f"gives column {column.name!r} the type {column.type!r}, not {', '.join(_TYPES)}.",
        )
    if column.unit.lower() in _NOT_A_UNIT or placeholder(column.unit):
        yield _finding(
            dataset,
            line,
            "series_placeholder_metadata",
            f"gives column {column.name!r} the unit [{column.unit}].",
        )
    if placeholder(column.description):
        yield _finding(
            dataset,
            line,
            "series_placeholder_metadata",
            f"describes column {column.name!r} as {column.description!r}.",
        )
    elif word_count(column.description) < 3 or _same_words(column.description, column.name):
        yield _finding(
            dataset,
            line,
            "series_vacuous_metadata",
            f"describes column {column.name!r} only as {column.description!r}.",
        )


def _type_problems(dataset: Dataset, table: list[tuple[int, list[str]]]) -> Iterator[Finding]:
    """Report the first cell of each column that is not of the column's type."""
    for index, column in enumerate(dataset.series.column_schema):
        fits = _TYPES.get(column.type, _is_string)
        for line, row in table[1:]:
            if row[index] and not fits(row[index]):
                yield _finding(
                    dataset,
                    line,
                    "series_column_type_mismatch",
                    f"has {row[index]!r} in column {column.name!r}, whose type is {column.type}.",
                )
                break


def _same_words(description: str, name: str) -> bool:
    return description.strip().lower().replace(" ", "_") == name.lower()


def _is_integer(cell: str) -> bool:
    return bool(re.fullmatch(r"-?\d+", cell))


def _is_number(cell: str) -> bool:
    try:
        return math.isfinite(float(cell))
    except ValueError:
        return False


def _is_string(cell: str) -> bool:
    return True


def _is_boolean(cell: str) -> bool:
    return cell in ("True", "False", "true", "false")


def _is_date(cell: str) -> bool:
    return bool(re.fullmatch(r"\d{4}-\d{2}-\d{2}", cell)) and _parses(dt.date, cell)


def _is_datetime(cell: str) -> bool:
    return bool(re.search(r"[T ]", cell)) and _parses(dt.datetime, cell.replace("Z", "+00:00"))


def _parses(kind: type[dt.date], cell: str) -> bool:
    try:
        kind.fromisoformat(cell)
    except ValueError:
        return False
    return True


_TYPES = {
    "integer": _is_integer,
    "number": _is_number,
    "string": _is_string,
    "boolean": _is_boolean,
    "date": _is_date,
    "datetime": _is_datetime,
}


def _finding(dataset: Dataset, line: int, code: str, message: str) -> Finding:
    lines = dataset.page.file.read_text(encoding="utf-8").splitlines()
    return Finding(
        line=line,
        code=code,
        message=f"{dataset.name} {message}",
        context=lines[line - 1][:140] if line <= len(lines) else "",
    )
