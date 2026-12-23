"""The ``# Key: value`` lines that say where a dataset's numbers came from."""

from __future__ import annotations

import datetime as dt
import re
from typing import Iterator, Optional

from binder.topics.check import Finding
from binder.topics.datasets.files import Dataset, placeholder, reassurance, word_count

REQUIRED = {
    "Figures": "series_missing_figures",
    "Source": "series_missing_source",
    "Locator": "series_missing_locator",
    "URL": "series_missing_url",
    "License": "series_missing_license",
    "Verified": "series_missing_verified",
    "Epistemic": "series_missing_epistemic",
    "Method": "series_missing_method",
    "Columns": "series_missing_columns",
}
FILLED_IN = ("Source", "Locator", "URL", "License", "Epistemic", "Method", "Computation", "Notes")
STATUSES = ("measured", "modeled", "assumed", "constructed")
METHODS = ("transcribed", "digitized", "scripted", "derived")
EARLIEST = dt.date(2020, 1, 1)

_URL = re.compile(r"https?://[^\s/$.?#]\S*", re.IGNORECASE)
_DUMMY_HOST = re.compile(
    r"https?://(?:[^/]+\.)?(?:example\.(?:com|org|net)|localhost|127\.0\.0\.1|0\.0\.0\.0)\b",
    re.IGNORECASE,
)


def header_problems(dataset: Dataset) -> Iterator[Finding]:
    """Report header lines that are missing, were never filled in, or say too little."""
    for key, code in REQUIRED.items():
        if not dataset.field(key):
            yield _finding(dataset, key, code, f"has no '# {key}:' line.")
    if not dataset.field("Computation") and not dataset.field("Notes"):
        yield _finding(
            dataset,
            "Notes",
            "series_missing_computation_or_notes",
            "has neither a '# Computation:' nor a '# Notes:' line.",
        )

    for number, line in enumerate(dataset.notes, 1):
        if word := reassurance(line):
            yield Finding(
                line=number,
                code="series_banned_reassurance_word",
                message=f"{dataset.name} says {word!r} instead of how the numbers were obtained.",
                context=line[:140],
            )
            break

    for key in FILLED_IN:
        if word := placeholder(dataset.field(key)):
            yield _finding(
                dataset, key, "series_placeholder_metadata", f"has {word!r} in its '# {key}:' line."
            )
    for key, problem in _RULES.items():
        value = dataset.field(key)
        if value and not placeholder(value) and (found := problem(value)):
            code, message = found
            yield _finding(dataset, key, code, message)

    explained = f"{dataset.field('Computation')} {dataset.field('Notes')}"
    if explained.strip() and word_count(explained) < 6:
        yield _finding(
            dataset,
            "Computation" if dataset.field("Computation") else "Notes",
            "series_vacuous_metadata",
            "explains its rows in fewer than 6 words.",
        )


def _verified(value: str) -> Optional[tuple[str, str]]:
    try:
        date = dt.date.fromisoformat(value)
    except ValueError:
        return "series_invalid_verified", f"has the date {value!r}, which is not YYYY-MM-DD."
    today = dt.date.today()
    if EARLIEST <= date <= today:
        return None
    return (
        "series_invalid_verified",
        f"was verified on {value}, which is not between {EARLIEST} and {today}.",
    )


def _epistemic(value: str) -> Optional[tuple[str, str]]:
    if _first_word(value) not in STATUSES:
        return "series_invalid_epistemic", f"must start '# Epistemic:' with {_either(STATUSES)}."
    if word_count(value) < 3:
        return "series_vacuous_metadata", f"does not say what was {_first_word(value)}."
    return None


def _method(value: str) -> Optional[tuple[str, str]]:
    if _first_word(value) in METHODS:
        return None
    return "series_invalid_method", f"must start '# Method:' with {_either(METHODS)}."


def _locator(value: str) -> Optional[tuple[str, str]]:
    if word_count(value) >= 2 and len(value) >= 8:
        return None
    return (
        "series_vacuous_metadata",
        "does not name the table, figure, page, or file of its source.",
    )


def _url(value: str) -> Optional[tuple[str, str]]:
    if not _URL.fullmatch(value):
        return "series_invalid_url", f"has {value!r}, which is not one http(s) address."
    if _DUMMY_HOST.match(value):
        return "series_placeholder_metadata", f"has the made-up address {value}."
    return None


def _sha256(value: str) -> Optional[tuple[str, str]]:
    if re.fullmatch(r"[0-9a-f]{64}", value):
        return None
    return "series_invalid_sha256", "has an '# Upstream-SHA256:' that is not 64 hex digits."


_RULES = {
    "Verified": _verified,
    "Epistemic": _epistemic,
    "Method": _method,
    "Locator": _locator,
    "URL": _url,
    "Upstream-SHA256": _sha256,
}


def _first_word(value: str) -> str:
    return re.split(r"[\s(;,:]+", value, maxsplit=1)[0].lower()


def _either(words: tuple[str, ...]) -> str:
    return ", ".join(words[:-1]) + f", or {words[-1]}"


def _finding(dataset: Dataset, key: str, code: str, message: str) -> Finding:
    line = dataset.line_of(key)
    return Finding(
        line=line,
        code=code,
        message=f"{dataset.name} {message}",
        context=dataset.notes[line - 1][:140] if dataset.notes else "",
    )
