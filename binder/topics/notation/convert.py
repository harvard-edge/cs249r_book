r"""Replace raw symbols with macros. Used by ``binder notation assign`` and ``apply``.

An edit is a dictionary: a ``site`` from ``binder notation report --json`` plus the
``macro`` to write there. Nothing is guessed: a site without exactly one answer is returned
to the person or model that chose the macros.
"""

from __future__ import annotations

from collections import defaultdict
from itertools import accumulate
from typing import Any

from binder.topics.notation.latex import (
    normalized,
    read_group,
    skip_space,
    tokenize,
    without_space,
)
from binder.topics.notation.markdown import chapter_math
from binder.topics.notation.raw_symbols import is_position
from binder.topics.notation.symbols import Registry

Edit = dict[str, Any]


def choose_macros(
    report: dict[str, Any], glossary: dict[str, Any], registry: Registry
) -> dict[str, list[Edit]]:
    """Match each site in a report to the glossary row for its symbol and line.

    A retired macro name gets its current name unless a row claims it. The result also
    lists the sites that match no row, those that match several, and those outside body text.
    """
    result: dict[str, list[Edit]] = {
        "assignments": [],
        "unresolved": [],
        "ambiguous": [],
        "not_body": [],
    }
    for section in report["sections"]:
        for site in section["sites"]:
            site = dict(site, section=section["heading"])
            if site["source"] != "body":
                result["not_body"].append(site)
                continue
            rows = _matching_rows(site, glossary.get("rows", []))
            if len(rows) == 1:
                row = rows[0]
                site |= {
                    "macro": row["macro"],
                    "via": "glossary",
                    "meaning": row.get("meaning", ""),
                }
                result["assignments"].append(site)
            elif rows:
                site["options"] = [row["macro"] for row in rows]
                result["ambiguous"].append(site)
            elif site["kind"] == "alias":
                site |= {"macro": registry.canonical(site["raw"].lstrip("\\")), "via": "alias"}
                result["assignments"].append(site)
            else:
                result["unresolved"].append(site)
    return result


def replace_symbols(text: str, edits: list[Edit], registry: Registry) -> tuple[str, list[str]]:
    """Return the page with each edit made, and why any edit was refused.

    An edit is refused if the page no longer has the raw symbol at that position.
    """
    spans = {(m.line, m.column): m for m in chapter_math(text) if m.source == "body"}
    line_starts = [0, *accumulate(len(line) + 1 for line in text.split("\n"))]
    by_span: dict[tuple[int, int], list[Edit]] = defaultdict(list)
    for edit in edits:
        by_span[edit["line"], edit["col"]].append(edit)
    refused, changes = [], []
    for (line, column), group in by_span.items():
        math = spans.get((line, column))
        if math is None:
            refused.append(f"line {line} col {column}: no body math span starts here")
            continue
        tokens = tokenize(math.text)
        offsets = [0, *accumulate(map(len, tokens))]
        first = line_starts[line - 1] + column - 1 + (2 if math.display else 1)
        done = 0
        for edit in sorted(group, key=lambda edit: edit["token_start"]):
            start, end = edit["token_start"], edit["token_end"]
            found = "".join(tokens[start:end])
            if normalized(found) != normalized(edit["raw"]):
                refused.append(
                    f"line {line}: expected {edit['raw']!r} at tokens {start}-{end}, found {found!r}"
                )
                continue
            new, end = _replacement(tokens, start, end, edit["macro"].lstrip("\\"), registry)
            if start < done:
                refused.append(f"line {line}: assignments overlap at tokens {start}-{end}")
                continue
            done = end
            changes.append((first + offsets[start], first + offsets[end], new))
    for start, end, new in sorted(changes, reverse=True):
        text = text[:start] + new + text[end:]
    return text, refused


def _matching_rows(site: Edit, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return the glossary rows for a site, by exact position if any row gives one."""
    rows = [row for row in rows if (row.get("symbol") or row.get("glyph")) == site["raw"]]
    position = ("line", "col", "token_start")
    exact = [
        row
        for row in rows
        if any(all(at[key] == site[key] for key in position) for at in row.get("sites", []))
    ]
    return exact or [row for row in rows if site["line"] in row.get("lines", [])]


def _replacement(
    tokens: list[str], start: int, end: int, macro: str, registry: Registry
) -> tuple[str, int]:
    """Return what to write for the symbol at ``start``, and the end of what it replaces."""
    if macro == "Glyph":
        return f"\\Glyph{{{''.join(tokens[start:end]).strip()}}}", end
    symbol = registry.get(macro)
    index = ""
    if symbol:
        whole = _end_of(symbol.latex, tokens, start)
        if whole > end:  # a macro for P_t replaces the subscript too
            end = whole
        elif whole:  # a macro for A keeps the index in A_{i0}
            index = _index(tokens[whole:end], registry)
    needs_space = not index and end < len(tokens) and tokens[end][0].isalpha()
    return f"\\{macro}{index}{' ' if needs_space else ''}", end


def _end_of(latex: str, tokens: list[str], start: int) -> int:
    """Return the end of the longest run from ``start`` that reads ``latex``, or 0."""
    want, read, best = normalized(latex), "", 0
    for i in range(start, len(tokens)):
        read += tokens[i]
        if normalized(read) == want and not tokens[i].isspace():
            best = i + 1
        if len(read) > 2 * len(latex) + 8:
            break
    return best


def _index(tokens: list[str], registry: Registry) -> str:
    """Return the script at the start of ``tokens`` if it is an index or a power."""
    mark = skip_space(tokens, 0)
    if mark < len(tokens) and tokens[mark] in ("_", "^"):
        group, _ = read_group(tokens, mark + 1)
        if is_position(without_space(group), registry.exempt):
            return "".join(tokens)
    return ""
