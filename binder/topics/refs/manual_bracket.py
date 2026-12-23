"""Pandoc prints the names and years of cited authors; prose does not type them.

Bad:  ``Vaswani et al. (2017) showed`` or ``Vaswani et al. (2017) [@vaswani2017]``
Good: ``@vaswani2017 showed`` or ``Attention replaced recurrence [@vaswani2017].``

The check also reports citations that are badly spaced or joined with a comma.
"""

from __future__ import annotations

import re
from typing import Iterator, NamedTuple

from binder.cli.core.qmd import lines_outside_code
from binder.topics.check import Check, Finding, Page
from binder.topics.refs.markdown import around, without_code_spans


class _Rule(NamedTuple):
    code: str
    pattern: re.Pattern[str]
    message: str


_NAME = r"[A-Z][a-z][a-zA-Z'-]"
_YEAR = r"\b(?:19|20)\d{2}\b"
_PAREN_WITH_YEAR = rf"\(\s*[^)\n]{{0,80}}{_YEAR}[^)\n]{{0,80}}\)"
_CROSS_REFERENCE = (
    r"[Ss]ec-|[Ff]ig-|[Tt]bl-|[Ee]q-|[Ll]st-|exr-|exm-|thm-|cor-|cnj-|def-|prp-|rem-|prf-|alg-"
)

_ALWAYS = (
    _Rule(
        "manual_bracket_citation",
        re.compile(r"et al\.[^.\n\[(]{0,80}\([^)\n]{0,500}\)\s*,?\s*\[@", re.IGNORECASE),
        "Hand-written *et al.* (…) before a bracket cite. Use only [@key], or @key in "
        "narrative prose.",
    ),
    _Rule(
        "manual_bracket_citation",
        re.compile(rf"\b{_NAME}*\s+&\s+{_NAME}*\s*\([^)\n]{{0,500}}\)\s*,?\s*\[@"),
        "Hand-typed *Author & Author* (…) before a bracket cite. Use only [@key], or @key "
        "in narrative prose.",
    ),
    _Rule(
        "manual_bracket_citation",
        re.compile(rf"\b{_NAME}+\s+and\s+{_NAME}+\s*,?\s*\[@"),
        "Hand-typed *Surname and Surname* before a bracket cite, which prints both names "
        "again. Use @key or [@key] alone.",
    ),
    _Rule(
        "manual_bracket_citation",
        re.compile(rf"\(\s*{_NAME}+,\s*(?:19|20)\d{{2}}\s*\)\s*,?\s*\[@"),
        "Hand-typed *(Surname, YEAR)* before a bracket cite, which prints it again. Use "
        "[@key] alone.",
    ),
    _Rule(
        "manual_bracket_citation",
        re.compile(rf"\*\*[^*\n]*\([^)\n]*{_YEAR}[^)\n]*\)\*\*\s*\[@"),
        "Footnote head **Term (Author, YEAR)** already names the source. Drop the cite, or "
        "move it to a specific claim in the body.",
    ),
    _Rule(
        "manual_bracket_citation",
        re.compile(r"^\[\^fn-[a-z0-9-]+\]:\s*\*\*[^*\n]+\*\*\s*\[@"),
        "Footnote head **Term** is followed at once by [@key], so the cite reads as part "
        "of the term. Move it to a specific claim in the body.",
    ),
    _Rule(
        "cite_placement",
        re.compile(r"\S\.\[@[A-Za-z]"),
        'Period BEFORE the citation. Write "text [@cite]." not "text.[@cite]".',
    ),
    _Rule(
        "cite_placement",
        re.compile(rf"[a-zA-Z]\[@(?!{_CROSS_REFERENCE})[A-Za-z]"),
        'Citation glued to the preceding word. Write "word [@cite]" not "word[@cite]".',
    ),
    _Rule(
        "cite_placement",
        re.compile(r"\[@[A-Za-z][\w:.-]+,\s*@[A-Za-z]"),
        "Comma-separated multi-cite [@a, @b]. Pandoc requires semicolons: [@a; @b].",
    ),
)

_ET_AL_WITH_YEAR = _Rule(
    "bare_manual_attribution",
    re.compile(
        rf"et al\.[^.\n\[(]{{0,100}}\(\s*[^)\n]{{0,60}}{_YEAR}[^)\n]{{0,60}}\)", re.IGNORECASE
    ),
    "Hand-typed *Author et al. (YEAR)* with no citation on this line. Use @key, or drop "
    "the attribution when no bib entry exists.",
)
_ET_AL = _Rule(
    "bare_etal_no_cite",
    re.compile(r"\bet\s+al\.", re.IGNORECASE),
    "Used *Author et al.* with no citation on the line. Add @key or [@key], or drop the "
    "name when no bib entry exists.",
)
# Reported only on a line with no citation at all.
_WITHOUT_CITATION = (
    _Rule(
        "bare_two_author_attribution",
        re.compile(rf"\b{_NAME}+\s+and\s+{_NAME}+\s*{_PAREN_WITH_YEAR}"),
        "Hand-typed *Surname and Surname (YEAR)* with no citation on this line. Use @key "
        "or [@key].",
    ),
    _Rule(
        "bare_three_author_attribution",
        re.compile(rf"\b{_NAME}+,\s+{_NAME}+,?\s+and\s+{_NAME}+\s*{_PAREN_WITH_YEAR}"),
        "Hand-typed *Surname, Surname, and Surname (YEAR)* with no citation on this line. "
        "Use @key or [@key].",
    ),
    _Rule(
        "bare_paren_author_attribution",
        re.compile(rf"\(\s*{_NAME}+\s+and\s+{_NAME}+,\s*(?:19|20)\d{{2}}\s*\)"),
        "Hand-typed *(Surname and Surname, YEAR)* with no citation on this line. Use [@key].",
    ),
)

_BRACKET_CITATION = re.compile(r"\[@[A-Za-z]")
_NARRATIVE_CITATION = re.compile(rf"@(?!{_CROSS_REFERENCE})[A-Za-z][\w:-]*")
_KEY_YEAR = re.compile(r"(?:18|19|20)\d{2}")
_CODE_COMMENT = re.compile(r"^\s*#\s+[A-Z]{3,}")


def find(page: Page) -> Iterator[Finding]:
    """Report each hand-typed attribution and each badly formed citation."""
    for number, line in lines_outside_code(page.lines):
        text = without_code_spans(line)
        yield from _matches(_ALWAYS, text, number)
        yield from _repeated_years(text, number)
        cited = _BRACKET_CITATION.search(text) or _NARRATIVE_CITATION.search(text)
        if not cited and not _CODE_COMMENT.match(line) and "arXiv:" not in text:
            et_al = _ET_AL_WITH_YEAR if _ET_AL_WITH_YEAR.pattern.search(text) else _ET_AL
            yield from _matches((et_al, *_WITHOUT_CITATION), text, number)


def _matches(rules: tuple[_Rule, ...], text: str, number: int) -> Iterator[Finding]:
    """Report each match of each rule on one line."""
    for rule in rules:
        for match in rule.pattern.finditer(text):
            yield Finding(number, rule.code, rule.message, around(text, match, 30, 40))


def _repeated_years(text: str, number: int) -> Iterator[Finding]:
    """Report ``@moore1965 showed in 1965``, which prints the year twice."""
    for match in _NARRATIVE_CITATION.finditer(text):
        year = _KEY_YEAR.search(match[0])
        if year and re.search(
            rf"\b(?:in|at|on|from|during|since)\s*\(?{year[0]}\)?\b|\(\s*{year[0]}\s*\)",
            text[match.end() : match.end() + 120],
        ):
            yield Finding(
                line=number,
                code="narrative_citation_year",
                message=(
                    "Narrative citation already renders the cited work's year. Do not repeat "
                    "the year later in the clause unless it is a separate fact."
                ),
                context=around(text, match, 5, 80),
            )


CHECK = Check(
    group="refs",
    name="manual-bracket",
    report_name="manual-bracket",
    description=(
        "Flag hand-typed Author et al. (YEAR) attributions: "
        "manual+bracket duplicates and bare prose without [@key]"
    ),
    find=find,
    note="*et al.*(…) — manual attribution next to [@k]",
)
