r"""Worked examples take their numbers from the cell, not from the keyboard.

A number typed into the prose goes stale when the cell's inputs change.

Bad:

    Energy is 100 GPUs $\times$ 700 W = `{python} Energy.total_str`.

Good:

    Energy is `{python} Energy.gpus_str` $\times$ `{python} Energy.power_str` = ...

Three kinds of line are read:

1. A calculation: a line that mixes ``{python}`` references with arithmetic.
2. A setup: a **Problem** or **Setup** line, or a bold list item, in a callout that has
   ``{python}`` references.
3. With ``--strict``, any line of such a callout that states a quantity with a unit. Text
   between ``<!-- lego-ok-block: reason -->`` and ``<!-- end lego-ok-block -->`` is exempt.

Teaching ranges ("10--20 percent"), tensor sizes, math, tables, headings, footnotes, and
captions are not read. A ``lego-ok`` comment on a single line is itself reported.
"""

from __future__ import annotations

import re
from dataclasses import replace
from typing import Any, Iterator, Mapping, Sequence

from binder.cli.core.qmd import lines_outside_code
from binder.topics.check import Check, Finding, Page

_Patterns = Sequence[tuple[re.Pattern[str], str]]

_CALLOUT_OPEN = re.compile(r"^:::+\s+\{#")
_CALLOUT_CLOSE = re.compile(r"^:::\s*$")
_STEP = re.compile(
    r"^\*\*(?:Step|Math|Operational|Embodied|Comparison|Problem|Solution|Result|Parameters)\b",
    re.I,
)
_CALCULATION = re.compile(
    r"(?:=|≈|\\approx).*\{python\}"
    r"|\{python\}.*(?:=|≈|\\approx|\s/\s|\s×\s|\stimes\s|\$\\times\$|\$times\$)"
)
_LESSON = re.compile(
    r"^\s*\d+\.\s+\*\*(?:Significance|Distinction|Common pitfall|Resolution|Engineering lesson)\b",
    re.I,
)
_SETUP = re.compile(
    r"^\*\*(?:Problem|Setup|Scenario|Variables|Initial Configuration|Strategy|Case|Cloud|"
    r"Break-Even|Final decision)\b",
    re.I,
)
_SCENARIO = re.compile(
    r"^(?:Consider|Imagine|Suppose|Your (?:team|organization))\b",
    re.I,
)
_POWER_OF_TEN = re.compile(r"10\s*\^|10\^\{")
_TENSOR_SIZE = re.compile(r"\d+\s*[×x]\s*\d+")
_SHORTHAND = re.compile(
    r"(?:×|\\times|\$\\times\$|÷|=|≈|\\approx|\s/\s).*\b\d+(?:\.\d+)?[KMBT]\b"
    r"|\b\d+(?:\.\d+)?[KMBT]\b.*(?:×|\\times|\$\\times\$|÷|=|≈|\\approx|\s/\s)"
)
_TIKZ = re.compile(
    r"^\\(?:draw|node|pic|fill|colorlet|addplot|begin|end|tikz|scope)\b|^\s*fill=|node distance="
)
_RANGE = re.compile(
    r"\d+(?:\.\d+)?\s*(?:percent|%)\s*[–-]\s*\d+(?:\.\d+)?\s*(?:percent|%)"
    r"|\d+\s+to\s+\d+\s+percent"
    r"|\d+[–-]\d+\s+percent"
)
_PRODUCT_NAME = re.compile(r"\b[A-Za-z]\d+(?:-\d+)?-\d+(?:\.\d+)?\s+GB\b")
_EXEMPT_OPEN = re.compile(r"<!--\s*lego-ok-block:")
_EXEMPT_CLOSE = re.compile(r"<!--\s*end lego-ok-block\s*-->")
_SUPPRESSION = re.compile(
    r"<!--\s*lego-ok\b(?!-block)|(?<![-\w])(?:#|//|/\*|%)\s*lego-ok\b|(?<!<!)--\s*lego-ok\b"
)
_IN_CALCULATIONS: _Patterns = (
    (re.compile(r"\d{1,3}(?:,\d{3})+"), "comma-formatted number"),
    (
        re.compile(
            r"\b\d+(?:\.\d+)?\s*(?:kWh|kg(?:\s*CO[₂2~]?)?|MW|MWh|Wh|GB|MB|KB|"
            r"g/kWh|metric tons|hours|seconds|GPUs?|months|years|flights|TB/s|QPS)\b",
            re.I,
        ),
        "unit-suffixed quantity literal",
    ),
    (_SHORTHAND, "calc operand K/M/B/T shorthand"),
    (re.compile(r"\b\d+\$\times\$"), "hardcoded multiplier ($\\times$ form)"),
    (
        re.compile(r"(?:times|×|\\times)\s*\d{2,}(?:\.\d+)?"),
        "numeric multiplier (2+ digits)",
    ),
    (re.compile(r"÷\s*\d+(?:\.\d+)?[KMBT]\b"), "division by K/M/B/T rate literal"),
    (re.compile(r"/(?:365|8760)\b"), "division by calendar constant"),
    (
        re.compile(r"/\s*\d{1,3}(?:,\d{3})+(?:\.\d+)?|\s/\s*\d{4,}(?:\.\d+)?"),
        "division by numeric literal",
    ),
)
_IN_SETUPS: _Patterns = (
    (re.compile(r"\b\d+\s+distinct\b"), "hardcoded distinct count"),
    (re.compile(r"\(\d+\s+GB\s+footprint\s+each\)"), "hardcoded footprint literal"),
    (re.compile(r"\$\d+(?:\.\d+)?(?:/|\s+per\b)"), "hardcoded price rate"),
    (re.compile(r"\\\$\d+(?:\.\d+)?/"), "hardcoded price rate (escaped $)"),
    (
        re.compile(
            r"\d{1,3}(?:,\d{3})+\s+(?:queries|images|transactions|GPUs?|tokens/s|samples/s)\b",
            re.I,
        ),
        "hardcoded scenario throughput/count",
    ),
    (
        re.compile(
            r"\b(?:Consider|Imagine|Suppose)\s+(?:a\s+)?(?:fleet|serving|cluster)\s+(?:of\s+)?\d+\b",
            re.I,
        ),
        "hardcoded fleet/serving size in setup",
    ),
)
_IN_CALLOUTS: _Patterns = (
    (
        re.compile(
            r"\b\d{1,3}(?:,\d{3})+\s+(?:GPUs?|nodes?|servers?|models?|workers?|machines?)\b",
            re.I,
        ),
        "comma-count + hardware/entity unit",
    ),
    (
        re.compile(
            r"\b\d{2,}\s+(?:GPUs?|nodes?|servers?)\b",
        ),
        "hardcoded hardware count",
    ),
    (
        re.compile(
            r"\b\d+(?:\.\d+)?\s+(?:GB|TB|MB|GiB|TiB)\b",
        ),
        "hardcoded storage/memory size",
    ),
    (
        re.compile(
            r"\b\d+(?:\.\d+)?\s+(?:MW|GW|kW|kWh|MWh|Wh)\b",
            re.I,
        ),
        "hardcoded power/energy quantity",
    ),
    (
        re.compile(r"\b\d{2,}\s+percent\b"),
        "hardcoded percentage",
    ),
    (
        re.compile(
            r"\b\d+(?:\.\d+)?\s+(?:seconds?|minutes?|hours?|weeks?|months?)\b",
        ),
        "hardcoded time duration",
    ),
    (
        re.compile(r"\\\$\d+(?:\.\d+)?/|\$\d+(?:\.\d+)?(?:/|\s+per\b)"),
        "hardcoded dollar rate",
    ),
    (
        re.compile(
            r"\b\d+(?:\.\d+)?\s+(?:tokens?/s|QPS|FLOPS|TFLOP/?s|PFLOP/?s|samples?/s|images?/s)\b",
            re.I,
        ),
        "hardcoded throughput rate",
    ),
    (
        re.compile(r"\d{1,3}(?:,\d{3})+"),
        "comma-formatted number in callout",
    ),
)
_NOT_READ = ("|", "#", "[^fn-", ": **")
_CAPTIONS = ("fig-cap=", "fig-alt=", "tbl-cap=", "lst-cap=")
_CONCLUSIONS = ("**Systems insight**", "**Significance (quantitative)**")
_BOLD_ITEM = re.compile(r"(?:\d+\.|[-*])\s+\*\*")
_LIST_ITEM = re.compile(r"\s*(?:[-*]|\d+\.)")
_ARITHMETIC = re.compile(r"=|≈|\\approx|\s/\s")
_SENTENCE_BREAK = re.compile(r"(?<=[.!?])\s+(?=[A-Z@\\])")
_ALLOWED = (
    _TENSOR_SIZE,
    _RANGE,
    _PRODUCT_NAME,
    _POWER_OF_TEN,
    re.compile(r"\{python\}\s+[A-Za-z_][A-Za-z0-9_.]*"),
    re.compile(r"#(?:sec|tbl|fig|eq|lst|algo)-[^\s`]+"),
    re.compile(r"@[A-Za-z0-9_-]+"),
    re.compile(r"<!--.*?-->"),
    re.compile(r"\$[^$]+\$"),
)


def _is_read(line: str) -> bool:
    """Return False for tables, headings, footnotes, captions, lessons, and TikZ."""
    text = line.lstrip()
    if not text or text.startswith(_NOT_READ) or _LESSON.match(text) or _TIKZ.match(text):
        return False
    return not any(part in line for part in _CAPTIONS + _CONCLUSIONS)


def _is_calculation(sentence: str, in_callout: bool) -> bool:
    """Return True for a worked step, or a sentence that computes with a cell's value."""
    if _STEP.match(sentence.lstrip()):
        return True
    if not _CALCULATION.search(sentence):
        return False
    is_step = in_callout and bool(_LIST_ITEM.match(sentence))
    return is_step or bool(_ARITHMETIC.search(sentence))


def _is_setup(line: str) -> bool:
    """Return True for a line that states the inputs of a worked example."""
    text = line.lstrip()
    return any(pattern.match(text) for pattern in (_SETUP, _SCENARIO, _BOLD_ITEM))


def _typed_numbers(text: str, patterns: _Patterns) -> list[str]:
    """Name each kind of typed number in the text, once the allowed ones are removed."""
    for allowed in _ALLOWED:
        text = allowed.sub("", text)
    return [label for pattern, label in patterns if pattern.search(text)]


def _callouts_with_python(page: Page) -> tuple[set[int], set[int]]:
    """Return the lines inside labeled callouts, and those whose callout displays a value."""
    inside, with_python, block = set(), set(), None
    for number, line in lines_outside_code(page.lines):
        if block is None:
            block = {} if _CALLOUT_OPEN.match(line) else None
        elif _CALLOUT_CLOSE.match(line):
            inside |= block.keys()
            if any("{python}" in text for text in block.values()):
                with_python |= block.keys()
            block = None
        else:
            block[number] = line
    return inside, with_python


def find(page: Page, strict: bool = False) -> Iterator[Finding]:
    """Report typed numbers in worked examples, and comments that silence this check."""
    inside, with_python = _callouts_with_python(page)
    prose = dict(lines_outside_code(page.lines))
    exempt = False
    for number, line in enumerate(page.lines, 1):
        if _SUPPRESSION.search(line):
            kinds = ["inline LEGO suppression"]
        elif number not in prose:
            continue
        else:
            exempt = bool(_EXEMPT_OPEN.search(line)) or (exempt and not _EXEMPT_CLOSE.search(line))
            if not _is_read(line) or "<!-- lego-ok" in line:
                continue
            kinds = []
            if "{python}" in line:
                for sentence in _SENTENCE_BREAK.split(line):
                    if "{python}" in sentence and _is_calculation(sentence, number in inside):
                        kinds += _typed_numbers(sentence, _IN_CALCULATIONS)
            elif number in with_python and _is_setup(line):
                kinds = _typed_numbers(line, _IN_SETUPS)
            if strict and not kinds and number in with_python and not exempt:
                kinds = _typed_numbers(line, _IN_CALLOUTS)
        if kinds:
            yield Finding(
                line=number,
                code="lego_prose_literal",
                message=", ".join(dict.fromkeys(kinds)),
                context=line.strip()[:120],
            )


def find_strictly(page: Page) -> Iterator[Finding]:
    """Report every quantity in a callout that displays a cell's value."""
    return find(page, strict=True)


def _with_options(options: Mapping[str, Any]) -> Check:
    """Report every quantity in a worked example, with ``--strict``."""
    return STRICT if options.get("strict") else CHECK


CHECK = Check(
    group="code",
    name="lego-prose-literals",
    report_name="lego-prose-literals",
    description="LEGO walkthrough prose literal scan",
    find=find,
    note="hardcoded numbers in callout walkthroughs that share {python} refs",
    with_options=_with_options,
)
STRICT = replace(CHECK, find=find_strictly)
