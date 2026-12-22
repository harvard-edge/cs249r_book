r"""Values shown in the text are made by the formatters in ``mlsysim.fmt``.

Bad: ``size_str = f"{size} GB"``, ``fmt(5, precision=2)``, ```{python} Fleet.size```.
Good: ``size_str = fmt_memory(size)``, ``fmt_int(5)``, ```{python} Fleet.size_str```.

The end of a name says what it holds: ``_str`` for text, ``_math`` and ``_eq`` for
formulas, and ``_frac`` for fractions.
"""

from __future__ import annotations

import ast
import re
from typing import Iterator, Optional

from binder.topics.check import Check, Finding, Page
from binder.topics.math.formatters import called_helpers, uses_before_import
from binder.topics.math.markdown import Cell, called_name, split_cells

_ENDINGS = ("_str", "_math", "_eq", "_frac")
_FOR_MATH = {"fmt_math", "fmt_display_math", "MarkdownStr"}
_FOR_FRACTIONS = {"fmt_frac", "MarkdownStr"}
_NOT_FOR_TEXT = {"assert_qty_close", "check", "fmt_frac", "sci_latex"}

_INLINE_VALUE = re.compile(r"`\{python\}\s+([A-Za-z_][\w.]*)`")
_ASSIGNMENT = re.compile(r"\s*([A-Za-z_]\w*)\s*=(?!=)\s*([^=].*)$")
_ONLY_A_NAME = re.compile(r"[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*\s*$")
_FLOAT_ASSIGNMENT = re.compile(r"\s*([A-Za-z_]\w*)\s*=\s*(\d+\.\d+(?:e-?\d+)?)\b")

_ROUNDED = re.compile(r"\bfmt\(\s*([A-Za-z_][\w.]*)\s*,[^)]*\bprecision\s*=\s*0\b")
_FORMATTED_TWICE = re.compile(
    r"\b(?:fmt|fmt_usd|fmt_percent|fmt_sci|fmt_val|fmt_unit)\(\s*"
    r"(?:fmt[a-z_]*\(|sci_latex\(|MarkdownStr\(|[A-Za-z_]\w*_(?:str|math|eq|frac)\b)"
)
_DECIMALS_ON_INTEGER = re.compile(r"\bfmt\(\s*(\d+)\s*,[^)]*\bprecision\s*=\s*([1-9]\d*)\b")
_FMT_OF_INTEGER = re.compile(r"\bfmt\(\s*(round|int)\(")
_SUFFIX_ON_PERCENT = re.compile(r"\bfmt_percent\([^)]*\bsuffix\s*=")
_ASSEMBLED_BY_HAND = (
    ("str(fmt(...))", re.compile(r"\bstr\s*\(\s*(?:fmt|fmt_int)\s*\(")),
    ("fmt(...) + literal", re.compile(r"\b(?:fmt|fmt_int)\s*\([^#\n]*\)\s*\+\s*[rRuUbBfF]*[\"']")),
    (
        "literal + fmt(...)",
        re.compile(r"[\"'][^#\n]*[\"']\s*\+\s*(?:str\s*\(\s*)?(?:fmt|fmt_int)\s*\("),
    ),
)


def find(page: Page) -> Iterator[Finding]:
    """Report values that skip the formatters or misuse them."""
    cells, others = split_cells(page)
    for cell in cells:
        yield from _mistakes_by_line(cell)
        yield from _lost_decimals(cell)
        yield from _math_by_hand(cell)
    yield from _missing_imports(cells)
    for number, line in others:
        for match in _INLINE_VALUE.finditer(line):
            if not match[1].endswith(_ENDINGS):
                yield Finding(
                    line=number,
                    code="inline_ref_no_canonical_suffix",
                    message=(
                        f"`{{python}} {match[1]}` does not end in an approved suffix "
                        f"({', '.join(_ENDINGS)}). Rename the underlying attribute so the "
                        "type-of-value is declared by the suffix."
                    ),
                    context=line.strip()[:160],
                )


def _mistakes_by_line(cell: Cell) -> Iterator[Finding]:
    """Report the mistakes that one line of code shows."""
    for number, line in enumerate(cell.lines, cell.first):
        for fault in (
            _made_without_formatter(line),
            _formatted_twice(line),
            _needless_decimals(line),
            _integer_through_fmt(line),
            _percent_with_suffix(line),
            _assembled_by_hand(line),
        ):
            if fault:
                yield Finding(number, *fault, line.strip()[:160])


Fault = Optional[tuple[str, str]]  # a code and a message


def _made_without_formatter(line: str) -> Fault:
    """Check that a displayed value is the result of a suitable formatter."""
    match = _ASSIGNMENT.match(line)
    ending = next((e for e in _ENDINGS if match and match[1].endswith(e)), "")
    if not ending or _ONLY_A_NAME.match(match[2]):
        return None
    helpers = called_helpers(match[2])
    if ending == "_str":
        helpers -= _NOT_FOR_TEXT
    else:
        helpers &= _FOR_FRACTIONS if ending == "_frac" else _FOR_MATH
    if helpers:
        return None
    is_fstring = match[2].startswith(("f'", 'f"'))
    return "noncanonical_fstring_assign" if is_fstring else "noncanonical_str_assign", (
        f"`{match[1]}` (suffix `{ending}`) is not built via the canonical helper family "
        "(fmt/fmt_int/fmt_usd/fmt_percent/fmt_pp/fmt_multiple/fmt_count/fmt_ratio/fmt_range/"
        "fmt_qty/fmt_qty_int/fmt_*_range/fmt_time/fmt_rate/domain fmt helpers/fmt_math/fmt_frac/"
        "MarkdownStr). Use the appropriate helper from mlsysim.fmt so the value renders "
        "correctly inside math mode."
    )


def _formatted_twice(line: str) -> Fault:
    """Check that a number formatter gets a number, not text from another formatter."""
    if not _FORMATTED_TWICE.search(line):
        return None
    return "double_wrap_fmt", (
        "Double-wrap detected: a fmt-family call receives a MarkdownStr (either another fmt(...) "
        "call or a _str/_math/_eq/_frac variable) as its first arg. The outer fmt() will raise "
        "ValueError at render time. Pass the underlying numeric value directly, and use "
        "prefix=/suffix= to compose the final string."
    )


def _needless_decimals(line: str) -> Fault:
    """Check that an integer is not given decimals."""
    match = _DECIMALS_ON_INTEGER.search(line)
    if not match:
        return None
    return "spurious_decimal_precision", (
        f"Integer literal `{match[1]}` is formatted with `precision={match[2]}`, which produces "
        f"spurious trailing zeros (e.g. `{match[1]}.{'0' * int(match[2])}`). Use `precision=0` or "
        f"`fmt_int({match[1]})` instead."
    )


def _integer_through_fmt(line: str) -> Fault:
    """Check that rounded values use ``fmt_int``."""
    match = _FMT_OF_INTEGER.search(line)
    if not match or "precision=0" not in line:
        return None
    return "prefer_fmt_int", (
        f"Use `fmt_int(...)` instead of `fmt({match[1]}(...), precision=0)` so integer display "
        "intent is explicit at the call site."
    )


def _percent_with_suffix(line: str) -> Fault:
    """Check that ``fmt_percent`` gets no ``suffix=``, which it rejects."""
    if not _SUFFIX_ON_PERCENT.search(line):
        return None
    return "fmt_percent_suffix", (
        "fmt_percent() does not accept suffix=. The percent glyph is owned by the formatter: pass "
        "style='prose' (\"85 percent\") or style='symbol' (\"85%\") instead of a suffix."
    )


def _assembled_by_hand(line: str) -> Fault:
    """Check that text around a number goes in ``prefix=`` and ``suffix=``."""
    if line.strip().startswith("#"):
        return None
    for form, pattern in _ASSEMBLED_BY_HAND:
        if pattern.search(line):
            return "manual_fmt_string_assembly", (
                f"Manual formatter string assembly detected ({form}). Use `prefix=` and/or "
                "`suffix=` on fmt()/fmt_int() instead of concatenating or coercing the formatter "
                "output."
            )
    return None


def _lost_decimals(cell: Cell) -> Iterator[Finding]:
    """Report ``fmt(x, precision=0)`` where the cell sets ``x`` to, say, 8.75."""
    floats: dict[str, tuple[int, str]] = {}
    for number, line in enumerate(cell.lines, cell.first):
        if match := _FLOAT_ASSIGNMENT.match(line):
            if not float(match[2]).is_integer():
                floats[match[1]] = (number, match[2])
            continue
        match = _ROUNDED.search(line)
        name = match[1].split(".")[-1] if match else ""
        if name in floats:
            yield Finding(
                line=number,
                code="precision_zero_on_small_float",
                message=_lost_decimals_message(name, *floats[name]),
                context=line.strip()[:160],
            )


def _lost_decimals_message(name: str, assigned: int, literal: str) -> str:
    """Explain what rounding does to the value."""
    value = float(literal)
    rounded = f"{value:.0f}"
    if rounded == "0":
        effect = (
            f"Rounding `{value}` to integer produces '0', which trips fmt()'s precision-loss "
            "guard at render time (loud failure — ValueError)."
        )
    else:
        effect = (
            f"Rounding `{value}` to integer produces '{rounded}', which does NOT trip fmt()'s "
            "guard but silently displays the wrong value. If the prose uses this in arithmetic "
            f"(e.g., `{name} × X = Y`), the rendered equation becomes nonsense (`{rounded} × X = "
            "Y` is false unless Y matches)."
        )
    return (
        f"`{name}` was assigned `{value}` at line {assigned} and is formatted with `precision=0`. "
        f"{effect} Fix options: (a) bump precision to preserve the value (e.g., `precision=2` for "
        f"`{value}`), (b) use `fmt_int({name})` if integer rounding to `{rounded}` is genuinely "
        'intentional, or (c) use `MarkdownStr(f"{x}")` for value ranges that span orders of '
        "magnitude."
    )


def _math_by_hand(cell: Cell) -> Iterator[Finding]:
    """Report ``MarkdownStr("$...$")``."""
    for node in ast.walk(cell.tree) if cell.tree else ():
        if called_name(node) != "MarkdownStr" or not node.args:
            continue
        text = _literal_text(node.args[0]).strip()
        if text.startswith("$") and text.endswith("$"):
            helper = "fmt_display_math" if text.startswith("$$") else "fmt_math"
            yield Finding(
                line=cell.page_line(node),
                code="manual_markdownstr_math",
                message=(
                    f"Manual MarkdownStr math wrapper detected. Use `{helper}(...)` so math "
                    "rendering goes through the canonical formatter API."
                ),
                context=(ast.get_source_segment("\n".join(cell.lines), node) or "").replace(
                    "\n", " "
                )[:160],
            )


def _literal_text(node: ast.AST) -> str:
    """Return the fixed text of a string expression, with ``{}`` for each value in it."""
    if isinstance(node, ast.Constant):
        return node.value if isinstance(node.value, str) else ""
    if isinstance(node, ast.JoinedStr):
        return "".join(_literal_text(part) or "{}" for part in node.values)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        return _literal_text(node.left) + _literal_text(node.right)
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
        return _literal_text(node.func.value)  # rf"$...$".replace(...)
    return ""


def _missing_imports(cells: list[Cell]) -> Iterator[Finding]:
    """Report formatters used before they are imported."""
    lines = {
        number: line for cell in cells for number, line in enumerate(cell.lines, cell.first)
    }
    for name, number in uses_before_import(cells):
        yield Finding(
            line=number,
            code="missing_fmt_import",
            message=(
                f"`{name}(...)` is used here but `{name}` has not yet been imported from "
                "`mlsysim.fmt` in any prior cell. Quarto evaluates cells in document order; add "
                f"`{name}` to this cell's import block (or an earlier cell's) so the call resolves "
                "at exec time."
            ),
            context=lines[number].strip()[:160],
        )


CHECK = Check(
    group="math",
    name="canonical",
    report_name="math-canonical",
    description="fmt-family + _str/_math/_eq/_frac suffix discipline",
    find=find,
    note="fmt-family + _str/_math/_eq/_frac suffix discipline (LEGO)",
)
