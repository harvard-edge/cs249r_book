r"""The text around a computed value does not repeat what the formatter wrote.

Bad: ```{python} Cost.total_str` percent`` where ``total_str = fmt_percent(x, style="prose")``,
which prints "5 percent percent". Good: ```{python} Cost.total_str```.

The same goes for ``$`` with ``fmt_usd``, "million" with ``fmt_count``, and a times sign
with ``fmt_multiple``. In tables a percentage is a symbol, and in prose it is a word.
"""

from __future__ import annotations

import ast
import re
from typing import Iterator, NamedTuple, Optional

from binder.topics.check import Check, Finding, Page
from binder.topics.math.markdown import (
    CAPTION_ATTRIBUTES,
    Cell,
    called_name,
    split_cells,
)

_INLINE_VALUE = re.compile(r"`\{python\}\s+([A-Za-z_][\w.]*)(?:\[[^\]`]+\])*`")
_ENDINGS = ("_str", "_math", "_eq", "_frac")
_MULTIPLES = ("fmt_multiple", "fmt_multiple_range")
_PERCENTS = ("fmt_percent", "fmt_percent_range", "fmt_pp")

_PERCENT = re.compile(r"\s*(?:%|percent|percentage)", re.IGNORECASE)
_POINTS = re.compile(r"\s*(?:percentage points?|pp)\b", re.IGNORECASE)
_SCALE = re.compile(r"\s*(?:K|M|B|T|million|billion|thousand|trillion)\b")
_TIMES = r"(?:\$\\times\$|\\times|×|x\b)"
_SPACED_TIMES = re.compile(rf"\s*{_TIMES}")
_TIGHT_TIMES = re.compile(_TIMES)
# "8× H100" counts devices. It is not a multiplier, so a plain number is right there.
_DEVICE_COUNT = re.compile(
    rf"{_TIMES} *(?:H100|H200|H800|A100|A800|A10|A30|A40|V100|B100|B200|GB200|GH200|"
    r"L4|L40S?|T4|MI\d{3}X?|TPU\w*|GPUs?|accelerators?)\b",
    re.IGNORECASE,
)


class Export(NamedTuple):
    """How a displayed value is made: the formatter, its text options, and whether it scales."""

    formatter: str
    options: tuple[tuple[str, Optional[str]], ...]

    @property
    def style(self) -> str:
        """The ``style=`` option, or the formatter's default."""
        default = "number" if self.formatter == "fmt_percent" else "prose"
        return dict(self.options).get("style") or default


def find(page: Page) -> Iterator[Finding]:
    """Report text that repeats or contradicts a formatter."""
    cells, others = split_cells(page)
    exports: dict[str, tuple[Export, int]] = {}
    for cell in cells:
        exports.update(_exports(cell))
    for name, (export, number) in exports.items():
        if export.formatter in _MULTIPLES and not _says_multiple(name):
            yield _finding(
                number,
                "mult_suffix",
                name,
                f"{export.formatter} now owns the times glyph; name the export with a canonical "
                "'mult' token before _str (for example, *_mult_str).",
            )
    for number, line in others:
        for match in _INLINE_VALUE.finditer(line):
            if export := _export_of(match[1], exports):
                for code, message in (
                    _repeated_sign(export, line[: match.start()], line[match.end() :][:28]),
                    _wrong_percent_style(export, line),
                ):
                    if code:
                        yield _finding(number, code, match[1], message)


def _finding(number: int, code: str, name: str, message: str) -> Finding:
    """Return a finding about one computed value."""
    return Finding(number, code, message, context=f"{{python}} {name}")


NOTHING = ("", "")


def _repeated_sign(export: Export, before: str, after: str) -> tuple[str, str]:
    """Return a code and message if the text next to a value repeats its sign."""
    name = export.formatter
    if name in ("fmt", "fmt_int"):
        if _TIGHT_TIMES.match(after) and not _DEVICE_COUNT.match(after):
            return "mult_wrong_formatter", (
                f"{name} is a generic number formatter, but prose uses it as a compact multiplier "
                "with a times glyph. Use fmt_multiple for the export, or add spaces around the "
                "glyph if this is an arithmetic product."
            )
    elif name in ("fmt_percent", "fmt_percent_range"):
        if export.style in ("prose", "symbol") and _PERCENT.match(after):
            return "percent_dup", (
                f"{name}(style={export.style!r}) already carries the glyph; prose repeats it: "
                f"…{after.strip()[:20]!r}"
            )
    elif name == "fmt_pp" and _POINTS.match(after):
        return "pp_dup", "fmt_pp already carries 'percentage points'; prose repeats it"
    elif name == "fmt_usd" and before.endswith("$"):
        return "usd_dup", "fmt_usd already carries '$'; prose prepends another"
    elif name == "fmt_count" and "scale" in dict(export.options) and _SCALE.match(after):
        return "scale_dup", (
            "fmt_count(scale=…) already carries the scale glyph; prose repeats it: "
            f"…{after.strip()[:12]!r}"
        )
    elif name in _MULTIPLES and _SPACED_TIMES.match(after):
        return "mult_double_glyph", (
            f"{name} already carries the times glyph; prose repeats a times glyph after the ref: "
            f"…{after.strip()[:12]!r}"
        )
    return NOTHING


def _wrong_percent_style(export: Export, line: str) -> tuple[str, str]:
    """Return a code and message for a word in a table, or a symbol outside one."""
    if export.formatter not in _PERCENTS:
        return NOTHING
    place = _place(line)
    if place == "table" and export.style == "prose":
        return "percent_prose_in_table", (
            f"{export.formatter}(style='prose') renders a word-form percentage in a table row. Use "
            "style='symbol' for table cells, or split the output into table and prose variables if "
            "the value is used in both lanes."
        )
    if place != "table" and export.style == "symbol":
        return "percent_symbol_in_prose", (
            f"{export.formatter}(style='symbol') renders a compact percentage glyph in {place}. Use "
            "style='prose' for prose/captions, or split the output into table and prose variables "
            "if the value is used in both lanes."
        )
    return NOTHING


def _place(line: str) -> str:
    """Return "caption", "table", or "prose"."""
    text = line.strip()
    if text.startswith(":") or any(attribute in text for attribute in CAPTION_ATTRIBUTES):
        return "caption"
    return "table" if text.startswith("|") or text.count("|") >= 2 else "prose"


def _says_multiple(name: str) -> bool:
    """Return True for names such as ``speedup_mult_str``."""
    last = name.split(".")[-1]
    return last.endswith("_str") and "mult" in last.removesuffix("_str").split("_")


def _export_of(name: str, exports: dict[str, tuple[Export, int]]) -> Optional[Export]:
    """Look up a value. For a short name, every class that has it must format it alike."""
    if name in exports:
        return exports[name][0]
    last = name.split(".")[-1]
    found = {export for full, (export, _) in exports.items() if full.split(".")[-1] == last}
    return found.pop() if len(found) == 1 else None


def _exports(cell: Cell) -> dict[str, tuple[Export, int]]:
    """Return each displayed value that a cell assigns, under ``Class.name``, and its line."""
    found = {}
    nodes = list(ast.walk(cell.tree)) if cell.tree else []
    classes = [node for node in nodes if isinstance(node, ast.ClassDef)]
    for node in nodes:
        if not isinstance(node, (ast.Assign, ast.AnnAssign)):
            continue
        export = _export(node.value)
        around = [c for c in classes if c.lineno <= node.lineno <= c.end_lineno]
        prefix = max(around, key=lambda c: c.lineno).name + "." if around else ""
        for target in node.targets if isinstance(node, ast.Assign) else [node.target]:
            name = getattr(target, "id", None) or getattr(target, "attr", "")
            if export and name.endswith(_ENDINGS):
                found[prefix + name] = (export, cell.page_line(node))
    return found


def _export(value: Optional[ast.expr]) -> Optional[Export]:
    """Return the formatter behind a value, or behind every item of a list."""
    if isinstance(value, ast.Call):
        calls = [value]
    elif isinstance(value, (ast.List, ast.Tuple, ast.ListComp, ast.GeneratorExp)):
        calls = [node for node in ast.walk(value) if isinstance(node, ast.Call)]
    else:
        return None
    found = {
        Export(
            called_name(call),
            tuple(sorted((k.arg, _text(k.value)) for k in call.keywords if k.arg)),
        )
        for call in calls
        if called_name(call).startswith("fmt")
    }
    return found.pop() if len(found) == 1 else None


def _text(node: ast.expr) -> Optional[str]:
    """Return the value of a string in the code, or None for anything else."""
    return node.value if isinstance(node, ast.Constant) and isinstance(node.value, str) else None


CHECK = Check(
    group="math",
    name="prose-contract",
    report_name="fmt-prose-contract",
    description="Formatter-owned glyph/unit prose contract",
    find=find,
    note="formatter-owned glyphs/units are not duplicated in prose",
)
