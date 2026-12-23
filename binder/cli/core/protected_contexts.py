r"""Tell a chapter's prose from code, math, and markup, so checks do not flag those.

``LineWalker`` tracks blocks that span lines, such as code fences and comments.
``inline_protected_spans`` finds what is not prose within a line, such as
``$x$``, ``\index{...}``, and citations.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterator, Optional

_ATTRIBUTE = re.compile(r'\b(?:title|fig-cap|fig-alt|lst-cap|tbl-cap)="(?:[^"\\]|\\.)*?"')
_PROTECTED = (
    re.compile(r"`[^`\n]+`"),  # inline code
    re.compile(r"(?<!\$)\$(?!\$)([^\n$]|\\\$)+?(?<!\\)\$(?!\$)"),  # inline math
    re.compile(r"\\index\{[^}\n]*\}"),
    re.compile(r"@(?:sec|fig|tbl|eq|lst|algo?)-[\w.-]+"),  # cross-reference
    re.compile(r"\\(?:auto)?(?:c)?ref\{[^}\n]*\}"),
    re.compile(r"\{#[\w.:-]+\}"),  # label
    re.compile(r"\[[^\]\n]*@[\w:-]+[^\]\n]*\]"),  # [@key]
    re.compile(r"(?<![\w@!])-?@[\w:-]+"),  # @key
    re.compile(r"\[\^[^\]\n]+\]"),  # footnote
)


@dataclass
class LineState:
    """The blocks that a line is inside."""

    in_yaml: bool = False
    in_code_fence: bool = False
    in_display_math: bool = False
    in_html_style_block: bool = False  # <style> or <script>
    in_html_comment: bool = False
    in_tip_callout: bool = False  # learning objectives
    in_checkpoint_callout: bool = False
    in_definition_callout: bool = False
    in_tikz: bool = False
    callout_depth: int = 0  # how many ::: {...} blocks are open

    @property
    def hidden(self) -> bool:
        """True in front matter, code, display math, styles, scripts, and comments."""
        return (
            self.in_yaml
            or self.in_code_fence
            or self.in_display_math
            or self.in_html_style_block
            or self.in_html_comment
        )


class LineWalker:
    """Iterate over a page as ``(line, state, number)``, with 1-based numbers.

    The line that opens or closes a block counts as inside it. The same
    ``state`` object is updated from line to line, so copy it to keep it.
    """

    _CODE_FENCE = re.compile(r"^\s*```")
    _HTML_OPEN = re.compile(r"<(style|script)\b", re.IGNORECASE)
    _HTML_CLOSE = re.compile(r"</(style|script)>", re.IGNORECASE)
    _TIKZ_OPEN = re.compile(r"^\s*\\begin\{tikzpicture\}")
    _TIKZ_CLOSE = re.compile(r"^\s*\\end\{tikzpicture\}")
    _DIV_OPEN = re.compile(r"^\s*:::+\s*\{")
    _DIV_CLOSE = re.compile(r"^\s*:::+\s*$")
    _CALLOUTS = (
        (re.compile(r"^\s*:::+\s*\{[^}]*\.(?:callout-tip|callout-learning-objectives)\b"),
         "in_tip_callout"),
        (re.compile(r"^\s*:::+\s*\{[^}]*\.callout-checkpoint\b"), "in_checkpoint_callout"),
        (re.compile(r"^\s*:::+\s*\{[^}]*\.callout-definition\b"), "in_definition_callout"),
    )
    _COMMENT_CLOSE = re.compile(r"--!>|-->")  # browsers accept both

    _MATH_AT_START = re.compile(r"^\s*\$\$")
    _MATH_AT_END = re.compile(r"\$\$\s*(?:\{[^}]*\}\s*)?$")
    _MATH_AFTER_END = re.compile(r"\\end\{[^}]+\}\s*\$\$")

    def __init__(self, text: str):
        """Start at the first line of ``text``, outside every block."""
        self.lines = text.split("\n")
        self.state = LineState()

    def __iter__(self) -> Iterator[tuple[str, LineState, int]]:
        """Yield each line with the blocks it is inside."""
        state = self.state
        seen_yaml = False
        for number, line in enumerate(self.lines, 1):
            # Comments come first: a ``` inside one does not open a code block.
            opens = "<!--" in line and not state.in_html_comment
            if opens or state.in_html_comment:
                state.in_html_comment = True
                yield line, state, number
                state.in_html_comment = not self._COMMENT_CLOSE.search(line)
            elif line.strip() == "---" and (state.in_yaml or not seen_yaml):
                closes = state.in_yaml
                state.in_yaml = seen_yaml = True
                yield line, state, number
                state.in_yaml = not closes
            elif self._CODE_FENCE.match(line):
                closes = state.in_code_fence
                state.in_code_fence = True
                yield line, state, number
                state.in_code_fence = not closes
            elif state.in_code_fence:
                yield line, state, number
            elif self._DIV_OPEN.match(line):
                for pattern, flag in self._CALLOUTS:
                    if state.callout_depth == 0 and pattern.match(line):
                        setattr(state, flag, True)
                        break
                state.callout_depth += 1
                yield line, state, number
            elif self._DIV_CLOSE.match(line):
                yield line, state, number
                state.callout_depth = max(0, state.callout_depth - 1)
                if state.callout_depth == 0:
                    for _, flag in self._CALLOUTS:
                        setattr(state, flag, False)
            elif delimiters := self._math_delimiters(line):
                was_inside = state.in_display_math
                state.in_display_math = True
                yield line, state, number
                state.in_display_math = was_inside if delimiters == 2 else not was_inside
            else:
                state.in_html_style_block |= bool(self._HTML_OPEN.search(line))
                state.in_tikz |= bool(self._TIKZ_OPEN.match(line))
                yield line, state, number
                if self._HTML_CLOSE.search(line):
                    state.in_html_style_block = False
                if self._TIKZ_CLOSE.match(line):
                    state.in_tikz = False

    @classmethod
    def _math_delimiters(cls, line: str) -> int:
        r"""Return 2 for a line such as ``$$ x $$``, 1 for one that opens or closes math, else 0.

        A ``$$`` counts at the start or end of the line, or after ``\end{...}``.
        Elsewhere it is two inline formulas side by side, as in ``$X$$Y$``. In
        ``$$ {#eq-a}`` one ``$$`` is at both the start and the end, so 2 needs two.
        """
        starts, ends = cls._MATH_AT_START.match(line), cls._MATH_AT_END.search(line)
        if starts and ends and line.count("$$") >= 2:
            return 2
        return 1 if starts or ends or cls._MATH_AFTER_END.search(line) else 0


def inline_protected_spans(line: str, *, attributes: bool = True) -> list[tuple[int, int]]:
    """Return the sorted ``(start, end)`` ranges of a line that are not prose.

    ``attributes`` says whether titles, captions, and alt text count as protected.
    """
    patterns = (*_PROTECTED, _ATTRIBUTE) if attributes else _PROTECTED
    merged: list[tuple[int, int]] = []
    for start, end in sorted(m.span() for pattern in patterns for m in pattern.finditer(line)):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def position_in_spans(position: int, spans: list[tuple[int, int]]) -> bool:
    """Return True if ``position`` is inside any of the ranges."""
    return any(start <= position < end for start, end in spans)


def is_sentence_start(line: str, position: int) -> bool:
    """Return True at the start of the line, a list item, or a heading, or after ``. ! ? :``."""
    before = re.sub(r"^\s*(?:[-*+]\s+|\d+\.\s+|\*\*+|#+\s+)*", "", line[:position]).rstrip()
    return not before or before[-1] in ".!?:"


def is_table_row(line: str) -> bool:
    """Return True for a row of a pipe table, separator rows included."""
    return line.lstrip().startswith("|")


def is_table_header_row(line: str) -> bool:
    """Return True for a pipe-table row with bold cells, the book's header style."""
    return is_table_row(line) and "**" in line


def is_table_caption_line(line: str) -> bool:
    """Return True for a table caption, ``: **Title**: text. {#tbl-label}``."""
    return bool(re.match(r"^:\s+\*\*", line.lstrip()))


def heading_level(line: str) -> Optional[int]:
    """Return 1 to 6 for a Markdown heading, or None."""
    match = re.match(r"^\s*(#{1,6})\s", line)
    return len(match[1]) if match else None


def is_div_attribute_line(line: str) -> bool:
    """Return True for a line that opens or closes a ``:::`` block."""
    return line.lstrip().startswith(":::")


def is_python_chunk_option(line: str) -> bool:
    """Return True for a code cell option such as ``#| echo: false``."""
    return line.lstrip().startswith("#|")


def default_line_skip(line: str, state: LineState) -> bool:
    """Return True for lines that hold no prose. Headings and tables are not skipped."""
    return (
        state.hidden
        or is_python_chunk_option(line)
        or is_div_attribute_line(line)
        or line.lstrip().startswith("\\")
    )
