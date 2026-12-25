"""Canonical Quarto Markdown (.qmd) scanner and structure helpers for Binder core.

Provides generated-path filtering, fast frontmatter parsing, CommonMark fenced
code block scanning, executable Python cell parsing, Pandoc math span detection,
and Quarto label / cross-reference extraction with zero imports from
``cli/checks/`` or ``cli/commands/``.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Iterator, Optional, Sequence

try:
    import yaml
    from yaml import CSafeLoader as _YamlLoader
except ImportError:  # pragma: no cover - PyYAML pure-Python fallback
    import yaml  # type: ignore[no-redef]
    from yaml import SafeLoader as _YamlLoader  # type: ignore[assignment]


GENERATED_DIRS: frozenset[str] = frozenset(
    {".quarto", "_build", "__pycache__", ".venv", "venv", "node_modules"}
)

_FENCE_OPEN_RE = re.compile(r"^ {0,3}(`{3,}|~{3,})(.*)$")
_PYTHON_INFO_RE = re.compile(r"^\{\s*python\b", re.IGNORECASE)
_CELL_OPTION_RE = re.compile(r"^#\|\s*([A-Za-z0-9_-]+)\s*:\s*(.*)$")
_LABEL_KINDS = r"(?:fig|tbl|sec|eq|lst|alg)"
_ATTR_BLOCK_RE = re.compile(r"\{[^{}\n]+\}")
_ATTR_LABEL_RE = re.compile(rf"#(({_LABEL_KINDS})-[A-Za-z0-9_.:-]+)")
_CELL_LABEL_RE = re.compile(
    rf"^#\|\s*label\s*:\s*['\"]?(({_LABEL_KINDS})-[A-Za-z0-9_.:-]+)['\"]?\s*$"
)
_XREF_RE = re.compile(rf"(?<![A-Za-z0-9_])@(({_LABEL_KINDS})-[A-Za-z0-9_.:-]+)")


@dataclass(frozen=True)
class FencedBlock:
    """One CommonMark fenced code block inside a QMD document."""

    start_line: int       # 1-indexed opening fence line
    end_line: int         # 1-indexed closing fence line (or last line if unclosed)
    fence_char: str       # '`' or '~'
    fence_len: int        # >= 3
    info: str             # text after opening fence, stripped (e.g. "{python}")
    body: str             # inner content between fences
    closed: bool          # False if EOF reached without matching closing fence


@dataclass(frozen=True)
class PythonCell:
    """One executable ``{python}`` cell with parsed Quarto ``#|`` options."""

    start_line: int       # 1-indexed opening ```{python} line
    end_line: int         # 1-indexed closing ``` line
    body_start_line: int  # 1-indexed first line of Python code (after #| options)
    code: str             # Python code body (after #| option lines)
    options: dict[str, str]
    label: Optional[str]


@dataclass(frozen=True)
class MathSpan:
    """One display (``$$...$$``) or inline (``$...$``) TeX math span."""

    start_line: int       # 1-indexed
    start_col: int        # 0-indexed
    end_line: int         # 1-indexed
    end_col: int          # 0-indexed exclusive
    display: bool         # True for $$...$$, False for $...$
    content: str          # inner math text without delimiters


@dataclass(frozen=True)
class QmdLabel:
    """One Quarto label definition from ``{#kind-...}`` or ``#| label: ...``."""

    kind: str             # fig | tbl | sec | eq | lst | alg
    label: str            # e.g. "fig-roofline"
    line: int             # 1-indexed
    source: str           # "attr" or "cell"


@dataclass(frozen=True)
class QmdXref:
    """One Quarto cross-reference (``@fig-...``, ``@sec-...``, etc.)."""

    kind: str             # fig | tbl | sec | eq | lst | alg
    label: str            # e.g. "fig-roofline"
    line: int             # 1-indexed
    col: int              # 0-indexed


def is_generated(path: Path, root: Path) -> bool:
    """True when *path* lies inside a generated tree below *root*."""
    try:
        parts = path.relative_to(root).parts[:-1]
    except ValueError:
        parts = path.parts[:-1]
    return any(part in GENERATED_DIRS or part.endswith("_files") for part in parts)


def iter_qmd_files(root: Path, *, exclude_generated: bool = True) -> list[Path]:
    """Return sorted ``.qmd`` files under *root* (or ``[root]`` if a ``.qmd`` file).

    When ``exclude_generated=True`` (default), skips any file inside ``_build/``,
    ``.quarto/``, ``*_files/``, ``__pycache__/``, ``.venv/``, ``venv/``, or
    ``node_modules/``.
    """
    root_path = Path(root)
    if root_path.is_file():
        return [root_path] if root_path.suffix == ".qmd" else []
    if not root_path.exists():
        return []

    found: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(root_path):
        if exclude_generated:
            dirnames[:] = [
                d for d in dirnames
                if d not in GENERATED_DIRS and not d.endswith("_files")
            ]
        for fname in filenames:
            if fname.endswith(".qmd"):
                found.append(Path(dirpath) / fname)
    found.sort()
    return found


def extract_frontmatter(source: Path | str) -> tuple[dict[str, Any], int]:
    """Parse leading YAML frontmatter without reading the full file body.

    Returns ``(metadata_dict, body_start_line)`` where ``body_start_line`` is
    1-indexed (``1`` if no valid leading ``---`` block exists). When given a
    ``Path``, reads line-by-line and stops immediately at the closing ``---``
    marker.
    """
    yaml_lines: list[str] = []
    close_line: Optional[int] = None

    if isinstance(source, Path):
        if not source.is_file():
            return {}, 1
        with source.open("r", encoding="utf-8") as fh:
            first = fh.readline()
            if not first:
                return {}, 1
            if first.lstrip("\ufeff").strip() != "---":
                return {}, 1
            for lineno, raw in enumerate(fh, start=2):
                stripped = raw.strip()
                if stripped in ("---", "..."):
                    close_line = lineno
                    break
                yaml_lines.append(raw)
    else:
        lines = source.splitlines(keepends=True)
        if not lines or lines[0].lstrip("\ufeff").strip() != "---":
            return {}, 1
        for lineno, raw in enumerate(lines[1:], start=2):
            stripped = raw.strip()
            if stripped in ("---", "..."):
                close_line = lineno
                break
            yaml_lines.append(raw)

    if close_line is None:
        return {}, 1

    raw_yaml = "".join(yaml_lines)
    if not raw_yaml.strip():
        return {}, close_line + 1

    try:
        parsed = yaml.load(raw_yaml, Loader=_YamlLoader)
    except yaml.YAMLError:
        return {}, 1

    if not isinstance(parsed, dict):
        return {}, 1
    return parsed, close_line + 1


def _is_closing_fence(line: str, fence_char: str, fence_len: int) -> bool:
    """Return True if *line* closes an active CommonMark fence."""
    stripped_lead = line.lstrip(" ")
    leading_spaces = len(line) - len(stripped_lead)
    if leading_spaces > 3 or not stripped_lead.startswith(fence_char):
        return False
    count = 0
    for ch in stripped_lead:
        if ch == fence_char:
            count += 1
        else:
            break
    if count < fence_len:
        return False
    return stripped_lead[count:].strip(" \t\r\n") == ""


def iter_fenced_blocks(text: str) -> Iterator[FencedBlock]:
    """Yield CommonMark fenced code blocks (3+ backticks or tildes, <=3 leading spaces)."""
    lines = text.splitlines()
    in_fence = False
    fence_char = ""
    fence_len = 0
    start_line = 0
    info = ""
    body_lines: list[str] = []

    for idx, line in enumerate(lines, start=1):
        if not in_fence:
            m = _FENCE_OPEN_RE.match(line)
            if not m:
                continue
            marker = m.group(1)
            rest = m.group(2)
            # CommonMark: info string for backtick fences cannot contain backticks.
            if marker[0] == "`" and "`" in rest:
                continue
            in_fence = True
            fence_char = marker[0]
            fence_len = len(marker)
            start_line = idx
            info = rest.strip()
            body_lines = []
        else:
            if _is_closing_fence(line, fence_char, fence_len):
                yield FencedBlock(
                    start_line=start_line,
                    end_line=idx,
                    fence_char=fence_char,
                    fence_len=fence_len,
                    info=info,
                    body="\n".join(body_lines),
                    closed=True,
                )
                in_fence = False
                body_lines = []
            else:
                body_lines.append(line)

    if in_fence:
        yield FencedBlock(
            start_line=start_line,
            end_line=len(lines),
            fence_char=fence_char,
            fence_len=fence_len,
            info=info,
            body="\n".join(body_lines),
            closed=False,
        )


def lines_outside_code(lines: Iterable[str]) -> Iterator[tuple[int, str]]:
    """Yield the 1-based number and text of each line outside ``` blocks.

    Any line that starts with three backticks opens or closes a block, whatever its indent.
    """
    in_code = False
    for number, line in enumerate(lines, 1):
        if line.lstrip().startswith("```"):
            in_code = not in_code
        elif not in_code:
            yield number, line


def fenced_line_mask(lines: Sequence[str]) -> list[bool]:
    """Return a boolean mask of length ``len(lines)``; True for fence delimiters and bodies."""
    mask = [False] * len(lines)
    in_fence = False
    fence_char = ""
    fence_len = 0

    for idx, raw_line in enumerate(lines):
        line = raw_line.rstrip("\r\n")
        if not in_fence:
            m = _FENCE_OPEN_RE.match(line)
            if m:
                marker = m.group(1)
                rest = m.group(2)
                if not (marker[0] == "`" and "`" in rest):
                    in_fence = True
                    fence_char = marker[0]
                    fence_len = len(marker)
                    mask[idx] = True
        else:
            mask[idx] = True
            if _is_closing_fence(line, fence_char, fence_len):
                in_fence = False
    return mask


_BQ_STEP_RE = re.compile(r"^ {0,3}> ?")
_LIST_STEP_RE = re.compile(r"^( {0,3})([-*+]|\d+[.)])( +)")


def strip_markdown_containers(
    raw_line: str,
    *,
    parent_list_indent: int = 0,
) -> tuple[int, int, str, int, list[int]]:
    """Strip CommonMark ``>`` and list markers from *raw_line*.

    When *parent_list_indent* > 0 and no new ``>`` marker appears on the line,
    up to *parent_list_indent* leading spaces belong to the enclosing list item
    before checking for a nested ``- `` / ``1. `` list marker.
    """
    rest = raw_line.rstrip("\r\n")
    q_depth = 0
    inner_col = 0
    marker_indents: list[int] = []
    used_parent = False
    while True:
        expanded = rest.expandtabs(4)
        bq = _BQ_STEP_RE.match(expanded)
        if bq is not None:
            q_depth += 1
            inner_col = 0
            marker_indents.clear()
            used_parent = True
            rest = expanded[len(bq.group(0)) :]
            continue
        if not used_parent and parent_list_indent > 0:
            used_parent = True
            if expanded.startswith(" " * parent_list_indent):
                candidate = expanded[parent_list_indent:]
                if _LIST_STEP_RE.match(candidate) is not None:
                    inner_col += parent_list_indent
                    rest = candidate
                    expanded = rest
        lm = _LIST_STEP_RE.match(expanded)
        if lm is not None:
            spaces_after = len(lm.group(3))
            mw = len(lm.group(1)) + len(lm.group(2)) + (1 if spaces_after >= 5 else spaces_after)
            inner_col += mw
            marker_indents.append(inner_col)
            rest = expanded[mw:]
            continue
        break
    expanded = rest.expandtabs(4)
    stripped = expanded.lstrip(" ")
    extra_indent = len(expanded) - len(stripped)
    return q_depth, inner_col, stripped, extra_indent, marker_indents


def _strip_n_blockquotes(raw_line: str, target_q_depth: int) -> tuple[int, str]:
    """Strip up to *target_q_depth* CommonMark ``>`` prefixes; return ``(matched_depth, rest)``."""
    rest = raw_line.rstrip("\r\n")
    matched = 0
    while matched < target_q_depth:
        expanded = rest.expandtabs(4)
        bq = _BQ_STEP_RE.match(expanded)
        if bq is None:
            break
        matched += 1
        rest = expanded[len(bq.group(0)) :]
    return matched, rest


def container_fenced_line_mask(lines: Sequence[str]) -> list[bool]:
    """Boolean mask for CommonMark code fences, including fences inside lists and blockquotes."""
    mask = [False] * len(lines)
    in_fence = False
    fence_char = ""
    fence_len = 0
    open_q_depth = 0
    open_list_indent = 0
    list_stack: list[tuple[int, int]] = []  # (q_depth, list_content_indent)

    for idx, raw_line in enumerate(lines):
        if in_fence:
            matched_q, after_q = _strip_n_blockquotes(raw_line, open_q_depth)
            if matched_q < open_q_depth:
                in_fence = False
            else:
                expanded = after_q.expandtabs(4)
                stripped = expanded.lstrip(" ")
                indent = len(expanded) - len(stripped)
                if open_list_indent > 0 and stripped and indent < open_list_indent:
                    in_fence = False
                else:
                    mask[idx] = True
                    if (
                        open_list_indent <= indent <= open_list_indent + 3
                        and stripped.startswith(fence_char * fence_len)
                        and stripped.rstrip(" \t") == fence_char * len(stripped.rstrip(" \t"))
                    ):
                        in_fence = False
                    continue

        q_probe, _, _, _, _ = strip_markdown_containers(raw_line)
        prior_list_indent = next(
            (li for qd, li in reversed(list_stack) if qd == q_probe), 0
        )
        q_depth, inner_col, stripped, extra_indent, marker_indents = strip_markdown_containers(
            raw_line, parent_list_indent=prior_list_indent
        )
        list_stack = [(qd, li) for qd, li in list_stack if qd <= q_depth]
        if not marker_indents and stripped:
            total_inner = inner_col + extra_indent
            list_stack = [
                (qd, li)
                for qd, li in list_stack
                if qd < q_depth or total_inner >= li
            ]
        for mi in marker_indents:
            list_stack.append((q_depth, mi))
        active_list_indent = next(
            (li for qd, li in reversed(list_stack) if qd == q_depth), 0
        )
        total_inner = inner_col + extra_indent
        max_fence_indent = active_list_indent + 3
        fm = (
            _CONTAINER_FENCE_RE.match(stripped)
            if total_inner <= max_fence_indent
            else None
        )
        if fm:
            marker, rem = fm.group(1), fm.group(2)
            if not (marker[0] == "`" and "`" in rem):
                in_fence = True
                fence_char = marker[0]
                fence_len = len(marker)
                open_q_depth = q_depth
                open_list_indent = active_list_indent
                mask[idx] = True
    return mask


_CONTAINER_FENCE_RE = re.compile(r"^(`{3,}|~{3,})(.*)$")


def _strip_matching_quotes(value: str) -> str:
    """Strip a single pair of matching outer quotes from a Quarto cell option value."""
    v = value.strip()
    if len(v) >= 2 and v[0] == v[-1] and v[0] in ("'", '"'):
        return v[1:-1]
    return v


def iter_python_cells(text: str) -> Iterator[PythonCell]:
    """Yield executable ``{python}`` code cells with parsed Quarto ``#|`` options."""
    for block in iter_fenced_blocks(text):
        if not _PYTHON_INFO_RE.match(block.info):
            continue
        body_lines = block.body.splitlines() if block.body else []
        options: dict[str, str] = {}
        code_offset = 0
        for idx, line in enumerate(body_lines):
            opt_match = _CELL_OPTION_RE.match(line)
            if opt_match:
                key = opt_match.group(1).strip()
                val = _strip_matching_quotes(opt_match.group(2))
                options[key] = val
                code_offset = idx + 1
            elif line.startswith("#|"):
                code_offset = idx + 1
            else:
                break

        code_lines = body_lines[code_offset:]
        body_start_line = block.start_line + 1 + code_offset
        yield PythonCell(
            start_line=block.start_line,
            end_line=block.end_line,
            body_start_line=body_start_line,
            code="\n".join(code_lines),
            options=options,
            label=options.get("label"),
        )


def _is_escaped(text: str, pos: int) -> bool:
    """Return True if *text[pos]* is preceded by an odd number of backslashes."""
    bs = 0
    j = pos - 1
    while j >= 0 and text[j] == "\\":
        bs += 1
        j -= 1
    return (bs % 2) == 1


def _non_code_segments(line: str) -> list[tuple[int, int]]:
    """Return ``(start, end)`` column spans of *line* outside inline backtick code."""
    segments: list[tuple[int, int]] = []
    n = len(line)
    i = 0
    seg_start = 0

    while i < n:
        if line[i] == "`" and not _is_escaped(line, i):
            tick_end = i
            while tick_end < n and line[tick_end] == "`":
                tick_end += 1
            ticks = tick_end - i
            close_pos = line.find("`" * ticks, tick_end)
            # Ensure closing delimiter has exact tick count
            while close_pos != -1:
                after = close_pos + ticks
                before_ok = close_pos == tick_end or line[close_pos - 1] != "`"
                after_ok = after == n or line[after] != "`"
                if before_ok and after_ok:
                    break
                close_pos = line.find("`" * ticks, close_pos + 1)
            if close_pos != -1:
                if seg_start < i:
                    segments.append((seg_start, i))
                i = close_pos + ticks
                seg_start = i
                continue
            i = tick_end
            continue
        i += 1

    if seg_start < n:
        segments.append((seg_start, n))
    return segments


def find_math_spans(text: str, *, skip_fences: bool = True) -> list[MathSpan]:
    """Find ``$$...$$`` display and ``$...$`` inline math spans outside code fences/spans.

    Respects backslash-escaped ``\\$``, inline backtick spans, and Pandoc's
    currency rules (rejecting spans like ``$5 to $10`` and aborting speculative
    inline scans at any unescaped non-closing ``$`` so currency amounts like
    ``$5`` do not merge into a subsequent ``$x = 1$`` span).
    """
    lines = text.splitlines()
    if not lines:
        return []
    mask = fenced_line_mask(lines) if skip_fences else [False] * len(lines)

    # Precompute line start offsets in a normalized "\n"-joined buffer.
    joined = "\n".join(lines)
    line_starts: list[int] = []
    offset = 0
    for ln in lines:
        line_starts.append(offset)
        offset += len(ln) + 1

    # Build character mask: True = masked (fenced code or inline code span)
    char_masked = [False] * len(joined)
    for line_idx, ln in enumerate(lines):
        base = line_starts[line_idx]
        if mask[line_idx]:
            for p in range(base, base + len(ln)):
                char_masked[p] = True
            continue
        # Mask inline backtick spans on non-fenced lines
        segs = _non_code_segments(ln)
        if len(segs) != 1 or segs[0] != (0, len(ln)):
            for p in range(base, base + len(ln)):
                char_masked[p] = True
            for s, e in segs:
                for p in range(base + s, base + e):
                    char_masked[p] = False

    def _offset_to_line_col(pos: int) -> tuple[int, int]:
        lo, hi = 0, len(line_starts) - 1
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if line_starts[mid] <= pos:
                lo = mid
            else:
                hi = mid - 1
        return lo + 1, pos - line_starts[lo]

    spans: list[MathSpan] = []
    n = len(joined)
    i = 0

    while i < n:
        if char_masked[i] or joined[i] != "$" or _is_escaped(joined, i):
            i += 1
            continue

        # Display math: $$ ... $$
        if i + 1 < n and joined[i + 1] == "$" and not char_masked[i + 1]:
            j = i + 2
            close_pos = -1
            while j + 1 < n:
                if (
                    not char_masked[j]
                    and not char_masked[j + 1]
                    and joined[j] == "$"
                    and joined[j + 1] == "$"
                    and not _is_escaped(joined, j)
                ):
                    close_pos = j
                    break
                j += 1
            if close_pos != -1:
                s_line, s_col = _offset_to_line_col(i)
                e_line, e_col = _offset_to_line_col(close_pos + 2)
                spans.append(
                    MathSpan(
                        start_line=s_line,
                        start_col=s_col,
                        end_line=e_line,
                        end_col=e_col,
                        display=True,
                        content=joined[i + 2 : close_pos],
                    )
                )
                i = close_pos + 2
                continue
            i += 2
            continue

        # Inline math: $ ... $ (Pandoc tex_math_dollars rules)
        if i + 1 >= n or joined[i + 1] in (" ", "\t", "\n", "$"):
            i += 1
            continue

        j = i + 1
        close_pos = -1
        while j < n:
            if char_masked[j]:
                break
            # Do not cross blank lines
            if joined[j] == "\n" and j + 1 < n and joined[j + 1] == "\n":
                break
            if joined[j] == "$" and not _is_escaped(joined, j):
                # Reject $$ as inline closer
                if j + 1 < n and joined[j + 1] == "$":
                    break
                prev_ch = joined[j - 1]
                next_ch = joined[j + 1] if j + 1 < n else ""
                if prev_ch not in (" ", "\t", "\n") and not next_ch.isdigit():
                    close_pos = j
                    break
                # An unescaped $ that cannot close inline math (e.g. a later
                # $x opener or $10 currency token) aborts the speculative scan
                # so an earlier currency $5 cannot merge across into $x = 1$.
                break
            j += 1

        if close_pos != -1:
            s_line, s_col = _offset_to_line_col(i)
            e_line, e_col = _offset_to_line_col(close_pos + 1)
            spans.append(
                MathSpan(
                    start_line=s_line,
                    start_col=s_col,
                    end_line=e_line,
                    end_col=e_col,
                    display=False,
                    content=joined[i + 1 : close_pos],
                )
            )
            i = close_pos + 1
        else:
            i += 1

    return spans


def find_labels(text: str) -> list[QmdLabel]:
    """Extract Quarto label definitions from ``{#kind-...}`` attrs and ``#| label:`` directives."""
    lines = text.splitlines()
    mask = fenced_line_mask(lines)
    labels: list[QmdLabel] = []

    for idx, line in enumerate(lines, start=1):
        if mask[idx - 1]:
            cm = _CELL_LABEL_RE.match(line)
            if cm:
                labels.append(
                    QmdLabel(kind=cm.group(2), label=cm.group(1), line=idx, source="cell")
                )
            continue

        for seg_start, seg_end in _non_code_segments(line):
            seg = line[seg_start:seg_end]
            for attr_m in _ATTR_BLOCK_RE.finditer(seg):
                for lbl_m in _ATTR_LABEL_RE.finditer(attr_m.group(0)):
                    labels.append(
                        QmdLabel(
                            kind=lbl_m.group(2),
                            label=lbl_m.group(1),
                            line=idx,
                            source="attr",
                        )
                    )

    return labels


def find_xrefs(text: str) -> list[QmdXref]:
    """Extract ``@fig-``/``@tbl-``/``@sec-``/``@eq-``/``@lst-``/``@alg-`` refs outside fences/code."""
    lines = text.splitlines()
    mask = fenced_line_mask(lines)
    xrefs: list[QmdXref] = []

    for idx, line in enumerate(lines, start=1):
        if mask[idx - 1]:
            continue
        for seg_start, seg_end in _non_code_segments(line):
            seg = line[seg_start:seg_end]
            for m in _XREF_RE.finditer(seg):
                raw_label = m.group(1).rstrip(".,;:")
                if not raw_label or "-" not in raw_label:
                    continue
                xrefs.append(
                    QmdXref(
                        kind=m.group(2),
                        label=raw_label,
                        line=idx,
                        col=seg_start + m.start(),
                    )
                )

    return xrefs
