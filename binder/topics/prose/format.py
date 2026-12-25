"""Change words to the spellings in ``rules/mitpress_terms.yaml`` and ``rules/terms.yaml``.

Before: ``a tradeoff in pytorch``. After: ``a trade-off in PyTorch``.

This module turns text into text. ``binder format mitpress-terms`` writes unambiguous
single-form prose edits; ``spelling_dict.py`` reports both single-form and multi-variant
term mismatches across prose, chunk-option captions, and caption/title attributes.
"""

from __future__ import annotations

import re
from functools import lru_cache
from typing import Iterator, NamedTuple, Sequence

from binder.cli.core.qmd import extract_frontmatter, fenced_line_mask
from binder.cli.core.rule_files import rule_data, strict_case_map
from binder.topics.prose.markdown import blank, replace_spans

TERMS_FILE = "mitpress_terms.yaml"
TECH_TERMS_FILE = "terms.yaml"

_QUOTED_ATTR_STR = r'"(?:[^"\\]|\\.)*"|\'(?:[^\'\\]|\\.)*\''
_UNCLOSED_QUOTE_TAIL = r'"(?:[^"\\]|\\.)*$|\'(?:[^\'\\]|\\.)*$'
_CODE_SPAN_RE = re.compile(r"(`+)(?!`).*?(?<!`)\1(?!`)")

_NOT_PROSE = (
    _CODE_SPAN_RE,
    re.compile(r"\$\$?[^$]*\$\$?"),
    re.compile(r"\]\([^)]*\)"),  # link and image targets
    re.compile(r"<[A-Za-z][A-Za-z0-9+.-]*://[^>]+>|\b[A-Za-z][A-Za-z0-9+.-]*://\S+"),
    re.compile(r"(?<![\w:])/(?:[\w.-]+/)+[\w.-]*"),  # absolute filesystem paths (/usr/local/cuda/bin)
    re.compile(
        rf"\{{(?:[^{{}}\"'\\]|\\.|{_QUOTED_ATTR_STR})*\}}"
        rf"|\{{(?:\s*(?:[#.]|[A-Za-z_][\w-]*=))(?:[^{{}}\"'\\]|\\.|{_QUOTED_ATTR_STR})*(?:{_UNCLOSED_QUOTE_TAIL})?$"
    ),
    re.compile(r"@[\w:.\-/]+"),
    re.compile(r"\[\^[^\]]*\]"),
    re.compile(r"\bfn-[\w-]+"),
)

_ATTR_TEXT = re.compile(r'\b(fig-cap|tbl-cap|lst-cap|fig-alt|title)="((?:[^"\\]|\\.)*)"')
_CHUNK_CAPTION_RE = re.compile(r"^(\s*#\|\s*(?:fig-cap|tbl-cap|lst-cap|fig-alt)\s*:\s*)(.+?)\s*$")
_DIV_ATTR_OPEN_RE = re.compile(r"^\s*:::+\s*\{")
_INLINE_ATTR_UNCLOSED_RE = re.compile(
    rf"\{{(?:\s*(?:[#.]|[A-Za-z_][\w-]*=))(?:[^{{}}\"'\\]|\\.|{_QUOTED_ATTR_STR})*(?:{_UNCLOSED_QUOTE_TAIL})?$"
)
_HTML_OPEN_RE = re.compile(r"^\s*<(style|script)\b", re.IGNORECASE)
_HTML_CLOSE_RE = re.compile(r"</(style|script)\s*>", re.IGNORECASE)
_ATTR_MASK = (
    _CODE_SPAN_RE,
    re.compile(r"\$\$?[^$]*\$\$?"),
    re.compile(r"\]\([^)]*\)"),
    re.compile(r"<[A-Za-z][A-Za-z0-9+.-]*://[^>]+>|\b[A-Za-z][A-Za-z0-9+.-]*://\S+"),
    re.compile(r"(?<![\w:])/(?:[\w.-]+/)+[\w.-]*"),
    re.compile(r"\\(?:ref|index)\{[^}]*\}"),
    re.compile(r"@[\w:.\-/]+"),
)

_LIST_ITEM_RE = re.compile(r"^ *(?:[-*+]|\d+[.)]) +")
_BULLET_PREFIX_RE = re.compile(r"^(?:[-*+]|\d+[.)])$")

# O(N) single-pass token scanner for O(1) dictionary lookups against terms.yaml.
# Leading `.` is excluded (e.g. `.safetensors` file extension); trailing `.` is
# excluded only when followed by an identifier character (e.g. `torch.compile`).
_WORD_TOKEN = re.compile(r"(?<![.\w-])[A-Za-z0-9][A-Za-z0-9-]*(?!(?:\.\w|[\w-]))")


class _Rules(NamedTuple):
    """Compiled spelling patterns and O(1) canonical term casing map."""

    spellings: tuple[tuple[re.Pattern[str], str], ...]
    term_map: dict[str, tuple[str, ...]]
    exempt: tuple[re.Pattern[str], ...]


def _is_sentence_or_cell_start(text: str, pos: int) -> bool:
    """Return True if *pos* begins a line, list bullet, table cell, or sentence after punctuation."""
    prefix = text[:pos].rstrip()
    if not prefix:
        return True
    if _BULLET_PREFIX_RE.match(prefix.lstrip()):
        return True
    return prefix.endswith(("|", ":", ".", "!", "?", "**", "*"))


def _allows_initial_cap(found: str, allowed: tuple[str, ...], text: str, pos: int) -> bool:
    """Allow sentence/bullet/cell-initial capital on lowercase-first words (e.g. ``Im2col``, ``MicroVM``)."""
    if len(allowed) == 1:
        canon = allowed[0]
        if (
            canon
            and canon[0].islower()
            and found == canon[0].upper() + canon[1:]
            and _is_sentence_or_cell_start(text, pos)
        ):
            return True
    return False


def fix_terms(text: str) -> str:
    """Return the text with every unambiguous single-form term in the book's spelling."""
    lines = text.splitlines(keepends=True)
    raw_lines = [line.rstrip("\n") for line in lines]
    for index, line, edits in misspelled_terms(
        raw_lines, include_variants=False, include_attributes=False
    ):
        lines[index] = replace_spans(line, edits) + lines[index][len(line) :]
    return "".join(lines)


def _div_attr_state(lines: Sequence[tuple[int, str]]) -> tuple[bool, bool]:
    """Return ``(is_closed, in_quote)`` across accumulated ``::: { ...`` lines."""
    started = False
    depth = 0
    quote: str | None = None
    escaped = False
    for _, text in lines:
        for ch in text:
            if quote is not None:
                if escaped:
                    escaped = False
                elif ch == "\\":
                    escaped = True
                elif ch == quote:
                    quote = None
                continue
            if not started:
                if ch == "{":
                    started = True
                    depth = 1
                continue
            if ch in {'"', "'"}:
                quote = ch
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth <= 0:
                    return True, False
    return False, quote is not None


def _body_without_code_or_tikz(
    lines: Sequence[str], *, yield_chunk_captions: bool = False
) -> Iterator[tuple[int, str, str, tuple[tuple[int, str], ...]]]:
    """Yield ``(number, line, kind, span_lines)`` outside YAML, code, HTML scripts, and TikZ.

    ``kind`` is ``"prose"``, ``"chunk_cap"``, or ``"div_attr"``.
    """
    if not lines:
        return
    _, body_start = extract_frontmatter("\n".join(lines))
    fence_mask = fenced_line_mask(lines)
    in_tikz = False
    in_html_block = False
    in_indented_code = False
    prev_blank = True
    list_content_indent: int | None = None
    div_buf: list[tuple[int, str]] = []

    for idx in range(body_start - 1, len(lines)):
        line = lines[idx]
        if fence_mask[idx]:
            div_buf.clear()
            in_indented_code = False
            prev_blank = False
            list_content_indent = None
            if yield_chunk_captions and _CHUNK_CAPTION_RE.match(line):
                yield idx + 1, line, "chunk_cap", ()
            continue
        if "\\begin{tikzpicture}" in line:
            div_buf.clear()
            in_tikz = True
            continue
        if in_tikz:
            if "\\end{tikzpicture}" in line:
                in_tikz = False
            continue
        if _HTML_OPEN_RE.match(line):
            div_buf.clear()
            in_html_block = not bool(_HTML_CLOSE_RE.search(line))
            continue
        if in_html_block:
            if _HTML_CLOSE_RE.search(line):
                in_html_block = False
            continue
        if div_buf:
            if not line.strip():
                _, in_q = _div_attr_state(div_buf)
                if not in_q:
                    div_buf.clear()
                    prev_blank = True
                    continue
            div_buf.append((idx + 1, line))
            closed, _ = _div_attr_state(div_buf)
            if closed:
                if yield_chunk_captions:
                    yield div_buf[0][0], "", "div_attr", tuple(div_buf)
                div_buf.clear()
            continue
        if _DIV_ATTR_OPEN_RE.match(line):
            in_indented_code = False
            prev_blank = False
            list_content_indent = None
            candidate = [(idx + 1, line)]
            closed, _ = _div_attr_state(candidate)
            if closed:
                if yield_chunk_captions:
                    yield idx + 1, line, "div_attr", tuple(candidate)
            else:
                div_buf = candidate
            continue
        if not line.strip():
            prev_blank = True
            continue
        expanded = line.expandtabs(4)
        indent_cols = len(expanded) - len(expanded.lstrip(" "))
        code_threshold = (list_content_indent + 4) if list_content_indent is not None else 4
        if indent_cols >= code_threshold and (in_indented_code or prev_blank):
            in_indented_code = True
            prev_blank = False
            continue
        in_indented_code = False
        m_list = _LIST_ITEM_RE.match(expanded)
        if m_list is not None:
            list_content_indent = len(m_list.group(0))
        elif indent_cols == 0:
            list_content_indent = None
        prev_blank = False
        yield idx + 1, line, "prose", ()
        unclosed_m = _INLINE_ATTR_UNCLOSED_RE.search(
            blank(line, _CODE_SPAN_RE, re.compile(r"\$\$?[^$]*\$\$?"))
        )
        if unclosed_m is not None:
            tail = " " * unclosed_m.start() + line[unclosed_m.start() :]
            closed, _ = _div_attr_state([(idx + 1, tail)])
            if not closed:
                div_buf = [(idx + 1, tail)]


def _iter_div_attr_issues(
    span_lines: tuple[tuple[int, str], ...],
    rules: _Rules,
    exempt: tuple[re.Pattern[str], ...],
    *,
    include_variants: bool,
) -> Iterator[tuple[int, str, int, int, str, bool]]:
    joined = "\n".join(text for _, text in span_lines)
    offsets: list[tuple[int, int, int, str]] = []
    pos = 0
    for number, text in span_lines:
        offsets.append((pos, pos + len(text), number - 1, text))
        pos += len(text) + 1
    for attr_m in _ATTR_TEXT.finditer(joined):
        val_start = attr_m.start(2)
        attr_prose = blank(attr_m.group(2), *exempt, *_ATTR_MASK)
        for s, e, right in _edits(
            attr_prose,
            rules,
            include_variants=include_variants,
            include_spellings=False,
        ):
            abs_s = val_start + s
            abs_e = val_start + e
            for lo, hi, line_idx, raw_line in offsets:
                if lo <= abs_s and abs_e <= hi:
                    yield line_idx, raw_line, abs_s - lo, abs_e - lo, right, False
                    break


def iter_term_issues(
    lines: Sequence[str],
    *,
    include_variants: bool = True,
    include_attributes: bool = True,
) -> Iterator[tuple[int, str, int, int, str, bool]]:
    """Yield ``(index, line, start, end, right, auto_fixable)`` for each term mismatch."""
    rules = _rules()
    exempt = rules.exempt
    for number, line, kind, span_lines in _body_without_code_or_tikz(
        lines, yield_chunk_captions=include_attributes
    ):
        if kind == "chunk_cap":
            cm = _CHUNK_CAPTION_RE.match(line)
            if cm:
                val_start = cm.start(2)
                cap_prose = blank(cm.group(2), *exempt, *_ATTR_MASK)
                for s, e, right in _edits(
                    cap_prose,
                    rules,
                    include_variants=include_variants,
                    include_spellings=False,
                ):
                    yield number - 1, line, val_start + s, val_start + e, right, False
            continue
        if kind == "div_attr":
            yield from _iter_div_attr_issues(
                span_lines,
                rules,
                exempt,
                include_variants=include_variants,
            )
            continue
        if line.lstrip().startswith("#|"):
            continue
        prose_edits = [
            (s, e, right, " / " not in right)
            for s, e, right in _edits(
                blank(line, *exempt, *_NOT_PROSE),
                rules,
                include_variants=include_variants,
                include_spellings=True,
            )
        ]
        if include_attributes:
            for attr_m in _ATTR_TEXT.finditer(line):
                val_start = attr_m.start(2)
                attr_prose = blank(attr_m.group(2), *exempt, *_ATTR_MASK)
                for s, e, right in _edits(
                    attr_prose,
                    rules,
                    include_variants=include_variants,
                    include_spellings=False,
                ):
                    prose_edits.append((val_start + s, val_start + e, right, False))
            deduped: list[tuple[int, int, str, bool]] = []
            for item in sorted(prose_edits, key=lambda it: (it[0], it[1])):
                if not deduped or item[0] >= deduped[-1][1]:
                    deduped.append(item)
            prose_edits = deduped
        for s, e, right, auto_fixable in prose_edits:
            yield number - 1, line, s, e, right, auto_fixable


def misspelled_terms(
    lines: Sequence[str],
    *,
    include_variants: bool = True,
    include_attributes: bool = False,
) -> Iterator[tuple[int, str, list[tuple[int, int, str]]]]:
    """Yield ``(index, line, edits)`` for each line with a term to change."""
    cur_index: int | None = None
    cur_line = ""
    cur_edits: list[tuple[int, int, str]] = []
    for index, line, s, e, right, _ in iter_term_issues(
        lines,
        include_variants=include_variants,
        include_attributes=include_attributes,
    ):
        if cur_index is not None and index != cur_index:
            yield cur_index, cur_line, cur_edits
            cur_edits = []
        cur_index = index
        cur_line = line
        cur_edits.append((s, e, right))
    if cur_index is not None and cur_edits:
        yield cur_index, cur_line, cur_edits


def _dedup_edits(found: list[tuple[int, int, str]]) -> list[tuple[int, int, str]]:
    edits: list[tuple[int, int, str]] = []
    for edit in sorted(found):
        if not edits or edit[0] >= edits[-1][1]:
            edits.append(edit)
    return edits


def _record_term_mismatch(
    found: list[tuple[int, int, str]],
    word: str,
    allowed: tuple[str, ...],
    prose: str,
    s: int,
    e: int,
    *,
    include_variants: bool,
    allow_initial_cap: bool = True,
) -> None:
    if word in allowed:
        return
    if allow_initial_cap and _allows_initial_cap(word, allowed, prose, s):
        return
    if len(allowed) > 1:
        if include_variants:
            found.append((s, e, " / ".join(allowed)))
    else:
        found.append((s, e, allowed[0]))


def _edits(
    prose: str,
    rules: _Rules,
    *,
    include_variants: bool = True,
    include_spellings: bool = True,
) -> list[tuple[int, int, str]]:
    """Return ``(start, end, right form)`` changes for one line, without overlaps."""
    found: list[tuple[int, int, str]] = []
    if include_spellings:
        found.extend(
            (*match.span(), match.expand(right))
            for wrong, right in rules.spellings
            for match in wrong.finditer(prose)
        )
    tmap = rules.term_map
    if tmap:
        for match in _WORD_TOKEN.finditer(prose):
            word = match[0]
            s, e = match.span()
            allowed = tmap.get(word.lower())
            if allowed is not None:
                _record_term_mismatch(
                    found, word, allowed, prose, s, e, include_variants=include_variants
                )
            elif "-" in word:
                offset = s
                for part_idx, part in enumerate(word.split("-")):
                    if part:
                        part_allowed = tmap.get(part.lower())
                        if part_allowed is not None:
                            _record_term_mismatch(
                                found,
                                part,
                                part_allowed,
                                prose,
                                offset,
                                offset + len(part),
                                include_variants=include_variants,
                                allow_initial_cap=(part_idx == 0),
                            )
                    offset += len(part) + 1
    return _dedup_edits(found)


@lru_cache(maxsize=1)
def _rules() -> _Rules:
    """Compile ``mitpress_terms.yaml`` and ``terms.yaml``."""
    data = rule_data(TERMS_FILE)
    return _Rules(
        spellings=tuple(
            (re.compile(item["pattern"]), item["replacement"])
            for item in data.get("spelling_terms") or []
        ),
        term_map=strict_case_map(),
        exempt=tuple(re.compile(item["pattern"]) for item in data.get("exempt_patterns") or []),
    )
