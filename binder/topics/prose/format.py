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

from binder.cli.core.qmd import (
    container_fenced_line_mask,
    extract_frontmatter,
    strip_markdown_containers,
)
from binder.cli.core.rule_files import rule_data, strict_case_map
from binder.topics.prose.markdown import blank, replace_spans

TERMS_FILE = "mitpress_terms.yaml"
TECH_TERMS_FILE = "terms.yaml"

_QUOTED_ATTR_STR = r'"(?:[^"\\]|\\.)*"|\'(?:[^\'\\]|\\.)*\''
_UNCLOSED_QUOTE_TAIL = r'"(?:[^"\\]|\\.)*$|\'(?:[^\'\\]|\\.)*$'
_CODE_SPAN_RE = re.compile(r"(`+)(?!`)(?:(?!\n[ \t]*\n).)*?(?<!`)\1(?!`)", re.DOTALL)
_HTML_COMMENT_DOC_RE = re.compile(r"<!--.*?--!?>", re.DOTALL)
_DISPLAY_MATH_DOC_RE = re.compile(r"(?<!\\)\$\$.*?(?<!\\)\$\$", re.DOTALL)
_INLINE_MATH_DOC_RE = re.compile(
    r"(?<!\\)(?<!\$)\$(?!\$)(?:(?!\n[ \t]*\n)(?:[^$\\]|\\.))+?(?<!\\)\$(?!\$)",
    re.DOTALL,
)
_NESTED_LATEX_CMD_RE = re.compile(
    r"\\[A-Za-z]+(?:\[[^\]]*\])?(?:\{(?:[^{}]|\{(?:[^{}]|\{[^{}]*\})*\})*\})*",
    re.DOTALL,
)
_ANGLE_LINK_DEST = r"<(?:[^<>\n\\]|\\.)*>"
_BARE_LINK_DEST = (
    r"(?:(?!\n[ \t]*\n)(?:[^()\s\\]|\\.|\((?:[^()\s\\]|\\.|\([^()\s]*\))*\)))*"
)
_LINK_TITLE_OPT = (
    r'(?:\s+(?:"(?:[^"\\]|\\.)*"|\'(?:[^\'\\]|\\.)*\'|\((?:[^)\\]|\\.)*\)))?'
)
_LINK_TARGET_PAT = (
    rf"\]\(\s*(?:{_ANGLE_LINK_DEST}|{_BARE_LINK_DEST}){_LINK_TITLE_OPT}\s*\)"
    r"|\]\[[^\]]*\]"
)
_REF_LINK_DEF_PAT = (
    rf"(?:^|(?<=\n))(?:[ \t]*>)*[ \t]{{0,3}}\[[^\^\n\]]+\]:[ \t]*(?:\n[ \t]*)?(?:{_ANGLE_LINK_DEST}|\S+)"
    rf"{_LINK_TITLE_OPT}"
)
_DOC_PROTECTED_RE = re.compile(
    r"<!--.*?--!?>"
    r"|(`+)(?!`)(?:(?!\n[ \t]*\n).)*?(?<!`)\1(?!`)"
    r"|\\begin\{tikzpicture\}.*?\\end\{tikzpicture\}"
    r"|<(script|style)\b(?:[^>'\"\n]|\"[^\"\n]*\"|'[^'\n]*')*>.*?</\2\s*>"
    r"|(?<!\\)\$\$.*?(?<!\\)\$\$"
    r"|(?<!\\)(?<!\$)\$(?!\$)(?:(?!\n[ \t]*\n)(?:[^$\\]|\\.))+?(?<!\\)\$(?!\$)"
    r"|\\[A-Za-z]+(?:\[[^\]]*\])?(?:\{(?:[^{}]|\{(?:[^{}]|\{[^{}]*\})*\})*\})*"
    rf"|{_REF_LINK_DEF_PAT}"
    rf"|{_LINK_TARGET_PAT}",
    re.IGNORECASE | re.DOTALL,
)
_HTML_TAG_RE = re.compile(r"""</?[A-Za-z](?:[^>"'\n]|"[^"\n]*"|'[^'\n]*')*>""")
_BRACE_ATTR_BLOCK_RE = re.compile(
    rf"\{{(?:\s*(?:[#.]|[A-Za-z_][\w-]*=))(?:[^{{}}\"'\\]|\\.|{_QUOTED_ATTR_STR})*\}}"
)

_NOT_PROSE = (
    _CODE_SPAN_RE,
    re.compile(r"\$\$?[^$]*\$\$?"),
    re.compile(_LINK_TARGET_PAT),  # link and image targets (including nested parens)
    re.compile(
        r"<[A-Za-z][A-Za-z0-9+.-]*://[^>]+>|<[^>\s]+@[^>\s]+>|\b[A-Za-z][A-Za-z0-9+.-]*://\S+"
    ),
    _HTML_TAG_RE,
    re.compile(r"(?<![\w:])/(?:[\w.-]+/)+[\w.-]*|\b[\w.-]+(?:/[\w.-]+)+/\w[\w.-]*\.[A-Za-z0-9]{1,6}\b"),
    re.compile(
        rf"\{{(?:[^{{}}\"'\\]|\\.|{_QUOTED_ATTR_STR})*\}}"
        rf"|\{{(?:\s*(?:[#.]|[A-Za-z_][\w-]*=))(?:[^{{}}\"'\\]|\\.|{_QUOTED_ATTR_STR})*(?:{_UNCLOSED_QUOTE_TAIL})?$"
    ),
    re.compile(r"@[\w:.\-/]+"),
    re.compile(r"\[\^[^\]]*\]"),
    re.compile(r"\bfn-[\w-]+"),
)

_ATTR_TEXT = re.compile(
    r"""\b(?:fig-cap|tbl-cap|lst-cap|fig-alt|title)=(?:"((?:[^"\\]|\\.)*)"|'((?:[^'\\]|\\.)*)')"""
)
_CHUNK_CAPTION_RE = re.compile(
    r"^((?:[ \t]*>)*\s*#\|\s*(?:fig-cap|tbl-cap|lst-cap|fig-alt)\s*:\s*)(.*?)\s*$"
)
_CHUNK_BLOCK_SCALAR_RE = re.compile(r"^[|>][-+]?$")
_CHUNK_CONT_RE = re.compile(
    r"^((?:[ \t]*>)*\s*#\|\s{2,})(?![A-Za-z_][\w-]*\s*:)(.+?)\s*$"
)
_CHUNK_EMPTY_RE = re.compile(r"^(?:[ \t]*>)*\s*#\|\s*$")
_BLOCKQUOTE_LEAD_RE = re.compile(r"^(?:[ \t]*>)+")
_DIV_ATTR_OPEN_RE = re.compile(r"^\s*:::+\s*\{")
_INLINE_ATTR_UNCLOSED_RE = re.compile(
    rf"\{{(?:\s*(?:[#.]|[A-Za-z_][\w-]*=))(?:[^{{}}\"'\\]|\\.|{_QUOTED_ATTR_STR})*(?:{_UNCLOSED_QUOTE_TAIL})?$"
)
_ATTR_MASK = (
    _CODE_SPAN_RE,
    _DISPLAY_MATH_DOC_RE,
    _INLINE_MATH_DOC_RE,
    re.compile(_LINK_TARGET_PAT),
    re.compile(
        r"<[A-Za-z][A-Za-z0-9+.-]*://[^>]+>|<[^>\s]+@[^>\s]+>|\b[A-Za-z][A-Za-z0-9+.-]*://\S+"
    ),
    _HTML_TAG_RE,
    re.compile(r"(?<![\w:])/(?:[\w.-]+/)+[\w.-]*"),
    _NESTED_LATEX_CMD_RE,
    re.compile(r"@[\w:.\-/]+"),
)

_LIST_ITEM_RE = re.compile(r"^ *(?:[-*+]|\d+[.)]) +")
_BULLET_PREFIX_RE = re.compile(r"^(?:[-*+]|\d+[.)])$")

# O(N) single-pass token scanner for O(1) dictionary lookups against terms.yaml.
# Leading `\` (LaTeX command), `.` (`.safetensors`), and internal `snake_case`
# underscores are excluded while Markdown `_emphasis_` / `__bold__` are matched.
_WORD_TOKEN = re.compile(
    r"(?<![\\.A-Za-z0-9-])(?<![A-Za-z0-9]_)(?<![A-Za-z0-9]__)"
    r"[A-Za-z0-9][A-Za-z0-9-]*"
    r"(?!(?:\.[A-Za-z0-9]|[A-Za-z0-9-]|_+[A-Za-z0-9]))"
)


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


def _attr_value_span(attr_m: re.Match[str]) -> tuple[int, str]:
    if attr_m.group(1) is not None:
        return attr_m.start(1), attr_m.group(1)
    return attr_m.start(2), attr_m.group(2) or ""


def _blank_preserve_newlines(text: str, *patterns: re.Pattern[str]) -> str:
    """Replace every matched character except ``\\n`` with a space."""
    for pat in patterns:
        text = pat.sub(lambda m: re.sub(r"[^\n]", " ", m.group(0)), text)
    return text


def _mask_multiline_protected(
    lines: Sequence[str], body_start: int, fence_mask: Sequence[bool]
) -> list[str]:
    """Blank multiline comments, CommonMark code spans, ``<script>``/``<style>``, math, and LaTeX commands."""
    body_only = [
        " " * len(line) if (idx < body_start - 1 or fence_mask[idx]) else line
        for idx, line in enumerate(lines)
    ]
    doc = _blank_preserve_newlines("\n".join(body_only), _DOC_PROTECTED_RE)
    return doc.split("\n")


def _body_without_code_or_tikz(
    lines: Sequence[str], *, yield_chunk_captions: bool = False
) -> Iterator[tuple[int, str, str, str, tuple[tuple[int, str], ...]]]:
    """Yield ``(number, raw_line, masked_line, kind, span_lines)`` outside code/TikZ/HTML scripts.

    ``kind`` is ``"prose"``, ``"chunk_cap"``, or ``"div_attr"``.
    """
    if not lines:
        return
    _, body_start = extract_frontmatter("\n".join(lines))
    body_lines = ["" if idx < body_start - 1 else l for idx, l in enumerate(lines)]
    fence_mask = container_fenced_line_mask(body_lines)
    masked_lines = _mask_multiline_protected(lines, body_start, fence_mask)
    in_indented_code = False
    in_chunk_cap = False
    in_paragraph = False
    prev_q_depth = 0
    list_stack: list[tuple[int, int]] = []
    div_buf: list[tuple[int, str]] = []

    for idx in range(body_start - 1, len(lines)):
        line = lines[idx]
        masked_line = masked_lines[idx]
        if fence_mask[idx]:
            div_buf.clear()
            in_indented_code = False
            in_paragraph = False
            if yield_chunk_captions:
                cm = _CHUNK_CAPTION_RE.match(line)
                if cm is not None:
                    in_chunk_cap = True
                    raw_val = cm.group(2).strip()
                    if raw_val and not _CHUNK_BLOCK_SCALAR_RE.match(raw_val):
                        yield idx + 1, line, line, "chunk_cap", ((cm.start(2), cm.group(2)),)
                elif in_chunk_cap:
                    cont_m = _CHUNK_CONT_RE.match(line)
                    if cont_m is not None:
                        yield (
                            idx + 1,
                            line,
                            line,
                            "chunk_cap",
                            ((cont_m.start(2), cont_m.group(2)),),
                        )
                    elif not _CHUNK_EMPTY_RE.match(line):
                        in_chunk_cap = False
            continue
        in_chunk_cap = False
        if div_buf:
            if not line.strip():
                _, in_q = _div_attr_state(div_buf)
                if not in_q:
                    div_buf.clear()
                    in_paragraph = False
                    continue
            div_buf.append((idx + 1, line))
            closed, _ = _div_attr_state(div_buf)
            if closed:
                if yield_chunk_captions:
                    yield div_buf[0][0], "", "", "div_attr", tuple(div_buf)
                div_buf.clear()
                in_paragraph = False
            continue
        if _DIV_ATTR_OPEN_RE.match(masked_line):
            in_indented_code = False
            in_paragraph = False
            candidate = [(idx + 1, line)]
            closed, _ = _div_attr_state(candidate)
            if closed:
                if yield_chunk_captions:
                    yield idx + 1, line, masked_line, "div_attr", tuple(candidate)
            else:
                div_buf = candidate
            continue
        if not line.strip():
            in_paragraph = False
            list_stack = [(qd, li) for qd, li in list_stack if qd == 0]
            if prev_q_depth > 0:
                in_indented_code = False
            prev_q_depth = 0
            continue
        if _BLOCKQUOTE_LEAD_RE.match(line) and not _BLOCKQUOTE_LEAD_RE.sub("", line).strip():
            q_only, _, _, _, _ = strip_markdown_containers(line)
            in_paragraph = False
            list_stack = [(qd, li) for qd, li in list_stack if qd <= q_only]
            if q_only < prev_q_depth:
                in_indented_code = False
            prev_q_depth = q_only
            continue
        q_probe, _, _, _, _ = strip_markdown_containers(line)
        prior_li = next((li for qd, li in reversed(list_stack) if qd == q_probe), 0)
        q_depth, base_col, stripped_content, extra_indent, marker_indents = strip_markdown_containers(
            line, parent_list_indent=prior_li
        )
        if q_depth < prev_q_depth:
            in_indented_code = False
            in_paragraph = False
        prev_q_depth = q_depth
        list_stack = [(qd, li) for qd, li in list_stack if qd <= q_depth]
        if marker_indents:
            for mi in marker_indents:
                list_stack.append((q_depth, mi))
            if extra_indent >= 4:
                in_indented_code = True
                in_paragraph = False
                continue
            in_indented_code = False
        else:
            indent_cols = base_col + extra_indent
            list_stack = [
                (qd, li)
                for qd, li in list_stack
                if qd < q_depth or indent_cols >= li
            ]
            # Any 4+-space indented block outside an open paragraph is treated conservatively as code
            active_list_indent = next(
                (li for qd, li in reversed(list_stack) if qd == q_depth), None
            )
            code_threshold = min(4, active_list_indent + 4) if active_list_indent is not None else 4
            if indent_cols >= code_threshold and (in_indented_code or not in_paragraph):
                in_indented_code = True
                in_paragraph = False
                continue
            in_indented_code = False
        in_paragraph = not stripped_content.startswith(("#", ":::", "---"))
        yield idx + 1, line, masked_line, "prose", ()
        unclosed_m = _INLINE_ATTR_UNCLOSED_RE.search(masked_line)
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
        val_start, val_raw = _attr_value_span(attr_m)
        attr_prose = _blank_preserve_newlines(val_raw, *exempt, *_ATTR_MASK)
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
    for number, line, masked_line, kind, span_lines in _body_without_code_or_tikz(
        lines, yield_chunk_captions=include_attributes
    ):
        if kind == "chunk_cap":
            for val_start, val_raw in span_lines:
                cap_prose = blank(val_raw, *exempt, *_ATTR_MASK)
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
                blank(masked_line, *exempt, *_NOT_PROSE),
                rules,
                include_variants=include_variants,
                include_spellings=True,
            )
        ]
        if include_attributes:
            for brace_m in _BRACE_ATTR_BLOCK_RE.finditer(masked_line):
                b_start = brace_m.start()
                for attr_m in _ATTR_TEXT.finditer(brace_m.group(0)):
                    rel_val_start, val_raw = _attr_value_span(attr_m)
                    val_start = b_start + rel_val_start
                    attr_prose = blank(val_raw, *exempt, *_ATTR_MASK)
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
                parts = word.split("-")
                n_parts = len(parts)
                offset = s
                idx_p = 0
                while idx_p < n_parts:
                    matched_span = 0
                    for end_p in range(n_parts, idx_p, -1):
                        sub = "-".join(parts[idx_p:end_p])
                        if not sub:
                            continue
                        sub_allowed = tmap.get(sub.lower())
                        if sub_allowed is not None:
                            _record_term_mismatch(
                                found,
                                sub,
                                sub_allowed,
                                prose,
                                offset,
                                offset + len(sub),
                                include_variants=include_variants,
                                allow_initial_cap=(idx_p == 0),
                            )
                            offset += len(sub) + 1
                            idx_p = end_p
                            matched_span = 1
                            break
                    if not matched_span:
                        offset += len(parts[idx_p]) + 1
                        idx_p += 1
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
