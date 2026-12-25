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

_NOT_PROSE = (
    re.compile(r"`[^`]*`"),
    re.compile(r"\$\$?[^$]*\$\$?"),
    re.compile(r"\]\([^)]*\)"),  # link and image targets
    re.compile(r"<https?://[^>]+>|https?://\S+"),
    re.compile(r"\{[^}]*\}"),
    re.compile(r"@[\w:.\-/]+"),
    re.compile(r"\[\^[^\]]*\]"),
    re.compile(r"\bfn-[\w-]+"),
)

_ATTR_TEXT = re.compile(r'\b(fig-cap|tbl-cap|lst-cap|fig-alt|title)="([^"]+)"')
_CHUNK_CAPTION_RE = re.compile(r"^(\s*#\|\s*(?:fig-cap|tbl-cap|lst-cap|fig-alt)\s*:\s*)(.+?)\s*$")
_ATTR_MASK = (
    re.compile(r"`[^`]*`"),
    re.compile(r"\$\$?[^$]*\$\$?"),
    re.compile(r"\]\([^)]*\)"),
    re.compile(r"<https?://[^>]+>|https?://\S+"),
    re.compile(r"\\(?:ref|index)\{[^}]*\}"),
    re.compile(r"@[\w:.\-/]+"),
)

_LIST_ITEM_RE = re.compile(r"^ {0,3}(?:[-*+]|\d+[.)])\s")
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


def _body_without_code_or_tikz(
    lines: Sequence[str], *, yield_chunk_captions: bool = False
) -> Iterator[tuple[int, str, bool]]:
    """Yield 1-based ``(number, line, is_chunk_caption)`` outside YAML, code, and TikZ."""
    if not lines:
        return
    _, body_start = extract_frontmatter("\n".join(lines))
    fence_mask = fenced_line_mask(lines)
    in_tikz = False
    in_indented_code = False
    prev_blank = True
    in_list = False

    for idx in range(body_start - 1, len(lines)):
        line = lines[idx]
        if fence_mask[idx]:
            in_indented_code = False
            prev_blank = False
            in_list = False
            if yield_chunk_captions and _CHUNK_CAPTION_RE.match(line):
                yield idx + 1, line, True
            continue
        if "\\begin{tikzpicture}" in line:
            in_tikz = True
            continue
        if in_tikz:
            if "\\end{tikzpicture}" in line:
                in_tikz = False
            continue
        if not line.strip():
            prev_blank = True
            continue
        is_four_space = line.startswith(("    ", "\t"))
        if is_four_space and (in_indented_code or (prev_blank and not in_list)):
            in_indented_code = True
            prev_blank = False
            continue
        if not is_four_space:
            in_indented_code = False
            in_list = bool(_LIST_ITEM_RE.match(line))
        prev_blank = False
        yield idx + 1, line, False


def misspelled_terms(
    lines: Sequence[str],
    *,
    include_variants: bool = True,
    include_attributes: bool = False,
) -> Iterator[tuple[int, str, list[tuple[int, int, str]]]]:
    """Yield ``(index, line, edits)`` for each line with a term to change."""
    rules = _rules()
    exempt = rules.exempt
    for number, line, is_chunk_cap in _body_without_code_or_tikz(
        lines, yield_chunk_captions=include_attributes
    ):
        if is_chunk_cap:
            cm = _CHUNK_CAPTION_RE.match(line)
            if cm:
                val_start = cm.start(2)
                cap_prose = blank(cm.group(2), *exempt, *_ATTR_MASK)
                cap_edits = [
                    (val_start + s, val_start + e, right)
                    for s, e, right in _edits(
                        cap_prose,
                        rules,
                        include_variants=include_variants,
                        include_spellings=False,
                    )
                ]
                if cap_edits:
                    yield number - 1, line, cap_edits
            continue
        if line.lstrip().startswith("#|"):
            continue
        edits = _edits(
            blank(line, *exempt, *_NOT_PROSE),
            rules,
            include_variants=include_variants,
            include_spellings=True,
        )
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
                    edits.append((val_start + s, val_start + e, right))
            edits = _dedup_edits(edits)
        if edits:
            yield number - 1, line, edits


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
    if s > 0 and prose[s - 1] in {'"', "“", "'"}:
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
