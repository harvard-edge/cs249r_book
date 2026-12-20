"""Footnote validation checks extracted from ``ValidateCommand``.

Covers the ``footnotes`` check group: placement, integrity, cross-chapter,
capitalization, definition-shape, slug-taxonomy, silence-rule, physical-units,
sentence-count, and lead-in-capitalization.
"""

from __future__ import annotations

import re
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from rich.markup import escape as _rich_escape

try:
    from ..core.validation_types import ValidationIssue, ValidationRunResult
except ImportError:
    try:
        from core.validation_types import ValidationIssue, ValidationRunResult
    except ImportError:
        try:
            from cli.core.validation_types import ValidationIssue, ValidationRunResult
        except ImportError:
            from binder.cli.core.validation_types import ValidationIssue, ValidationRunResult


def line_for_token(content: str, token: str) -> int:
    """Return the 1-based line of a token's first occurrence, or 1 when absent."""
    index = content.find(token)
    if index < 0:
        return 1
    return content[:index].count("\n") + 1


def run_footnote_placement(vc: Any, root: Path) -> ValidationRunResult:
    """footnotes --scope placement: flag footnotes in forbidden or misanchored spots.

    Reports inline ``^[...]`` footnotes, markers right after a citation, before punctuation, or
    stacked, ``:[^fn-...]`` definitions, definitions placed between items of one list, and
    markers in table cells, captions, callout titles, or boxing div blocks. Spacing-only divs
    such as ``.fallacy-pitfall`` do not count as boxes.
    """
    start = time.time()
    files = vc._qmd_files(root)
    issues: List[ValidationIssue] = []

    fn_pat = re.compile(r"\[\^fn-[\w-]+\]")
    fn_def_pat = re.compile(r"^\[\^(fn-[\w-]+)\]:")
    inline_fn_pat = re.compile(r"\^\[[^\]]+\]")
    list_item_pat = re.compile(r"^(?P<indent>\s*)(?P<marker>(?:[-+*]|\d+[.)]))\s+")
    table_sep_pat = re.compile(r"^\|[\s\-:+]+\|")
    # Citation-then-footnote: visually anchors the footnote to the
    # bibliographic reference instead of the concept term. \s*
    # tolerates any whitespace between the two tokens (zero, single
    # space, multiple spaces) — the misanchoring is the same
    # regardless of how they are spaced.
    # See book-prose.md §5 ("Footnote Marker Placement").
    cite_then_fn_pat = re.compile(r"(\[@[^\]\s]+\])\s*(\[\^fn-[\w-]+\])")
    fn_before_punct_pat = re.compile(r"(\[\^fn-[\w-]+\])\s*([\.,;:!?])")
    fn_before_quote_pat = re.compile(r"(\[\^fn-[\w-]+\])\s*([\"”])")
    punct_space_fn_pat = re.compile(r"([\.,;:!?])\s+(\[\^fn-[\w-]+\])")
    stacked_fn_pat = re.compile(r"(\[\^fn-[\w-]+\])\s*(\[\^fn-[\w-]+\])")
    def_colon_prefix_pat = re.compile(r"^:\s*\[\^fn-[\w-]+\]")

    # Div classes that are SPACING wrappers, not boxes. `footnote_in_div`
    # exists because a footnote inside a box (tcolorbox callout, minipage,
    # float) lands in a restricted mode where the sidenote breaks. A div
    # that compiles to a bare \begingroup...\endgroup does not box its
    # content, so a footnote inside it renders normally and must not be
    # flagged.
    #
    # .fallacy-pitfall (filters/fallacy-pitfall.lua, added 2026-08 for the
    # publisher's Fallacy/Pitfall spacing request) emits only
    # \par\Needspace\addvspace\begingroup\setlength{\parindent}{0pt} ...
    # \par\endgroup. Wrapping existing Fallacy prose in it swallowed a
    # pre-existing footnote and produced a false positive.
    footnote_safe_div_classes = {"fallacy-pitfall"}
    div_class_pat = re.compile(r"^:{3,4}\s*\{([^}]*)\}")

    for file in files:
        lines = vc._read_text(file).splitlines()
        div_depth = 0
        div_start_line = 0
        # Parallel to div_depth: True where the enclosing div boxes content.
        div_boxes: List[bool] = []

        def previous_list_item(line_index: int) -> Optional[Tuple[int, int]]:
            """Return (line, indent) for the list item immediately before a block."""
            for prev_index in range(line_index - 1, -1, -1):
                prev_line = lines[prev_index]
                prev_stripped = prev_line.strip()
                if not prev_stripped:
                    continue
                if fn_def_pat.match(prev_stripped):
                    return None
                if (
                    prev_stripped.startswith("#")
                    or prev_stripped.startswith(":::")
                    or prev_stripped.startswith("```")
                    or prev_stripped.startswith("|")
                ):
                    return None
                marker = list_item_pat.match(prev_line)
                if marker:
                    return prev_index + 1, len(marker.group("indent"))
                if not prev_line.startswith((" ", "\t")):
                    return None
            return None

        def next_list_item_after_footnote(line_index: int) -> Optional[Tuple[int, int]]:
            """Return (line, indent) when a later list item follows before prose."""
            for next_index in range(line_index + 1, len(lines)):
                next_line = lines[next_index]
                next_stripped = next_line.strip()
                if not next_stripped:
                    continue
                if fn_def_pat.match(next_stripped):
                    continue
                marker = list_item_pat.match(next_line)
                if marker:
                    return next_index + 1, len(marker.group("indent"))
                if next_line.startswith((" ", "\t")):
                    continue
                return None
            return None

        for idx, line in enumerate(lines, 1):
            stripped = line.strip()

            # Track div nesting
            if re.match(r"^:{3,4}\s*\{", stripped) or re.match(r"^:{3,4}\s+\w", stripped):
                div_depth += 1
                attr_match = div_class_pat.match(stripped)
                classes = {
                    token.lstrip(".")
                    for token in (attr_match.group(1).split() if attr_match else [])
                    if token.startswith(".")
                }
                div_boxes.append(not (classes & footnote_safe_div_classes))
                if div_depth == 1:
                    div_start_line = idx
            elif re.match(r"^:{3,4}\s*$", stripped):
                if div_depth > 0:
                    div_depth -= 1
                    if div_boxes:
                        div_boxes.pop()
                    if div_depth == 0:
                        div_start_line = 0

            fn_def = fn_def_pat.match(stripped)
            if fn_def:
                prev_list = previous_list_item(idx - 1)
                next_list = next_list_item_after_footnote(idx - 1)
                if prev_list and next_list:
                    issues.append(
                        ValidationIssue(
                            file=vc._relative_file(file),
                            line=idx,
                            code="footnote_def_interrupts_list",
                            message=(
                                f"Footnote definition [^{fn_def.group(1)}]: appears between "
                                f"list items (previous item line {prev_list[0]}, next item "
                                f"line {next_list[0]}). Move the definition after the complete "
                                f"Markdown list so Pandoc preserves the list structure."
                            ),
                            severity="error",
                            context=stripped[:80],
                        )
                    )

            # Check inline footnotes (always forbidden). Mask inline code
            # first: a regex such as `^[0-9]+$` is not footnote syntax.
            line_no_code = re.sub(r"`[^`]*`", lambda m: " " * len(m.group(0)), line)
            for m in inline_fn_pat.finditer(line_no_code):
                issues.append(
                    ValidationIssue(
                        file=vc._relative_file(file),
                        line=idx,
                        code="inline_footnote",
                        message="Inline footnote syntax; use [^fn-name] reference format",
                        severity="error",
                        context=m.group(0)[:80],
                    )
                )

            # Citation immediately followed by footnote marker
            # ([@cite][^fn-...]) — the marker should anchor to the
            # concept term, not the bibliographic reference.
            # rich-escape the bracketed tokens so [@key] doesn't get
            # eaten by Rich's variable-interpolation markup.
            for m in cite_then_fn_pat.finditer(line):
                cite, fn = m.group(1), m.group(2)
                issues.append(
                    ValidationIssue(
                        file=vc._relative_file(file),
                        line=idx,
                        code="footnote_after_citation",
                        message=(
                            f"Footnote {_rich_escape(fn)} placed immediately "
                            f"after citation {_rich_escape(cite)}; the marker "
                            f"should anchor to the concept term it "
                            f"elaborates, not the bibliographic reference. "
                            f"Move the marker leftward onto the term (see "
                            f"book-prose.md §5)."
                        ),
                        severity="error",
                        context=_rich_escape(m.group(0)[:80]),
                    )
                )

            if def_colon_prefix_pat.match(stripped):
                issues.append(
                    ValidationIssue(
                        file=vc._relative_file(file),
                        line=idx,
                        code="footnote_def_colon_prefix",
                        message="Footnote definition starts with ':[^fn-name]'; use canonical '[^fn-name]:' syntax",
                        severity="error",
                        context=stripped[:80],
                    )
                )

            if not fn_def:
                for m in fn_before_punct_pat.finditer(line):
                    fn_marker, punct = m.group(1), m.group(2)
                    issues.append(
                        ValidationIssue(
                            file=vc._relative_file(file),
                            line=idx,
                            code="footnote_inside_punctuation",
                            message=f"Footnote {_rich_escape(fn_marker)} placed before punctuation '{punct}'; move marker after punctuation per CMOS §14.19/§14.26",
                            severity="error",
                            context=_rich_escape(stripped[:80]),
                        )
                    )

                for m in fn_before_quote_pat.finditer(line):
                    fn_marker, quote = m.group(1), m.group(2)
                    issues.append(
                        ValidationIssue(
                            file=vc._relative_file(file),
                            line=idx,
                            code="footnote_inside_quote",
                            message=f"Footnote {_rich_escape(fn_marker)} placed before closing quotation mark '{quote}'; move marker after quote per CMOS §14.19/§14.26",
                            severity="error",
                            context=_rich_escape(stripped[:80]),
                        )
                    )

                if not stripped.startswith("#"):
                    for m in punct_space_fn_pat.finditer(line):
                        punct, fn_marker = m.group(1), m.group(2)
                        issues.append(
                            ValidationIssue(
                                file=vc._relative_file(file),
                                line=idx,
                                code="footnote_spaced_from_punctuation",
                                message=f"Footnote {_rich_escape(fn_marker)} separated from preceding punctuation '{punct}' by whitespace; remove space per CMOS §14.19/§14.26",
                                severity="error",
                                context=_rich_escape(stripped[:80]),
                            )
                        )

                for m in stacked_fn_pat.finditer(line):
                    fn1, fn2 = m.group(1), m.group(2)
                    issues.append(
                        ValidationIssue(
                            file=vc._relative_file(file),
                            line=idx,
                            code="footnote_stacked_markers",
                            message=f"Stacked footnote markers {_rich_escape(fn1)}{_rich_escape(fn2)}; unstack markers across distinct terms",
                            severity="error",
                            context=_rich_escape(stripped[:80]),
                        )
                    )

            footnotes = fn_pat.findall(line)
            if not footnotes:
                continue

            # Table cell check
            if stripped.startswith("|") and stripped.count("|") >= 2 and not table_sep_pat.match(stripped):
                for fn in footnotes:
                    issues.append(
                        ValidationIssue(
                            file=vc._relative_file(file),
                            line=idx,
                            code="footnote_in_table",
                            message=f"Footnote {fn} in table cell",
                            severity="error",
                            context=stripped[:80],
                        )
                    )

            # YAML caption check
            if re.match(r"^\s*(fig-cap|tbl-cap):", line):
                cap_type = "figure" if "fig-cap" in line else "table"
                for fn in footnotes:
                    issues.append(
                        ValidationIssue(
                            file=vc._relative_file(file),
                            line=idx,
                            code=f"footnote_in_{cap_type}_caption",
                            message=f"Footnote {fn} in {cap_type} caption",
                            severity="error",
                            context=stripped[:80],
                        )
                    )

            # Markdown caption check
            if re.match(r"^:\s*\*\*[^*]+\*\*:", line):
                for fn in footnotes:
                    issues.append(
                        ValidationIssue(
                            file=vc._relative_file(file),
                            line=idx,
                            code="footnote_in_markdown_caption",
                            message=f"Footnote {fn} in markdown caption",
                            severity="error",
                            context=stripped[:80],
                        )
                    )

            # Callout title check
            if re.match(r"^:{3,4}\s*\{.*title=", stripped):
                title_match = re.search(r'title="([^"]*)"', line)
                if title_match and fn_pat.search(title_match.group(1)):
                    for fn in fn_pat.findall(title_match.group(1)):
                        issues.append(
                            ValidationIssue(
                                file=vc._relative_file(file),
                                line=idx,
                                code="footnote_in_callout_title",
                                message=f"Footnote {fn} in callout title (breaks LaTeX)",
                                severity="error",
                                context=stripped[:80],
                            )
                        )

            # Div block check
            if div_depth > 0 and div_start_line != idx and any(div_boxes):
                for fn in footnotes:
                    issues.append(
                        ValidationIssue(
                            file=vc._relative_file(file),
                            line=idx,
                            code="footnote_in_div",
                            message=f"Footnote {fn} inside div block (started line {div_start_line})",
                            severity="error",
                            context=stripped[:80],
                        )
                    )

    return ValidationRunResult(
        name="footnote-placement",
        description="Check footnotes in forbidden locations and citation-adjacent placements",
        files_checked=len(files),
        issues=issues,
        elapsed_ms=int((time.time() - start) * 1000),
    )


def run_footnote_refs(vc: Any, root: Path) -> ValidationRunResult:
    """footnotes --scope integrity: check footnote references against definitions.

    Per file, undefined references, duplicate definitions, and definitions without a blank line
    before them are errors; unused definitions are warnings.
    """
    start = time.time()
    files = vc._qmd_files(root)
    issues: List[ValidationIssue] = []

    ref_pat = re.compile(r"\[\^([^]]+)\]")
    def_pat = re.compile(r"^\[\^([^]]+)\]:\s*(.+)$", re.MULTILINE)

    for file in files:
        content = vc._read_text(file)
        lines = content.split("\n")

        # Collect definitions
        fn_defs: Dict[str, str] = {}
        for m in def_pat.finditer(content):
            fn_defs[m.group(1)] = m.group(2)

        # Collect references (excluding definition lines themselves)
        fn_refs: Dict[str, List[int]] = defaultdict(list)
        for line_num, line in enumerate(lines, 1):
            for m in ref_pat.finditer(line):
                fn_id = m.group(1)
                dm = def_pat.match(line)
                if dm and dm.group(1) == fn_id:
                    continue  # definition line, not a reference
                fn_refs[fn_id].append(line_num)

        # Undefined references
        for fn_id in sorted(set(fn_refs.keys()) - set(fn_defs.keys())):
            first_line = fn_refs[fn_id][0]
            issues.append(
                ValidationIssue(
                    file=vc._relative_file(file),
                    line=first_line,
                    code="undefined_footnote_ref",
                    message=f"Undefined footnote reference: [^{fn_id}]",
                    severity="error",
                    context=f"[^{fn_id}]",
                )
            )

        # Unused definitions
        for fn_id in sorted(set(fn_defs.keys()) - set(fn_refs.keys())):
            def_line = line_for_token(content, f"[^{fn_id}]:")
            issues.append(
                ValidationIssue(
                    file=vc._relative_file(file),
                    line=def_line,
                    code="unused_footnote_def",
                    message=f"Unused footnote definition: [^{fn_id}]",
                    severity="warning",
                    context=f"[^{fn_id}]:",
                )
            )

        # Duplicate definitions
        def_counts: Dict[str, int] = defaultdict(int)
        for line in lines:
            dm = re.match(r"^\[\^([^]]+)\]:", line)
            if dm:
                def_counts[dm.group(1)] += 1
        for fn_id, count in def_counts.items():
            if count > 1:
                issues.append(
                    ValidationIssue(
                        file=vc._relative_file(file),
                        line=line_for_token(content, f"[^{fn_id}]:"),
                        code="duplicate_footnote_def",
                        message=f"Duplicate footnote definition ({count}x): [^{fn_id}]",
                        severity="error",
                        context=f"[^{fn_id}]:",
                    )
                )

        # Missing blank line before footnote definition
        # Pandoc requires footnote definitions to start a new block.
        # Without a preceding blank line, Pandoc treats the definition
        # as continuation text and renders [^fn-name] as literal text.
        fn_def_line_pat = re.compile(r"^\[\^[^\]]+\]:")
        for idx, line in enumerate(lines):
            if fn_def_line_pat.match(line) and idx > 0:
                prev = lines[idx - 1]
                if prev.strip():  # previous line is not blank
                    fn_match = re.match(r"^\[\^([^\]]+)\]:", line)
                    fn_id_str = fn_match.group(1) if fn_match else "?"
                    issues.append(
                        ValidationIssue(
                            file=vc._relative_file(file),
                            line=idx + 1,
                            code="footnote_missing_blank_line",
                            message=(
                                f"Footnote definition [^{fn_id_str}] has no blank line before it — "
                                f"Pandoc will not parse it as a footnote"
                            ),
                            severity="error",
                            context=f"prev: {prev.strip()[:60]}",
                        )
                    )

    return ValidationRunResult(
        name="footnote-refs",
        description="Validate footnote references and definitions",
        files_checked=len(files),
        issues=issues,
        elapsed_ms=int((time.time() - start) * 1000),
    )


def run_footnote_cross_chapter(vc: Any, root: Path) -> ValidationRunResult:
    """Find duplicate footnote IDs across chapters."""
    start = time.time()
    files = vc._qmd_files(root)
    issues: List[ValidationIssue] = []

    fn_def_pat = re.compile(
        r"^\[\^(fn-[^\]]+)\]:\s*(.+?)(?=\n\n|\n\[\^|\Z)",
        re.DOTALL | re.MULTILINE,
    )

    # Collect all footnotes by ID
    footnotes_by_id: Dict[str, List[Tuple[Path, str]]] = defaultdict(list)

    for file in files:
        content = vc._read_text(file)
        for m in fn_def_pat.finditer(content):
            fn_id = m.group(1)
            fn_content = " ".join(m.group(2).split())[:200]
            footnotes_by_id[fn_id].append((file, fn_content))

    # Report duplicates
    for fn_id, occurrences in footnotes_by_id.items():
        if len(occurrences) <= 1:
            continue
        for file, content in occurrences:
            line_no = line_for_token(vc._read_text(file), f"[^{fn_id}]:")
            issues.append(ValidationIssue(
                file=vc._relative_file(file), line=line_no,
                code="cross_chapter_footnote",
                message=f"Footnote [^{fn_id}] also defined in {len(occurrences) - 1} other file(s)",
                severity="warning",
                context=content[:80],
                suggestion=f"Rename footnote ID '[^{fn_id}]' to be distinct to this chapter (e.g. '[^{fn_id}-<topic>]')",
            ))

    return ValidationRunResult(
        name="cross-chapter-footnotes",
        description="Detect duplicate footnote IDs across chapters",
        files_checked=len(files),
        issues=issues,
        elapsed_ms=int((time.time() - start) * 1000),
    )


def _import_footnote_caps():
    try:
        from cli.checks import footnote_caps
        return footnote_caps
    except ImportError:
        try:
            from . import footnote_caps
            return footnote_caps
        except ImportError:
            try:
                from checks import footnote_caps
                return footnote_caps
            except ImportError:
                from binder.cli.checks import footnote_caps
                return footnote_caps


def run_footnote_capitalization(vc: Any, root: Path) -> ValidationRunResult:
    """footnotes --scope capitalization: flag lowercase footnote openings.

    Uses the shared footnote-caps scanner with its allowlist of ids whose lowercase opening is
    canonical.
    """
    start = time.time()
    files = vc._qmd_files(root)
    issues: List[ValidationIssue] = []

    fc = _import_footnote_caps()
    allowlist = fc.load_allowlist(fc.DEFAULT_ALLOWLIST)
    for f in files:
        for v in fc.scan_file(f, allowlist):
            snippet = v.raw_line if len(v.raw_line) <= 160 else v.raw_line[:157] + "..."
            code = "footnote_lowercase_first_letter"
            message = (
                f"Footnote opens with lowercase {v.first_char!r}; "
                f"capitalize, or add the id to books/config/binder/rules/footnote_caps_allowlist.txt "
                f"if the lowercase is canonical (brand/math/SI)"
            )
            issues.append(
                ValidationIssue(
                    file=vc._relative_file(f),
                    line=v.line_no,
                    code=code,
                    message=message,
                    severity="error",
                    context=snippet,
                )
            )

    return ValidationRunResult(
        name="footnote_capitalization",
        description="Footnote definitions must begin with a capital letter",
        files_checked=len(files),
        issues=issues,
        elapsed_ms=int((time.time() - start) * 1000),
    )


def run_footnote_definition_shape(vc: Any, root: Path) -> ValidationRunResult:
    """Footnote definition lines must match one canonical opener shape.

    After ``[^fn-slug]:`` and optional ``[offset=…mm]``, the body must begin with:

    - **S3** ``**Term** (gloss): `` — etymology / parenthetical gloss before colon
    - **S2** ``**Term**\\index{…}\\index{…}: `` — index tags stacked before colon
    - **S1/S5** ``**Term**: `` — standard definitional head (incl. biography)

    Bare ``@sec-`` openers and plain prose (no bold head) are rejected.
    Reference: the project prose style guide *Canonical definition-line shapes*.
    """
    start = time.time()
    files = vc._qmd_files(root)
    issues: List[ValidationIssue] = []

    def_line = re.compile(r"^\[\^(fn-[a-z0-9-]+)\]:\s*(.*)$")
    offset_prefix = re.compile(r"^\[offset=[^\]]+\]\s*")
    # Index payloads may contain one nested brace pair for see/seealso
    # targets, for example ``\index{FAISS|see{Facebook AI Similarity
    # Search}}``. Accept that canonical MakeIndex form in S2/S3 heads.
    index_tag = r"\\index\{(?:[^{}]|\{[^{}]*\})+\}"
    # S3: **Term** (…): or **Term**\index{}… (…): — gloss colon after closing )
    pat_etymology = re.compile(
        rf"^\*\*.+?\*\*(?:{index_tag}\s*)*\s*\([^)]*\):\s*",
        re.DOTALL,
    )
    # S2: **Term**\index{}…+: before colon
    pat_index_first = re.compile(
        rf"^\*\*.+?\*\*\s*(?:{index_tag}\s*)+:\s*",
        re.DOTALL,
    )
    # S1/S5: **Term**: — bold span then colon
    pat_standard = re.compile(
        r"^\*\*.+?\*\*:\s*",
        re.DOTALL,
    )

    def opener_ok(rest: str) -> bool:
        """True when a definition body starts with an allowed bold-head shape."""
        rest = rest.strip()
        om = offset_prefix.match(rest)
        if om:
            rest = rest[om.end() :].lstrip()
        if not rest:
            return False
        if rest.startswith("@"):
            return False
        if pat_etymology.match(rest):
            return True
        if pat_index_first.match(rest):
            return True
        if pat_standard.match(rest):
            return True
        return False

    for file in files:
        text = vc._read_text(file)
        in_fence = False
        for idx, line in enumerate(text.splitlines(), 1):
            if line.lstrip().startswith("```"):
                in_fence = not in_fence
                continue
            if in_fence:
                continue
            m = def_line.match(line)
            if not m:
                continue
            body = m.group(2)
            if opener_ok(body):
                continue
            fn_id = m.group(1)
            issues.append(
                ValidationIssue(
                    file=vc._relative_file(file),
                    line=idx,
                    code="footnote_definition_shape",
                    message=(
                        f"Footnote [^{fn_id}] does not match canonical opener "
                        r"(**Term**:, **Term**\index{}:, or **Term** (gloss):). "
                        "See book-prose.md §5 Canonical definition-line shapes."
                    ),
                    severity="error",
                    context=(line.strip()[:140]),
                )
            )

    return ValidationRunResult(
        name="footnote-definition-shape",
        description=(
            "Footnote definitions use bold head + colon per book-prose §5 (S1–S5)"
        ),
        files_checked=len(files),
        issues=issues,
        elapsed_ms=int((time.time() - start) * 1000),
    )


def run_footnote_slug_taxonomy(vc: Any, root: Path) -> ValidationRunResult:
    """Validate that footnote IDs follow canonical 3-token / 2-hyphen fn-word1-word2-word3 format."""
    start = time.time()
    files = vc._qmd_files(root)
    issues: List[ValidationIssue] = []

    fc = _import_footnote_caps()
    allowlist = fc.load_allowlist(fc.DEFAULT_ALLOWLIST)
    fn_pat = re.compile(r"\[\^(fn-[a-z0-9-]+)\]")

    for file in files:
        content = vc._read_text(file)
        lines = content.splitlines()
        for idx, line in enumerate(lines, 1):
            for m in fn_pat.finditer(line):
                fn_id = m.group(1)
                if fn_id in allowlist:
                    continue
                tokens = fn_id.split("-")
                concept_tokens = tokens[1:] if len(tokens) > 1 else tokens
                if len(concept_tokens) != 3:
                    issues.append(
                        ValidationIssue(
                            file=vc._relative_file(file),
                            line=idx,
                            code="footnote_slug_taxonomy",
                            message=(
                                f"Footnote [^{fn_id}] has {len(concept_tokens)} concept tokens "
                                f"({'/'.join(concept_tokens)}); must follow canonical 3-token "
                                f"fn-word1-word2-word3 taxonomy"
                            ),
                            severity="warning",
                            context=line.strip()[:100],
                        )
                    )

    return ValidationRunResult(
        name="footnote-slug-taxonomy",
        description="Footnote IDs must follow canonical 3-token / 2-hyphen fn-topic-slug format",
        files_checked=len(files),
        issues=issues,
        elapsed_ms=int((time.time() - start) * 1000),
    )


def run_footnote_silence_rule(vc: Any, root: Path) -> ValidationRunResult:
    """Flag elementary SI unit definitions or generic CS 101 glosses that violate the Silence Rule."""
    start = time.time()
    files = vc._qmd_files(root)
    issues: List[ValidationIssue] = []

    silence_elem_pat = re.compile(
        r"^\[\^(fn-[a-z0-9-]+)\]:\s*(?:\*+[^*]+\*+:)?\s*(?:The|An?)\s+(?:SI\s+unit|basic\s+unit|fundamental\s+unit|standard\s+CS)\b",
        re.IGNORECASE,
    )

    for file in files:
        lines = vc._read_text(file).splitlines()
        for idx, line in enumerate(lines, 1):
            m = silence_elem_pat.match(line.strip())
            if m:
                fn_id = m.group(1)
                issues.append(
                    ValidationIssue(
                        file=vc._relative_file(file),
                        line=idx,
                        code="footnote_silence_rule_violation",
                        message=(
                            f"Footnote [^{fn_id}] begins with an elementary SI or CS 101 gloss. "
                            f"Enforce Silence Rule: lead immediately with ML Systems tether."
                        ),
                        severity="error",
                        context=line.strip()[:120],
                    )
                )

    return ValidationRunResult(
        name="footnote-silence-rule",
        description="Footnotes must not open with elementary SI or CS 101 glosses",
        files_checked=len(files),
        issues=issues,
        elapsed_ms=int((time.time() - start) * 1000),
    )


def run_footnote_physical_units(vc: Any, root: Path) -> ValidationRunResult:
    """Flag physical unit capitalization mismatches (e.g. PJ/bit instead of pJ/bit)."""
    start = time.time()
    files = vc._qmd_files(root)
    issues: List[ValidationIssue] = []

    pj_err_pat = re.compile(r"\bPJ/(?:bit|MAC|op|cycle)\b")

    for file in files:
        lines = vc._read_text(file).splitlines()
        for idx, line in enumerate(lines, 1):
            m = pj_err_pat.search(line)
            if m:
                issues.append(
                    ValidationIssue(
                        file=vc._relative_file(file),
                        line=idx,
                        code="physical_unit_capitalization_error",
                        message=(
                            f"Physical unit mismatch '{m.group(0)}': 'PJ' is Petajoules (10^15 J). "
                            f"Use 'pJ' for picojoules (10^-12 J)."
                        ),
                        severity="error",
                        context=line.strip()[:100],
                    )
                )

    return ValidationRunResult(
        name="footnote-physical-units",
        description="Check SI physical unit capitalization (e.g. pJ/bit vs PJ/bit)",
        files_checked=len(files),
        issues=issues,
        elapsed_ms=int((time.time() - start) * 1000),
    )


def run_footnote_sentence_count(vc: Any, root: Path) -> ValidationRunResult:
    """Enforce maximum 3 sentences per footnote definition (Litmus Gate 4)."""
    start = time.time()
    files = vc._qmd_files(root)
    issues: List[ValidationIssue] = []

    fn_def_pat = re.compile(r'^\[\^(fn-[a-z0-9-]+)\]:\s*(.+)$')
    abbrevs = ['e.g.', 'i.e.', 'vs.', 'v.', 'co.', 'etc.', 'al.', 'ref.', 'fig.', 'tab.', 'lst.', 'eq.', 'sec.', 'appdx.', 'no.', 'vol.', 'p.', 'pp.', 'dr.', 'prof.', 'approx.', 'inc.', 'corp.', 'ltd.', 'h.', 't.', 'e.', 'c.', 'j.', 'm.', 'a.', 's.']

    for file in files:
        lines = vc._read_text_cached(file).split("\n")
        for idx, line in enumerate(lines, 1):
            m = fn_def_pat.match(line.strip())
            if m:
                slug = m.group(1)
                body = m.group(2)

                # Clean math and index tags before sentence splitting
                clean_body = re.sub(r'\$[^$]+\$', 'MATH', body)
                clean_body = re.sub(r'\\index\{[^}]+\}', '', clean_body)
                for abbr in abbrevs:
                    clean_body = re.sub(re.escape(abbr), abbr.replace('.', 'DOT'), clean_body, flags=re.IGNORECASE)
                clean_body = re.sub(r'(\d+)\.(\d+)', r'\1DOT\2', clean_body)

                sentences = [s for s in re.split(r'(?<=[.!?])\s+(?=[A-Z\["\'`])', clean_body) if s.strip()]
                if len(sentences) > 3:
                    issues.append(
                        ValidationIssue(
                            file=vc._relative_file(file),
                            line=idx,
                            code="footnote_sentence_count_exceeded",
                            message=(
                                f"Footnote '[^{slug}]' has {len(sentences)} sentences (max allowed is 3 under Gate 4). "
                                f"Consolidate definitions to <= 3 sentences."
                            ),
                            severity="error",
                            context=line.strip()[:100],
                        )
                    )

    return ValidationRunResult(
        name="footnote-sentence-count",
        description="Enforce maximum 3 sentences per footnote definition (Litmus Gate 4)",
        files_checked=len(files),
        issues=issues,
        elapsed_ms=int((time.time() - start) * 1000),
    )


def run_footnote_lead_in_colon_capitalization(vc: Any, root: Path) -> ValidationRunResult:
    """Enforce CMOS §6.63 / §14.19 bold lead-in colon capitalization."""
    start = time.time()
    files = vc._qmd_files(root)
    issues: List[ValidationIssue] = []

    leadin_pat = re.compile(r'^(?:[-*1-9.]+\s+|\s*\[\^fn-[^\]]+\]:\s*|\s*(?:\[offset=[^\]]+\]\s*)?)\*\*([^*]+)\*\*(?:\\index\{[^}]+\})*:\s*([a-z])')

    for file in files:
        lines = vc._read_text_cached(file).split("\n")
        in_code_block = False
        for idx, line in enumerate(lines, 1):
            line_str = line.strip()
            if line_str.startswith("```"):
                in_code_block = not in_code_block
                continue
            if in_code_block or line_str.startswith("#"):
                continue

            m = leadin_pat.match(line_str)
            if m:
                issues.append(
                    ValidationIssue(
                        file=vc._relative_file(file),
                        line=idx,
                        code="bold_leadin_colon_capitalization",
                        message=(
                            f"CMOS §6.63 / §14.19 violation: First letter after lead-in colon '{m.group(1)}: {m.group(2)}' "
                            f"must be capitalized when introducing a complete sentence definition."
                        ),
                        severity="error",
                        context=line_str[:100],
                    )
                )

    return ValidationRunResult(
        name="footnote-lead-in-capitalization",
        description="Enforce CMOS §6.63 / §14.19 bold lead-in colon capitalization",
        files_checked=len(files),
        issues=issues,
        elapsed_ms=int((time.time() - start) * 1000),
    )
