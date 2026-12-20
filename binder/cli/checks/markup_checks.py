"""Markup validation checks extracted from ``ValidateCommand``.

Covers the ``markup`` check group: patterns (rendering), prose-leaks,
list-spacing, div-fences, callouts, callout-title-hygiene, callout-title-case,
unclosed-html-comments, cross-chapter-callout-ref, raw-tex-inline-value,
callout-schema, and dropcaps.
"""

from __future__ import annotations

import re
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

try:
    from ..core.validation_types import (
        ValidationIssue,
        ValidationRunResult,
        _inline_python_math_spans,
    )
except ImportError:
    try:
        from core.validation_types import (
            ValidationIssue,
            ValidationRunResult,
            _inline_python_math_spans,
        )
    except ImportError:
        try:
            from cli.core.validation_types import (
                ValidationIssue,
                ValidationRunResult,
                _inline_python_math_spans,
            )
        except ImportError:
            from binder.cli.core.validation_types import (
                ValidationIssue,
                ValidationRunResult,
                _inline_python_math_spans,
            )

# ::: or :::: followed by space then non-{ character — malformed fence
_DIV_FENCE_3 = re.compile(r"^:::[ ]+[^{ ]")
_DIV_FENCE_4 = re.compile(r"^::::[ ]+[^{ ]")

# Generic Quarto callout classes always permitted regardless of book extensions.
_STANDARD_QUARTO_CALLOUT_CLASSES: frozenset[str] = frozenset({
    "callout-note",
    "callout-tip",
    "callout-warning",
    "callout-caution",
    "callout-important",
})
_CUSTOM_CALLOUT_CLASSES_CACHE: Dict[Tuple[Path, int, int], frozenset[str]] = {}
_CALLOUT_TITLE_OPTIONAL_CLASSES = {"callout-learning-objectives"}

# Per-type bold-label schema: a callout of this type must match one of the
# allowed sequences of bold paragraph-lead labels (**Label**:) and
# ***Term*** heads. Types not listed are heterogeneous by design
# (.callout-example, .callout-perspective carry many valid shapes) and are
# not schema-enforced. "«term»" is the sentinel for a ***Term*** head.
#
# War stories come in three compact archetypes: a short disaster where the
# damage folds into Failure mode (Context / Failure mode / Systems lesson),
# a failure with a distinct downstream impact (**Consequence**), and a
# constraint-response story where the engineering fix stays visible as
# **Resolution**.
_CALLOUT_LABEL_SCHEMAS = {
    "callout-case-study": (
        ("Context", "Failure mode", "Systems lesson"),
        ("Context", "Failure mode", "Consequence", "Systems lesson"),
        ("Context", "Failure mode", "Resolution", "Systems lesson"),
    ),
    # callouts.md is the operational owner of per-type callout structure and
    # mandates the 5-part arc: Context -> Mechanism -> Impact -> Fix ->
    # Systems lesson. The three Failure-mode shapes below are the older arc,
    # kept so any not-yet-migrated box still validates. (Aligned 2026-08-16:
    # the corpus was standardized to the 5-part arc and this table had gone
    # stale, producing 30 false mismatches against correct content.)
    "callout-war-story": (
        ("Context", "Mechanism", "Impact", "Fix", "Systems lesson"),
        ("Context", "Mechanism", "Impact", "Response", "Systems lesson"),
        ("Context", "Failure mode", "Systems lesson"),
        ("Context", "Failure mode", "Consequence", "Systems lesson"),
        ("Context", "Failure mode", "Resolution", "Systems lesson"),
    ),
    "callout-definition": (("«term»",),),
}


def load_custom_callout_classes(config_path: Path) -> frozenset[str]:
    """Return ``callout-*`` class names declared in *config_path* (``custom-numbered-blocks.yml``)."""
    resolved = config_path.resolve()
    try:
        st = resolved.stat()
    except OSError:
        return frozenset()
    cache_key = (resolved, st.st_mtime_ns, st.st_size)
    cached = _CUSTOM_CALLOUT_CLASSES_CACHE.get(cache_key)
    if cached is not None:
        return cached
    try:
        import yaml
        loader = getattr(yaml, "CSafeLoader", yaml.SafeLoader)
        data = yaml.load(resolved.read_text(encoding="utf-8"), Loader=loader) or {}
    except Exception:
        return frozenset()
    if not isinstance(data, dict):
        return frozenset()
    found: set[str] = set()
    filter_meta = data.get("filter-metadata")
    if isinstance(filter_meta, dict):
        for entry in filter_meta.values():
            if isinstance(entry, dict) and isinstance(entry.get("classes"), dict):
                for name in entry["classes"]:
                    if isinstance(name, str) and name.startswith("callout-"):
                        found.add(name)
    if isinstance(data.get("classes"), dict):
        for name in data["classes"]:
            if isinstance(name, str) and name.startswith("callout-"):
                found.add(name)
    result = frozenset(found)
    _CUSTOM_CALLOUT_CLASSES_CACHE[cache_key] = result
    return result


def allowed_callout_classes(vc: Any) -> frozenset[str]:
    """Combine standard Quarto callouts with project-declared custom callout classes."""
    book_dir = getattr(vc.config_manager, "book_dir", None)
    if book_dir is not None:
        local_cfg = Path(book_dir) / "config" / "shared" / "base" / "custom-numbered-blocks.yml"
        if local_cfg.is_file():
            return _STANDARD_QUARTO_CALLOUT_CLASSES | vc._load_custom_callout_classes(local_cfg)
    return _STANDARD_QUARTO_CALLOUT_CLASSES | vc._load_custom_callout_classes(
        vc.CUSTOM_BLOCKS_CONFIG
    )


def run_rendering(vc: Any, root: Path) -> ValidationRunResult:
    """markup --scope patterns: flag Markdown patterns that render incorrectly.

    Outside code fences, reports inline Python in grid tables or inline math, missing or
    dollar-sign backticks, quad asterisks, footnotes in table rows, unescaped currency dollars,
    and lowercase ``x`` used for multiplication. Math spans are masked before the currency
    check, and attribute blocks, cross-reference IDs, hex literals, ``fig-alt`` lines, and index
    lines are excluded from the multiplication check.
    """
    start = time.time()
    files = vc._qmd_files(root)
    issues: List[ValidationIssue] = []

    regex_checks = [
        ("missing_opening_backtick", re.compile(r"(?<!`)(\{python\}\s+\w+`)"), "Missing opening backtick on inline Python", "error"),
        ("dollar_before_python", re.compile(r"\$\{python\}\s+\w+`"), "Dollar sign instead of backtick before {python}", "error"),
        ("quad_asterisks", re.compile(r"\*{4,}"), "Quad asterisks — likely malformed bold/italic", "warning"),
        ("footnote_in_table", re.compile(r"^\|.*\[\^fn-[^\]]+\].*\|"), "Footnote in table cell — may break PDF", "warning"),
        ("double_dollar_python", re.compile(r"\$\$[^$]*`\{python\}"), "Inline Python in display math", "error"),
        # Currency: unescaped $ before number can be parsed as math. Use \$ for currency (see book-prose.md).
        # Match: $1,000 (comma), $4.00 (decimal), $50 million/billion/etc.
        # Exclude: $1.5 \times (math), $0.5$ (inline math), $4.6 / (division).
        ("unescaped_currency", re.compile(
            r"(?<!\\)\$[0-9]{1,3}(?:,[0-9]{3})+(?=\s(?!\s*\\times)|,[0-9]|\)|$)"  # $1,000, exclude $25,000 \times
            r"|(?<!\\)\$[0-9]+\.[0-9]+(?=\s(?!\s*\\times)(?!\s*/)(?!\s*-)(?!\s*\+)(?!\s*\\ll)|,[0-9]|\)|$|/)(?!\\$)"  # $4.00, exclude math
            r"|(?<!\\)\$[0-9]+(?=\s+(?:million|billion|thousand|M|B|K|per|each|/))"  # $50 million
        ), "Unescaped dollar before number — use \\$ for currency", "warning"),
    ]

    grid_sep_pat = re.compile(r"^\+[-:=+]+\+$")
    math_span_pat = re.compile(r"(?<!\\)\$(?!\$)(?!`)(.+?)(?<!\\)\$")

    # Lowercase 'x' used as multiplication in prose (should be $\times$).
    # Matches: `...`x word, NUMx word — but NOT hex (0x61), code, fig-alt, or \index.
    # The pattern requires a lowercase letter after x+space, which naturally
    # excludes hardware counts like "8x A100" (uppercase after x).
    lowercase_x_mult_pat = re.compile(
        r"""`x\s+[a-z]"""    # `...`x word  (after inline python)
        r"""|"""
        r"""(?<![A-Z])\dx\s+[a-z]"""   # Nx word — but not after uppercase (excludes MI300X, H100x, etc.)
    )
    # Hex literal pattern to exclude matches like 0x61, 0xff
    hex_literal_pat = re.compile(r"0x[0-9a-fA-F]")
    # Cross-reference ID pattern: @tbl-foo300x, @fig-bar2x, @sec-baz1x — these are labels not multiplication
    xref_id_pat = re.compile(r"@(?:tbl|fig|sec|eq|lst|algo)-[a-z0-9_-]+x\b", re.IGNORECASE)
    # Quarto attribute blocks can contain IDs such as
    # {#tbl-assumptions-mi300x tbl-colwidths="[...]"}; those are
    # identifiers, not prose multiplication.
    attr_block_pat = re.compile(r"\{[^{}]*(?:#[A-Za-z0-9_-]+|\.[A-Za-z0-9_-]+)[^{}]*\}")
    # fig-alt lines to skip
    fig_alt_pat = re.compile(r'fig-alt\s*=\s*"')

    for file in files:
        lines = vc._read_text(file).splitlines()
        in_grid = False
        in_code = False

        for idx, line in enumerate(lines, 1):
            stripped = line.strip()

            # Code block tracking
            if stripped.startswith("```"):
                in_code = not in_code
                continue
            if in_code:
                continue

            # Grid table tracking
            if grid_sep_pat.match(stripped):
                in_grid = True
            elif in_grid and not stripped.startswith("|") and not grid_sep_pat.match(stripped) and stripped:
                in_grid = False

            if in_grid and "`{python}" in line:
                issues.append(
                    ValidationIssue(
                        file=vc._relative_file(file),
                        line=idx,
                        code="grid_table_python",
                        message="Grid table with inline Python — convert to pipe table",
                        severity="error",
                        context=stripped[:120],
                    )
                )

            # Python inside $...$ or \(...\) math
            for math_span in _inline_python_math_spans(line):
                inner = math_span[2:-2] if math_span.startswith(r"\(") else math_span[1:-1]
                inner_clean = re.sub(r"\^\{[^}]*`\{python\}[^`]*`[^}]*\}", "", inner)
                if "{python}" in inner_clean:
                    issues.append(
                        ValidationIssue(
                            file=vc._relative_file(file),
                            line=idx,
                            code="python_in_dollar_math",
                            message="Inline Python inside $...$ math block",
                            severity="error",
                            context=math_span[:120],
                        )
                    )

            # Lowercase 'x' used as multiplication in prose
            # Skip fig-alt lines and index entries
            if not fig_alt_pat.search(line) and not stripped.startswith("\\index"):
                # Strip cross-reference IDs before checking (e.g. @tbl-mi300x, @fig-foo2x)
                line_no_attrs = attr_block_pat.sub("", line)
                line_no_xrefs = xref_id_pat.sub("", line_no_attrs)
                for rm in lowercase_x_mult_pat.finditer(line_no_xrefs):
                    # Exclude hex literals like 0x61, 0xff
                    ctx_start = max(0, rm.start() - 1)
                    if hex_literal_pat.match(line_no_xrefs[ctx_start : rm.end()]):
                        continue
                    issues.append(
                        ValidationIssue(
                            file=vc._relative_file(file),
                            line=idx,
                            code="lowercase_x_multiplication",
                            message="Lowercase 'x' used as multiplication — use $\\times$ instead",
                            severity="warning",
                            context=rm.group(0)[:120],
                        )
                    )

            # Standard regex checks
            # For currency check, strip inline math spans first to avoid
            # false positives like $312 \times 10^{12} being flagged as currency.
            line_no_math = math_span_pat.sub("MATHSPAN", line)
            for code, pattern, message, severity in regex_checks:
                check_line = line_no_math if code == "unescaped_currency" else line
                for rm in pattern.finditer(check_line):
                    issues.append(
                        ValidationIssue(
                            file=vc._relative_file(file),
                            line=idx,
                            code=code,
                            message=message,
                            severity=severity,
                            context=rm.group(0)[:120],
                        )
                    )

    return ValidationRunResult(
        name="rendering",
        description="Check for problematic rendering patterns",
        files_checked=len(files),
        issues=issues,
        elapsed_ms=int((time.time() - start) * 1000),
    )


def run_markdown_list_spacing(vc: Any, root: Path) -> ValidationRunResult:
    """Flag bold lead-in paragraphs that need a blank line before a list."""
    start = time.time()
    try:
        from cli.checks import markdown_list_spacing
    except ImportError:
        try:
            from . import markdown_list_spacing
        except ImportError:
            try:
                from checks import markdown_list_spacing
            except ImportError:
                from binder.cli.checks import markdown_list_spacing

    files = vc._qmd_files(root)
    issues: List[ValidationIssue] = []

    for file in files:
        for issue in markdown_list_spacing.check_file(file):
            issues.append(
                ValidationIssue(
                    file=vc._relative_file(file),
                    line=issue.line_number,
                    code="bold_leadin_list_spacing",
                    message=(
                        "Bold lead-in paragraph is immediately followed by a list item; "
                        "Pandoc may render the list marker inline."
                    ),
                    severity="error",
                    context=issue.context[:160],
                    suggestion=issue.suggestion,
                )
            )

    return ValidationRunResult(
        name="markdown-list-spacing",
        description="Check bold lead-in paragraphs before Markdown lists",
        files_checked=len(files),
        issues=issues,
        elapsed_ms=int((time.time() - start) * 1000),
    )


def run_dropcaps(vc: Any, root: Path) -> ValidationRunResult:
    """markup --scope dropcaps: flag drop-cap paragraphs that start with non-text.

    Finds the first paragraph line after the first numbered H2 that follows a chapter heading,
    outside front matter, code, and divs, and reports it when it begins with a cross-reference,
    Markdown link, or inline code. Only that one line per file is examined.
    """
    start = time.time()
    files = vc._qmd_files(root)
    issues: List[ValidationIssue] = []

    chapter_hdr = re.compile(r"^#\s+[^#].*\{#sec-")
    numbered_h2 = re.compile(r"^##\s+[^#]")
    unnumbered_h2 = re.compile(r"^##\s+.*\{.*\.unnumbered.*\}")
    starts_xref = re.compile(r"^\s*@(sec|fig|tbl|lst|eq|algo)-")
    starts_link = re.compile(r"^\s*\[")
    starts_inline = re.compile(r"^\s*`")
    yaml_fence = re.compile(r"^---\s*$")
    code_fence = re.compile(r"^```")
    div_fence = re.compile(r"^:::")
    blank = re.compile(r"^\s*$")
    html_comment = re.compile(r"^\s*<!--")
    raw_latex = re.compile(r"^\s*\\")
    list_item = re.compile(r"^\s*[-*+]|\s*\d+\.")

    for file in files:
        lines = vc._read_text(file).splitlines()
        in_fm = False
        in_code = False
        in_div = 0
        found_chapter = False
        found_h2 = False

        for idx, line in enumerate(lines, 1):
            if idx == 1 and yaml_fence.match(line):
                in_fm = True
                continue
            if in_fm:
                if yaml_fence.match(line):
                    in_fm = False
                continue
            if code_fence.match(line):
                in_code = not in_code
                continue
            if in_code:
                continue
            if div_fence.match(line):
                stripped = line.strip()
                if stripped == ":::":
                    in_div = max(0, in_div - 1)
                elif stripped.startswith(":::"):
                    in_div += 1
                continue
            if in_div > 0:
                continue

            if chapter_hdr.match(line):
                found_chapter = True
                found_h2 = False
                continue
            if not found_chapter:
                continue
            if numbered_h2.match(line) and not unnumbered_h2.match(line):
                if not found_h2:
                    found_h2 = True
                continue
            if not found_h2:
                continue
            if blank.match(line) or html_comment.match(line) or raw_latex.match(line) or list_item.match(line):
                continue
            if line.strip().startswith("#"):
                continue

            # First paragraph line
            if starts_xref.match(line):
                issues.append(
                    ValidationIssue(
                        file=vc._relative_file(file),
                        line=idx,
                        code="dropcap_crossref",
                        message="Drop cap paragraph starts with cross-reference",
                        severity="error",
                        context=line.strip()[:120],
                    )
                )
            elif starts_link.match(line):
                issues.append(
                    ValidationIssue(
                        file=vc._relative_file(file),
                        line=idx,
                        code="dropcap_link",
                        message="Drop cap paragraph starts with markdown link",
                        severity="error",
                        context=line.strip()[:120],
                    )
                )
            elif starts_inline.match(line):
                issues.append(
                    ValidationIssue(
                        file=vc._relative_file(file),
                        line=idx,
                        code="dropcap_inline",
                        message="Drop cap paragraph starts with inline code",
                        severity="error",
                        context=line.strip()[:120],
                    )
                )
            # Only check first paragraph per file
            break

    return ValidationRunResult(
        name="dropcaps",
        description="Validate drop cap compatibility",
        files_checked=len(files),
        issues=issues,
        elapsed_ms=int((time.time() - start) * 1000),
    )


def run_div_fences(vc: Any, root: Path) -> ValidationRunResult:
    """Flag ::: or :::: lines with trailing text instead of {.class} or closure."""
    start = time.time()
    files = vc._qmd_files(root)
    issues: List[ValidationIssue] = []

    for file in files:
        lines = vc._read_text(file).splitlines()
        in_code = False
        for idx, line in enumerate(lines, 1):
            stripped = line.strip()
            if stripped.startswith("```"):
                in_code = not in_code
                continue
            if in_code:
                continue
            if _DIV_FENCE_4.match(stripped):
                issues.append(
                    ValidationIssue(
                        file=vc._relative_file(file),
                        line=idx,
                        code="malformed_div_fence_4",
                        message="Nested div fence (::::) has trailing text; must be bare :::: or :::: {.class}",
                        severity="error",
                        context=stripped[:80],
                    )
                )
            elif _DIV_FENCE_3.match(stripped):
                issues.append(
                    ValidationIssue(
                        file=vc._relative_file(file),
                        line=idx,
                        code="malformed_div_fence_3",
                        message="Div fence (:::) has trailing text; must be bare ::: or ::: {.class}",
                        severity="error",
                        context=stripped[:80],
                    )
                )

    return ValidationRunResult(
        name="div-fences",
        description="Malformed div fences (::: / ::::) with trailing text",
        files_checked=len(files),
        issues=issues,
        elapsed_ms=int((time.time() - start) * 1000),
    )


def run_callout_structure(vc: Any, root: Path) -> ValidationRunResult:
    """Validate generic callout mechanics from book-prose §4."""
    start = time.time()
    files = vc._qmd_files(root)
    allowed_classes = vc._allowed_callout_classes()
    issues: List[ValidationIssue] = []

    for file in files:
        lines = vc._read_text(file).splitlines()
        in_code = False
        for idx, line in enumerate(lines, 1):
            stripped = line.strip()
            if stripped.startswith("```"):
                in_code = not in_code
                continue
            if in_code:
                continue

            opener = vc._CALLOUT_OPEN_RE.match(stripped)
            if not opener:
                continue

            attrs = opener.group(1)
            classes = [
                cls for cls in vc._ATTR_CLASS_RE.findall(attrs)
                if cls.startswith("callout-")
            ]
            if not classes:
                continue

            if "icon=false" in attrs:
                issues.append(
                    ValidationIssue(
                        file=vc._relative_file(file),
                        line=idx,
                        code="callout_icon_false",
                        message="Remove icon=false; callout icons should follow the type default",
                        severity="error",
                        context=stripped[:160],
                    )
                )

            has_title = re.search(r'\btitle\s*=', attrs) is not None
            for cls in classes:
                if cls not in allowed_classes:
                    issues.append(
                        ValidationIssue(
                            file=vc._relative_file(file),
                            line=idx,
                            code="unsupported_callout_type",
                            message=f"Unsupported callout type .{cls}; use a type from book-prose §4",
                            severity="error",
                            context=stripped[:160],
                        )
                    )
                if cls in _CALLOUT_TITLE_OPTIONAL_CLASSES:
                    if has_title:
                        issues.append(
                            ValidationIssue(
                                file=vc._relative_file(file),
                                line=idx,
                                code="learning_objectives_explicit_title",
                                message="Learning Objectives callouts use the auto-generated label; omit title=",
                                severity="warning",
                                context=stripped[:160],
                            )
                        )
                elif not has_title:
                    issues.append(
                        ValidationIssue(
                            file=vc._relative_file(file),
                            line=idx,
                            code="callout_missing_title",
                            message=f".{cls} callout needs an explicit chapter-specific title",
                            severity="error",
                            context=stripped[:160],
                        )
                    )

    return ValidationRunResult(
        name="callouts",
        description="Callout types, required titles, and unsupported attributes",
        files_checked=len(files),
        issues=issues,
        elapsed_ms=int((time.time() - start) * 1000),
    )


def run_callout_schema(vc: Any, root: Path) -> ValidationRunResult:
    """Enforce a uniform bold-label structure per callout type.

    Some callout types carry a fixed narrative schema: every
    ``.callout-war-story`` follows the callouts.md 5-part arc, and
    every ``.callout-definition`` opens with a single ``***Term***`` head.
    This scope flags any instance of an enforced type whose bold
    paragraph-lead labels deviate, keeping the structure consistent across
    the corpus. Heterogeneous types (example, perspective) are skipped.
    """
    start = time.time()
    files = vc._qmd_files(root)
    issues: List[ValidationIssue] = []
    label_re = re.compile(r"^\*\*([^*]+?)\*\*:")
    term_re = re.compile(r"^\*\*\*([^*]+?)\*\*\*")
    close_re = re.compile(r"^(:{3,})\s*$")
    id_re = re.compile(r"#([\w-]+)")

    for file in files:
        lines = vc._read_text(file).splitlines()
        in_code = False
        stack: List[list] = []  # [colons, callout_class, id, [labels], open_line]
        for idx, raw in enumerate(lines, 1):
            stripped = raw.strip()
            if stripped.startswith("```"):
                in_code = not in_code
                continue
            if in_code:
                continue
            opener = vc._CALLOUT_OPEN_RE.match(stripped)
            if opener:
                attrs = opener.group(1)
                cls = next(
                    (c for c in vc._ATTR_CLASS_RE.findall(attrs)
                     if c.startswith("callout-")),
                    "",
                )
                cid = id_re.search(attrs)
                colons = len(stripped) - len(stripped.lstrip(":"))
                stack.append([colons, cls, cid.group(1) if cid else "(no-id)", [], idx])
                continue
            cm = close_re.match(stripped)
            if cm and stack:
                colons = len(cm.group(1))
                for k in range(len(stack) - 1, -1, -1):
                    if stack[k][0] == colons:
                        _, cls, cid, labels, open_line = stack.pop(k)
                        allowed = _CALLOUT_LABEL_SCHEMAS.get(cls)
                        if allowed is not None and tuple(labels) not in allowed:
                            expected = " or ".join(
                                "[" + " / ".join(s) + "]" for s in allowed
                            )
                            issues.append(
                                ValidationIssue(
                                    file=vc._relative_file(file),
                                    line=open_line,
                                    code="callout_schema_mismatch",
                                    message=(
                                        f".{cls} {cid}: expected bold labels "
                                        f"{expected}; found "
                                        f"[{' / '.join(labels) if labels else '(none)'}]"
                                    ),
                                    severity="error",
                                    suggestion=(
                                        f"Fold or rename labels so every .{cls} "
                                        "shares the same structure"
                                    ),
                                )
                            )
                        break
                continue
            if stack:
                lm = label_re.match(stripped)
                if lm:
                    stack[-1][3].append(lm.group(1))
                elif term_re.match(stripped):
                    stack[-1][3].append("«term»")

    return ValidationRunResult(
        name="callout-schema",
        description="Per-type bold-label structure (war-story, definition)",
        files_checked=len(files),
        issues=issues,
        elapsed_ms=int((time.time() - start) * 1000),
    )


def run_callout_title_hygiene(vc: Any, root: Path) -> ValidationRunResult:
    """Flag callout blocks with generic titles, missing titles, trailing periods, or broken markup."""
    start = time.time()
    files = vc._qmd_files(root)
    issues: List[ValidationIssue] = []

    block_start_re = re.compile(r"^:{3,}\s*\{?(.*?)\}?\s*$")
    title_attr_re = re.compile(r'title=["\'](.*?)["\']')

    for file in files:
        text = vc._read_text(file)
        lines = text.splitlines()
        for idx, line in enumerate(lines, 1):
            stripped = line.strip()
            m = block_start_re.match(stripped)
            if not m:
                continue

            attrs = m.group(1).strip()
            classes = re.findall(r"\.([a-zA-Z0-9_-]+)", attrs)
            if not classes:
                parts = attrs.split()
                if parts and not parts[0].startswith(("#", ".")):
                    classes = [parts[0]]
            if not classes:
                continue

            matching_type = None
            for c in classes:
                cl = c.lower()
                if cl.startswith("callout") or cl in ("dfn", "exmp", "nbk", "pri", "thm", "lem", "cor", "prop", "rem", "case", "lighthouse", "takeaway"):
                    matching_type = cl
                    break
            if not matching_type:
                continue

            block_type = matching_type
            if block_type in ("callout-learning-objectives", "callout-chapter-takeaways", "chapter-takeaways", "learning-objectives"):
                continue

            title = None
            tm = title_attr_re.search(attrs)
            if tm:
                title = tm.group(1)
            else:
                for k in range(idx, min(idx + 5, len(lines))):
                    next_l = lines[k].strip()
                    if not next_l or next_l == ":::":
                        continue
                    if next_l.startswith("#"):
                        title = next_l.lstrip("#").strip()
                        break
                    elif next_l.startswith("**") and next_l.endswith("**") and len(next_l) < 80:
                        title = next_l.strip("*").strip()
                        break

            context = stripped[:100]
            if title is None or not title.strip():
                issues.append(
                    ValidationIssue(
                        file=vc._relative_file(file),
                        line=idx,
                        code="callout_missing_title",
                        message=f"Callout ':::.{block_type}' is missing a descriptive title -- add title=\"...\"",
                        severity="error",
                        context=context,
                    )
                )
            else:
                t = title.strip()
                if t.lower() in ("note", "tip", "important", "warning", "caution", "callout", "untitled", "title", "example", "definition"):
                    issues.append(
                        ValidationIssue(
                            file=vc._relative_file(file),
                            line=idx,
                            code="callout_generic_title",
                            message=f"Callout title '{t}' is generic -- use a specific descriptive title",
                            severity="error",
                            context=context,
                        )
                    )
                elif t.endswith(".") and not t.endswith(("etc.", "e.g.", "p.")):
                    issues.append(
                        ValidationIssue(
                            file=vc._relative_file(file),
                            line=idx,
                            code="callout_title_trailing_period",
                            message=f"Callout title '{t}' has trailing period -- remove trailing period per title style",
                            severity="error",
                            context=context,
                        )
                    )
                elif "@" in t:
                    issues.append(
                        ValidationIssue(
                            file=vc._relative_file(file),
                            line=idx,
                            code="callout_title_xref_leak",
                            message=f"Callout title attribute '{t}' contains '@' cross-reference -- remove @-ref from title attribute",
                            severity="error",
                            context=context,
                        )
                    )

    return ValidationRunResult(
        name="callout-title-hygiene",
        description="Flag callout blocks with generic, missing, or improperly formatted titles",
        files_checked=len(files),
        issues=issues,
        elapsed_ms=int((time.time() - start) * 1000),
    )


def run_callout_title_case(vc: Any, root: Path) -> ValidationRunResult:
    """Enforce sentence-case on callout title attributes."""
    try:
        from ..core.heading_case import is_exempt_callout_title, transform_sentence_case
    except ImportError:
        try:
            from core.heading_case import is_exempt_callout_title, transform_sentence_case
        except ImportError:
            try:
                from cli.core.heading_case import is_exempt_callout_title, transform_sentence_case
            except ImportError:
                from binder.cli.core.heading_case import is_exempt_callout_title, transform_sentence_case

    start = time.time()
    files = vc._qmd_files(root)
    issues: List[ValidationIssue] = []

    title_attr_re = re.compile(r'title=["\'](.*?)["\']')

    for file in files:
        text = vc._read_text(file)
        lines = text.splitlines()
        for idx, line in enumerate(lines, 1):
            stripped = line.strip()
            if not stripped.startswith(":::"):
                continue
            tm = title_attr_re.search(stripped)
            if not tm:
                continue
            title = tm.group(1).strip()
            if not title:
                continue
            if is_exempt_callout_title(title):
                continue
            expected = transform_sentence_case(title, is_callout=True)
            if title != expected:
                issues.append(
                    ValidationIssue(
                        file=vc._relative_file(file),
                        line=idx,
                        code="callout-title-case",
                        message=f"expected '{expected}', got '{title}'",
                        severity="error",
                        context=stripped[:100],
                    )
                )

    return ValidationRunResult(
        name="callout-title-case",
        description="Callout title attribute sentence-case compliance",
        files_checked=len(files),
        issues=issues,
        elapsed_ms=int((time.time() - start) * 1000),
    )


def run_unclosed_html_comments(vc: Any, root: Path) -> ValidationRunResult:
    """Flag unclosed <!-- HTML comment tags that silently swallow prose and code."""
    start = time.time()
    files = vc._qmd_files(root)
    issues: List[ValidationIssue] = []

    for file in files:
        text = vc._read_text(file)
        lines = text.splitlines()
        in_comment = False
        comment_start_line = 0

        for idx, line in enumerate(lines, 1):
            pos = 0
            while pos < len(line):
                if not in_comment:
                    start_idx = line.find("<!--", pos)
                    if start_idx != -1:
                        in_comment = True
                        comment_start_line = idx
                        pos = start_idx + 4
                    else:
                        break
                else:
                    end_idx = line.find("-->", pos)
                    if end_idx != -1:
                        in_comment = False
                        pos = end_idx + 3
                    else:
                        break

        if in_comment:
            context = lines[comment_start_line - 1].strip()[:100] if comment_start_line <= len(lines) else ""
            issues.append(
                ValidationIssue(
                    file=vc._relative_file(file),
                    line=comment_start_line,
                    code="unclosed_html_comment",
                    message=(
                        f"Unclosed '<!--' HTML comment starting on line {comment_start_line} "
                        f"-- add '-->' to close comment and prevent text from being swallowed"
                    ),
                    severity="error",
                    context=context,
                )
            )

    return ValidationRunResult(
        name="unclosed-html-comments",
        description="Flag unclosed <!-- HTML comment tags",
        files_checked=len(files),
        issues=issues,
        elapsed_ms=int((time.time() - start) * 1000),
    )


def run_cross_chapter_callout_ref(vc: Any, root: Path) -> ValidationRunResult:
    """Flag \\ref{} to callout ids (nbk/ws/chk/lhs/psp/exmp, plus dfn/thrm in vol2-vol4) defined in a different file."""
    start = time.time()
    files = vc._qmd_files(root)
    issues: List[ValidationIssue] = []
    defs = {}
    def_pat = re.compile(r"\{#((?:nbk|ws|chk|lhs|psp|exmp|dfn|thrm)-[\w-]+)")
    ref_pat = re.compile(r"\\ref\{((?:nbk|ws|chk|lhs|psp|exmp|dfn|thrm)-[\w-]+)\}")
    texts = {f: vc._read_text(f) for f in files}
    for f, t in texts.items():
        for m in def_pat.finditer(t):
            defs[m.group(1)] = f
    # 2026-10-12: enforced for vol1 only. 2026-10-13: vol2-vol4 refs fixed
    # (117 at the time), so every volume is enforced for callouts.
    # 2026-11-20: dfn|thrm added for vol2-vol4 (vol1 still has 6 legacy dfn cross-refs).
    enforced_volumes = {"vol1", "vol2", "vol3", "vol4"}
    dfn_thrm_enforced_volumes = {"vol2", "vol3", "vol4"}
    for f, t in texts.items():
        f_parts = set(Path(f).parts)
        if not enforced_volumes & f_parts:
            continue
        enforce_dfn_thrm = bool(dfn_thrm_enforced_volumes & f_parts)
        for idx, line in enumerate(t.splitlines(), 1):
            for m in ref_pat.finditer(line):
                label = m.group(1)
                if not enforce_dfn_thrm and label.startswith(("dfn-", "thrm-")):
                    continue
                d = defs.get(label)
                if d is not None and d != f:
                    issues.append(
                        ValidationIssue(
                            file=vc._relative_file(f),
                            line=idx,
                            code="cross_chapter_callout_ref",
                            message=f"\\ref{{{label}}} is defined in {vc._relative_file(d)}; cite its section with @sec- instead.",
                            severity="error",
                            context=line.strip()[:100],
                        )
                    )
    return ValidationRunResult(
        name="cross-chapter-callout-ref",
        description="Flag cross-chapter \\ref to callout ids",
        files_checked=len(files),
        issues=issues,
        elapsed_ms=int((time.time() - start) * 1000),
    )


def run_raw_tex_inline_value(vc: Any, root: Path) -> ValidationRunResult:
    """Flag raw LaTeX boxes wrapping inline {python} values in prose (dropped by HTML)."""
    start = time.time()
    files = vc._qmd_files(root)
    issues: List[ValidationIssue] = []
    pat = re.compile(r"\\(?:mbox|hbox|makebox)\{[^{}]*`\{python\}")
    for file in files:
        in_code = False
        for idx, line in enumerate(vc._read_text(file).splitlines(), 1):
            if line.lstrip().startswith("```"):
                in_code = not in_code
                continue
            if in_code:
                continue
            m = pat.search(line)
            if m:
                issues.append(
                    ValidationIssue(
                        file=vc._relative_file(file),
                        line=idx,
                        code="raw_tex_inline_value",
                        message="Raw LaTeX box around an inline {python} value; HTML drops it. Remove the box.",
                        severity="error",
                        context=line.strip()[:100],
                    )
                )
    return ValidationRunResult(
        name="raw-tex-inline-value",
        description="Flag raw LaTeX boxes around inline {python} values",
        files_checked=len(files),
        issues=issues,
        elapsed_ms=int((time.time() - start) * 1000),
    )


def run_prose_tex_leaks(vc: Any, root: Path) -> ValidationRunResult:
    """Flag TeX habits that Pandoc Markdown prints literally (added 2026-10-01).

    - A tie between word characters (``0.85~million``, ``Scope~1``) prints a
      literal tilde; 21 such ties shipped in a vol2 chapter. Markdown
      subscripts (``CO~2~``) are not flagged.
    - A ``$`` closer followed by a digit is not a closer to Pandoc, so
      ``128$\\times$32`` prints as raw text (vol2 fig-tensor-core-tiling).
    Code blocks, inline code, ``{=latex}`` blocks and math are masked first.
    """
    t0 = time.time()
    files = vc._qmd_files(root)
    issues: List[ValidationIssue] = []
    blank = lambda m: re.sub(r"[^\n]", " ", m.group(0))
    for f in files:
        text = vc._read_text_cached(f)
        prose = re.sub(r"(?ms)^```.*?^```", blank, text)
        prose = re.sub(r"`[^`\n]*`", blank, prose)
        glued = [m.start() for m in re.finditer(r"[0-9A-Za-z]\$\\times\$[0-9A-Za-z]", prose)]
        masked = re.sub(r"\$\$.*?\$\$|\$[^$\n]+\$", blank, prose, flags=re.S)
        masked = re.sub(r"~[^~\s]{1,12}~", blank, masked)
        ties = [m.start() + 1 for m in re.finditer(r"[A-Za-z0-9.]~[A-Za-z0-9]", masked)]
        # A closer `$` directly followed by an inline {python} ref renders as `$` + digit
        # (`$\\pm$`{python} x`` printed "$±$5" in vol4); a caption attribute eats `\\,`.
        for ln_no, line in enumerate(prose.split("\n"), 1):
            L = re.sub(r"`\{python\}[^`]*`", "\x01", line).replace("\\$", "  ").replace("$$", "  ")
            depth = 0
            for i, ch in enumerate(L):
                if ch == "$":
                    depth ^= 1
                    if depth == 0 and i + 1 < len(L) and L[i + 1] == "\x01":
                        issues.append(ValidationIssue(file=vc._relative_file(f), line=ln_no,
                            code="math-closer-before-inline-ref", severity="error",
                            message="a $ closer right before an inline {python} value renders as $ + digit; move the value outside the math or use a Unicode symbol",
                            context=line[:120]))
        for m in re.finditer(r'fig-(?:cap|alt)="([^"]*)"', text):
            if re.search(r"(?<!\\)\\[,;:! _]", m.group(1)):
                issues.append(ValidationIssue(file=vc._relative_file(f), line=text.count("\n", 0, m.start()) + 1,
                    code="caption-attr-escape", severity="error",
                    message="inside a fig-cap/fig-alt attribute, \\, and similar escapes lose their backslash; double it (\\\\,)",
                    context=m.group(1)[:120]))
        for pos, code, msg in [(g, "math-closer-digit", "a $ closer followed by a digit is not math to Pandoc; write $128 \\times 32$")
                               for g in glued] + [(k, "latex-tie", "LaTeX tie ~ prints a literal tilde in Markdown; use a plain space") for k in ties]:
            line = text.count("\n", 0, pos) + 1
            issues.append(ValidationIssue(file=vc._relative_file(f), line=line, code=code,
                                          message=msg, severity="error",
                                          context=text.split("\n")[line - 1][:120]))
    return ValidationRunResult(
        name="prose-tex-leaks",
        description="No literal TeX ties or glued math closers in prose",
        files_checked=len(files), issues=issues,
        elapsed_ms=int((time.time() - t0) * 1000),
    )
