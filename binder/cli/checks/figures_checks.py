"""Figure validation checks extracted from ``ValidateCommand``.

Covers the ``figures`` check group: captions, explore-bindings, caption-heads,
div-syntax, label-required, margin-caption-required, flow, files,
alt-text-style, print-scale, data-provenance, and cell-provenance.
"""

from __future__ import annotations

import argparse
import os
import re
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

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

try:
    from ..core.project_config import resolve_manifest_path
except ImportError:
    try:
        from core.project_config import resolve_manifest_path
    except ImportError:
        try:
            from cli.core.project_config import resolve_manifest_path
        except ImportError:
            from binder.cli.core.project_config import resolve_manifest_path


_CAPTION_HEAD_ATTR_RE = re.compile(
    r"""\b(?P<key>fig-cap|tbl-cap|lst-cap)\s*=\s*"(?P<value>[^"]*)\""""
)
_MARKDOWN_CAPTION_HEAD_RE = re.compile(
    r"""^\s*:\s+(?P<value>.+?)\s+\{#(?P<label>(?:fig|tbl|lst)-[\w-]+)"""
)
_CHUNK_CAPTION_HEAD_RE = re.compile(
    r"""^\s*(?:#|%%)\|\s*(?P<key>fig-cap|tbl-cap|lst-cap)\s*:\s*(?P<value>.*?)\s*$"""
)
_CAPTION_HEAD_STYLE_RE = re.compile(
    r"""^\*\*(?P<head>[^*\n]+)\*\*(?P<index>(?:\\index\{[^}\n]+\})*):\s+(?P<body>\S.*)$"""
)

_MD_IMAGE_ANY_RE = re.compile(r"!\[[^\]]*\]\s*\([^)]+\)")
_MD_IMAGE_WITH_LABEL_RE = re.compile(r"!\[[^\]]*\]\s*\([^)]+\)\s*\{[^}]*#fig-")
_FIG_DIV_OPEN_RE = re.compile(r"^:::+\s*\{[^}]*#fig-[\w-]+")
# Chapter-opener cover images are decorative and not cross-referenced
# by convention. They carry fig-alt for accessibility but no #fig-
# label. Skip them in the label-required check.
_COVER_IMAGE_RE = re.compile(r"!\[[^\]]*\]\s*\([^)]*/cover_[\w-]+\.(png|jpg|jpeg|svg|gif|webp)")

_COLUMN_MARGIN_OPEN = re.compile(r"^(:{3,})\s*\{[^}]*\.column-margin[^}]*\}\s*$")
_MARGIN_IMAGE = re.compile(r"!\[[^\]]*\]\s*\(")
# A caption line is the whole line wrapped in single asterisks. The
# negative lookaheads keep `**Bold**` and `***Term***` from matching.
_MARGIN_CAPTION = re.compile(r"^\*(?!\*)(.+?)(?<!\*)\*$")

_MARKDOWN_IMAGE_FIG = re.compile(r"!\[.*\]\s*\([^)]+\)\s*\{#fig-")
_CHUNK_FIG_OPTION = re.compile(r"^#\|\s*(fig-cap|fig-alt)\s*[:=]")


def realcase(path: str) -> str:
    """Resolve actual case of a path on disk."""
    dirname, basename = os.path.split(path)
    if dirname == path:
        return dirname
    dirname = realcase(dirname)
    norm_base = os.path.normcase(basename)
    try:
        for child in os.listdir(dirname):
            if os.path.normcase(child) == norm_base:
                return os.path.join(dirname, child)
    except OSError:
        pass
    return path


def provenance_repo_root(root: Path, default_repo_root: Path) -> Path:
    """Resolve the repository root enclosing a ``books/`` subtree."""
    cur = root.resolve()
    for cand in (cur, *cur.parents):
        if cand.name == "books" and cand.parent != cand:
            return cand.parent
    return default_repo_root


def _import_figure_print_scale():
    try:
        from cli.checks import figure_print_scale as fps
        return fps
    except ImportError:
        try:
            from . import figure_print_scale as fps
            return fps
        except ImportError:
            try:
                from checks import figure_print_scale as fps
                return fps
            except ImportError:
                from binder.cli.checks import figure_print_scale as fps
                return fps


def _import_figure_data_provenance():
    try:
        from cli.checks import figure_data_provenance as fdp
        return fdp
    except ImportError:
        try:
            from . import figure_data_provenance as fdp
            return fdp
        except ImportError:
            try:
                from checks import figure_data_provenance as fdp
                return fdp
            except ImportError:
                from binder.cli.checks import figure_data_provenance as fdp
                return fdp


def run_mitpress_caption_head_style(vc: Any, root: Path) -> ValidationRunResult:
    """figures --scope caption-heads: check captions use ``**Bold Title**: Explanation``.

    Chunk-option captions are checked anywhere; attribute and Markdown ``{#label}`` captions are
    checked outside code fences. Flags a missing bold head, a colon inside the bold, terminal
    punctuation in the head, a lowercase body start, and extra bold in the body.
    """
    start = time.time()
    files = vc._qmd_files(root)
    issues: List[ValidationIssue] = []

    def check_caption(
        file: Path,
        line_no: int,
        key: str,
        value: str,
        context: str,
    ) -> None:
        """Append caption-head style issues for one caption value."""
        if not value.startswith("**"):
            issues.append(
                ValidationIssue(
                    file=vc._relative_file(file),
                    line=line_no,
                    code="caption_head_missing_bold",
                    message=f"{key} must start with a bold caption head: **Bold Title**: Explanation",
                    severity="error",
                    context=context[:160],
                )
            )
            return

        match = _CAPTION_HEAD_STYLE_RE.match(value)
        if not match:
            issues.append(
                ValidationIssue(
                    file=vc._relative_file(file),
                    line=line_no,
                    code="caption_head_separator",
                    message=f"{key} must use colon outside bold: **Bold Title**: Explanation",
                    severity="error",
                    context=context[:160],
                )
            )
            return

        head = match.group("head").strip()
        body = match.group("body").lstrip()
        if head.endswith((".", ":", ";", "!", "?")):
            issues.append(
                ValidationIssue(
                    file=vc._relative_file(file),
                    line=line_no,
                    code="caption_head_terminal_punctuation",
                    message=f"{key} caption head should not end with punctuation inside bold",
                    severity="error",
                    context=context[:160],
                )
            )
        if body and re.match(r"[a-z]", body[0]):
            issues.append(
                ValidationIssue(
                    file=vc._relative_file(file),
                    line=line_no,
                    code="caption_body_lowercase_after_colon",
                    message=f"{key} caption text after the colon should begin as a sentence",
                    severity="error",
                    context=context[:160],
                )
            )
        if "**" in body:
            issues.append(
                ValidationIssue(
                    file=vc._relative_file(file),
                    line=line_no,
                    code="caption_body_extra_bold",
                    message=f"{key} caption body should be plain prose; only the leading caption head is bold",
                    severity="error",
                    context=context[:160],
                )
            )

    for file in files:
        lines = vc._read_text(file).splitlines()
        in_code = False
        for idx, line in enumerate(lines, 1):
            stripped = line.rstrip()
            if stripped.startswith("```"):
                in_code = not in_code
                continue
            chunk_match = _CHUNK_CAPTION_HEAD_RE.match(line)
            if chunk_match:
                check_caption(
                    file,
                    idx,
                    chunk_match.group("key"),
                    chunk_match.group("value").strip().strip("'\""),
                    line.strip(),
                )
                continue
            if in_code:
                continue

            for attr_match in _CAPTION_HEAD_ATTR_RE.finditer(line):
                check_caption(
                    file,
                    idx,
                    attr_match.group("key"),
                    attr_match.group("value").strip(),
                    line.strip(),
                )

            md_match = _MARKDOWN_CAPTION_HEAD_RE.match(line)
            if md_match:
                label = md_match.group("label")
                key = f"{label.split('-', 1)[0]}-caption"
                check_caption(
                    file,
                    idx,
                    key,
                    md_match.group("value").strip(),
                    line.strip(),
                )

    return ValidationRunResult(
        name="caption-heads",
        description="Check figure, table, and listing caption heads use **Bold Title**: Explanation",
        files_checked=len(files),
        issues=issues,
        elapsed_ms=int((time.time() - start) * 1000),
    )


def run_explore_bindings(vc: Any, root: Path) -> ValidationRunResult:
    """Report outdated Explore inputs before the book falls back to static figures."""
    try:
        from tools.scripts.compile_figure_explore import check_bindings
    except ImportError:
        from binder.tools.scripts.compile_figure_explore import check_bindings

    start = time.time()
    explicit_targets = getattr(vc, "_target_files", None)
    files_arg = list(explicit_targets) if explicit_targets is not None else None
    try:
        count, problems = check_bindings(
            root.resolve(),
            files=files_arg,
            text_cache=vc._text_cache,
        )
    except (OSError, KeyError, TypeError, ValueError) as exc:
        count = 0
        problems = [("books/_extensions/mlsysbook-ext/figure-explore/figure-registry.json", str(exc))]
    issues = [ValidationIssue(path, 1, "explore-binding", message) for path, message in problems]
    return vc._result("explore-bindings", "Explore chapter and player bindings", count, issues, start)


def run_figures(vc: Any, root: Path) -> ValidationRunResult:
    """figures --scope captions: flag figures missing a caption or alt text.

    Checks attribute-labeled figures, where Markdown image text also counts as a caption, and
    code-cell figures whose ``fig-`` label lacks ``fig-cap`` or ``fig-alt``.
    """
    start = time.time()
    files = vc._qmd_files(root)
    issues: List[ValidationIssue] = []

    fig_id_pat = re.compile(r"\{#(fig-[a-zA-Z0-9_-]+)[\s}]")
    md_cap_pat = re.compile(r"!\[(.+?)\]\(")

    for file in files:
        lines = vc._read_text(file).splitlines()
        seen_ids: Set[str] = set()

        # Pass 1: attribute-based figures
        for idx, line in enumerate(lines, 1):
            m = fig_id_pat.search(line)
            if not m:
                continue
            fig_id = m.group(1)
            has_cap = bool(re.search(r'fig-cap="[^"]+', line))
            has_alt = bool(re.search(r'fig-alt="[^"]+', line))

            if "![" in line:
                md_m = md_cap_pat.search(line)
                if md_m and md_m.group(1).strip():
                    has_cap = True

            seen_ids.add(fig_id)
            missing = []
            if not has_cap:
                missing.append("caption")
            if not has_alt:
                missing.append("alt-text")
            if missing:
                issues.append(
                    ValidationIssue(
                        file=vc._relative_file(file),
                        line=idx,
                        code="incomplete_figure",
                        message=f"Figure {fig_id} missing: {', '.join(missing)}",
                        severity="error",
                        context=line.strip()[:120],
                    )
                )

        # Pass 2: code-cell figures
        in_code = False
        code_start = 0
        cell_opts: Dict[str, str] = {}
        for idx, line in enumerate(lines, 1):
            stripped = line.rstrip()
            if not in_code and re.match(r"^```\{(?:python|r|julia|ojs)", stripped):
                in_code = True
                code_start = idx
                cell_opts = {}
                continue
            if in_code and stripped == "```":
                label = cell_opts.get("label", "")
                if label.startswith("fig-") and label not in seen_ids:
                    cap_val = cell_opts.get("fig-cap", "")
                    alt_val = cell_opts.get("fig-alt", "")
                    missing = []
                    if not cap_val:
                        missing.append("caption")
                    if not alt_val:
                        missing.append("alt-text")
                    if missing:
                        issues.append(
                            ValidationIssue(
                                file=vc._relative_file(file),
                                line=code_start,
                                code="incomplete_figure",
                                message=f"Figure {label} missing: {', '.join(missing)}",
                                severity="error",
                                context=f"code-cell figure {label}",
                            )
                        )
                    seen_ids.add(label)
                in_code = False
                cell_opts = {}
                continue
            if in_code:
                opt_m = re.match(r"^#\|\s*([\w-]+):\s*(.+)$", stripped)
                if opt_m:
                    val = opt_m.group(2).strip().strip("\"'")
                    cell_opts[opt_m.group(1)] = val

    return ValidationRunResult(
        name="figures",
        description="Check figures have captions and alt-text",
        files_checked=len(files),
        issues=issues,
        elapsed_ms=int((time.time() - start) * 1000),
    )


def run_margin_caption_required(vc: Any, root: Path) -> ValidationRunResult:
    """Every `.column-margin` figure carries a one-line italic caption.

    `margin-figures.md` §2 makes the caption STANDARD, not optional:
    each margin illustration ends with a single `*…*` italic line
    stating why the figure is there. Margin figures are unnumbered
    and never `@fig-` referenced, so no other check covers them —
    a dropped caption is silent. This is the margin-figure analogue
    of `table-caption-required` and `listing-caption-required`.

    Flags, per `.column-margin` block that contains an image:
      * no italic caption line at all;
      * the caption sitting *above* the image instead of below it;
      * a bold `**…**` line used where the italic caption belongs.
    """
    start = time.time()
    files = vc._qmd_files(root)
    raw_issues: List[ValidationIssue] = []
    for file in files:
        if vc._captions_skip_file(file):
            continue
        lines = vc._read_text(file).splitlines()
        idx = 0
        while idx < len(lines):
            opener = _COLUMN_MARGIN_OPEN.match(lines[idx].rstrip())
            if not opener:
                idx += 1
                continue
            fence = opener.group(1)
            open_line = idx + 1
            body: List[str] = []
            cursor = idx + 1
            while cursor < len(lines) and lines[cursor].strip() != fence:
                body.append(lines[cursor])
                cursor += 1

            image_at = [
                i for i, ln in enumerate(body)
                if _MARGIN_IMAGE.search(ln) or "\\includegraphics" in ln
            ]
            # Architecture stack figures in Purpose sections do not carry a caption by default.
            if any("margin_stack.svg" in ln for ln in body):
                idx = cursor + 1
                continue
            if image_at:
                caption_at = [
                    i for i, ln in enumerate(body)
                    if _MARGIN_CAPTION.match(ln.strip())
                ]
                bold_at = [
                    i for i, ln in enumerate(body)
                    if re.match(r"^\*\*[^*].*\*\*:?$", ln.strip())
                ]
                if not caption_at:
                    detail = (
                        "a bold line is used instead"
                        if bold_at else "no italic line found"
                    )
                    raw_issues.append(ValidationIssue(
                        file=vc._relative_file(file),
                        line=open_line,
                        code="margin_figure_missing_caption",
                        message=(
                            "Margin figure has no italic caption "
                            f"({detail}). Add a one-line `*…*` caption "
                            "below the image saying why the figure is "
                            "shown (margin-figures.md §2)."
                        ),
                        severity="error",
                        context=lines[idx].strip()[:120],
                    ))
                elif caption_at[0] < image_at[0]:
                    raw_issues.append(ValidationIssue(
                        file=vc._relative_file(file),
                        line=open_line + caption_at[0] + 1,
                        code="margin_figure_caption_above_image",
                        message=(
                            "Margin-figure caption sits above the image. "
                            "The italic caption follows the image "
                            "(margin-figures.md §2)."
                        ),
                        severity="error",
                        context=body[caption_at[0]].strip()[:120],
                    ))
            idx = cursor + 1

    issues = vc._apply_captions_baseline(
        raw_issues, "margin_caption_required"
    )
    return ValidationRunResult(
        name="margin-caption-required",
        description=(
            "`.column-margin` figures must carry a one-line italic "
            "*caption* below the image (margin-figures.md §2)"
        ),
        files_checked=len(files),
        issues=issues,
        elapsed_ms=int((time.time() - start) * 1000),
    )


def run_figure_label_required(vc: Any, root: Path) -> ValidationRunResult:
    """Flag `![](...)` markdown image figures with no `{#fig-X}` label.

    A bare `![alt](path)` is fine when wrapped in a
    `::: {#fig-X fig-cap=... fig-alt=...}` div (the conventional
    pattern in this book), since the div carries the label. We flag
    only images that are *neither* inline-labeled (`{#fig-X}` on the
    same line) *nor* enclosed in a `#fig-` div. Skips callouts,
    frontmatter, and backmatter the same way the other caption
    scopes do.
    """
    start = time.time()
    files = vc._qmd_files(root)
    raw_issues: List[ValidationIssue] = []
    for file in files:
        if vc._captions_skip_file(file):
            continue
        lines = vc._read_text(file).splitlines()
        # Walk lines tracking div stack tagged by kind: "callout",
        # "fig" (a #fig-X labeled div), or "other".
        div_stack: List[str] = []
        in_code = False
        for idx, line in enumerate(lines, 1):
            stripped = line.rstrip()
            if stripped.startswith("```"):
                in_code = not in_code
                continue
            if in_code:
                continue
            if vc._CAPTIONS_CALLOUT_OPEN_RE.match(stripped):
                div_stack.append("callout")
                continue
            if _FIG_DIV_OPEN_RE.match(stripped):
                div_stack.append("fig")
                continue
            if vc._CAPTIONS_DIV_OPEN_RE.match(stripped):
                # Unnumbered margin illustrations live in `.column-margin`
                # divs and are intentionally label-free marginalia
                # (figure-margin.md §1/§8): no `{#fig-X}`, never referenced
                # via `@fig-`. Tag them so their images are not flagged.
                kind = "margin" if ".column-margin" in stripped else "other"
                div_stack.append(kind)
                continue
            if vc._CAPTIONS_DIV_CLOSE_RE.match(stripped):
                if div_stack:
                    div_stack.pop()
                continue
            if "callout" in div_stack or "fig" in div_stack or "margin" in div_stack:
                continue
            if not _MD_IMAGE_ANY_RE.search(line):
                continue
            if _MD_IMAGE_WITH_LABEL_RE.search(line):
                continue
            if _COVER_IMAGE_RE.search(line):
                continue
            raw_issues.append(ValidationIssue(
                file=vc._relative_file(file),
                line=idx,
                code="figure_missing_label",
                message=(
                    "Markdown image figure has no {#fig-X} label "
                    "and is not enclosed in a `::: {#fig-X ...}` "
                    "div. Wrap it so the figure can be "
                    "cross-referenced with `@fig-X` in prose."
                ),
                severity="error",
                context=line.strip()[:120],
            ))

    issues = vc._apply_captions_baseline(raw_issues, "figure_label_required")
    return ValidationRunResult(
        name="figure-label-required",
        description=(
            "Markdown-image figures in body prose must carry a "
            "{#fig-X} label so they can be cross-referenced"
        ),
        files_checked=len(files),
        issues=issues,
        elapsed_ms=int((time.time() - start) * 1000),
    )


def run_figure_div_syntax(vc: Any, root: Path) -> ValidationRunResult:
    """Enforce div syntax for figures (no markdown-image figs or chunk options)."""
    start = time.time()
    files = vc._qmd_files(root)
    issues: List[ValidationIssue] = []

    for file in files:
        lines = vc._read_text(file).splitlines()
        for idx, line in enumerate(lines, 1):
            if _MARKDOWN_IMAGE_FIG.search(line):
                issues.append(
                    ValidationIssue(
                        file=vc._relative_file(file),
                        line=idx,
                        code="markdown_image_fig",
                        message="Use div syntax for figures, not ![Caption](path){#fig-...}",
                        severity="error",
                        context=line.strip()[:80],
                    )
                )
            if _CHUNK_FIG_OPTION.match(line.strip()):
                issues.append(
                    ValidationIssue(
                        file=vc._relative_file(file),
                        line=idx,
                        code="chunk_fig_option",
                        message="Use div syntax for fig-cap/fig-alt, not #| chunk options",
                        severity="error",
                        context=line.strip()[:80],
                    )
                )

    return ValidationRunResult(
        name="div-syntax",
        description="Enforce figure div syntax (no markdown-image or chunk fig-cap/fig-alt)",
        files_checked=len(files),
        issues=issues,
        elapsed_ms=int((time.time() - start) * 1000),
    )


def run_float_flow(vc: Any, root: Path) -> ValidationRunResult:
    """figures --scope flow: flag figures and tables placed far from their first reference.

    A float that is defined but never referenced is an orphan. A float defined more than 30
    non-code lines after its first reference is late, unless some reference lies within 30 lines
    before or 10 lines after it; one defined more than 10 lines before its first reference is
    early. All findings are warnings. References on ``fig-cap``/``fig-alt`` lines and
    self-references inside a float div are ignored.
    """
    start = time.time()
    files = vc._qmd_files(root)
    issues: List[ValidationIssue] = []

    div_def_pat = re.compile(r":::\s*\{[^}]*#((?:fig|tbl)-[\w-]+)")
    img_def_pat = re.compile(r"!\[.*?\]\(.*?\)\s*\{[^}]*#((?:fig|tbl)-[\w-]+)")
    tbl_cap_pat = re.compile(r"^:\s+.*\{[^}]*#((?:fig|tbl)-[\w-]+)")
    ref_pat = re.compile(r"@((?:fig|tbl)-[\w-]+)", re.IGNORECASE)

    for file in files:
        lines = vc._read_text(file).splitlines()
        defs: Dict[str, int] = {}
        refs: Dict[str, List[int]] = defaultdict(list)
        in_code = False
        in_float = False
        float_label: Optional[str] = None
        code_spans: List[Tuple[int, int]] = []
        code_start = 0
        cell_opts: Dict[str, str] = {}

        for idx, line in enumerate(lines, 1):
            stripped = line.rstrip()

            # Code block tracking
            if not in_code and re.match(r"^```\{", stripped):
                in_code = True
                code_start = idx
                cell_opts = {}
                continue
            if in_code and stripped == "```":
                code_spans.append((code_start, idx))
                label = cell_opts.get("label", "")
                if label.startswith(("fig-", "tbl-")) and label not in defs:
                    defs[label] = code_start
                in_code = False
                cell_opts = {}
                continue
            if in_code:
                opt_m = re.match(r"^#\|\s*([\w-]+):\s*(.+)$", stripped)
                if opt_m:
                    cell_opts[opt_m.group(1)] = opt_m.group(2).strip().strip("\"'")
                continue

            # Attribute-based definitions
            for pat in [div_def_pat, img_def_pat, tbl_cap_pat]:
                m = pat.search(line)
                if m:
                    label = m.group(1)
                    if label not in defs:
                        defs[label] = idx
                    if pat == div_def_pat:
                        in_float = True
                        float_label = label

            # Track float block end
            if in_float:
                ls = line.strip()
                # A bare closer of any width; `:::: {#fig-x}` is an opener.
                if re.match(r"^:{3,}\s*$", ls):
                    in_float = False
                    float_label = None

            # References
            if "fig-cap=" in line or "fig-alt=" in line:
                continue
            for m in ref_pat.finditer(line):
                label = m.group(1)
                label = label.split("-", 1)[0].lower() + "-" + label.split("-", 1)[1]
                if in_float and label == float_label:
                    continue
                refs[label].append(idx)

        # Evaluate status
        all_labels = set(defs.keys()) | set(refs.keys())
        for label in sorted(all_labels):
            def_line = defs.get(label)
            ref_lines = refs.get(label, [])
            first_ref = min(ref_lines) if ref_lines else None

            if not def_line:
                continue  # XREF — informational, skip
            if not first_ref:
                issues.append(
                    ValidationIssue(
                        file=vc._relative_file(file),
                        line=def_line,
                        code="orphan_float",
                        message=f"{'Figure' if label.startswith('fig-') else 'Table'} {label} defined but never referenced",
                        severity="warning",
                        context=label,
                    )
                )
                continue

            # Compute prose gap
            gap = def_line - first_ref
            code_lines = 0
            if gap > 0:
                for cs, ce in code_spans:
                    os_ = max(first_ref, cs)
                    oe_ = min(def_line, ce)
                    if os_ <= oe_:
                        code_lines += oe_ - os_ + 1
            prose_gap = gap - code_lines

            if prose_gap > 30:
                # Check closest reference
                closest = min(ref_lines, key=lambda r: abs(def_line - r))
                closest_gap = def_line - closest
                if -10 <= closest_gap <= 30:
                    continue  # OK
                issues.append(
                    ValidationIssue(
                        file=vc._relative_file(file),
                        line=def_line,
                        code="late_float",
                        message=f"{label} defined at L{def_line}, first referenced at L{first_ref} (too far after mention)",
                        severity="warning",
                        context=label,
                    )
                )
            elif prose_gap < -10:
                issues.append(
                    ValidationIssue(
                        file=vc._relative_file(file),
                        line=def_line,
                        code="early_float",
                        message=f"{label} defined at L{def_line}, first referenced at L{first_ref} (appears before mention)",
                        severity="warning",
                        context=label,
                    )
                )

    return ValidationRunResult(
        name="float-flow",
        description="Audit figure/table placement relative to first reference",
        files_checked=len(files),
        issues=issues,
        elapsed_ms=int((time.time() - start) * 1000),
    )


def run_images(vc: Any, root: Path) -> ValidationRunResult:
    """figures --scope files: flag local image references that are missing or miscased.

    Covers PNG, JPEG, GIF, and SVG Markdown images and skips remote URLs. Root-relative paths
    resolve under ``books/`` in the configured root, then the root itself; other paths resolve
    against the QMD file. An existing file whose on-disk path case differs is also an error.
    """
    start = time.time()
    files = vc._qmd_files(root)
    issues: List[ValidationIssue] = []

    img_pat = re.compile(r"!\[[^\]]{0,1000}\]\(([^)]+)\)(?:\{[^}]*\})?")
    valid_exts = {".png", ".jpg", ".jpeg", ".gif", ".svg"}
    repo_root = vc.config_manager.root_dir

    for file in files:
        content = vc._read_text(file)
        for m in img_pat.finditer(content):
            img_path = m.group(1).strip()
            if img_path.startswith(("http://", "https://")):
                continue
            ext = Path(img_path).suffix.lower()
            if ext not in valid_exts:
                continue

            if img_path.startswith("/"):
                resolved = (repo_root / "books" / img_path.lstrip("/")).resolve()
                if not resolved.exists():
                    resolved = (repo_root / img_path.lstrip("/")).resolve()
            else:
                resolved = (file.parent / img_path).resolve()
            line_no = content[: m.start()].count("\n") + 1

            if not resolved.exists():
                issues.append(
                    ValidationIssue(
                        file=vc._relative_file(file),
                        line=line_no,
                        code="missing_image",
                        message=f"Image not found: {img_path}",
                        severity="error",
                        context=img_path,
                    )
                )
            else:
                # Case check
                try:
                    actual = realcase(str(resolved))
                    if str(resolved) != actual:
                        issues.append(
                            ValidationIssue(
                                file=vc._relative_file(file),
                                line=line_no,
                                code="image_case_mismatch",
                                message=f"Image case mismatch: ref='{Path(str(resolved)).name}' disk='{Path(actual).name}'",
                                severity="error",
                                context=img_path,
                            )
                        )
                except (FileNotFoundError, OSError):
                    pass

    return ValidationRunResult(
        name="images",
        description="Validate image references exist on disk",
        files_checked=len(files),
        issues=issues,
        elapsed_ms=int((time.time() - start) * 1000),
    )


def run_mitpress_alt_text_style(vc: Any, root: Path) -> ValidationRunResult:
    """Alt-text inside `fig-alt=\"...\"` follows body-prose rules (§10.12).

    Flags: capitalized concept terms, `%` symbol, bare `vs`, LaTeX
    commands, and other body-prose rule violations that leak into
    alt-text attribute strings.
    """
    return vc._run_audit_check(
        root, "audit.checks.alt_text_style",
        "alt-text-style", "alt-text style compliance (§10.12)",
    )


def run_figure_print_scale(
    vc: Any, root: Path, ns: Optional[argparse.Namespace] = None
) -> ValidationRunResult:
    """figures --scope print-scale: printed size of matplotlib body figures.

    Executes each chapter's python cells in a subprocess and measures every
    figure inside a ``#fig-`` div; see ``cli/checks/figure_print_scale.py``.
    Positional files (pre-commit) narrow the run to those chapters.
    """
    fps = _import_figure_print_scale()

    t0 = time.time()
    repo_root = Path(__file__).resolve().parents[3]
    if ns is not None and getattr(ns, "files", None):
        candidates = [(repo_root / f) if not Path(f).is_absolute() else Path(f) for f in ns.files]
        candidates = [q.resolve() for q in candidates if q.suffix == ".qmd" and q.is_file()]
    else:
        candidates = vc._qmd_files(root)
    cells_fn = getattr(fps, "_cells", None)
    qmds: List[Path] = []
    for q in candidates:
        text = vc._read_text_cached(q)
        if "```{python}" not in text or "{#fig-" not in text:
            continue
        if cells_fn is not None and not any(fid is not None for fid, _ in cells_fn(text)):
            continue
        qmds.append(q)
    issues = [ValidationIssue(**f) for f in fps.check_chapters(qmds, repo_root)] if qmds else []
    return ValidationRunResult(
        name="figure-print-scale",
        description="Matplotlib print scale and font floor (limits from mlsysim.viz.style)",
        files_checked=len(qmds), issues=issues,
        elapsed_ms=int((time.time() - t0) * 1000),
    )


def run_figure_data_provenance(
    vc: Any, root: Path, ns: Optional[argparse.Namespace] = None
) -> ValidationRunResult:
    """figures --scope data-provenance: Tier-2 CSV headers, column schemas, and Frictionless manifest."""
    fdp = _import_figure_data_provenance()

    t0 = time.time()
    repo_root = provenance_repo_root(root, Path(__file__).resolve().parents[3])
    # Never auto-seal books/datapackage.json on --fix: sealing is gated by
    # figure_data_provenance.py --seal (metadata-only) or --seal-data --reason.

    if ns is not None and getattr(ns, "files", None):
        resolved = [(repo_root / f) if not Path(f).is_absolute() else Path(f) for f in ns.files]
        qmds = [p.resolve() for p in resolved if p.suffix == ".qmd" and p.is_file()]
        csvs = [p.resolve() for p in resolved if p.suffix == ".csv" and p.is_file() and fdp._is_book_csv(p, repo_root)]
        manifest_paths = {
            (repo_root / fdp.DATAPACKAGE_REL_PATH).resolve(),
            resolve_manifest_path(repo_root, "epoch_sustainability_manifest").resolve(),
        }
        manifest_staged = any(p.resolve() in manifest_paths for p in resolved)
        checked, violations = fdp.collect_data_provenance(
            qmds,
            scan_root=Path("/nonexistent"),
            repo_root=repo_root,
            verify_manifest=bool(qmds),
        )
        for p in resolved:
            if p.is_file():
                for stray in fdp.discover_stray_book_datasets(p, repo_root=repo_root):
                    checked += 1
                    violations.append(
                        fdp.ProvenanceViolation(
                            file=fdp._rel(stray, repo_root),
                            line=1,
                            code="stray_chapter_dataset",
                            message=(
                                f"Dataset file '{stray.name}' sits outside a chapter 'data/' directory, "
                                "which would bypass Tier-2 provenance and manifest sealing."
                            ),
                            context=fdp._rel(stray, repo_root),
                            suggestion=(
                                "Move empirical datasets to books/volN/<chapter>/data/<name>.csv "
                                "and seal books/datapackage.json."
                            ),
                        )
                    )
        bib_ctx = fdp._load_bib_context(repo_root)
        anchor_cache: dict = {}
        for csv_path in csvs:
            checked += 1
            violations.extend(
                fdp.check_csv_file(
                    csv_path,
                    repo_root=repo_root,
                    bib_cache=bib_ctx,
                    anchor_cache=anchor_cache,
                )
            )
        if csvs or manifest_staged:
            target_csvs = fdp.discover_book_csvs(repo_root) if manifest_staged else csvs
            violations.extend(
                fdp.check_datapackage(
                    target_csvs,
                    repo_root=repo_root,
                    check_orphans=True,
                )
            )
    else:
        qmds = vc._qmd_files(root)
        scan_root = root.parent if (root.is_file() and root.suffix == ".qmd") else root
        checked, violations = fdp.collect_data_provenance(qmds, scan_root=scan_root, repo_root=repo_root)

    issues = [ValidationIssue(**v.to_issue_kwargs()) for v in violations]
    return ValidationRunResult(
        name="figure-data-provenance",
        description="Tier-2 data/*.csv provenance headers, column schemas, and Frictionless manifest",
        files_checked=checked,
        issues=issues,
        elapsed_ms=int((time.time() - t0) * 1000),
    )


def run_figure_cell_provenance(
    vc: Any, root: Path, ns: Optional[argparse.Namespace] = None
) -> ValidationRunResult:
    """figures --scope cell-provenance: #fig-* Python cell header Provenance: block."""
    fdp = _import_figure_data_provenance()

    t0 = time.time()
    repo_root = provenance_repo_root(root, Path(__file__).resolve().parents[3])
    if ns is not None and getattr(ns, "files", None):
        resolved = [(repo_root / f) if not Path(f).is_absolute() else Path(f) for f in ns.files]
        qmds = [p.resolve() for p in resolved if p.suffix == ".qmd" and p.is_file()]
    else:
        qmds = vc._qmd_files(root)
    checked, violations = fdp.collect_cell_provenance(qmds, repo_root=repo_root)
    issues = [ValidationIssue(**v.to_issue_kwargs()) for v in violations]
    return ValidationRunResult(
        name="figure-cell-provenance",
        description="Matplotlib #fig-* cell header Provenance: lineage block",
        files_checked=checked,
        issues=issues,
        elapsed_ms=int((time.time() - t0) * 1000),
    )
