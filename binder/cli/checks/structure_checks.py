"""Structure validation checks extracted from ``ValidateCommand``.

Covers the ``structure`` check group: parts, concept-maps, concept-order,
heading-levels, pdf-entry-numbering, number-offset, h2-landings,
purpose-unnumbered, purpose-stack, and appendix-opening.
"""

from __future__ import annotations

import re
import time
from pathlib import Path
from typing import Any, List, Optional, Set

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

_PURPOSE_HEADING = re.compile(r"^## Purpose\b")
_PURPOSE_STACK_HOOK = re.compile(r"^\s*_[A-Z][^_]+\?_\s*$")


def run_parts(vc: Any, root: Path) -> ValidationRunResult:
    """structure --scope parts: flag part keys missing from ``summaries.yml``.

    Keys come from the book-level and per-volume ``parts/summaries.yml`` files and are compared
    case-insensitively with underscores and hyphens removed. The check returns a passing
    zero-file result when PyYAML is unavailable or no keys load; unparsable summary files are
    ignored.
    """
    start = time.time()
    files = vc._qmd_files(root)
    issues: List[ValidationIssue] = []

    part_key_pat = re.compile(r"\\part\{key:([^}]+)\}")

    # Load summaries
    summaries_keys: Set[str] = set()
    try:
        from ..core.discovery import discover_volumes
    except ImportError:
        try:
            from core.discovery import discover_volumes
        except ImportError:
            try:
                from cli.core.discovery import discover_volumes
            except ImportError:
                from binder.cli.core.discovery import discover_volumes

    possible_paths = [vc.config_manager.book_dir / "parts" / "summaries.yml"] + [
        vc.config_manager.book_dir / vol / "parts" / "summaries.yml"
        for vol in discover_volumes(vc.config_manager.book_dir)
    ]

    try:
        import yaml
    except ImportError:
        return ValidationRunResult(
            name="parts",
            description="Validate part keys (skipped — pyyaml not installed)",
            files_checked=0,
            issues=[],
            elapsed_ms=int((time.time() - start) * 1000),
        )

    for yml_path in possible_paths:
        if yml_path.exists():
            try:
                data = yaml.safe_load(yml_path.read_text(encoding="utf-8")) or {}
                for part in data.get("parts", []):
                    if "key" in part:
                        summaries_keys.add(part["key"].lower().replace("_", "").replace("-", ""))
            except (OSError, yaml.YAMLError, AttributeError, TypeError) as exc:
                issues.append(vc._checker_error(vc._relative_file(yml_path), 0, "parts", exc))

    if issues:
        # A summaries.yml failed to parse; part keys cannot be judged.
        return vc._result("parts", "Validate \\part{key:...} against summaries.yml",
                          0, issues, start)
    if not summaries_keys:
        # No summaries found — skip gracefully
        return ValidationRunResult(
            name="parts",
            description="Validate part keys (skipped — no summaries.yml found)",
            files_checked=0,
            issues=[],
            elapsed_ms=int((time.time() - start) * 1000),
        )

    for file in files:
        content = vc._read_text(file)
        for m in part_key_pat.finditer(content):
            key = m.group(1)
            norm = key.lower().replace("_", "").replace("-", "")
            if norm not in summaries_keys:
                line_no = content[: m.start()].count("\n") + 1
                issues.append(
                    ValidationIssue(
                        file=vc._relative_file(file),
                        line=line_no,
                        code="invalid_part_key",
                        message=f"Part key '{key}' not found in summaries.yml",
                        severity="error",
                        context=m.group(0),
                        suggestion="Use a key defined in the volume's parts/summaries.yml, "
                                   "or add the part there.",
                    )
                )

    return ValidationRunResult(
        name="parts",
        description="Validate \\part{key:...} against summaries.yml",
        files_checked=len(files),
        issues=issues,
        elapsed_ms=int((time.time() - start) * 1000),
    )


def run_concept_order(vc: Any, root: Path) -> ValidationRunResult:
    """Report schema-v2 concepts touched before their owning chapter teaches them."""
    result = vc._run_concept_maps(root, include_order=True)
    result.issues = [i for i in result.issues if "used before it is taught" in i.message]
    result.name = "concept-order"
    result.description = "Concepts used before their owning chapter"
    return result


def run_concept_maps(vc: Any, root: Path, include_order: bool = False) -> ValidationRunResult:
    """Validate concept-map YAML files and QMD frontmatter wiring."""
    start = time.time()
    issues: List[ValidationIssue] = []
    try:
        from cli.checks.concept_maps import check_concept_maps
    except ImportError:
        try:
            from .concept_maps import check_concept_maps
        except ImportError:
            try:
                from checks.concept_maps import check_concept_maps
            except ImportError:
                from binder.cli.checks.concept_maps import check_concept_maps

    repo_root = vc.config_manager.root_dir
    book_dir = vc.config_manager.book_dir.resolve()
    resolved_root = root.resolve()
    if resolved_root == book_dir:
        contents_dir = book_dir
    elif book_dir in resolved_root.parents:
        # Always scope concept-map validation to the full volume directory
        # (never a single chapter) so cross-chapter ownership checks resolve.
        rel_parts = resolved_root.relative_to(book_dir).parts
        vol_candidate = book_dir / rel_parts[0]
        contents_dir = (
            vol_candidate
            if rel_parts and re.fullmatch(r"vol[1-4]", rel_parts[0]) and vol_candidate.is_dir()
            else book_dir
        )
    else:
        contents_dir = book_dir
    validate_taxonomy = getattr(vc, "_concept_maps_validate_taxonomy", True)
    findings = check_concept_maps(
        contents_dir,
        repo_root,
        include_order=include_order,
        validate_taxonomy=validate_taxonomy,
    )
    for finding in findings:
        issues.append(
            ValidationIssue(
                file=finding.path,
                line=1,
                code="concept_map_wiring",
                message=finding.message,
                severity=finding.severity,
            )
        )

    map_files = list(contents_dir.glob("**/*_concepts.y*ml"))
    return ValidationRunResult(
        name="concept-maps",
        description="Concept-map YAML files and frontmatter wiring",
        files_checked=len(map_files),
        issues=issues,
        elapsed_ms=int((time.time() - start) * 1000),
    )


def run_heading_levels(vc: Any, root: Path) -> ValidationRunResult:
    """Detect heading level skips outside of div contexts.

    Headings inside Quarto divs (callouts, panels, columns, etc.) are
    in a separate nesting context and are excluded from the hierarchy
    check. Only headings at the top-level (div depth 0) are compared
    against each other.
    """
    start = time.time()
    files = vc._qmd_files(root)
    issues: List[ValidationIssue] = []

    heading_pat = re.compile(r"^(#{1,6})\s+")
    code_fence = re.compile(r"^```")
    yaml_fence = re.compile(r"^---\s*$")
    # Div open: ::: or :::: (with optional class/id)
    div_open_pat = re.compile(r"^(:{3,})\s*\{")
    # Div close: bare ::: or :::: on its own line
    div_close_pat = re.compile(r"^(:{3,})\s*$")

    for file in files:
        lines = vc._read_text(file).splitlines()
        in_code = False
        in_yaml = False
        prev_level = 0
        div_depth = 0

        for idx, line in enumerate(lines, 1):
            stripped = line.strip()

            # Track YAML front matter
            if idx == 1 and yaml_fence.match(line):
                in_yaml = True
                continue
            if in_yaml:
                if yaml_fence.match(line):
                    in_yaml = False
                continue

            # Track code blocks
            if code_fence.match(stripped):
                in_code = not in_code
                continue
            if in_code:
                continue

            # Track div nesting depth
            if div_open_pat.match(stripped):
                div_depth += 1
                continue
            if div_close_pat.match(stripped) and div_depth > 0:
                div_depth -= 1
                continue

            # Skip headings inside divs — they're in a nested context
            if div_depth > 0:
                continue

            m = heading_pat.match(line)
            if not m:
                continue

            level = len(m.group(1))

            # Only flag if we skip a level going deeper
            # (e.g., ## -> #### skips ###)
            if prev_level > 0 and level > prev_level + 1:
                skipped = ", ".join(
                    f"H{i}" for i in range(prev_level + 1, level)
                )
                heading_text = line.lstrip("#").strip()
                # Truncate at { to remove attributes
                if "{" in heading_text:
                    heading_text = heading_text[: heading_text.index("{")].strip()
                issues.append(
                    ValidationIssue.from_template(
                        code="heading_level_skip",
                        file=vc._relative_file(file),
                        line=idx,
                        severity="warning",
                        context=heading_text[:80],
                        prev_level=prev_level,
                        level=level,
                        skipped=skipped,
                    )
                )

            prev_level = level

    return ValidationRunResult(
        name="heading-levels",
        description="Detect skipped heading levels (e.g., ## to ####)",
        files_checked=len(files),
        issues=issues,
        elapsed_ms=int((time.time() - start) * 1000),
    )


def run_pdf_entry_numbering(vc: Any, root: Path) -> ValidationRunResult:
    """Flag a top-level ``number-sections: false`` in a volume's PDF entry file.

    The entry file (``index-volN.qmd``, ``volN/index.qmd``, or
    ``volN/frontmatter/about.qmd``) supplies the whole book's metadata in a
    PDF build, so a top-level ``number-sections: false`` there unnumbers
    every chapter. Scope it under ``format: html:`` instead.
    """
    start = time.time()
    # _qmd_files drops index-volN.qmd and volN/index.qmd as scaffolding,
    # which are exactly the entry files this check exists for.
    explicit_targets = getattr(vc, "_target_files", None)
    if explicit_targets is not None:
        files = [p for p in explicit_targets if p.suffix == ".qmd" and p.exists()]
    elif root.is_dir():
        files = sorted(
            p for p in root.rglob("*.qmd")
            if not any(part.startswith("_") for part in p.relative_to(root).parts)
        )
    else:
        files = vc._qmd_files(root)
    issues: List[ValidationIssue] = []
    checked = 0
    for file in files:
        parts = file.parts
        is_entry = (
            re.fullmatch(r"index-vol\d\.qmd", file.name) is not None
            or (file.name == "index.qmd" and len(parts) >= 2 and re.fullmatch(r"vol\d", parts[-2]))
            or (file.name == "about.qmd" and len(parts) >= 3 and parts[-2] == "frontmatter"
                and re.fullmatch(r"vol\d", parts[-3]))
        )
        if not is_entry:
            continue
        lines = vc._read_text(file).splitlines()
        if not lines or lines[0].strip() != "---":
            continue
        checked += 1
        for idx, line in enumerate(lines[1:], 2):
            if line.strip() == "---":
                break
            if re.match(r"^number-sections:\s*false\s*$", line):
                issues.append(ValidationIssue(
                    file=vc._relative_file(file),
                    line=idx,
                    code="pdf_entry_number_sections_off",
                    message=("top-level number-sections: false in a volume entry file "
                             "turns off chapter numbering for the whole PDF (figures print as 0.x)"),
                    context=line.strip(),
                    suggestion="move it under format: html:",
                ))
    return ValidationRunResult(
        name="pdf-entry-numbering",
        description="Volume PDF entry files keep book-wide numbering on",
        files_checked=checked,
        issues=issues,
        elapsed_ms=int((time.time() - start) * 1000),
    )


def run_number_offset(vc: Any, root: Path) -> ValidationRunResult:
    """Require each chapter's ``number-offset`` to equal its folder number minus one.

    A chapter lives in ``books/volN/NN_name/NN_name.qmd``; its front matter
    ``number-offset: [k]`` sets the printed chapter number to k + 1, so k
    must be NN - 1. Files outside numbered chapter folders are skipped.
    """
    start = time.time()
    files = vc._qmd_files(root)
    issues: List[ValidationIssue] = []
    offset_pat = re.compile(r"^number-offset:\s*\[\s*(\d+)\s*\]\s*$")
    checked = 0
    for file in files:
        folder = file.parent.name
        m_folder = re.match(r"^(\d\d)_", folder)
        if not m_folder or file.stem != folder:
            continue
        lines = vc._read_text(file).splitlines()
        if not lines or lines[0].strip() != "---":
            continue
        checked += 1
        for idx, line in enumerate(lines[1:], 2):
            if line.strip() == "---":
                break
            m = offset_pat.match(line.strip())
            if m:
                expected = int(m_folder.group(1)) - 1
                if int(m.group(1)) != expected:
                    issues.append(ValidationIssue(
                        file=vc._relative_file(file),
                        line=idx,
                        code="number_offset_mismatch",
                        message=(f"number-offset [{m.group(1)}] prints chapter {int(m.group(1)) + 1}, "
                                 f"but the folder is chapter {int(m_folder.group(1))}"),
                        context=line.strip(),
                        suggestion=f"number-offset: [{expected}]",
                    ))
                break
    return ValidationRunResult(
        name="number-offset",
        description="Chapter number-offset matches its NN_ folder",
        files_checked=checked,
        issues=issues,
        elapsed_ms=int((time.time() - start) * 1000),
    )


def run_h2_landings(vc: Any, root: Path) -> ValidationRunResult:
    """Require H2 sections to orient readers before H3 subsections.

    This catches the common source-shape problem:

        ## Section
        ### First subsection

    Index markers and blank lines do not count as prose. A line that starts
    with one or more ``\\index{...}`` markers and then continues with text
    does count as prose, matching common chapter style.
    """
    start = time.time()
    files = vc._qmd_files(root)
    issues: List[ValidationIssue] = []

    h2_pat = re.compile(r"^##\s+")
    h3_pat = re.compile(r"^###\s+")
    code_fence = re.compile(r"^```")
    yaml_fence = re.compile(r"^---\s*$")
    div_open_pat = re.compile(r"^(:{3,})\s*\{")
    div_close_pat = re.compile(r"^(:{3,})\s*$")
    index_prefix_pat = re.compile(r"^(?:\\index\{[^}]*\}\s*)+")

    def visible_content(stripped: str) -> str:
        """Return reader-visible content after ignorable leading markers."""
        if not stripped or stripped.startswith("<!--"):
            return ""
        without_index = index_prefix_pat.sub("", stripped).strip()
        return without_index

    for file in files:
        lines = vc._read_text(file).splitlines()
        in_code = False
        in_yaml = False
        div_depth = 0

        for idx, line in enumerate(lines, 1):
            stripped = line.strip()

            if idx == 1 and yaml_fence.match(line):
                in_yaml = True
                continue
            if in_yaml:
                if yaml_fence.match(line):
                    in_yaml = False
                continue

            if code_fence.match(stripped):
                in_code = not in_code
                continue
            if in_code:
                continue

            if div_open_pat.match(stripped):
                div_depth += 1
                continue
            if div_close_pat.match(stripped) and div_depth > 0:
                div_depth -= 1
                continue
            if div_depth > 0:
                continue

            if not h2_pat.match(line) or line.startswith("###"):
                continue

            first_line = None
            first_text = ""
            look = idx
            while look < len(lines):
                candidate = visible_content(lines[look].strip())
                look += 1
                if not candidate:
                    continue
                first_line = look
                first_text = candidate
                break

            if first_line is None or not h3_pat.match(first_text):
                continue

            heading_text = line.lstrip("#").strip()
            if "{" in heading_text:
                heading_text = heading_text[: heading_text.index("{")].strip()
            subsection_text = first_text.lstrip("#").strip()
            if "{" in subsection_text:
                subsection_text = subsection_text[: subsection_text.index("{")].strip()
            issues.append(
                ValidationIssue.from_template(
                    code="h2_missing_landing",
                    file=vc._relative_file(file),
                    line=idx,
                    context=(
                        f"{heading_text[:60]} → {subsection_text[:60]}"
                    ),
                    heading_text=heading_text,
                    subsection_text=subsection_text,
                )
            )

    return ValidationRunResult(
        name="h2-landings",
        description="Detect H2 sections that drop directly into H3 subsections",
        files_checked=len(files),
        issues=issues,
        elapsed_ms=int((time.time() - start) * 1000),
    )


def run_purpose_unnumbered(vc: Any, root: Path) -> ValidationRunResult:
    """Ensure all '## Purpose' headings have {.unnumbered}."""
    start = time.time()
    files = vc._qmd_files(root)
    issues: List[ValidationIssue] = []

    for file in files:
        lines = vc._read_text(file).splitlines()
        for idx, line in enumerate(lines, 1):
            if _PURPOSE_HEADING.match(line) and ".unnumbered" not in line:
                issues.append(
                    ValidationIssue.from_template(
                        code="purpose_not_unnumbered",
                        file=vc._relative_file(file),
                        line=idx,
                        context=line.strip()[:80],
                    )
                )

    return ValidationRunResult(
        name="purpose-unnumbered",
        description="Ensure Purpose sections are unnumbered",
        files_checked=len(files),
        issues=issues,
        elapsed_ms=int((time.time() - start) * 1000),
    )


def run_purpose_stack(vc: Any, root: Path) -> ValidationRunResult:
    """Ensure every chapter has Purpose section, architecture stack SVG, caption, and hook question."""
    start = time.time()
    files = [f for f in vc._qmd_files(root) if re.match(r"^\d{2}_", f.name)]
    issues: List[ValidationIssue] = []

    for file in files:
        lines = vc._read_text(file).splitlines()
        purpose_idx: Optional[int] = None
        purpose_text = ""

        for idx, line in enumerate(lines, 1):
            if _PURPOSE_HEADING.match(line):
                purpose_idx = idx
                purpose_text = line.strip()
                break

        if purpose_idx is None:
            issues.append(
                ValidationIssue.from_template(
                    code="purpose_heading_missing",
                    file=vc._relative_file(file),
                    line=1,
                    context=lines[0][:80] if lines else "",
                )
            )
            continue

        if ".unnumbered" not in purpose_text or ".unlisted" not in purpose_text:
            issues.append(
                ValidationIssue.from_template(
                    code="purpose_heading_classes",
                    file=vc._relative_file(file),
                    line=purpose_idx,
                    context=purpose_text[:80],
                )
            )

        # Scan the Purpose section: from purpose_idx until the next ## heading (or end of section/file)
        has_stack = False
        stack_idx: Optional[int] = None
        has_hook = False

        for j in range(purpose_idx, min(len(lines), purpose_idx + 60)):
            line_str = lines[j].strip()
            if line_str.startswith("## ") and not line_str.startswith("## Purpose"):
                break
            if "margin_stack.svg" in line_str:
                has_stack = True
                stack_idx = j + 1

            if _PURPOSE_STACK_HOOK.match(line_str):
                has_hook = True

        if not has_stack:
            issues.append(
                ValidationIssue.from_template(
                    code="purpose_stack_missing",
                    file=vc._relative_file(file),
                    line=purpose_idx,
                    context=purpose_text[:80],
                )
            )
        else:
            svg_path = file.parent / "images" / "svg" / "margin_stack.svg"
            if not svg_path.is_file():
                issues.append(
                    ValidationIssue.from_template(
                        code="purpose_stack_file_missing",
                        file=vc._relative_file(file),
                        line=stack_idx or purpose_idx,
                        context=lines[(stack_idx or purpose_idx) - 1].strip()[:80],
                    )
                )

        if not has_hook:
            issues.append(
                ValidationIssue.from_template(
                    code="purpose_hook_missing",
                    file=vc._relative_file(file),
                    line=purpose_idx,
                    context=purpose_text[:80],
                )
            )

    return ValidationRunResult(
        name="purpose-stack",
        description="Ensure every chapter has Purpose section with architecture stack SVG and hook question",
        files_checked=len(files),
        issues=issues,
        elapsed_ms=int((time.time() - start) * 1000),
    )


def run_appendix_opening_shape(vc: Any, root: Path) -> ValidationRunResult:
    """structure --scope appendix-opening: appendices open unheaded.

    purpose.md: an appendix opens with exactly one unheaded orientation
    paragraph and then `## How to Use This Appendix`. The chapter-style
    `## Purpose` heading and italic hook question are anti-pattern 8a.
    A taxonomy appendix may follow the paragraph with Learning Objectives,
    so the orientation block ends at the first div or `##` heading.

    Added 2026-08-17 after a sweep reshaped vol1 but left three vol2
    appendices on the old chapter-style opening.
    """
    start = time.time()
    files = [f for f in vc._qmd_files(root) if f.name.startswith("appendix_")]
    issues: List[ValidationIssue] = []
    hook = re.compile(r"^_.*\?_$")

    for file in files:
        lines = vc._read_text(file).splitlines()
        i = 0
        if lines and lines[0].strip() == "---":
            for j in range(1, len(lines)):
                if lines[j].strip() == "---":
                    i = j + 1
                    break
        # The orientation paragraph follows the H1 title.
        for j in range(i, len(lines)):
            if lines[j].strip().startswith("# "):
                i = j + 1
                break

        paragraphs: List[str] = []
        current: List[str] = []
        heading_line = heading_text = None
        for offset, raw in enumerate(lines[i:], start=i + 1):
            s = raw.strip()
            if s.startswith("##") or s.startswith(":::"):
                heading_line, heading_text = offset, s
                break
            if not s:
                if current:
                    paragraphs.append(" ".join(current))
                    current = []
            else:
                current.append(s)
        if current:
            paragraphs.append(" ".join(current))

        def add(line_no, msg, ctx):
            """Append an ``appendix_opening_shape`` error for the current file."""
            issues.append(
                ValidationIssue(
                    file=vc._relative_file(file), line=line_no,
                    code="appendix_opening_shape", message=msg,
                    severity="error", context=ctx[:120],
                )
            )

        if heading_text and heading_text.startswith("## ") and "Purpose" in heading_text:
            add(heading_line,
                "Appendix uses a chapter-style Purpose heading; open with an "
                "unheaded orientation paragraph (purpose.md 8a)",
                heading_text)
        for p in paragraphs:
            if hook.match(p):
                add(heading_line or i,
                    "Appendix opens with an italic hook question; that is "
                    "chapter-only (purpose.md 8a)", p)
        if len(paragraphs) != 1 and not any(hook.match(p) for p in paragraphs):
            add(i, f"Appendix has {len(paragraphs)} opening paragraphs; "
                   f"purpose.md wants exactly one",
                paragraphs[0] if paragraphs else "(none)")

    return ValidationRunResult(
        name="appendix-opening-shape",
        description="Appendices open with one unheaded orientation paragraph",
        files_checked=len(files),
        issues=issues,
        elapsed_ms=int((time.time() - start) * 1000),
    )
