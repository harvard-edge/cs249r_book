"""Reference, citation, and cross-reference validation checks extracted from ``ValidateCommand``.

Covers the ``refs`` check group: python-syntax, inline-python, cross-refs,
citations, scaffold-citations, duplicate-year, duplicate-key, manual-bracket,
principles, inline, self-ref, capitalized, xref-case, callout-ref-noun,
margin-pointers, callout-ref-form, redundant-xref-prefix, unlinked-prose-refs,
and cross-volume-epub-refs.
"""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from binder.cli.core.discovery import VOLUME_DIRS
from binder.cli.core.project_config import default_repo_root, resolve_baseline_path
from binder.cli.core.validation_types import (
    ASSIGN_PATTERN,
    CELL_END_PATTERN,
    CELL_START_PATTERN,
    CITATION_BRACKET_PATTERN,
    CITATION_REF_PATTERN,
    CLASS_DEF_PATTERN,
    EXCLUDED_CITATION_PREFIXES,
    GRID_TABLE_SEP_PATTERN,
    INLINE_REF_PATTERN,
    TUPLE_ASSIGN_PATTERN,
    ValidationIssue,
    ValidationRunResult,
    _inline_python_latex_operator_warnings,
    _inline_python_math_spans,
)


_ATTR_ID_RE = re.compile(r"#([A-Za-z0-9_-]+)")

_SCAFFOLD_CITATION_KIND_RE = re.compile(
    r"^:::+\s*\{[^}]*\.(callout-learning-objectives|callout-takeaways)\b"
)
_SCAFFOLD_DIV_OPEN_RE = re.compile(r"^:::+\s*\{")
_SCAFFOLD_DIV_CLOSE_RE = re.compile(r"^:::+\s*$")
_SCAFFOLD_PURPOSE_RE = re.compile(r"^##\s+Purpose\b")
_SCAFFOLD_H2_RE = re.compile(r"^##\s+")

# Redundant-noun detection fragments for native Quarto cross-references.
_XREF_NOUN = (
    r"(?:sections?|secs?\.|§|"
    r"chapters?|chaps?\.|chs?\.|"
    r"appendi(?:x|ces)|apps?\.|"
    r"tables?|tbls?\.|tabs?\.|"
    r"figures?|figs?\.?|"
    r"equations?|eqns?\.|eqs?\.|"
    r"listings?|lsts?\.|"
    r"algorithms?|algos?\.?|algs?\.)"
)
_XREF_NOUN_EMPH = r"(?:\*\*|\*|_)?"
_XREF_GAP = r"(?:[ \t~\u00A0\u202F]|&nbsp;)+"
_NATIVE_XREF_PREFIX = r"(?:fig|tbl|sec|eq|lst|algo?)[-_]"
_XREF_AT = (
    r"(?:@([A-Za-z0-9_-]+)"
    r"|\[(?!-)@(" + _NATIVE_XREF_PREFIX + r"[A-Za-z0-9_-]+)\])"
)


def run_python_syntax(vc: Any, root: Path) -> ValidationRunResult:
    """Compile every ```{python} code block to catch syntax errors."""
    start = time.time()
    files = vc._qmd_files(root)
    issues: List[ValidationIssue] = []

    block_start_re = re.compile(r"^```\{python\}")
    block_end_re = re.compile(r"^```\s*$")

    for file in files:
        content = vc._read_text(file)
        lines = content.split("\n")
        rel = vc._relative_file(file)

        in_block = False
        block_lines: List[str] = []
        block_start_line = 0

        for i, line in enumerate(lines, start=1):
            if block_start_re.match(line):
                in_block = True
                block_lines = []
                block_start_line = i
                continue
            if in_block and block_end_re.match(line):
                in_block = False
                # 2026-09-20: Keep #| directives as Python comments so
                # SyntaxError line numbers match the QMD source. This gate
                # caught six malformed Volume IV cells during reader review.
                source = "\n".join(block_lines)
                if not source.strip():
                    continue
                try:
                    compile(source, f"{rel}:{block_start_line}", "exec")
                except SyntaxError as exc:
                    err_line = block_start_line + (exc.lineno or 1)
                    issues.append(ValidationIssue(
                        file=rel,
                        line=err_line,
                        code="python_syntax",
                        message=f"Python syntax error: {exc.msg}",
                        severity="error",
                        context=(exc.text or "").strip()[:120],
                        suggestion="Fix the cell so it compiles; ./binder/binder check code --scope exec "
                                   "--path <file> also runs it.",
                    ))
                continue
            if in_block:
                block_lines.append(line)

    return ValidationRunResult(
        name="python-syntax",
        description="Validate Python code block syntax (compile check)",
        files_checked=len(files),
        issues=issues,
        elapsed_ms=int((time.time() - start) * 1000),
    )


def run_inline_python(vc: Any, root: Path) -> ValidationRunResult:
    """refs --scope inline-python: flag inline Python syntax and placement hazards.

    Outside code fences, reports missing or dollar-sign backticks, inline Python in display or
    inline math, in grid tables, or unwrapped by backticks, plus warnings for non-canonical
    values next to LaTeX operators and inline Python in headings.
    """
    start = time.time()
    files = vc._qmd_files(root)
    issues: List[ValidationIssue] = []

    regex_checks = [
        ("missing_backtick", re.compile(r"(?<!`)(\{python\}\s+\w+`)"), "Missing opening backtick before {python}", "error"),
        ("dollar_as_backtick", re.compile(r"\$\{python\}\s+\w+`"), "Dollar sign used instead of backtick before {python}", "error"),
        ("display_math", re.compile(r"\$\$[^$]*`?\{python\}"), "Inline Python inside $$...$$ display math", "error"),
    ]

    for file in files:
        lines = vc._read_text(file).splitlines()
        in_code_block = False
        in_grid = False

        for idx, line in enumerate(lines, 1):
            stripped = line.strip()
            if stripped.startswith("```"):
                in_code_block = not in_code_block
                continue
            if in_code_block:
                continue

            for code, pattern, message, severity in regex_checks:
                for match in pattern.finditer(line):
                    issues.append(ValidationIssue(
                        file=vc._relative_file(file),
                        line=idx,
                        code=code,
                        message=message,
                        severity=severity,
                        context=match.group(0)[:160],
                    ))

            for ref in _inline_python_latex_operator_warnings(line):
                issues.append(ValidationIssue(
                    file=vc._relative_file(file),
                    line=idx,
                    code="latex_adjacent_raw",
                    message="Non-canonical inline Python adjacent to LaTeX operator",
                    severity="warning",
                    context=ref[:160],
                ))

            for math_span in _inline_python_math_spans(line):
                issues.append(ValidationIssue(
                    file=vc._relative_file(file),
                    line=idx,
                    code="python_in_math",
                    message="Inline Python inside $...$ math can render incorrectly",
                    severity="error",
                    context=math_span[:160],
                ))

            if GRID_TABLE_SEP_PATTERN.match(stripped):
                in_grid = True
            elif in_grid and not stripped.startswith("|") and stripped:
                in_grid = False

            if in_grid and "`{python}" in line:
                issues.append(ValidationIssue(
                    file=vc._relative_file(file),
                    line=idx,
                    code="grid_table_python",
                    message="Inline Python in grid table; convert to pipe table",
                    severity="error",
                    context=line.strip()[:160],
                ))

            # Unwrapped {python} — missing backticks entirely
            # Match {python} NOT preceded by ` and NOT at start of #| label line
            if "{python}" in line and not stripped.startswith("#|"):
                for um in re.finditer(r"(?<!`)\{python\}\s+\w+", line):
                    # Make sure it's not inside a backtick span
                    before = line[:um.start()]
                    if before.count("`") % 2 == 0:  # even backticks = not inside span
                        issues.append(ValidationIssue(
                            file=vc._relative_file(file),
                            line=idx,
                            code="unwrapped_python",
                            message="Inline Python missing backtick wrapping — will render as literal text",
                            severity="error",
                            context=um.group(0)[:120],
                        ))

            # Inline Python in headings — fragile for TOC/bookmarks/PDF
            if stripped.startswith("#") and not stripped.startswith("#|") and "`{python}" in line:
                issues.append(ValidationIssue(
                    file=vc._relative_file(file),
                    line=idx,
                    code="python_in_heading",
                    message="Inline Python in heading — fragile for TOC, bookmarks, and PDF",
                    severity="warning",
                    context=stripped[:120],
                ))

    return ValidationRunResult(
        name="inline-python",
        description="Validate inline Python syntax and placement",
        files_checked=len(files),
        issues=issues,
        elapsed_ms=int((time.time() - start) * 1000),
    )


def run_refs(
    vc: Any, root: Path, citations_in_code: bool, citations_in_raw: bool
) -> ValidationRunResult:
    """refs --scope cross-refs: flag citations that Pandoc will not process.

    With ``citations_in_code``, reports bracket citations inside ``.tikz``, ``.latex``, or
    ``.tex`` fenced blocks; with ``citations_in_raw``, inside raw HTML, LaTeX, or TeX blocks.
    """
    start = time.time()
    files = vc._qmd_files(root)
    issues: List[ValidationIssue] = []

    fenced_code_pattern = re.compile(r"```\{([^}]+)\}(.*?)```", re.DOTALL)
    raw_block_pattern = re.compile(r"```\{=(html|latex|tex)\}(.*?)```", re.DOTALL | re.IGNORECASE)
    problematic_classes = {"tikz", "latex", "tex"}

    for file in files:
        content = vc._read_text(file)
        if citations_in_code:
            for match in fenced_code_pattern.finditer(content):
                attrs = match.group(1)
                code_content = match.group(2)
                class_match = re.search(r"\.([A-Za-z][A-Za-z0-9_-]*)", attrs)
                cls = class_match.group(1).lower() if class_match else "unknown"
                if cls not in problematic_classes:
                    continue
                for cite_match in CITATION_BRACKET_PATTERN.finditer(code_content):
                    offset = match.start() + len(f"```{{{attrs}}}") + cite_match.start()
                    line_no = content[:offset].count("\n") + 1
                    line = content.splitlines()[line_no - 1] if line_no - 1 < len(content.splitlines()) else ""
                    issues.append(ValidationIssue(
                        file=vc._relative_file(file),
                        line=line_no,
                        code="citation_in_code",
                        message=f"Citation in .{cls} code block will not be processed",
                        severity="error",
                        context=line.strip()[:160],
                    ))

        if citations_in_raw:
            for match in raw_block_pattern.finditer(content):
                raw_type = match.group(1).lower()
                block = match.group(2)
                for cite_match in CITATION_BRACKET_PATTERN.finditer(block):
                    offset = match.start() + cite_match.start()
                    line_no = content[:offset].count("\n") + 1
                    line = content.splitlines()[line_no - 1] if line_no - 1 < len(content.splitlines()) else ""
                    issues.append(ValidationIssue(
                        file=vc._relative_file(file),
                        line=line_no,
                        code="citation_in_raw",
                        message=f"Citation in raw {raw_type} block will not be processed",
                        severity="error",
                        context=line.strip()[:160],
                    ))

    return ValidationRunResult(
        name="refs",
        description="Validate citation/reference placement in raw/code blocks",
        files_checked=len(files),
        issues=issues,
        elapsed_ms=int((time.time() - start) * 1000),
    )


def run_principle_refs(vc: Any, root: Path) -> ValidationRunResult:
    """Validate semantic principle IDs and references.

    This is a markup/semantic invariant, not a style-capitalization pass:
    it does not decide whether a principle name should be lowercase in
    prose. It only enforces the reference mechanics in book-prose §4.
    """
    start = time.time()
    files = vc._qmd_files(root)
    issues: List[ValidationIssue] = []
    manual_principle_re = re.compile(r"\b[Pp]rinciple\s+\d+(?:\.\d+)?\b")
    bad_principle_ref_re = re.compile(r"\b[Pp]rinciple\s+\\ref\{(?!pri-)([^}]+)\}")
    cite_principle_re = re.compile(r"@pri-[A-Za-z0-9_-]+")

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
            if opener:
                attrs = opener.group(1)
                classes = set(vc._ATTR_CLASS_RE.findall(attrs))
                if "callout-principle" in classes:
                    ids = _ATTR_ID_RE.findall(attrs)
                    if not any(label.startswith("pri-") for label in ids):
                        issues.append(
                            ValidationIssue(
                                file=vc._relative_file(file),
                                line=idx,
                                code="principle_missing_pri_id",
                                message="Principle callout must use a semantic #pri-* ID",
                                severity="error",
                                context=stripped[:160],
                            )
                        )
                    if any(label.startswith("nte-") for label in ids):
                        issues.append(
                            ValidationIssue(
                                file=vc._relative_file(file),
                                line=idx,
                                code="principle_uses_note_id",
                                message="Principle callout uses #nte-*; use #pri-* for principles",
                                severity="error",
                                context=stripped[:160],
                            )
                        )

            manual_match = manual_principle_re.search(line)
            if manual_match:
                issues.append(
                    ValidationIssue(
                        file=vc._relative_file(file),
                        line=idx,
                        code="manual_principle_number",
                        message="Avoid manual principle numbering; use Principle \\ref{pri-*}",
                        severity="error",
                        context=line.strip()[:160],
                    )
                )

            bad_ref_match = bad_principle_ref_re.search(line)
            if bad_ref_match:
                issues.append(
                    ValidationIssue(
                        file=vc._relative_file(file),
                        line=idx,
                        code="principle_ref_non_pri",
                        message="Principle references must point to \\ref{pri-*}",
                        severity="error",
                        context=line.strip()[:160],
                    )
                )

            cite_match = cite_principle_re.search(line)
            if cite_match:
                issues.append(
                    ValidationIssue(
                        file=vc._relative_file(file),
                        line=idx,
                        code="principle_citation_syntax",
                        message="Use Principle \\ref{pri-*}, not @pri-* citation syntax",
                        severity="error",
                        context=line.strip()[:160],
                    )
                )

    return ValidationRunResult(
        name="principles",
        description="Principle callout IDs and reference mechanics",
        files_checked=len(files),
        issues=issues,
        elapsed_ms=int((time.time() - start) * 1000),
    )


def bibliography_for_qmd(vc: Any, file: Path) -> Optional[Path]:
    """Resolve the bibliography a .qmd renders against, or None for non-book files.

    Every volume renders against the shared ``books/references.bib``
    (unified 2026-09-30). A volume-specific ``references-volN.bib`` still
    wins when one exists. The returned path may not exist; the caller
    reports that rather than skipping the file.
    """
    try:
        rel = file.relative_to(vc.config_manager.book_dir)
    except ValueError:
        return None
    parts = set(rel.parts)
    contents = vc.config_manager.book_dir
    for vol in ("vol1", "vol2", "vol3", "vol4"):
        if vol in parts:
            dedicated = contents / f"references-{vol}.bib"
            if dedicated.exists():
                return dedicated
            break
    if not ({"vol1", "vol2", "vol3", "vol4", "frontmatter", "backmatter"} & parts):
        return None
    return contents / "references.bib"


def run_citations(vc: Any, root: Path) -> ValidationRunResult:
    """refs --scope citations: flag citation keys missing from the file's bibliography.

    Files without a resolvable bibliography are skipped. Front matter, style blocks, code, and
    math are stripped before collecting ``@key`` references, and cross-reference prefixes and
    numeric tokens are ignored. Each missing key is reported once, at its first occurrence.
    """
    start = time.time()
    files = vc._qmd_files(root)
    issues: List[ValidationIssue] = []

    bib_key_pattern = re.compile(r"@\w+\{([^,\s]+)")
    corpus_cache = getattr(vc, "_corpus_cache", None)
    bib_keys_by_file: Dict[Path, Optional[Set[str]]] = {}

    for file in files:
        bib_file = bibliography_for_qmd(vc, file)
        if bib_file is None:
            continue
        if bib_file not in bib_keys_by_file:
            resolved_bib = bib_file.resolve() if bib_file.exists() else bib_file
            if corpus_cache is not None and resolved_bib in corpus_cache.bib_keys_by_path:
                bib_keys_by_file[bib_file] = corpus_cache.bib_keys_by_path[resolved_bib]
            elif bib_file.is_file():
                parsed_keys = set(bib_key_pattern.findall(vc._read_text(bib_file)))
                bib_keys_by_file[bib_file] = parsed_keys
                if corpus_cache is not None:
                    corpus_cache.bib_keys_by_path[resolved_bib] = parsed_keys
            else:
                bib_keys_by_file[bib_file] = None
                issues.append(ValidationIssue(
                    file=vc._relative_file(bib_file),
                    line=0,
                    code="bibliography_missing",
                    message=f"Bibliography {bib_file.name} does not exist (or is a broken link); "
                            f"citations in files that render against it were not checked.",
                    severity="error",
                    suggestion="Restore the file or its symlink target (books/references.bib -> ../bibs/references.bib).",
                ))
        bib_keys = bib_keys_by_file[bib_file]
        if bib_keys is None:
            continue

        content = vc._read_text(file)
        # Strip YAML frontmatter (--- ... --- at file top) to avoid email false positives
        qmd_content_no_code = re.sub(r"^---\n.*?\n---\n", "", content, flags=re.DOTALL)
        # Strip HTML style/script blocks to avoid CSS @media false positives
        qmd_content_no_code = re.sub(r"<style\b[^>]*>.*?</style>", "", qmd_content_no_code, flags=re.DOTALL)
        qmd_content_no_code = re.sub(r"```.*?```", "", qmd_content_no_code, flags=re.DOTALL)
        qmd_content_no_code = re.sub(r"`[^`]+`", "", qmd_content_no_code)
        # Strip math. Pandoc's `@` citation syntax has no meaning inside
        # math mode, but "Pass@k", "Pass@100" and "pass@1" are ordinary
        # notation there, and each was reported as a missing citation key.
        qmd_content_no_code = re.sub(r"\$\$.*?\$\$", "", qmd_content_no_code, flags=re.DOTALL)
        qmd_content_no_code = re.sub(r"(?<!\\)\$[^$\n]+\$", "", qmd_content_no_code)
        refs = set(CITATION_REF_PATTERN.findall(qmd_content_no_code))
        refs = {r.rstrip(".,;:") for r in refs if not r.startswith(EXCLUDED_CITATION_PREFIXES)}
        refs = {r for r in refs if not re.match(r"^\d+\.\d+", r)}
        missing = sorted(refs - bib_keys)
        for key in missing:
            # Exact-key match, so @smith2020 does not land on @smith2020a.
            hit = re.search(r"@" + re.escape(key) + r"(?![\w:+-])", content)
            line_no = content.count("\n", 0, hit.start()) + 1 if hit else 1
            issues.append(ValidationIssue(
                file=vc._relative_file(file),
                line=line_no,
                code="missing_citation",
                message=f"Citation key @{key} is not in {bib_file.name}",
                severity="error",
                context=f"@{key}",
                suggestion=f"Fix the key's spelling, or add the entry to "
                           f"{vc._relative_file(bib_file.resolve())} with "
                           f"./binder/binder bib add --doi <doi> (or --arxiv/--url/--isbn).",
            ))

    return ValidationRunResult(
        name="citations",
        description="Validate citation keys against bibliography files",
        files_checked=len(files),
        issues=issues,
        elapsed_ms=int((time.time() - start) * 1000),
    )


def load_scaffold_citation_baseline(
    baseline_path: Optional[Path] = None,
) -> Set[Tuple[str, str, str]]:
    """Load grandfathered ``(file, kind, key)`` scaffold citations.

    Returns an empty set when the baseline file is missing or is not valid JSON.
    """
    path = (
        baseline_path
        if baseline_path is not None
        else resolve_baseline_path(default_repo_root(), "scaffold_citation_baseline.json")
    )
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return set()
    return {
        (entry.get("file", ""), entry.get("kind", ""), entry.get("key", ""))
        for entry in data.get("allowed", [])
    }


def scaffold_citation_kind(raw_kind: str) -> str:
    """Map a callout class to its baseline kind name, or return it unchanged."""
    if raw_kind == "callout-learning-objectives":
        return "learning-objectives"
    if raw_kind == "callout-takeaways":
        return "takeaways"
    return raw_kind


def is_bibliography_citation_key(key: str) -> bool:
    """True when a citation token names a bibliography entry.

    Trailing punctuation is ignored; cross-reference prefixes and numeric tokens are rejected.
    """
    key = key.rstrip(".,;:)")
    return (
        bool(key)
        and not key.startswith(EXCLUDED_CITATION_PREFIXES)
        and not key.lower().startswith(EXCLUDED_CITATION_PREFIXES)
        and not re.match(r"^\d+\.\d+", key)
    )


def run_scaffold_citations(
    vc: Any,
    root: Path,
    *,
    baseline_path: Optional[Path] = None,
) -> ValidationRunResult:
    """Block new bibliography citations in pedagogical scaffolding.

    Purpose sections, learning objectives, and takeaways frame the chapter;
    they should not carry provenance. Put source support in the body prose,
    technical callout where the claim is taught, figure/table caption, or
    appendix prose instead.
    """
    start = time.time()
    files = vc._qmd_files(root)
    effective_baseline = (
        baseline_path
        if baseline_path is not None
        else getattr(vc, "SCAFFOLD_CITATION_BASELINE_PATH", None)
    )
    baseline = load_scaffold_citation_baseline(effective_baseline)
    issues: List[ValidationIssue] = []

    for file in files:
        rel = vc._relative_file(file)
        lines = vc._read_text(file).splitlines()
        in_fence = False
        in_purpose = False
        callout_kind: Optional[str] = None
        callout_depth = 0

        for line_no, line in enumerate(lines, start=1):
            if vc._BIB_FENCE_RE.match(line):
                in_fence = not in_fence
                continue
            if in_fence:
                continue

            if _SCAFFOLD_PURPOSE_RE.match(line):
                in_purpose = True
            elif in_purpose and _SCAFFOLD_H2_RE.match(line):
                in_purpose = False

            if callout_kind:
                if _SCAFFOLD_DIV_OPEN_RE.match(line):
                    callout_depth += 1
                elif _SCAFFOLD_DIV_CLOSE_RE.match(line):
                    callout_depth -= 1
                    if callout_depth <= 0:
                        callout_kind = None
                    continue
            else:
                match = _SCAFFOLD_CITATION_KIND_RE.match(line)
                if match:
                    callout_kind = scaffold_citation_kind(match.group(1))
                    callout_depth = 1

            kind = "purpose" if in_purpose else callout_kind
            if not kind:
                continue

            for key in CITATION_REF_PATTERN.findall(line):
                key = key.rstrip(".,;:)")
                if not is_bibliography_citation_key(key):
                    continue
                if (rel, kind, key) in baseline:
                    continue
                issues.append(ValidationIssue(
                    file=rel,
                    line=line_no,
                    code="citation_in_scaffold",
                    message=(
                        f"Bibliography citation @{key} appears in {kind}. "
                        "Purpose, learning objectives, and takeaways should not carry citations."
                    ),
                    severity="error",
                    context=line.strip()[:220],
                    suggestion=(
                        f"Move @{key} to the body prose, a technical callout/caption, "
                        "or appendix passage where the sourced claim is actually taught; "
                        f"leave the {kind} text citation-free."
                    ),
                ))

    return ValidationRunResult(
        name="scaffold-citations",
        description="No bibliography citations in Purpose, learning objectives, or takeaways",
        files_checked=len(files),
        issues=issues,
        elapsed_ms=int((time.time() - start) * 1000),
    )


def run_duplicate_citation_year(vc: Any, root: Path) -> ValidationRunResult:
    """Flag `[@citekey] (YEAR)` patterns — the citation already renders the year."""
    start = time.time()
    files = vc._qmd_files(root)
    issues: List[ValidationIssue] = []
    # `[-?@...]` followed by optional whitespace and a bare `(YEAR)`.
    # Year range 1800–2099 keeps things loose without false-matching
    # measurements like `(1964 ms)` or `(100 µs)`.
    dup_year = re.compile(r"\[-?@[^\]]+\]\s*\((1[89]\d{2}|20\d{2})\)")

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
            # Strip inline code spans so `[@foo] (1964)` inside backticks
            # — documentation of the anti-pattern itself — does not fire.
            scrubbed = re.sub(r"`[^`]+`", "", line)
            for m in dup_year.finditer(scrubbed):
                context = scrubbed[max(0, m.start() - 10) : min(len(scrubbed), m.end() + 10)].strip()
                issues.append(
                    ValidationIssue(
                        file=vc._relative_file(file),
                        line=idx,
                        code="duplicate_citation_year",
                        message=(
                            "Redundant (YEAR) after citation — Pandoc already renders "
                            "the year inside the citation. Move citation to sentence end "
                            "or reword to avoid two parenthetical years."
                        ),
                        severity="error",
                        context=context,
                    )
                )

    return ValidationRunResult(
        name="duplicate-citation-year",
        description='Flag "[@citekey] (YEAR)" — citation already carries the year',
        files_checked=len(files),
        issues=issues,
        elapsed_ms=int((time.time() - start) * 1000),
    )


def run_duplicate_citation_key(vc: Any, root: Path) -> ValidationRunResult:
    """Flag same-key duplicates in cite groups: `[@k; @k]` or `[@k] [@k]`."""
    start = time.time()
    files = vc._qmd_files(root)
    issues: List[ValidationIssue] = []
    same_bracket_dup = re.compile(
        r"\[@(?P<k>[A-Za-z][\w:.-]*)"
        r"(?:\s*;\s*@[\w:.-]+){0,8}"
        r"\s*;\s*@(?P=k)\b"
    )
    stacked_same_dup = re.compile(
        r"\[@(?P<k>[A-Za-z][\w:.-]*)\][\s,;.]*\[@(?P=k)\b"
    )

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
            # Strip inline code spans so anti-pattern documentation
            # in backticks does not fire on the example string.
            scrubbed = re.sub(r"`[^`]+`", "", line)
            for m in same_bracket_dup.finditer(scrubbed):
                context = scrubbed[max(0, m.start() - 10) : min(len(scrubbed), m.end() + 10)].strip()
                issues.append(
                    ValidationIssue(
                        file=vc._relative_file(file),
                        line=idx,
                        code="duplicate_citation_key_in_bracket",
                        message=(
                            f"Same key @{m.group('k')} appears twice inside one cite group. "
                            "Citeproc renders each occurrence as a separate (Author Year), "
                            "duplicating the rendered citation. Drop the redundant copy."
                        ),
                        severity="error",
                        context=context,
                    )
                )
            for m in stacked_same_dup.finditer(scrubbed):
                context = scrubbed[max(0, m.start() - 10) : min(len(scrubbed), m.end() + 10)].strip()
                issues.append(
                    ValidationIssue(
                        file=vc._relative_file(file),
                        line=idx,
                        code="duplicate_citation_key_stacked",
                        message=(
                            f"Same key @{m.group('k')} appears in two adjacent cite brackets. "
                            "Citeproc renders each as '(Author Year)', producing a visible "
                            "(Author Year) (Author Year) duplicate. Remove one bracket, or "
                            "separate the two facts with prose so each cite anchors a distinct claim."
                        ),
                        severity="error",
                        context=context,
                    )
                )

    return ValidationRunResult(
        name="duplicate-citation-key",
        description='Flag "[@k; @k]" or "[@k] [@k]" — same-key citeproc dup',
        files_checked=len(files),
        issues=issues,
        elapsed_ms=int((time.time() - start) * 1000),
    )


def run_manual_bracket_citation(vc: Any, root: Path) -> ValidationRunResult:
    """Flag hand-typed author/year attributions in prose.

    Two failure modes are caught here, both rooted in the same anti-pattern:
    an author + year written by hand instead of letting citeproc render the
    name from a `@key` / `[@key]` citation.
    """
    start = time.time()
    files = vc._qmd_files(root)
    issues: List[ValidationIssue] = []
    et_al_bracket = re.compile(
        r"et al\.[^.\n\[(]{0,80}\([^)\n]{0,500}\)\s*,?\s*\[@",
        re.IGNORECASE,
    )
    two_surname_amp_bracket = re.compile(
        r"\b[A-Z][a-z][a-zA-Z'-]*\s+&\s+[A-Z][a-z][a-zA-Z'-]*\s*"
        r"\([^)\n]{0,500}\)\s*,?\s*\[@"
    )
    two_surname_and_bracket = re.compile(
        r"\b[A-Z][a-z][a-zA-Z'-]+\s+and\s+[A-Z][a-z][a-zA-Z'-]+\s*,?\s*\[@"
    )
    single_paren_author_year_bracket = re.compile(
        r"\(\s*[A-Z][a-z][a-zA-Z'-]+,\s*(?:19|20)\d{2}\s*\)\s*,?\s*\[@"
    )
    bold_head_year_bracket = re.compile(
        r"\*\*[^*\n]*\([^)\n]*\b(?:19|20)\d{2}\b[^)\n]*\)\*\*\s*\[@"
    )
    footnote_head_then_bracket = re.compile(
        r"^\[\^fn-[a-z0-9-]+\]:\s*\*\*[^*\n]+\*\*\s*\[@",
        re.M,
    )
    period_before_bracket = re.compile(r"\S\.\[@[A-Za-z]")
    no_space_before_bracket = re.compile(r"[a-zA-Z]\[@(?![Ss]ec-|[Ff]ig-|[Tt]bl-|[Ee]q-|[Ll]st-|exr-|exm-|thm-|cor-|cnj-|def-|prp-|rem-|prf-|alg-)[A-Za-z]")
    comma_multicite = re.compile(r"\[@[A-Za-z][\w:.-]+,\s*@[A-Za-z]")
    et_al_bare = re.compile(
        r"et al\.[^.\n\[(]{0,100}"
        r"\(\s*[^)\n]{0,60}\b(?:19|20)\d{2}\b[^)\n]{0,60}\)",
        re.IGNORECASE,
    )
    et_al_loose = re.compile(r"\bet\s+al\.", re.IGNORECASE)
    two_surname_and_paren = re.compile(
        r"\b[A-Z][a-z][a-zA-Z'-]+\s+and\s+[A-Z][a-z][a-zA-Z'-]+\s*"
        r"\(\s*[^)\n]{0,80}\b(?:19|20)\d{2}\b[^)\n]{0,80}\)"
    )
    three_surname_paren = re.compile(
        r"\b[A-Z][a-z][a-zA-Z'-]+,\s+[A-Z][a-z][a-zA-Z'-]+,?\s+and\s+"
        r"[A-Z][a-z][a-zA-Z'-]+\s*"
        r"\(\s*[^)\n]{0,80}\b(?:19|20)\d{2}\b[^)\n]{0,80}\)"
    )
    paren_two_authors = re.compile(
        r"\(\s*[A-Z][a-z][a-zA-Z'-]+\s+and\s+[A-Z][a-z][a-zA-Z'-]+,\s*"
        r"(?:19|20)\d{2}\s*\)"
    )
    bracket_cite = re.compile(r"\[@[A-Za-z]")
    narrative_cite = re.compile(
        r"@(?![Ss]ec-|[Ff]ig-|[Tt]bl-|[Ee]q-|[Ll]st-|exr-|exm-|thm-|cor-|cnj-|"
        r"def-|prp-|rem-|prf-|alg-)[A-Za-z][\w:-]*"
    )

    def issue_et_al(f: Path, line_num: int, context: str) -> ValidationIssue:
        return ValidationIssue(
            file=vc._relative_file(f),
            line=line_num,
            code="manual_bracket_citation",
            message=(
                "Hand-written *et al.* (…) before a bracket cite—use only [@key] "
                "(or @key in narrative prose), not both. Citeproc already expands "
                "the key; drop the parenthetical name/venue you typed before [."
            ),
            severity="error",
            context=context,
        )

    def issue_ampersand(f: Path, line_num: int, context: str) -> ValidationIssue:
        return ValidationIssue(
            file=vc._relative_file(f),
            line=line_num,
            code="manual_bracket_citation",
            message=(
                "Hand-typed *Author & Author* (…) before a bracket cite—use only "
                "[@key] (or @key in narrative), not both. Citeproc already prints "
                "names from the key; drop the duplicate author line."
            ),
            severity="error",
            context=context,
        )

    def issue_bare_attribution(f: Path, line_num: int, context: str) -> ValidationIssue:
        return ValidationIssue(
            file=vc._relative_file(f),
            line=line_num,
            code="bare_manual_attribution",
            message=(
                "Hand-typed *Author et al. (YEAR)* with no bibliography citation "
                "on this line. Use narrative @key (renders as 'Author et al. "
                "(YEAR)') so the work appears in references.bib, or restructure "
                "to drop the attribution when no bib entry exists."
            ),
            severity="error",
            context=context,
        )

    def issue_etal_no_cite(f: Path, line_num: int, context: str) -> ValidationIssue:
        return ValidationIssue(
            file=vc._relative_file(f),
            line=line_num,
            code="bare_etal_no_cite",
            message=(
                "Used *Author et al.* in prose with no citation on the line. "
                "Either add narrative @key (renders as 'Author et al. (YEAR)') "
                "or [@key] as a fact anchor, or rewrite to drop the named "
                "attribution when no bib entry exists."
            ),
            severity="error",
            context=context,
        )

    def issue_two_authors_no_cite(f: Path, line_num: int, context: str) -> ValidationIssue:
        return ValidationIssue(
            file=vc._relative_file(f),
            line=line_num,
            code="bare_two_author_attribution",
            message=(
                "Hand-typed *Surname and Surname (YEAR)* with no bibliography "
                "citation on this line. Use narrative @key (renders as "
                "'Surname and Surname (YEAR)') or [@key] as a fact anchor, "
                "not the manual paren-year form."
            ),
            severity="error",
            context=context,
        )

    def issue_three_authors_no_cite(f: Path, line_num: int, context: str) -> ValidationIssue:
        return ValidationIssue(
            file=vc._relative_file(f),
            line=line_num,
            code="bare_three_author_attribution",
            message=(
                "Hand-typed *Surname, Surname, and Surname (YEAR)* with no "
                "bibliography citation on this line. Replace with narrative "
                "@key (citeproc renders the names from the bib entry) or "
                "[@key] as a fact anchor."
            ),
            severity="error",
            context=context,
        )

    def issue_paren_authors_no_cite(f: Path, line_num: int, context: str) -> ValidationIssue:
        return ValidationIssue(
            file=vc._relative_file(f),
            line=line_num,
            code="bare_paren_author_attribution",
            message=(
                "Hand-typed *(Surname and Surname, YEAR)* parenthetical "
                "with no bibliography citation on this line. Replace with "
                "[@key] — citeproc renders it the same way and links to "
                "the bib entry."
            ),
            severity="error",
            context=context,
        )

    def issue_two_surname_and_bracket(f: Path, line_num: int, context: str) -> ValidationIssue:
        return ValidationIssue(
            file=vc._relative_file(f),
            line=line_num,
            code="manual_bracket_citation",
            message=(
                "Hand-typed *Surname and Surname* before a bracket cite — "
                "citeproc already prints both authors from [@key]. Use "
                "narrative @key (renders as 'Surname and Surname (YEAR)') "
                "or [@key] alone, not both."
            ),
            severity="error",
            context=context,
        )

    def issue_single_paren_year_bracket(f: Path, line_num: int, context: str) -> ValidationIssue:
        return ValidationIssue(
            file=vc._relative_file(f),
            line=line_num,
            code="manual_bracket_citation",
            message=(
                "Hand-typed *(Surname, YEAR)* before a bracket cite — "
                "citeproc renders [@key] as '(Author YEAR)' immediately "
                "after, duplicating the prose. Use [@key] alone."
            ),
            severity="error",
            context=context,
        )

    def issue_bold_head_bracket(f: Path, line_num: int, context: str) -> ValidationIssue:
        return ValidationIssue(
            file=vc._relative_file(f),
            line=line_num,
            code="manual_bracket_citation",
            message=(
                "Footnote bold head **Term (Author, YEAR)** is followed by "
                "a bracket cite [@key]; citeproc renders '(Author YEAR)' "
                "right after, duplicating the head's parenthetical. Per "
                "book convention (Dartmouth Conference, AlexNet, HIPAA, "
                "EU AI Act, etc.), the bold head IS the attribution — drop "
                "the cite, or place it later in the body attached to a "
                "specific factual claim."
            ),
            severity="error",
            context=context,
        )

    def issue_footnote_head_then_bracket(f: Path, line_num: int, context: str) -> ValidationIssue:
        return ValidationIssue(
            file=vc._relative_file(f),
            line=line_num,
            code="manual_bracket_citation",
            message=(
                "Footnote bold head **Term** followed immediately by "
                "[@cite] — citeproc inserts '(Author YEAR)' right after "
                "the term name, making the cite read as part of the term "
                "rather than attribution for the body. Place the cite "
                "inside the body sentence at a specific factual claim "
                "(e.g., '...without centralizing the raw information "
                "[@key].')."
            ),
            severity="error",
            context=context,
        )

    def issue_narrative_year_dup(f: Path, line_num: int, context: str) -> ValidationIssue:
        return ValidationIssue(
            file=vc._relative_file(f),
            line=line_num,
            code="narrative_citation_year",
            message=(
                "Narrative citation already renders the cited work's year. "
                "Do not repeat the same year later in the clause; move it "
                "or remove it unless it is a genuinely separate timeline fact."
            ),
            severity="error",
            context=context,
        )

    def issue_period_before_bracket(f: Path, line_num: int, context: str) -> ValidationIssue:
        return ValidationIssue(
            file=vc._relative_file(f),
            line=line_num,
            code="cite_placement",
            message=(
                "Period BEFORE the citation. Convention is "
                "\"text [@cite].\" not \"text.[@cite]\" — the citation "
                "is part of the sentence and goes before terminal "
                "punctuation."
            ),
            severity="error",
            context=context,
        )

    def issue_no_space_before_bracket(f: Path, line_num: int, context: str) -> ValidationIssue:
        return ValidationIssue(
            file=vc._relative_file(f),
            line=line_num,
            code="cite_placement",
            message=(
                "Citation glued to the preceding word. Always insert a "
                "space: \"word [@cite]\" not \"word[@cite]\"."
            ),
            severity="error",
            context=context,
        )

    def issue_comma_multicite(f: Path, line_num: int, context: str) -> ValidationIssue:
        return ValidationIssue(
            file=vc._relative_file(f),
            line=line_num,
            code="cite_placement",
            message=(
                "Comma-separated multi-cite [@a, @b]. Pandoc's citation "
                "syntax requires semicolons: [@a; @b]."
            ),
            severity="error",
            context=context,
        )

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
            scrubbed = re.sub(r"`[^`]+`", "", line)
            for m in et_al_bracket.finditer(scrubbed):
                context = scrubbed[
                    max(0, m.start() - 5) : min(len(scrubbed), m.end() + 24)
                ].strip()
                issues.append(issue_et_al(file, idx, context))
            for m in two_surname_amp_bracket.finditer(scrubbed):
                context = scrubbed[
                    max(0, m.start() - 5) : min(len(scrubbed), m.end() + 24)
                ].strip()
                issues.append(issue_ampersand(file, idx, context))
            for m in two_surname_and_bracket.finditer(scrubbed):
                context = scrubbed[
                    max(0, m.start() - 5) : min(len(scrubbed), m.end() + 24)
                ].strip()
                issues.append(issue_two_surname_and_bracket(file, idx, context))
            for m in single_paren_author_year_bracket.finditer(scrubbed):
                context = scrubbed[
                    max(0, m.start() - 5) : min(len(scrubbed), m.end() + 24)
                ].strip()
                issues.append(issue_single_paren_year_bracket(file, idx, context))
            for m in bold_head_year_bracket.finditer(scrubbed):
                context = scrubbed[
                    max(0, m.start() - 5) : min(len(scrubbed), m.end() + 24)
                ].strip()
                issues.append(issue_bold_head_bracket(file, idx, context))
            if footnote_head_then_bracket.match(scrubbed):
                context = scrubbed[: min(len(scrubbed), 80)]
                issues.append(issue_footnote_head_then_bracket(file, idx, context))
            for m in period_before_bracket.finditer(scrubbed):
                context = scrubbed[
                    max(0, m.start() - 5) : min(len(scrubbed), m.end() + 24)
                ].strip()
                issues.append(issue_period_before_bracket(file, idx, context))
            for m in no_space_before_bracket.finditer(scrubbed):
                context = scrubbed[
                    max(0, m.start() - 5) : min(len(scrubbed), m.end() + 24)
                ].strip()
                issues.append(issue_no_space_before_bracket(file, idx, context))
            for m in comma_multicite.finditer(scrubbed):
                context = scrubbed[
                    max(0, m.start() - 5) : min(len(scrubbed), m.end() + 24)
                ].strip()
                issues.append(issue_comma_multicite(file, idx, context))
            for m in narrative_cite.finditer(scrubbed):
                key = m.group(0)[1:]
                key_year_match = re.search(r"(?:18|19|20)\d{2}", key)
                if not key_year_match:
                    continue
                key_year = key_year_match.group(0)
                tail = scrubbed[m.end() : m.end() + 120]
                year_dup = re.search(
                    rf"\b(?:in|at|on|from|during|since)\s*\(?{key_year}\)?\b"
                    rf"|(?:\(\s*{key_year}\s*\))",
                    tail,
                )
                if year_dup:
                    context = scrubbed[
                        max(0, m.start() - 5) : min(len(scrubbed), m.end() + 80)
                    ].strip()
                    issues.append(issue_narrative_year_dup(file, idx, context))
            line_has_cite = bool(
                bracket_cite.search(scrubbed)
                or narrative_cite.search(scrubbed)
            )
            looks_like_code_comment = (
                bool(re.match(r"^\s*#\s+[A-Z]{3,}", line))
                or "arXiv:" in scrubbed
            )
            if not line_has_cite and not looks_like_code_comment:
                for m in et_al_bare.finditer(scrubbed):
                    context = scrubbed[
                        max(0, m.start() - 5) : min(len(scrubbed), m.end() + 24)
                    ].strip()
                    issues.append(issue_bare_attribution(file, idx, context))
                if not et_al_bare.search(scrubbed):
                    for m in et_al_loose.finditer(scrubbed):
                        context = scrubbed[
                            max(0, m.start() - 30) : min(len(scrubbed), m.end() + 40)
                        ].strip()
                        issues.append(issue_etal_no_cite(file, idx, context))
                for m in two_surname_and_paren.finditer(scrubbed):
                    context = scrubbed[
                        max(0, m.start() - 5) : min(len(scrubbed), m.end() + 24)
                    ].strip()
                    issues.append(issue_two_authors_no_cite(file, idx, context))
                for m in three_surname_paren.finditer(scrubbed):
                    context = scrubbed[
                        max(0, m.start() - 5) : min(len(scrubbed), m.end() + 24)
                    ].strip()
                    issues.append(issue_three_authors_no_cite(file, idx, context))
                for m in paren_two_authors.finditer(scrubbed):
                    context = scrubbed[
                        max(0, m.start() - 10) : min(len(scrubbed), m.end() + 24)
                    ].strip()
                    issues.append(issue_paren_authors_no_cite(file, idx, context))

    return ValidationRunResult(
        name="manual-bracket",
        description=(
            "Flag hand-typed Author et al. (YEAR) attributions: "
            "manual+bracket duplicates and bare prose without [@key]"
        ),
        files_checked=len(files),
        issues=issues,
        elapsed_ms=int((time.time() - start) * 1000),
    )


def run_inline_refs(
    vc: Any, root: Path, check_patterns: bool, check_scope: bool = False
) -> ValidationRunResult:
    """refs --scope inline: flag inline Python references not defined in Python cells.

    A reference resolves when its name, or the name before a dot, is assigned or defined as a
    class in a Python cell of the same file. ``check_patterns`` adds grid-table, inline
    f-string, inline call, and YAML caption hazards. ``check_scope`` is retired and only
    reports that it is.
    """
    start = time.time()
    files = vc._qmd_files(root)
    issues: List[ValidationIssue] = []

    yaml_option_inline = re.compile(r"^#\|\s*(fig-cap|tbl-cap|lst-cap|fig-alt):\s*.*`\{python\}")
    inline_fstring = re.compile(r"`\{python\}\s*f\"[^`]+`")
    inline_func_call = re.compile(r"`\{python\}\s*\w+\([^`]+\)`")

    for file in files:
        lines = vc._read_text(file).splitlines()
        refs: List[Tuple[int, str]] = []
        compute_vars: Set[str] = set()
        compute_classes: Set[str] = set()
        in_cell = False

        for idx, line in enumerate(lines, 1):
            if CELL_START_PATTERN.match(line.strip()):
                in_cell = True
                continue
            if in_cell and CELL_END_PATTERN.match(line.strip()):
                in_cell = False
                continue
            if in_cell:
                cls_match = CLASS_DEF_PATTERN.match(line.strip())
                if cls_match:
                    compute_classes.add(cls_match.group(1))
                assign = ASSIGN_PATTERN.match(line.strip())
                if assign:
                    compute_vars.add(assign.group(1))
                tuple_assign = TUPLE_ASSIGN_PATTERN.match(line.strip())
                if tuple_assign:
                    for name in re.split(r'\s*,\s*', tuple_assign.group(1)):
                        compute_vars.add(name.strip())

            for match in INLINE_REF_PATTERN.finditer(line):
                refs.append((idx, match.group(1)))

        for line_no, ref in refs:
            if "." in ref:
                cls_name = ref.split(".", 1)[0]
                resolved = cls_name in compute_classes or cls_name in compute_vars
            else:
                resolved = ref in compute_vars
            if not resolved:
                issues.append(ValidationIssue(
                    file=vc._relative_file(file),
                    line=line_no,
                    code="undefined_inline_ref",
                    message=f"Inline reference `{ref}` is not defined in python cells",
                    severity="error",
                    context=f"`{{python}} {ref}`",
                ))

        if check_patterns:
            in_grid = False
            for idx, line in enumerate(lines, 1):
                stripped = line.strip()
                if GRID_TABLE_SEP_PATTERN.match(stripped):
                    in_grid = True
                elif in_grid and stripped and not stripped.startswith("|"):
                    in_grid = False
                if in_grid and "`{python}" in line:
                    issues.append(ValidationIssue(
                        file=vc._relative_file(file),
                        line=idx,
                        code="grid_table_inline_python",
                        message="Inline Python in grid tables is unsupported",
                        severity="error",
                        context=stripped[:160],
                    ))
                if inline_fstring.search(line):
                    issues.append(ValidationIssue(
                        file=vc._relative_file(file),
                        line=idx,
                        code="inline_fstring",
                        message="Inline f-string should be precomputed in Python cell",
                        severity="warning",
                        context=stripped[:160],
                    ))
                if inline_func_call.search(line):
                    issues.append(ValidationIssue(
                        file=vc._relative_file(file),
                        line=idx,
                        code="inline_function_call",
                        message="Inline function call should be precomputed in Python cell",
                        severity="warning",
                        context=stripped[:160],
                    ))
                if yaml_option_inline.search(line):
                    issues.append(ValidationIssue(
                        file=vc._relative_file(file),
                        line=idx,
                        code="yaml_option_inline_python",
                        message="Inline Python in YAML fig/tbl/lst metadata will not render",
                        severity="error",
                        context=stripped[:160],
                    ))
    if check_scope:
        # The class-body scope analysis lived in
        # binder/tools/scripts/maintenance/validate_inline_refs.py, retired
        # in b643113bce. Say so instead of crashing on the import.
        issues.append(ValidationIssue(
            file="(binder)",
            line=0,
            code="check_scope_retired",
            message="--check-scope is retired: its class-body scope analysis was removed "
                    "with validate_inline_refs.py, so nothing was scope-checked.",
            severity="error",
            suggestion="Drop --check-scope; undefined inline refs are still caught "
                       "by ./binder/binder check refs --scope inline.",
        ))

    return ValidationRunResult(
        name="inline-refs",
        description="Validate inline Python refs and rendering hazard patterns",
        files_checked=len(files),
        issues=issues,
        elapsed_ms=int((time.time() - start) * 1000),
    )


def run_self_referential(vc: Any, root: Path) -> ValidationRunResult:
    """Detect sections that reference themselves or their parent.

    A parent section may legitimately introduce and link to one of its
    child subsections. That is forward navigation, not a self-reference.
    """
    start = time.time()
    files = vc._qmd_files(root)
    issues: List[ValidationIssue] = []

    heading_pat = re.compile(r"^(#{1,6})\s+(.+?)(?:\s+\{#([^}]+)\})?$")
    ref_pat = re.compile(r"@(sec-[a-zA-Z0-9-]+)")

    for file in files:
        lines = vc._read_text(file).splitlines()

        # Build heading hierarchy
        headings: List[Dict] = []
        parent_stack: Dict[int, Dict] = {}

        for idx, line in enumerate(lines, 1):
            m = heading_pat.match(line)
            if not m:
                continue
            level = len(m.group(1))
            title = m.group(2).strip()
            sec_id = m.group(3)
            parent_id = None
            for plevel in range(level - 1, 0, -1):
                if plevel in parent_stack:
                    parent_id = parent_stack[plevel].get("id")
                    break
            hd = {"level": level, "title": title, "id": sec_id,
                  "line": idx, "parent_id": parent_id}
            headings.append(hd)
            parent_stack[level] = hd
            parent_stack = {k: v for k, v in parent_stack.items() if k <= level}

        # Build section map for parent-title lookup.
        section_map: Dict[str, Dict] = {}
        for hd in headings:
            if hd["id"]:
                section_map[hd["id"]] = hd

        # Check references
        for idx, line in enumerate(lines, 1):
            for m in ref_pat.finditer(line):
                ref_id = m.group(1)
                # Find which section this line belongs to
                current = None
                for hd in headings:
                    if hd["line"] <= idx:
                        current = hd
                    else:
                        break
                if not current or not current["id"]:
                    continue

                cur_id = current["id"]
                if ref_id == cur_id:
                    issues.append(ValidationIssue(
                        file=vc._relative_file(file), line=idx,
                        code="self_reference",
                        message=f"Section '{current['title']}' references itself (@{ref_id})",
                        severity="warning",
                        context=line.strip()[:120],
                    ))
                elif current["parent_id"] == ref_id:
                    parent = section_map.get(ref_id)
                    ptitle = parent["title"] if parent else ref_id
                    issues.append(ValidationIssue(
                        file=vc._relative_file(file), line=idx,
                        code="parent_reference",
                        message=f"Section '{current['title']}' references its parent '{ptitle}' (@{ref_id})",
                        severity="warning",
                        context=line.strip()[:120],
                    ))
    return ValidationRunResult(
        name="self-referential",
        description="Detect self-references and references to a parent section",
        files_checked=len(files),
        issues=issues,
        elapsed_ms=int((time.time() - start) * 1000),
    )


def run_mitpress_capitalized_refs(vc: Any, root: Path) -> ValidationRunResult:
    """Flag capitalized prose references: 'Chapter 12' → 'chapter 12' (§10.4)."""
    start = time.time()
    files = vc._qmd_files(root)
    issues: List[ValidationIssue] = []
    # Match "Chapter N", "Section N", "Figure N", "Table N" in prose
    # but NOT at sentence start, in headings, or in protected contexts
    cap_ref = re.compile(r"(?<=[a-z,;:] )(Chapter|Section|Figure|Table) \d")

    for file in files:
        lines = vc._read_text(file).splitlines()
        in_code = False
        for idx, line in enumerate(lines, 1):
            stripped = line.strip()
            if stripped.startswith("```"):
                in_code = not in_code
                continue
            if (
                in_code
                or stripped.startswith("#")
                or stripped.startswith("<!--")
                or stripped.startswith("-->")
                or stripped.startswith("|")
                or stripped.startswith(":::")
            ):
                continue
            if "fig-cap=" in line or "fig-alt=" in line or "title=" in line:
                continue
            for m in cap_ref.finditer(line):
                context = line[max(0, m.start() - 10) : min(len(line), m.end() + 10)].strip()
                issues.append(
                    ValidationIssue(
                        file=vc._relative_file(file),
                        line=idx,
                        code="mitpress_capitalized_refs",
                        message=f'Lowercase "{m.group(1).lower()}" in prose refs (§10.4)',
                        severity="warning",
                        context=context,
                    )
                )

    return ValidationRunResult(
        name="mitpress-capitalized-refs",
        description='Lowercase "chapter/section/figure/table" in prose references (MIT Press §10.4)',
        files_checked=len(files),
        issues=issues,
        elapsed_ms=int((time.time() - start) * 1000),
    )


def ref_sentence_position(line: str, lines: List[str], idx: int, col: int, ref_end: int) -> tuple[bool, bool]:
    """Return (is_sentence_start, is_mid_sentence) for a reference.

    Shared by xref-case (the @-prefix) and callout-ref-case (the noun before
    a custom callout \\ref{}), so both follow one sentence-position rule.
    `idx` is the 1-based line number; `col` is where the reference starts.
    """
    before = line[:col].rstrip()
    is_sentence_start = False
    is_mid_sentence = False

    if not before:
        # Line-start ref: classify by the preceding non-blank line.
        # A blank line, a sentence-final prev line, a heading, or a div
        # close => sentence start. Only call mid-sentence when the prev
        # line genuinely ends inside a clause (lowercase word, digit,
        # comma, semicolon) -- a symmetric-conservative test that
        # mirrors the same-line rule and avoids treating metadata (a
        # standalone \index{} line) as running prose.
        prev = ""
        prev_blank = False
        for pi in range(idx - 2, -1, -1):
            ps = lines[pi].strip()
            if not ps:
                prev_blank = True
                break
            prev = ps
            break
        # Strip trailing \index{...} tags -- they are metadata
        # appended to the paragraph, not sentence content.
        prev = re.sub(r'(\s*\\index\{[^}]*\})+\s*$', '', prev)
        if prev_blank or not prev:
            is_sentence_start = True
        elif (prev[-1] in ".?!"
                or prev.startswith("#")
                or prev.endswith(":::")):
            is_sentence_start = True
        elif prev[-1].islower() or prev[-1].isdigit() or prev[-1] in ",;":
            is_mid_sentence = True
    else:
        last = before[-1]
        if re.search(r'[.?!]\s*$', before):
            is_sentence_start = True
        elif last in ",;":
            is_mid_sentence = True
        elif last == "(":
            # Parenthetical: "(see @sec-x)" lowercases, but
            # "Foo. (@Sec-x ...)" opens a sentence inside parens.
            head = before[:-1].rstrip()
            if head and head[-1] in ".?!":
                is_sentence_start = True
            else:
                is_mid_sentence = True
        elif last.islower() or last.isdigit():
            # Preceded by a lowercase word or a number -> the ref
            # sits inside a clause. (Uppercase/acronym before is
            # left unflagged on purpose -- it may end a clause.)
            is_mid_sentence = True
        elif re.search(r':\s*$', before):
            # A colon splits two ways (MIT Press house style):
            #   * after a bold structural label ("**Setup**: @Fig- shows
            #     ...") the colon introduces a complete sentence, so the
            #     ref is a sentence start and takes a capital prefix
            #     (emphasis.md bold lead-in rule).
            #   * in plain running prose ("...as follows: @sec-3 derives
            #     ...") the colon introduces a single clause, so the ref
            #     is mid-sentence and takes a lowercase prefix.
            # Drop any \index{} tag before testing the label shape. A task
            # checkbox ("- [ ] **Label**:") is still a bold lead-in
            # (added 2026-12-21; it was read as plain prose).
            head = re.sub(r'\\index\{[^}]*\}', '', before[:-1]).strip()
            is_label_leadin = bool(
                re.fullmatch(r'(?:[-*+]\s+(?:\[[ xX]\]\s+)?|\d+[.)]\s+)?\*\*[^*]+\*\*', head)
            )
            after_ref = line[ref_end:].strip()
            if after_ref and after_ref[0] not in ".,;:)]":
                if is_label_leadin:
                    is_sentence_start = True
                else:
                    is_mid_sentence = True
        # otherwise (em-dash, other punctuation): neutral, no flag

    return is_sentence_start, is_mid_sentence


def run_xref_sentence_start_case(vc: Any, root: Path) -> ValidationRunResult:
    """Flag crossref prefix casing that fights sentence position."""
    start = time.time()
    files = vc._qmd_files(root)
    issues: List[ValidationIssue] = []
    xref_re = re.compile(r"@([Ff]ig|[Tt]bl|[Ss]ec|[Ee]q|[Ll]st|[Aa]lgo?)-[\w-]+")
    alg_bracket_re = re.compile(r"\[(Algorithm|algorithm)\s+(@[Aa]lgo?-[\w-]+)\]")
    bare_alg_re = re.compile(r"(?<!\[)\b(Algorithm|algorithm)\s+@[Aa]lgo?-[\w-]+")
    footnote_def = re.compile(r"^\s*\[\^fn-")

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
            if stripped.startswith("#|"):
                continue
            if stripped.startswith(":::"):
                continue
            if stripped.startswith("<!--"):
                continue
            if footnote_def.match(line):
                continue
            on_heading = stripped.startswith("#")

            for m in xref_re.finditer(line):
                ref_type = m.group(1)
                is_capitalized = ref_type[0].isupper()
                type_lower = ref_type.lower()
                is_sentence_start, is_mid_sentence = ref_sentence_position(
                    line, lines, idx, m.start(), m.end()
                )

                context = line.strip()[:100]
                if not is_capitalized and is_sentence_start:
                    cap_form = f"@{type_lower[0].upper()}{type_lower[1:]}-"
                    issues.append(
                        ValidationIssue(
                            file=vc._relative_file(file),
                            line=idx,
                            code="xref_sentence_start_case",
                            message=(
                                f"Lowercase @{type_lower}- at sentence start "
                                f"-- use {cap_form} for uppercase prefix"
                            ),
                            severity="error",
                            context=context,
                        )
                    )
                elif is_capitalized and is_mid_sentence and not on_heading:
                    low_form = f"@{type_lower}-"
                    issues.append(
                        ValidationIssue(
                            file=vc._relative_file(file),
                            line=idx,
                            code="xref_midsentence_case",
                            message=(
                                f"Capitalized @{ref_type}- mid-sentence "
                                f"-- use {low_form} for lowercase prefix"
                            ),
                            severity="error",
                            context=context,
                        )
                    )

            for m in alg_bracket_re.finditer(line):
                direct_ref = m.group(2)
                is_sentence_start, _ = ref_sentence_position(
                    line, lines, idx, m.start(), m.end()
                )
                stem = direct_ref[2:]
                replacement = f"@{'A' if is_sentence_start else 'a'}{stem}"
                context = line.strip()[:100]
                issues.append(
                    ValidationIssue(
                        file=vc._relative_file(file),
                        line=idx,
                        code="algorithm_ref_bracketed_prefix",
                        message=(
                            "Use direct algorithm references such as "
                            f"{replacement}, not bracketed [Algorithm @alg-id]"
                        ),
                        severity="warning",
                        context=context,
                        suggestion=f"{m.group(0)} → {replacement}",
                    )
                )

            for m in bare_alg_re.finditer(line):
                context = line.strip()[:100]
                issues.append(
                    ValidationIssue(
                        file=vc._relative_file(file),
                        line=idx,
                        code="algorithm_ref_bare_prefix",
                        message=(
                            "Use direct algorithm references such as @Alg-id "
                            "or @alg-id, not bare Algorithm @alg-id"
                        ),
                        severity="warning",
                        context=context,
                    )
                )

    return ValidationRunResult(
        name="xref-sentence-start-case",
        description="Flag crossref prefix casing that fights sentence position (MIT Press convention)",
        files_checked=len(files),
        issues=issues,
        elapsed_ms=int((time.time() - start) * 1000),
    )


def run_unlinked_prose_refs(vc: Any, root: Path) -> ValidationRunResult:
    """Flag unlinked hardcoded prose references such as 'Appendix B', 'Section 3.1', or 'Chapter 2'.

    All section and appendix references in prose must use @sec- cross-references.
    """
    start = time.time()
    files = vc._qmd_files(root)
    issues: List[ValidationIssue] = []
    unlinked_re = re.compile(r"\b(Appendix|Section|Chapter)\s+([A-Z]\b|\d+(?:\.\d+)*)")

    for file in files:
        lines = vc._read_text(file).splitlines()
        in_code = False
        for idx, line in enumerate(lines, 1):
            stripped = line.strip()
            if stripped.startswith("```"):
                in_code = not in_code
                continue
            if (
                in_code
                or stripped.startswith("#|")
                or stripped.startswith(":::")
                or stripped.startswith("|")
                or stripped.startswith("<!--")
            ):
                continue

            for m in unlinked_re.finditer(line):
                before = line[: m.start()]
                if (
                    "`" in before
                    or "\\index" in before
                    or "\\ref" in before
                    or "fig-cap" in before
                    or "fig-alt" in before
                ):
                    continue
                if (
                    "Chapter Reference" in stripped
                    or "Section References" in stripped
                ):
                    continue

                context = stripped[:100]
                issues.append(
                    ValidationIssue(
                        file=vc._relative_file(file),
                        line=idx,
                        code="unlinked_prose_ref",
                        message=(
                            f"Unlinked hardcoded reference '{m.group(0)}' in prose "
                            f"-- use @sec- cross-references instead of plain text"
                        ),
                        severity="error",
                        context=context,
                    )
                )

    return ValidationRunResult(
        name="unlinked-prose-refs",
        description="Flag unlinked hardcoded prose references like 'Appendix B' or 'Section 3.1'",
        files_checked=len(files),
        issues=issues,
        elapsed_ms=int((time.time() - start) * 1000),
    )


def run_cross_volume_epub_refs(vc: Any, root: Path) -> ValidationRunResult:
    """Flag cross-volume reference targets that will break single-volume EPUB/HTML builds."""
    start = time.time()
    files = vc._qmd_files(root)
    issues: List[ValidationIssue] = []

    volumes = tuple(VOLUME_DIRS)
    volume_set = frozenset(volumes)

    def _volume_of(path: Path) -> str | None:
        """Return the volume name (``vol1``–``vol4``) when a path contains that directory, else None."""
        for part in path.parts:
            if part in volume_set:
                return part
        return None

    def _vol_label(vol: str) -> str:
        if vol.startswith("vol") and vol[3:].isdigit():
            return f"Volume {vol[3:]}"
        return vol

    ids_by_vol: Dict[str, Set[str]] = {v: set() for v in volumes}

    for qmd in files:
        vol = _volume_of(qmd)
        if vol is None:
            continue
        text = vc._read_text(qmd)
        for m in re.finditer(r"\{#([a-zA-Z0-9_-]+)", text):
            ids_by_vol[vol].add(m.group(1).lower())

    for file in files:
        vol = _volume_of(file)
        if vol is None:
            continue
        own_ids = ids_by_vol[vol]
        src_label = _vol_label(vol)

        text = vc._read_text(file)
        lines = text.splitlines()
        in_code = False
        for idx, line in enumerate(lines, 1):
            stripped = line.strip()
            if stripped.startswith("```"):
                in_code = not in_code
                continue
            if in_code or stripped.startswith("#|") or stripped.startswith(":::") or stripped.startswith("|"):
                continue

            for m in re.finditer(r"@([a-zA-Z0-9]+-[a-zA-Z0-9_-]+)", line):
                ref_id = m.group(1).lower()
                if ref_id.startswith(("sec-", "tbl-", "fig-", "eq-", "lst-")):
                    if ref_id in own_ids:
                        continue
                    other_vols = [
                        ov for ov in volumes if ov != vol and ref_id in ids_by_vol[ov]
                    ]
                    if other_vols:
                        dst_label = "/".join(_vol_label(ov) for ov in other_vols)
                        context = stripped[:100]
                        issues.append(
                            ValidationIssue(
                                file=vc._relative_file(file),
                                line=idx,
                                code="cross_volume_epub_ref",
                                message=(
                                    f"Cross-volume reference '{m.group(0)}' in {src_label} points to a {dst_label} target missing from {src_label} TOC "
                                    f"-- use a {src_label} target ID to prevent broken EPUB links"
                                ),
                                severity="error",
                                context=context,
                            )
                        )

    return ValidationRunResult(
        name="cross-volume-epub-refs",
        description="Flag cross-volume references that break single-volume EPUB builds",
        files_checked=len(files),
        issues=issues,
        elapsed_ms=int((time.time() - start) * 1000),
    )


def custom_callout_prefixes(vc: Any) -> List[str]:
    """Prefixes declared in custom-numbered-blocks.yml, longest-first."""
    try:
        text = vc.CUSTOM_BLOCKS_CONFIG.read_text(encoding="utf-8")
    except OSError:
        return []
    found = re.findall(r"^\s*prefix:\s*([A-Za-z][A-Za-z0-9]*)", text, re.MULTILINE)
    return sorted(set(found), key=len, reverse=True)


def run_callout_ref_form(vc: Any, root: Path) -> ValidationRunResult:
    """Custom numbered callouts must be referenced with \\ref{id}, not @id."""
    start = time.time()
    files = vc._qmd_files(root)
    issues: List[ValidationIssue] = []
    prefixes = custom_callout_prefixes(vc)

    if not prefixes:
        return ValidationRunResult(
            name="callout-ref-form",
            description="Custom numbered callouts must use \\ref{id}, not @id",
            files_checked=0,
            issues=[ValidationIssue(
                file=str(vc.CUSTOM_BLOCKS_CONFIG),
                line=0,
                code="callout_prefixes_unreadable",
                message=(
                    "Could not read callout prefixes from "
                    "custom-numbered-blocks.yml; check is inert"
                ),
                severity="warning",
            )],
            elapsed_ms=int((time.time() - start) * 1000),
        )

    ref_re = re.compile(r"@(" + "|".join(prefixes) + r")-([\w-]+)")

    for file in files:
        lines = vc._read_text(file).splitlines()
        in_code = False
        for idx, line in enumerate(lines, 1):
            stripped = line.strip()
            if stripped.startswith("```"):
                in_code = not in_code
                continue
            if in_code or stripped.startswith("#|"):
                continue
            for m in ref_re.finditer(line):
                prefix, slug = m.group(1), m.group(2)
                issues.append(ValidationIssue(
                    file=vc._relative_file(file),
                    line=idx,
                    code="callout_at_ref",
                    message=(
                        f"@{prefix}-{slug} references a custom numbered "
                        f"callout; use \\ref{{{prefix}-{slug}}} instead "
                        f"(the @-form renders the label too, duplicating it "
                        f"when prose already names the artifact)"
                    ),
                    severity="error",
                    context=line.strip()[:100],
                    suggestion=f"Replace @{prefix}-{slug} with \\ref{{{prefix}-{slug}}}",
                ))

            dup_m = re.search(
                r"\b(example|notebook|napkin math|principle|theorem|checkpoint|war story|perspective|definition|case study|lighthouse)\s*\(\s*\1\s*\\ref\{",
                line,
                re.IGNORECASE
            )
            if dup_m:
                issues.append(ValidationIssue(
                    file=vc._relative_file(file),
                    line=idx,
                    code="duplicate_callout_noun",
                    message=(
                        f"Duplicate callout noun '{dup_m.group(1)} (\\ref{{...}})' — "
                        f"use (\\ref{{...}}) when noun is already outside parentheses"
                    ),
                    severity="error",
                    context=line.strip()[:100],
                    suggestion="Remove duplicate callout noun inside parens: change to '(\\ref{...})'",
                ))

    return ValidationRunResult(
        name="callout-ref-form",
        description="Custom numbered callouts must use \\ref{id}, not @id",
        files_checked=len(files),
        issues=issues,
        elapsed_ms=int((time.time() - start) * 1000),
    )


def run_redundant_xref_prefix(vc: Any, root: Path) -> ValidationRunResult:
    """Flag redundant prose nouns preceding native cross-references."""
    start = time.time()
    files = vc._qmd_files(root)
    issues: List[ValidationIssue] = []

    pat = re.compile(
        rf"(?<![A-Za-z0-9_]){_XREF_NOUN_EMPH}({_XREF_NOUN}){_XREF_NOUN_EMPH}"
        rf"{_XREF_GAP}{_XREF_AT}",
        re.IGNORECASE,
    )
    trailing_noun = re.compile(
        rf"(?<![A-Za-z0-9_]){_XREF_NOUN_EMPH}({_XREF_NOUN}){_XREF_NOUN_EMPH}"
        rf"[ \t~\u00A0\u202F]*$",
        re.IGNORECASE,
    )
    leading_ref = re.compile(rf"^{_XREF_AT}", re.IGNORECASE)

    def _issue(file: Path, line_no: int, noun: str, target: str, context: str) -> ValidationIssue:
        return ValidationIssue(
            file=vc._relative_file(file),
            line=line_no,
            code="redundant_xref_prefix",
            message=(
                f"Redundant noun '{noun}' before native cross-reference '@{target}'. "
                f"Quarto auto-generates the noun label; write '@{target}' or '@{target.capitalize()}' directly."
            ),
            severity="error",
            context=context,
            suggestion=f"Remove '{noun}' and use '@{target}' (or '@{target.capitalize()}' at sentence start)",
        )

    for file in files:
        lines = vc._read_text(file).splitlines()
        in_code = False
        prose: List[tuple] = []  # (line_no, text) for prose lines only
        for idx, line in enumerate(lines, 1):
            stripped = line.strip()
            if stripped.startswith("```"):
                in_code = not in_code
                continue
            if in_code or stripped.startswith("#|"):
                continue
            prose.append((idx, line))

            for m in pat.finditer(line):
                target = m.group(2) or m.group(3)
                issues.append(_issue(file, idx, m.group(1), target, stripped[:100]))

        # Second pass over consecutive prose lines for the wrapped form.
        for (idx, line), (next_idx, next_line) in zip(prose, prose[1:]):
            if next_idx != idx + 1:
                continue
            tail = trailing_noun.search(line)
            if not tail:
                continue
            head = leading_ref.match(next_line.lstrip())
            if not head:
                continue
            target = head.group(1) or head.group(2)
            issues.append(
                _issue(file, idx, tail.group(1), target, line.strip()[-60:])
            )

    return ValidationRunResult(
        name="redundant-xref-prefix",
        description="Flag redundant nouns before @-crossrefs",
        files_checked=len(files),
        issues=issues,
        elapsed_ms=int((time.time() - start) * 1000),
    )


# The prose noun accepted before each custom callout prefix's \ref{}. Shared by
# callout-ref-noun (a noun is present) and callout-ref-case (how it is cased).
# "notebook" stays matchable so callout-ref-case can name it as retired.
CALLOUT_REF_NOUNS = {
    "nbk": r"notebooks?|napkin[ -]math",
    "pri": r"principles?",
    "dfn": r"definitions?|invariants?",
    "exmp": r"examples?",
    "lhs": r"lighthouses?",
    "psp": r"(?:systems )?perspectives?",
    "thrm": r"theorems?",
    "chk": r"checkpoints?",
    "cs": r"case stud(?:y|ies)",
    "ws": r"war stor(?:y|ies)",
}


def run_callout_ref_noun(vc: Any, root: Path) -> ValidationRunResult:
    """A \\ref{} to a custom numbered callout must follow its noun (added 2026-10-01)."""
    t0 = time.time()
    nouns = CALLOUT_REF_NOUNS
    files = vc._qmd_files(root)
    issues: List[ValidationIssue] = []
    pat = re.compile(r"\\ref\{(" + "|".join(nouns) + r")-[^}]+\}")
    for f in files:
        text = vc._read_text_cached(f)
        # Blank fenced code (LEGO cell header comments name callouts but never render).
        text = re.sub(r"(?ms)^```.*?^```", lambda c: re.sub(r"[^\n]", " ", c.group(0)), text)
        for m in pat.finditer(text):
            noun = nouns[m.group(1)]
            pre = re.sub(r"\\index\{[^{}]*\}", "", text[max(0, m.start() - 160):m.start()])[-60:]
            line_start = text.rfind("\n", 0, m.start()) + 1
            if re.fullmatch(r"\|[^|\n]*\|?\s*", text[line_start:m.start()]) or re.search(r"\|\s*\**$", text[line_start:m.start()]):
                continue  # the reference is the value of a table cell (a numbered "#" column)
            if re.search(r"(?i)(?:" + noun + r")[\s~]*$", pre):
                continue
            if re.search(r"\\ref\{[^}]+\}\s*(?:,|and|or|, and)\s*$", pre):
                continue
            stripped = pre.rstrip()
            if stripped.endswith("(") and re.search(r"(?i)\b(?:" + noun + r")$", stripped[:-1].rstrip()):
                continue
            issues.append(ValidationIssue(
                file=vc._relative_file(f), line=text.count("\n", 0, m.start()) + 1,
                code="callout-ref-noun", severity="error",
                message=f"{m.group(0)} prints a bare number; put its noun directly before it",
                context=text[max(0, m.start() - 60):m.end()].replace("\n", " ")))
    return ValidationRunResult(
        name="callout-ref-noun",
        description="Custom callout references carry their noun",
        files_checked=len(files), issues=issues,
        elapsed_ms=int((time.time() - t0) * 1000),
    )


def run_callout_ref_case(vc: Any, root: Path) -> ValidationRunResult:
    """The noun before a custom callout \\ref{} follows sentence position (added 2026-12-21).

    \\ref{} prints only the number, so the noun before it prints exactly as
    typed. Good: "in napkin math \\ref{nbk-x}", "(war story \\ref{ws-x})", and
    "Napkin math \\ref{nbk-x} shows" at a sentence start or after a bold label.
    Bad: Title Case ("War Story"), a capital mid-sentence, a lowercase sentence
    start, and the retired noun "notebook". Headings belong to headers:case.
    """
    t0 = time.time()
    files = vc._qmd_files(root)
    issues: List[ValidationIssue] = []
    nouns = CALLOUT_REF_NOUNS
    noun_alt = "|".join(f"(?:{n})" for n in nouns.values())
    pat = re.compile(
        r"(?i)(?<![\w-])(?P<noun>" + noun_alt + r")[\s~]*\\ref\{(?P<pfx>"
        + "|".join(nouns) + r")-[^}]+\}")
    footnote_lead = re.compile(r"^\s*\[\^fn-[^\]]+\]:\s*$")

    for file in files:
        lines = vc._read_text(file).splitlines()
        in_code = False
        for idx, line in enumerate(lines, 1):
            stripped = line.strip()
            if stripped.startswith("```"):
                in_code = not in_code
                continue
            if in_code or stripped.startswith(("#|", ":::", "<!--", "#")):
                continue
            for m in pat.finditer(line):
                noun = m.group("noun")
                if not re.fullmatch(f"(?i)(?:{nouns[m.group('pfx').lower()]})", noun):
                    continue  # a noun for a different callout type
                if footnote_lead.match(line[:m.start()]):
                    position = (True, False)
                else:
                    position = ref_sentence_position(line, lines, idx, m.start(), m.end())
                problem = _callout_noun_problem(noun, *position)
                if problem:
                    code, message = problem
                    issues.append(ValidationIssue(
                        file=vc._relative_file(file), line=idx, code=code,
                        severity="error", message=message, context=stripped[:120]))
    return ValidationRunResult(
        name="callout-ref-case",
        description="Custom callout reference nouns follow sentence position",
        files_checked=len(files), issues=issues,
        elapsed_ms=int((time.time() - t0) * 1000),
    )


def _callout_noun_problem(noun: str, starts_sentence: bool, mid_sentence: bool) -> Optional[Tuple[str, str]]:
    """Return (error code, message) when ``noun`` is retired or miscased, else None."""
    if noun.lower().startswith("notebook"):
        return ("callout_ref_retired_noun",
                f'"{noun} \\ref{{nbk-...}}" uses the retired noun; write "napkin math"')
    words = re.split(r"[ -]", noun)
    if any(w[:1].isupper() for w in words[1:]):
        return ("callout_ref_title_case",
                f'"{noun}" is Title Case; write "{noun[0]}{" ".join(words).lower()[1:]}"')
    if noun[0].isupper() and mid_sentence:
        return ("callout_ref_mid_sentence_capital",
                f'"{noun}" is mid-sentence; lowercase it ("{noun.lower()}")')
    if noun[0].islower() and starts_sentence:
        return ("callout_ref_sentence_start_lowercase",
                f'"{noun}" starts a sentence; capitalize the first letter only ("{noun[0].upper()}{noun[1:]}")')
    return None


def run_margin_pointers(vc: Any, root: Path) -> ValidationRunResult:
    """Margin navigation pointers follow the house form (added 2026-10-03)."""
    t0 = time.time()
    files = vc._qmd_files(root)
    issues: List[ValidationIssue] = []
    block = re.compile(r"(?m)^::: \{\.column-margin \.margin-pointer\}\n\s*([^\n]+?)\s*\n:::\s*$")
    label_re = re.compile(r"@[Ss](ec-[A-Za-z0-9_-]*[A-Za-z0-9])")
    # The verb marks the role; "is established in @sec-x" and "the bound established in @sec-x" both qualify.
    fwd = re.compile(r"\b(?:developed|measured|operationalized|enforced)\b[^.@]*\bin @")
    bwd = re.compile(r"\bestablished\b[^.@]*\bin @")
    # 2026-10-12 author ruling (Vol I): an appendix collects material for reference and
    # is never a concept's home, so a pointer into one may say "collected for reference
    # in". Accepted, not required, so the other volumes' pointers are unaffected.
    appx = re.compile(r"\bcollected for reference in @")
    homes: Dict[Path, Dict[str, object]] = {}

    def home_map(vol_dir: Path) -> Dict[str, object]:
        if vol_dir not in homes:
            h: Dict[str, object] = {}
            for q in vol_dir.rglob("*.qmd"):
                m = re.match(r"(\d\d)_", q.parent.name)
                # Appendix files live in backmatter/appendix_*.qmd or (vol3) appendices/.
                is_app = "appendix" in q.name or q.parent.name == "appendices"
                key: object = int(m.group(1)) if m else ("appendix" if is_app else "front")
                for lab in re.findall(r"\{#(sec-[A-Za-z0-9_-]+)", vc._read_text_cached(q)):
                    h[lab] = key
            homes[vol_dir] = h
        return homes[vol_dir]

    for f in files:
        parts = f.resolve().parts
        vol = next((p for p in parts if re.fullmatch(r"vol[1-4]", p)), None)
        m = re.match(r"(\d\d)_", f.parent.name)
        if not vol or not m:
            continue
        ch = int(m.group(1))
        home = home_map(Path(*parts[: parts.index(vol) + 1]))
        text = vc._read_text_cached(f)
        seen: Dict[str, int] = {}
        nested: set = set()
        stack: List[str] = []
        in_code = False
        for n_line, raw in enumerate(text.split("\n"), 1):
            if raw.startswith("```"):
                in_code = not in_code
                continue
            if in_code:
                continue
            fence = re.match(r"^(:{3,})\s*(\S.*)?$", raw)
            if not fence:
                continue
            if fence.group(2):
                if "margin-pointer" in fence.group(2) and stack:
                    nested.add(n_line + 1)
                stack.append(fence.group(2))
            elif stack:
                stack.pop()
        for b in block.finditer(text):
            line = text.count("\n", 0, b.start()) + 2
            body = b.group(1)
            labs = label_re.findall(body)
            problem = None
            if line in nested:
                problem = "pointer sits inside a callout or other fenced div; place it after the block"
            elif body[0] not in "↩↪⇄":
                problem = "pointer line must start with ↩, ↪, or ⇄"
            elif len(labs) != 1:
                problem = f"pointer cites {len(labs)} @sec- labels; exactly one is required"
            else:
                lab = "s" + labs[0]
                tgt = home.get(lab)
                if tgt is None:
                    problem = f"@{lab} is not defined in {vol}"
                elif tgt == ch:
                    problem = "pointer targets its own chapter; same-chapter references stay in prose"
                elif body[0] == "↩" and not (isinstance(tgt, int) and tgt < ch):
                    problem = "↩ must point to an earlier chapter"
                elif body[0] == "↪" and not (tgt == "appendix" or (isinstance(tgt, int) and tgt > ch)):
                    problem = "↪ must point to a later chapter or an appendix"
                elif body[0] == "↩" and not bwd.search(body):
                    problem = '↩ pointer wording uses "established in"'
                elif body[0] == "↪" and "**Byte layout:**" not in body and "**Protocol:**" not in body and not (fwd.search(body) or (tgt == "appendix" and appx.search(body))):
                    problem = '↪ pointer wording uses "developed / measured / operationalized / enforced in" (an appendix target may use "collected for reference in")'
                elif body[0] == "⇄" and not body.startswith("⇄ **Contrast:**"):
                    problem = "⇄ pointer must open with **Contrast:**"
                elif re.match(r"↪ \*\*(Byte layout|Protocol):\*\*", body) and tgt != "appendix":
                    # 2026-10-04: labeled pointers name an appendix wire format or protocol.
                    problem = "**Byte layout:** / **Protocol:** pointers must target an appendix section"
                elif re.search(r"\*\*(Byte layout|Protocol):\*\*", body) and not re.match(r"↪ \*\*(Byte layout|Protocol):\*\*", body):
                    problem = "**Byte layout:** / **Protocol:** labels go only on ↪ pointers, right after the arrow"
                elif lab in seen:
                    problem = f"second pointer to @{lab} in this chapter (first at line {seen[lab]})"
                seen.setdefault(lab, line)
            if problem:
                issues.append(ValidationIssue(
                    file=vc._relative_file(f), line=line, code="margin-pointer",
                    severity="error", message=problem, context=body[:120]))
    return ValidationRunResult(
        name="margin-pointers",
        description="Margin navigation pointers follow the house form",
        files_checked=len(files), issues=issues,
        elapsed_ms=int((time.time() - t0) * 1000),
    )
