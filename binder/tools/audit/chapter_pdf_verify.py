#!/usr/bin/env python3
"""Build a chapter's PDF, look for errors in it and in its LaTeX, and keep a ledger.

Usage (repo root)::

    ./binder/binder audit chapter-pdf --list
    ./binder/binder audit chapter-pdf --vol1 01_introduction
    ./binder/binder audit chapter-pdf --vol3 --all
    ./binder/binder audit chapter-pdf --volume vol4 01_boundary
    ./binder/binder audit chapter-pdf --report

Ledger: books/_build/audit/chapter_pdf_audit.json
Table:  books/_build/audit/chapter_pdf_audit.md
Copies: books/_build/pdf-audit/<vol>/<chapter>.{pdf,tex,log}
"""

from __future__ import annotations

import re
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from binder.tools.audit import chapter_verify  # noqa: E402
from binder.tools.audit.chapter_verify import Audit, ChapterResult, mark  # noqa: E402
from binder.topics.pdf import verify  # noqa: E402

TEX_ERROR_PATTERNS = [
    re.compile(r"! LaTeX Error", re.I),
    re.compile(r"Undefined control sequence", re.I),
    re.compile(r"Missing \$ inserted", re.I),
    re.compile(r"Package .+ Error", re.I),
    re.compile(r"Emergency stop", re.I),
    re.compile(r"Runaway argument", re.I),
    re.compile(r"Traceback \(most recent call last\)"),
    re.compile(r"NameError:", re.I),
    re.compile(r"AttributeError:", re.I),
    re.compile(r"ModuleNotFoundError:", re.I),
    re.compile(r"Error rendering", re.I),
    re.compile(r"`\{python\}"),
]

PDF_TEXT_ERROR_PATTERNS = [
    re.compile(r"Traceback \(most recent call last\)"),
    re.compile(r"NameError:", re.I),
    re.compile(r"AttributeError:", re.I),
    re.compile(r"ModuleNotFoundError:", re.I),
    re.compile(r"Error rendering", re.I),
    re.compile(r"\b(?:Figure|Table|Section|Equation)\s+\?\?+", re.I),
]

PDF_TEXT_WARN_PATTERNS = [
    re.compile(r"\?@(?:fig|sec|tbl|eq|lst|algo)-"),
    re.compile(r"@(?:fig|sec|tbl|eq|lst|algo)-[A-Za-z0-9_:-]+"),
]

MATH_ENVS = (
    "equation", "equation*", "align", "align*", "aligned", "gather", "gather*",
    "multline", "multline*", "split", "flalign", "flalign*", "eqnarray", "eqnarray*",
)


@dataclass
class PdfResult(ChapterResult):
    """The record of one chapter's PDF."""

    pdf: str = ""
    tex: str = ""
    pdf_bytes: int = 0
    tex_error_hits: list[str] = field(default_factory=list)
    pdf_text_hits: list[str] = field(default_factory=list)
    pdf_text_warnings: list[str] = field(default_factory=list)
    math_imbalance: list[str] = field(default_factory=list)
    display_math_blocks: int = 0
    inline_math_lines: int = 0


def verify_chapter(volume: str, chapter: str, skip_build: bool = False) -> PdfResult:
    """Check one chapter's source, build its PDF, and check the PDF and its LaTeX.

    A reference to another chapter cannot be resolved in this PDF. That is only noted here, and
    the build must not fail on it, so the build does not validate the PDF; this does. With
    ``skip_build`` the files that the last run kept are checked instead, and the status is
    ``pending`` if there are none.
    """
    result, _ = chapter_verify.start(PdfResult, volume, chapter)
    if result.status == "skip":
        return result

    folder = chapter_verify.BUILD_DIR / "pdf-audit" / volume
    pdf, tex, log = (folder / f"{result.chapter}{suffix}" for suffix in (".pdf", ".tex", ".log"))
    if skip_build:
        if not all(path.is_file() for path in (pdf, tex, log)):
            result.notes += "no archived PDF, LaTeX, and log (--skip-build)"
            return result
        result.build_ok = True
    else:
        site = chapter_verify.BUILD_DIR / f"pdf-{volume}" / "chapters" / result.chapter
        built_pdf = site / f"{result.chapter}.pdf"
        built_tex = chapter_verify.BOOK_DIR / f"{result.chapter}.tex"
        built_log = site / "latex-build.log"
        options = (f"--{volume}", result.chapter, "--skip-validate")
        if not chapter_verify.build(result, "pdf", options, [built_pdf, built_tex, built_log]):
            return result
        folder.mkdir(parents=True, exist_ok=True)
        shutil.copy2(built_pdf, pdf)
        shutil.copy2(built_tex, tex)
        shutil.copy2(built_log, log)

    result.pdf, result.tex = (str(path.relative_to(REPO_ROOT)) for path in (pdf, tex))
    result.pdf_bytes = pdf.stat().st_size
    _check_files(result, pdf, tex, log)
    passed = (
        not result.tex_error_hits
        and not result.math_imbalance
        and not result.pdf_text_hits
        and result.prose_ok
        and result.registry_ok
    )
    result.status = "pass" if passed else "fail"
    if passed:
        result.notes = (
            f"OK — PDF+TeX clean; display_math={result.display_math_blocks}, "
            f"inline_math_lines={result.inline_math_lines}; {result.notes}"
        ).removesuffix("; ")
    return result


def _check_files(result: PdfResult, pdf: Path, tex: Path, log: Path) -> None:
    """Record the errors in a PDF, in the LaTeX it was made from, and in the log."""
    (
        result.tex_error_hits,
        result.math_imbalance,
        result.display_math_blocks,
        result.inline_math_lines,
    ) = _scan_tex(tex)
    result.pdf_text_hits, result.pdf_text_warnings = _scan_pdf_text(pdf)
    try:
        errors = verify.examine(pdf, log, result.vol).errors
    except RuntimeError as unreadable:
        result.pdf_text_hits.append(str(unreadable))
    else:
        result.pdf_text_hits += [
            f"{error.code}: {error.message}"
            for error in errors
            if "crossref" not in error.code  # to a chapter that is not in this PDF
        ]
    if result.pdf_text_warnings:
        count = len(result.pdf_text_warnings)
        result.note("xref warnings (single-chapter PDF)", f"{count} patterns")
    if result.tex_error_hits:
        result.note("tex errors", result.tex_error_hits)
    if result.math_imbalance:
        result.note("math imbalance", result.math_imbalance)
    if result.pdf_text_hits:
        result.note("pdf errors", result.pdf_text_hits)


def _scan_tex(tex: Path) -> tuple[list[str], list[str], int, int]:
    """Scan the TeX source, ignoring whole-line comments, for errors and math balance.

    Returns ``(error_patterns, imbalances, display_math_count,
    inline_math_lines)``. ``imbalances`` names each math environment whose
    begin and end counts differ, plus unbalanced display brackets. Both counts
    are approximate: the display count adds display-environment begins to
    every display-bracket opener, and the inline count adds lines with paren
    delimiters to lines with a single dollar sign, so one line can count twice.
    """
    text = tex.read_text(encoding="utf-8", errors="replace")
    active_text = "\n".join(
        line for line in text.splitlines() if not line.lstrip().startswith("%")
    )
    hits: list[str] = [] if active_text.strip() else ["the LaTeX is empty"]
    for pat in TEX_ERROR_PATTERNS:
        if pat.search(active_text):
            hits.append(pat.pattern)

    imbalances: list[str] = []
    for env in MATH_ENVS:
        begin_n = len(re.findall(rf"\\begin\{{{re.escape(env)}\}}", active_text))
        end_n = len(re.findall(rf"\\end\{{{re.escape(env)}\}}", active_text))
        if begin_n != end_n:
            imbalances.append(f"{env}: begin={begin_n} end={end_n}")

    display_start = len(
        re.findall(
            r"\\begin\{(?:equation|align|gather|multline|flalign|eqnarray)",
            active_text,
        )
    )
    bracket_begin = len(re.findall(r"(?<!\\)\\\[", active_text))
    bracket_end = len(re.findall(r"(?<!\\)\\\]", active_text))
    if bracket_begin != bracket_end:
        imbalances.append(f"display brackets: [={bracket_begin} ]={bracket_end}")

    inline_paren = sum(1 for ln in active_text.splitlines() if "\\(" in ln or "\\)" in ln)
    inline_dollar = sum(1 for ln in active_text.splitlines() if re.search(r"(?<!\$)\$(?!\$)", ln))

    return hits, imbalances, display_start + max(0, active_text.count("\\[")), inline_paren + inline_dollar


def _scan_pdf_text(pdf: Path) -> tuple[list[str], list[str]]:
    """Extract text with ``pdftotext -layout`` and match error and warning patterns.

    Returns ``(error_patterns, warning_patterns)``. Errors cover tracebacks and
    ``Figure ??``-style unresolved references; warnings cover raw ``@fig-``
    style cross-reference keys. A pdftotext failure is reported as one error.
    """
    if not shutil.which("pdftotext"):
        return ["pdftotext is not installed, so the PDF text was not checked"], []
    proc = subprocess.run(
        ["pdftotext", "-layout", str(pdf), "-"],
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        return ["pdftotext failed"], []
    body = proc.stdout
    if not body.strip():
        return ["the PDF has no text"], []
    hits: list[str] = []
    warnings: list[str] = []
    for pat in PDF_TEXT_ERROR_PATTERNS:
        if pat.search(body):
            hits.append(pat.pattern)
    for pat in PDF_TEXT_WARN_PATTERNS:
        if pat.search(body):
            warnings.append(pat.pattern)
    return hits, warnings


AUDIT = Audit(
    kind="pdf",
    steps="Source checks → build PDF → scan the LaTeX for errors and unbalanced math → scan the "
    "text of the PDF.",
    verify=verify_chapter,
    columns={
        "TeX": lambda c: mark(not c["tex_error_hits"] if c["tex"] else None),
        "Math": lambda c: mark(not c["math_imbalance"] if c["tex"] else None),
        "PDF text": lambda c: mark(not c["pdf_text_hits"] if c["pdf"] else None),
        "KB": lambda c: str(-(-c["pdf_bytes"] // 1024) or ""),
    },
)


def main() -> int:
    """Run the audit from the command line."""
    return AUDIT.main(__doc__)


if __name__ == "__main__":
    raise SystemExit(main())
