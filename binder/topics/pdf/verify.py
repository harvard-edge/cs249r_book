"""A built volume has no fault that a reader would notice.

This puts together the rules that apply to every PDF::

    references.py    every reference prints as a number
    numbering.py     tables, figures, and boxes are numbered by chapter
    leaks.py         no Python errors or layout instructions are printed
    build_log.py     no text was lost or runs off the page
    trim edge        nothing crosses the line where the paper is cut

``binder build pdf`` runs it after each build and prints `checklist`. That also shows two
warnings: tables too close to the text (`table_spacing.py`) and crowded margins.
"""

from __future__ import annotations

import shutil
from dataclasses import dataclass, field, replace
from functools import partial
from importlib.util import find_spec
from pathlib import Path
from typing import Any, Iterator, Mapping, Optional, Sequence

from binder.cli.core.margin_geometry import MarginGeometrySummary, scan_pdf
from binder.cli.core.pdf import default_log_path
from binder.topics.check import Check, Finding, Page
from binder.topics.pdf import build_log, leaks, numbering, references, table_spacing
from binder.topics.pdf.built import counted, text_of, volume_of

_TEXT_CODES = (*references.CODES, *numbering.CODES, *leaks.CODES)
_TRIM_CODE = "page-edge-overflow"
_LABELS = {
    "unresolved-crossref": "No ?@sec/fig/tbl/eq/lst/alg literals in PDF text",
    "literal-crossref": "No bare @sec/fig/tbl/eq/lst/alg literals in PDF text",
    "undefined-latex-ref": "No Figure/Table/Section ?? in PDF text",
    "malformed-object-number": "No subsection-shaped object numbers such as Table 8.2.1",
    "duplicate-table-number": "No duplicate table numbers with different captions",
    "appendix-callout-number": "Appendix custom callouts use letter prefixes",
    "python-traceback": "No Python tracebacks or UserWarnings in PDF text",
    "layout-offset-leak": "No margin offset markers such as [-20mm] in PDF text",
    "quarto-crossref-warning": "No Quarto crossref warnings in build log",
    "overfull-hbox": "No severe layout overflow (Overfull hbox >= 20pt)",
    "overfull-vbox": "No vertical/margin overflow (Overfull vbox >= 20pt)",
    "missing-glyph": "No dropped characters (Missing character in build log)",
    _TRIM_CODE: "No rendered content crosses the physical trim boundary",
    table_spacing.CODE: "No cramped text immediately after rendered table rules",
}


@dataclass
class Report:
    """What was found in one PDF. ``not_run`` has the codes that could not be checked."""

    pdf: Path
    findings: list[Finding] = field(default_factory=list)
    not_run: set[str] = field(default_factory=set)
    margins: Optional[MarginGeometrySummary] = None

    @property
    def errors(self) -> list[Finding]:
        """Return the findings that fail a build."""
        return [found for found in self.findings if found.severity == "error"]


def examine(pdf: Path, log: Optional[Path] = None, volume: Optional[str] = None) -> Report:
    """Look for the faults that fail a build, in the PDF and in its log.

    The name of a volume's PDF says which volume it is; for another PDF, give the volume.
    """
    report = Report(pdf)
    if shutil.which("pdftotext"):
        text = text_of(pdf)
        report.findings += references.faults(text)
        report.findings += numbering.faults(text, volume or volume_of(pdf))
        report.findings += leaks.faults(text)
    else:
        report.not_run.update(_TEXT_CODES)
        message = "pdftotext not installed; install poppler (e.g. brew install poppler)"
        report.findings.append(Finding(1, "pdftotext-missing", message))
    if log is None:
        report.not_run.update(build_log.CODES)
    else:
        report.findings += build_log.faults(log)
    return report


def examine_geometry(report: Report) -> None:
    """Add what crosses the trim edge, and the state of the margins, to a report."""
    if find_spec("pymupdf") is None:
        report.not_run.add(_TRIM_CODE)
        return
    report.margins = scan_pdf(report.pdf)
    crossing = report.margins.page_edge_overflows
    if crossing:
        pages = sorted({found.page for found in crossing})
        message = (
            f"{len(crossing)} object(s) cross the physical trim boundary, on PDF page(s) "
            f"{', '.join(map(str, pages[:10]))}{', ...' if len(pages) > 10 else ''}"
        )
        finding = replace(
            counted(_TRIM_CODE, message, len(crossing)),
            line=pages[0],
            suggestion="Run ./binder/binder layout overlaps to locate the pages.",
        )
        report.findings.append(finding)


def examine_table_spacing(report: Report) -> None:
    """Add tables that are too close to the text to a report."""
    try:
        report.findings += table_spacing.faults(report.pdf)
    except ImportError:
        report.not_run.add(table_spacing.CODE)


def checklist(report: Report, title: str) -> str:
    """Return what was checked and what was found, for a person to read."""
    lines = [f"PDF validation ({title}): {report.pdf.name}", ""]
    found = {finding.code: finding.severity for finding in report.findings}
    for code, label in _LABELS.items():
        if code in found:
            mark = "[✗] {} (fail)" if found[code] == "error" else "[⚠] {} (warn)"
        else:
            mark = "[ⓘ] {} (skipped)" if code in report.not_run else "[✓] {} (pass)"
        lines.append("  " + mark.format(label))
    if report.margins is None:
        lines.append("  [ⓘ] Margin geometry scan (PyMuPDF unavailable) (skipped)")
    else:
        overlaps, overflows = report.margins.overlaps, report.margins.overflows
        mark, outcome = ("⚠", "warn") if overlaps else ("✓", "pass")
        lines.append(
            f"  [{mark}] Margin geometry: {overlaps} overlap(s), {overflows} overflow "
            f"(run `binder layout overlaps` to localize) ({outcome})"
        )
    warnings = [finding for finding in report.findings if finding.severity != "error"]
    lines += _numbered("Issues:", report.errors)
    lines += _numbered("Warnings (non-blocking):", warnings)
    return "\n".join(lines)


def failure_report(title: str, pdf: Path, findings: Sequence[Finding]) -> str:
    """Return the findings of a failed build, and what to do."""
    lines = [f"PDF validation failed for {title}:", f"  artifact: {pdf}"]
    lines += _numbered("Issues:", findings)
    lines += [
        "",
        "Fix the source QMD (missing {#tbl-...} label, broken @ref, blank lines",
        "inside pipe tables, etc.) and rebuild. Bypass with --skip-validate only",
        "when you intentionally need a broken artifact.",
    ]
    return "\n".join(lines)


def _numbered(title: str, findings: Sequence[Finding]) -> Iterator[str]:
    if findings:
        yield from ("", title)
    for number, found in enumerate(findings, 1):
        times = f" ({found.context})" if found.context else ""
        yield f"  {number}. [{found.code}] {found.message}{times}"


def _find(page: Page, log: Optional[Path] = None) -> Iterator[Finding]:
    """Report the faults of one volume's PDF."""
    volume = volume_of(page.file)
    if log is None and volume:
        log = default_log_path(page.file.parents[2], volume)
    report = examine(page.file, log)
    examine_geometry(report)
    yield from report.errors


def _with_options(options: Mapping[str, Any]) -> Check:
    """Read the build log given with ``--log``."""
    return with_log(Path(options["pdf_log"])) if options.get("pdf_log") else CHECK


CHECK = Check(
    group="pdf",
    name="verify",
    report_name="pdf-verify",
    description="Built PDF verification",
    find=_find,
    suffix=".pdf",
    binary=True,
    with_options=_with_options,
)


def with_log(log: Path) -> Check:
    """Return the check reading *log* instead of the one that the build saved."""
    return replace(CHECK, find=partial(_find, log=log))
