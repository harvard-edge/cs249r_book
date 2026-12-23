#!/usr/bin/env python3
"""Build a chapter's web page, look for errors that readers would see, and keep a ledger.

Usage (repo root)::

    ./binder/binder audit chapter-html --list
    ./binder/binder audit chapter-html --vol1 01_introduction
    ./binder/binder audit chapter-html --vol3 --all
    ./binder/binder audit chapter-html --volume vol4 01_boundary
    ./binder/binder audit chapter-html --report

Ledger: books/_build/audit/chapter_html_audit.json
Table:  books/_build/audit/chapter_html_audit.md
Pages:  books/_build/html-audit/<vol>/<chapter>.html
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

SCRIPTS = REPO_ROOT / "binder" / "tools" / "audit"

HTML_ERROR_PATTERNS = [
    re.compile(r"NameError:", re.I),
    re.compile(r"KeyError:", re.I),
    re.compile(r"AttributeError:", re.I),
    re.compile(r"ModuleNotFoundError:", re.I),
    re.compile(r"Traceback \(most recent call last\)"),
    re.compile(r"Error rendering"),
]

HTML_MATH_RENDER_PATTERNS = [
    (
        "spaced ASCII multiplication",
        re.compile(r"\b\d[\d,]*(?:\.\d+)?\s+x\s+(?:\d|\$|USD|[A-Za-z_(])"),
    ),
    (
        "literal dollar-times",
        re.compile(r"\$\s*\\times\s*\$"),
    ),
    # An unclosed `$...` in a chapter leaves a dollar sign and broken math in the prose.
    # visible_text() leaves out rendered math, so MathJax's own `\(...\)` never matches.
    (
        "unrendered math delimiter",
        re.compile(r"\\\(|\\\)|\\\[|\\\]"),
    ),
    (
        # `)` deliberately excluded: "(bandwidth/$)" and "per 1M tokens ($)"
        # are legitimate currency parentheticals.
        "unrendered math: $ before symbol",
        re.compile(r"\$\s*[(=\\]"),
    ),
    (
        "unresolved crossref",
        re.compile(r"\?@(?:sec|fig|tbl|eq|lst|algo)-|(?<![\w./])@(?:sec|fig|tbl|eq|lst|algo)-[\w-]+"),
    ),
]


@dataclass
class HtmlResult(ChapterResult):
    """The record of one chapter's page. A check that did not run is None."""

    html: str = ""
    html_spurious_clean: bool | None = None
    html_error_hits: list[str] = field(default_factory=list)
    html_math_artifacts_clean: bool | None = None
    html_math_artifact_hits: list[str] = field(default_factory=list)
    lego_focal_ok: bool | None = None


def verify_chapter(volume: str, chapter: str, skip_build: bool = False) -> HtmlResult:
    """Check one chapter's source, build its page, and check the page.

    Whether each cell is near the prose that uses it is advice for a reviewer (see
    ``binder/docs/LEGO_CELLS.md``), so it is in the table and does not decide the status. With
    ``skip_build`` the page that the last run kept is checked instead, and the status is
    ``pending`` if there is none.
    """
    result, qmd = chapter_verify.start(HtmlResult, volume, chapter)
    if result.status == "skip":
        return result
    result.lego_focal_ok, message = _lego_focal(qmd)
    if result.lego_focal_ok is None:
        result.note("cell placement was not checked", message)

    kept = chapter_verify.BUILD_DIR / "html-audit" / volume / f"{result.chapter}.html"
    if skip_build:
        if not kept.is_file():
            result.notes += "no archived HTML (--skip-build)"
            return result
        result.build_ok = True
    else:
        options = (f"--{volume}", f"{volume}/{result.chapter}", "--skip-hygiene", "--skip-validate")
        site = chapter_verify.BUILD_DIR / f"html-{volume}" / "chapters" / result.chapter
        built = site / volume / f"{chapter}.html"
        if not chapter_verify.build(result, "html", options, [built]):
            return result
        kept.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(built, kept)

    result.html = str(kept.relative_to(REPO_ROOT))
    _check_page(result, kept)
    passed = (
        not result.html_error_hits
        and result.html_math_artifacts_clean
        and result.html_spurious_clean
        and result.lego_focal_ok is not None
        and result.prose_ok
        and result.registry_ok
    )
    result.status = "pass" if passed else "fail"
    if passed:
        result.notes = "OK — build, page, cells, and registry clean"
        if not result.lego_focal_ok:
            result.notes += f"; cell placement advice: {message}"
    return result


def _check_page(result: HtmlResult, page: Path) -> None:
    """Record the errors on a page."""
    html = page.read_text(encoding="utf-8", errors="replace")
    text, with_math = visible_text(html), visible_text(html, math=True)
    result.html_error_hits = [p.pattern for p in HTML_ERROR_PATTERNS if p.search(with_math)]
    if not text.strip():
        result.html_error_hits.append("the page has no text")
    result.html_math_artifact_hits = math_artifacts(text)
    result.html_math_artifacts_clean = not result.html_math_artifact_hits
    result.html_spurious_clean, spurious = _audit_spurious(page)
    if result.html_error_hits:
        result.note("html errors", result.html_error_hits)
    if result.html_math_artifact_hits:
        result.note("math artifacts", result.html_math_artifact_hits[:2])
    if not result.html_spurious_clean:
        result.note("spurious .0", spurious[:2])


def visible_text(html: str, math: bool = False) -> str:
    """Return the text of a page that readers see, on one line.

    Code and scripts are left out, and so is what MathJax and pseudocode.js will draw, unless
    ``math`` is true.
    """
    from bs4 import BeautifulSoup

    soup = BeautifulSoup(html, "html.parser")
    content = soup.find("main") or soup.body
    if not content:
        return ""
    for tag in content(["script", "style", "annotation", "mjx-assistive-mml", "pre", "code"]):
        tag.decompose()
    if not math:
        for tag in content.find_all(class_=re.compile(r"\bmath\b|pseudocode")):
            tag.decompose()
    return re.sub(r"\s+", " ", content.get_text(separator=" "))


def math_artifacts(text: str) -> list[str]:
    """Return up to ten pieces of unrendered math or unresolved references, with context."""
    return [
        f"{label}: {text[max(0, match.start() - 50) : match.end() + 50].strip()}"
        for label, pattern in HTML_MATH_RENDER_PATTERNS
        for match in pattern.finditer(text)
    ][:10]


def _audit_spurious(page: Path) -> tuple[bool, list[str]]:
    """Look for numbers with a needless ``.0``; return up to ten lines about them."""
    done = subprocess.run(
        [sys.executable, str(SCRIPTS / "fmt" / "audit_html.py"), str(page)],
        capture_output=True,
        text=True,
    )
    if done.returncode == 0 and "CLEAN" in done.stdout:
        return True, []
    return False, [line for line in (done.stdout or done.stderr).splitlines() if line.strip()][:10]


def _lego_focal(qmd: Path) -> tuple[bool | None, str]:
    """Run ``lego_focal_verify.py`` on a chapter; return its verdict and its summary.

    The verdict is None if the script did not finish.
    """
    done = subprocess.run(
        [sys.executable, str(SCRIPTS / "lego_focal_verify.py"), str(qmd)],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )
    if done.returncode == 0 and not done.stdout.strip():
        return True, "no inline Python refs"
    # It prints a summary and then each issue, so with all of them there it got to the end.
    summary = re.search(r"ok=\d+/\d+ .*issues=(\d+)", done.stdout)
    listed = len(re.findall(r"^  - ", done.stdout, re.M))
    if not summary or int(summary[1]) != listed or done.returncode not in (0, 1):
        return None, (done.stderr or done.stdout).strip()[-200:]
    return done.returncode == 0, summary[0]


AUDIT = Audit(
    kind="html",
    steps="Source checks → build HTML → scan the page for errors, unrendered math, and `.0`.",
    verify=verify_chapter,
    columns={
        "HTML": lambda c: mark(not c["html_error_hits"] if c["html"] else None),
        "Math": lambda c: mark(c["html_math_artifacts_clean"]),
        "Spurious": lambda c: mark(c["html_spurious_clean"]),
        "LEGO": lambda c: mark(c["lego_focal_ok"]),
    },
)


def main() -> int:
    """Run the audit from the command line."""
    return AUDIT.main(__doc__)


if __name__ == "__main__":
    raise SystemExit(main())
