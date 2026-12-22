"""What a check is, and the single loop that runs one over the book."""

from __future__ import annotations

import time
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import Callable, Iterable, Iterator, Optional, Sequence

from binder.cli.core.captions import within_baseline
from binder.cli.core.validation_types import ValidationIssue, ValidationRunResult


@dataclass(frozen=True)
class Page:
    """One source file as a check sees it: a book-relative path and its text."""

    path: str
    text: str

    @cached_property
    def lines(self) -> list[str]:
        """The page split into lines; index 0 is line 1."""
        return self.text.splitlines()


@dataclass(frozen=True)
class Finding:
    """One problem on a page. ``line`` is 1-based."""

    line: int
    code: str
    message: str
    context: str = ""
    suggestion: str = ""
    severity: str = "error"


@dataclass(frozen=True)
class Check:
    """One rule, run as ``binder check <group> --scope <name>``.

    Give it one of two functions. ``find`` reports problems on one page.
    ``find_across`` receives every page at once, for rules that compare pages,
    and yields each finding with the page it belongs to.

    ``skip`` lists path parts such as ``/frontmatter/`` whose pages are exempt.
    ``baseline`` names the entry in ``captions_baseline.json`` that forgives
    older violations. ``rule_file`` names the file in ``books/config/binder/rules``
    the check reads; when that file changes, the commit hook rechecks every page.
    ``report_name`` and ``description`` appear in results and ``--json``.
    """

    group: str
    name: str
    report_name: str
    description: str
    find: Optional[Callable[[Page], Iterable[Finding]]] = None
    find_across: Optional[Callable[[Sequence[Page]], Iterable[tuple[Page, Finding]]]] = None
    note: str = ""
    skip: tuple[str, ...] = ()
    baseline: str = ""
    rule_file: str = ""
    default: bool = True

    def __post_init__(self) -> None:
        """Reject a check that has neither function, or both."""
        if (self.find is None) == (self.find_across is None):
            raise ValueError(f"{self.group}:{self.name} needs exactly one of find, find_across")

    def applies_to(self, path: str) -> bool:
        """Return False for pages this check exempts."""
        normalized = "/" + path.replace("\\", "/")
        return not any(part in normalized for part in self.skip)


def run_check(
    check: Check,
    files: Sequence[Path],
    *,
    read_text: Callable[[Path], str],
    display_path: Callable[[Path], str],
    use_baseline: bool = True,
) -> ValidationRunResult:
    """Run ``check`` over ``files`` and return its result."""
    started = time.time()
    paths = [(file, display_path(file)) for file in files]
    pages = (Page(path, read_text(file)) for file, path in paths if check.applies_to(path))
    if check.find_across is not None:
        issues = list(_issues_across(check, list(pages)))
    else:
        issues = [issue for page in pages for issue in _issues_on(check, page)]
    if check.baseline and use_baseline:
        issues = within_baseline(issues, check.baseline)
    return ValidationRunResult(
        name=check.report_name,
        description=check.description,
        files_checked=len(files),
        issues=issues,
        elapsed_ms=int((time.time() - started) * 1000),
    )


def _issues_on(check: Check, page: Page) -> Iterator[ValidationIssue]:
    """Yield the check's findings on one page."""
    try:
        for found in check.find(page):
            yield _issue(page.path, found)
    except Exception as exc:  # a crash must fail the run, not pass the page
        yield _issue(page.path, _crash(check, exc, f"--path {page.path}"))


def _issues_across(check: Check, pages: Sequence[Page]) -> Iterator[ValidationIssue]:
    """Yield the findings of a check that compares pages."""
    try:
        for page, found in check.find_across(pages):
            yield _issue(page.path, found)
    except Exception as exc:  # a crash must fail the run, not pass the book
        yield _issue("(all pages)", _crash(check, exc, ""))


def _issue(path: str, found: Finding) -> ValidationIssue:
    """Attach a path to a finding."""
    return ValidationIssue(
        file=path,
        line=found.line,
        code=found.code,
        message=found.message,
        severity=found.severity,
        context=found.context,
        suggestion=found.suggestion,
    )


def _crash(check: Check, exc: Exception, target: str) -> Finding:
    """Describe a check that crashed."""
    return Finding(
        line=0,
        code="checker_error",
        message=(
            f"The {check.name} check crashed ({type(exc).__name__}: {exc}); "
            "nothing after this point was checked."
        ),
        suggestion=(
            "Fix the page if it is malformed, otherwise fix the check; reproduce with "
            f"./binder/binder check {check.group} --scope {check.name} {target}".rstrip()
        ),
    )
