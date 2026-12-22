"""What a check is, and the single loop that runs one over the book."""

from __future__ import annotations

import time
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import Callable, Iterable, Iterator, Sequence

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

    ``find`` reports problems on one page. ``skip`` lists path parts such as
    ``/frontmatter/`` whose pages are exempt. ``baseline`` names the entry in
    ``captions_baseline.json`` that forgives older violations, if any.
    ``report_name`` and ``description`` appear in results and ``--json``.
    """

    group: str
    name: str
    report_name: str
    description: str
    find: Callable[[Page], Iterable[Finding]]
    note: str = ""
    skip: tuple[str, ...] = ()
    baseline: str = ""
    default: bool = True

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
    issues: list[ValidationIssue] = []
    for file in files:
        path = display_path(file)
        if check.applies_to(path):
            issues.extend(_issues_on_page(check, file, path, read_text))
    if check.baseline and use_baseline:
        issues = within_baseline(issues, check.baseline)
    return ValidationRunResult(
        name=check.report_name,
        description=check.description,
        files_checked=len(files),
        issues=issues,
        elapsed_ms=int((time.time() - started) * 1000),
    )


def _issues_on_page(
    check: Check, file: Path, path: str, read_text: Callable[[Path], str]
) -> Iterator[ValidationIssue]:
    """Yield the check's findings, or one error if the check itself crashed."""
    try:
        for found in check.find(Page(path, read_text(file))):
            yield ValidationIssue(
                file=path,
                line=found.line,
                code=found.code,
                message=found.message,
                severity=found.severity,
                context=found.context,
                suggestion=found.suggestion,
            )
    except Exception as exc:  # a crash must fail the run, not pass the page
        yield ValidationIssue(
            file=path,
            line=0,
            code="checker_error",
            message=(
                f"The {check.name} check could not process this file "
                f"({type(exc).__name__}: {exc}); nothing after this point was checked."
            ),
            suggestion=(
                "Fix the file if it is malformed, otherwise fix the checker; reproduce with "
                f"./binder/binder check {check.group} --scope {check.name} --path <file>."
            ),
        )
