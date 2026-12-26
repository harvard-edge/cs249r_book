"""What a check is, and the single loop that runs one over the book."""

from __future__ import annotations

import re
import shutil
import time
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, Mapping, Optional, Sequence

from binder.cli.core.captions import within_baseline
from binder.cli.core.qmd import iter_qmd_files
from binder.cli.core.validation_types import ValidationIssue, ValidationRunResult


@dataclass(frozen=True)
class Page:
    """One source file as a check sees it: a book-relative path and its text.

    ``file`` is where it is on disk. Tests that give only text leave it out.
    """

    path: str
    text: str
    file: Optional[Path] = None

    @cached_property
    def lines(self) -> list[str]:
        """The page split into lines; index 0 is line 1."""
        return self.text.splitlines()

    @property
    def root(self) -> Path:
        """The folder that ``path`` starts from: ``books/``, or a file's own folder outside it."""
        if self.file is None:
            raise ValueError(f"{self.path} was not read from disk")
        if Path(self.path).is_absolute():
            return self.file.parent
        return self.file.parents[len(Path(self.path).parts) - 1]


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

    Give it one of four functions. ``find(page)`` reports problems on one page.
    ``find_across(pages)`` receives every page at once, for rules that compare
    pages. ``find_in_volume(pages, volume)`` reports problems on ``pages`` and may
    read the rest of their volume, for rules such as "defined once per volume".
    These two yield each finding with the page it belongs to. ``find_in_repo(root)`` is
    for rules that are not about pages, such as "these tests pass". It receives the
    repository's folder, and yields each finding with the path of a file.

    ``skip`` lists path parts such as ``/frontmatter/`` whose pages are exempt.
    ``baseline`` names the entry in ``captions_baseline.json`` that forgives
    older violations. ``rule_file`` names the configuration file the check reads,
    in ``books/config/binder/rules`` unless it is a path from the repository; when that
    file changes, the commit hook rechecks every page. ``suffix`` is the type of file the
    check reads, or a tuple of types; ``.html`` means the built site. A ``binary`` check
    opens ``page.file`` itself, and its pages have no text.
    ``needs`` names a program the check runs; without it, the check fails and says so.
    ``guide`` is the path of a document that explains the rule.
    ``with_options`` receives the command-line options by name, such as ``strict``, and
    returns the form of the check that they ask for.
    ``report_name`` and ``description`` appear in results and ``--json``.
    """

    group: str
    name: str
    report_name: str
    description: str
    find: Optional[Callable[[Page], Iterable[Finding]]] = None
    find_across: Optional[Callable[[Sequence[Page]], Iterable[tuple[Page, Finding]]]] = None
    find_in_volume: Optional[
        Callable[[Sequence[Page], Sequence[Page]], Iterable[tuple[Page, Finding]]]
    ] = None
    find_in_repo: Optional[Callable[[Path], Iterable[tuple[str, Finding]]]] = None
    note: str = ""
    guide: str = ""
    skip: tuple[str, ...] = ()
    baseline: str = ""
    rule_file: str | tuple[str, ...] = ""
    suffix: str | tuple[str, ...] = ".qmd"
    binary: bool = False
    needs: str = ""
    default: bool = True
    with_options: Optional[Callable[[Mapping[str, Any]], Check]] = None

    def __post_init__(self) -> None:
        """Reject a check that does not have exactly one function."""
        functions = (self.find, self.find_across, self.find_in_volume, self.find_in_repo)
        if sum(function is not None for function in functions) != 1:
            raise ValueError(f"{self.group}:{self.name} needs exactly one find function")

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
    """Run a check that reads pages over ``files`` and return its result."""
    started = time.time()
    files = [file for file in files if check.applies_to(display_path(file))]
    missing = bool(check.needs) and shutil.which(check.needs) is None
    if missing:
        files = []

    def open_page(file: Path) -> Page:
        return Page(display_path(file), "" if check.binary else read_text(file), file)

    def load(some: Iterable[Path]) -> list[Page]:
        return [open_page(file) for file in some]

    if missing:
        issues = [_issue("(environment)", _not_installed(check.needs))]
    elif check.find is not None:
        issues = [
            issue
            for file in files
            for issue in _issues_on(check, display_path(file), lambda: open_page(file))
        ]
    elif check.find_across is not None:
        issues = list(_issues_across(check, lambda: check.find_across(load(files))))
    else:
        issues = []
        for root, members in _by_volume(files).items():
            others = iter_qmd_files(root) if root else members
            volume = [file for file in others if check.applies_to(display_path(file))]
            issues += _issues_across(
                check, lambda: check.find_in_volume(load(members), load(volume))
            )
    if check.baseline and use_baseline:
        issues = within_baseline(issues, check.baseline)
    return _result(check, len(files), issues, started)


def run_repo_check(check: Check, root: Path) -> ValidationRunResult:
    """Run a check of the repository at ``root`` and return its result."""
    started = time.time()
    if check.needs and shutil.which(check.needs) is None:
        return _result(check, 0, [_issue("(environment)", _not_installed(check.needs))], started)
    issues = []
    try:
        for path, found in check.find_in_repo(root):
            issues.append(_issue(path, found, check.guide))
    except Exception as exc:  # a crash must fail the run, not pass the repository
        issues.append(_issue("(repository)", _crash(check, exc, "")))
    return _result(check, 1, issues, started)


def _result(
    check: Check, files_checked: int, issues: list[ValidationIssue], started: float
) -> ValidationRunResult:
    """Describe a finished run."""
    return ValidationRunResult(
        name=check.report_name,
        description=check.description,
        files_checked=files_checked,
        issues=issues,
        elapsed_ms=int((time.time() - started) * 1000),
    )


def _issues_on(check: Check, path: str, open_page: Callable[[], Page]) -> Iterator[ValidationIssue]:
    """Yield the check's findings on one page."""
    try:
        for found in check.find(open_page()):
            yield _issue(path, found, check.guide)
    except Exception as exc:  # a crash or unreadable file must fail the run, not pass
        yield _issue(path, _crash(check, exc, f"--path {path}"))


def _by_volume(files: Iterable[Path]) -> dict[Optional[Path], list[Path]]:
    """Group files by the ``volN`` folder they are in, or None for files outside one."""
    groups: dict[Optional[Path], list[Path]] = {}
    for file in files:
        root = next((p for p in file.parents if re.fullmatch(r"vol\d+", p.name)), None)
        groups.setdefault(root, []).append(file)
    return groups


def _issues_across(
    check: Check, search: Callable[[], Iterable[tuple[Page, Finding]]]
) -> Iterator[ValidationIssue]:
    """Yield the findings of a check that compares pages."""
    try:
        for page, found in search():
            yield _issue(page.path, found, check.guide)
    except Exception as exc:  # a crash must fail the run, not pass the book
        yield _issue("(all pages)", _crash(check, exc, ""))


def _issue(path: str, found: Finding, guide: str = "") -> ValidationIssue:
    """Attach a path to a finding."""
    return ValidationIssue(
        file=path,
        line=found.line,
        code=found.code,
        message=found.message,
        severity=found.severity,
        context=found.context,
        suggestion=found.suggestion,
        rule_doc=guide,
    )


def _not_installed(program: str) -> Finding:
    """Describe a check that could not run because it needs a program."""
    return Finding(
        line=0,
        code=f"{program}_missing",
        message=f"{program} is not available, so this scope could not run.",
        suggestion=f"Install {program}, then rerun.",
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
