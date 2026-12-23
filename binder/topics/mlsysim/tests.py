"""The tests that guard MLSysIM's registry pass.

They cover what may be a constant, duplicate specifications, sources for every value, and
the book's appendix tables and registry paths.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterator

from binder.topics.check import Check, Finding
from binder.topics.mlsysim.program import failing_tests

_TESTS = (  # relative to mlsysim/
    "tests/registry/test_constants_allowlist.py",
    "tests/registry/test_registry_no_duplicate_specs.py",
    "tests/registry/test_provenance_audit.py",
    "tests/registry/test_book_anchors.py",
    "../binder/tests/tools/test_appendix_constants.py",
    "../binder/tests/tools/test_appendix_lineage.py",
    "../binder/tests/repo/test_no_legacy_constant_refs.py",
    "../binder/tests/book/test_mlsysim_registry_coverage.py",
)


def find_in_repo(root: Path) -> Iterator[tuple[str, Finding]]:
    """Report each registry test that fails."""
    return failing_tests(root, _TESTS, "registry_pytest")


CHECK = Check(
    group="registry",
    name="tests",
    report_name="registry-tests",
    description="mlsysim registry pytest gates",
    find_in_repo=find_in_repo,
    note="mlsysim pytest registry gate tests",
)
