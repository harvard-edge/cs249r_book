"""MLSysIM's unit conversions give the magnitudes that the book prints.

The tests catch, for example, a conversion that returns 312000000000000 where the book
shows 312.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterator

from binder.topics.check import Check, Finding
from binder.topics.mlsysim.program import failing_tests


def find_in_repo(root: Path) -> Iterator[tuple[str, Finding]]:
    """Report each unit conversion test that fails."""
    return failing_tests(root, ["tests/units/test_units_book_contract.py"], "unit_test")


CHECK = Check(
    group="units",
    name="physics",
    report_name="unit-tests",
    description="Physics engine unit conversion tests",
    find_in_repo=find_in_repo,
)
