"""Test requirements shared across MLSysIM domains."""

from pathlib import Path

import pytest

# PEP 517 source distributions have a root PKG-INFO. A missing repository
# fixture in a checkout must still fail its integration test.
requires_repository = pytest.mark.skipif(
    (Path(__file__).resolve().parents[1] / "PKG-INFO").is_file(),
    reason="requires the MLSysBook repository and its sibling curriculum sources",
)
