"""The multiple that a comparison row shows."""

import pytest

pytest.importorskip("marimo")
from mlsysim.labs.components import ComparisonRow  # noqa: E402


@pytest.mark.parametrize(
    "current, target, shown",
    [(100, 149, "1.49x"), (1, 1234, "1,234x"), (4, 1, "0.2500x"), (-10, -5, "0.5000x"), (0, 5, "undefined")],
)
def test_the_row_shows_the_target_as_a_multiple(current, target, shown):
    assert f">{shown}</span>" in ComparisonRow("Power", current, target, "W")
