"""Independent examples for tool calls."""

import pytest

from mlsysim.physics.tool_calls import calc_integration_adapters


def test_calc_integration_adapters():
    result = calc_integration_adapters(3, 5)
    # Three hosts each need five direct links. A shared protocol needs one endpoint each.
    assert result == pytest.approx((15, 8))
