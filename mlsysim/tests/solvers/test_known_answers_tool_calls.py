from pytest import approx

import mlsysim.engine.solvers.tool_calls as subject
from mlsysim import Q_


def test_ToolkitGranularityModel():
    # Saving 80 tokens saves $4. Ten shell attempts cost $60 plus two $5 changes.
    r = subject.ToolkitGranularityModel().solve(
        3, 20, 40, 4, Q_(0.05, "USD/token"), Q_(10, "USD"), 0.8, 0.1, 0.5, 0.2, Q_(5, "USD")
    )
    assert r.saved_tokens == 80
    assert r.shell_cost_per_accepted_with_loss.m_as("USD") == approx(70 / 5)
    assert r.structured_cost_per_accepted_with_loss.m_as("USD") == approx(105 / 8)
