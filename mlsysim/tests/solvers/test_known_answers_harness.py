
from pytest import approx

import mlsysim.engine.solvers.harness as harness
from mlsysim.core.units import Q_


def test_approval_escrow():
    # Three cohorts of four repairs hold leases. Approval consumes five of fourteen minutes.
    r = harness.ApprovalEscrowModel().solve(
        Q_(4, "1/min"), Q_(3, "min"), Q_(2, "GiB"), Q_(6, "1/min"), Q_(2, "min"), Q_(5, "min"), Q_(7, "min")
    )
    assert r.held == 12
    assert r.retained_memory == Q_(12 * 2, "GiB")
    assert r.remediation_held == 6 * 5
    assert r.time_to_mitigate == Q_(14, "min")
    assert r.approval_share == approx(5 / 14)
