
from pytest import approx
from scipy.stats import poisson

import mlsysim.engine.solvers.sandboxes as sandboxes
from mlsysim.core.units import Q_


def test_envelope_amortization():
    # Five fifteen-second calls become a single setup followed by fifteen seconds of work.
    r = sandboxes.EnvelopeAmortizationModel().solve(5, Q_(12, "s"), Q_(3, "s"), 0.2)
    assert r.per_call_total == Q_(75, "s")
    assert r.per_trajectory_total == Q_(27, "s")
    assert r.setup_saved == Q_(4 * 12, "s")
    assert r.reuse_speedup == approx(75 / 27)
    assert r.work_for_cap.to("s").magnitude == approx(4 * 12)


def test_workspace_provisioning():
    # Each copy takes five seconds versus half a second for the changed bytes.
    r = sandboxes.WorkspaceProvisioningModel().solve(
        3, Q_(20, "MB"), Q_(2, "MB"), Q_(4, "MB/s"), Q_(80, "kB"), Q_(4, "kB"), Q_(7, "byte")
    )
    assert r.full_copy_time.to("s").magnitude == approx(3 * 5)
    assert r.cow_time.to("s").magnitude == approx(3 * 0.5)
    assert r.file_copy == Q_(3 * 80, "kB")
    assert r.block_copy == Q_(3 * 4, "kB")
    assert r.logical_changes == Q_(3 * 7, "byte")


def test_sandbox_pool_reserve():
    # Twelve active guests share one base. Size spares above the Poisson 90th percentile.
    r = sandboxes.SandboxPoolReserveModel().solve(
        Q_(4, "1/s"), Q_(3, "s"), Q_(500, "ms"), Q_(8, "GB"), Q_(2, "GB"), Q_(3, "GB"), 0.1, 3, 2
    )
    spares = int(poisson.ppf(0.9, 2)) + 1
    assert r.reserve == spares
    assert r.reserve_miss == approx(poisson.sf(spares - 1, 2))
    assert r.slow_reserve == poisson.ppf(0.9, 4) + 1
    assert r.private_memory == Q_(96, "GB")
    assert r.pool_memory == Q_(8 + 24 + 3 * spares, "GB")
