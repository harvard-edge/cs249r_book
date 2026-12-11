#!/usr/bin/env python3
"""Run registry-migration CI gates (book sources, appendix cells, provenance)."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
MLSYSIM = (REPO / "mlsysim").resolve()


def _run(cmd: list[str], *, cwd: Path | None = None) -> int:
    """Echo ``cmd`` with a ``+`` prefix and run it, returning its exit code.

    ``cwd`` defaults to the repo root.
    """
    print("+", " ".join(cmd), flush=True)
    return subprocess.call(cmd, cwd=cwd or REPO)


def main() -> int:
    """Run every registry-migration gate in sequence and return 1 if any failed.

    Gates: the book registry-sources check, appendix LEGO cell verification,
    the strict mlsysim provenance audit, and the migration pytest files (run
    from the ``mlsysim`` directory). Later gates still run after a failure.
    """
    steps: list[tuple[str, list[str], Path | None]] = [
        ("book registry sources", [sys.executable, "binder/tools/audit/book_check_registry_sources.py"], REPO),
        ("appendix LEGO cells", [sys.executable, "binder/tools/audit/generate_appendix_constants.py", "--verify"], REPO),
        (
            "mlsysim provenance",
            [sys.executable, "-m", "mlsysim.tools.audit_provenance", "--scope", "all", "--strict"],
            MLSYSIM,
        ),
        (
            "pytest migration gates",
            [
                sys.executable,
                "-m",
                "pytest",
                str(MLSYSIM / "tests" / "registry" / "test_provenance.py"),
                str(MLSYSIM / "tests" / "registry" / "test_provenance_audit.py"),
                str(MLSYSIM / "tests" / "registry" / "test_constants_allowlist.py"),
                str(REPO / "binder" / "tests" / "test_appendix_constants.py"),
                str(REPO / "binder" / "tests" / "test_appendix_lineage.py"),
                str(REPO / "binder" / "tests" / "test_no_legacy_constant_refs.py"),
                str(REPO / "binder" / "tests" / "test_registry.py"),
                str(REPO / "binder" / "tests" / "test_mlsysim_registry_coverage.py"),
                "--no-cov",
                "-q",
            ],
            MLSYSIM,
        ),
    ]
    failed = 0
    for label, cmd, cwd in steps:
        print(f"\n=== {label} ===")
        if _run(cmd, cwd=cwd) != 0:
            failed += 1
    if failed:
        print(f"\n{failed} gate(s) failed")
        return 1
    print("\nAll registry migration gates passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
