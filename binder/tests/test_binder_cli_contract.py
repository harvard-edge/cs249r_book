import os
import subprocess
from pathlib import Path

from binder.cli.checks.cli_contract import CASES, run_contract


ROOT = Path(__file__).resolve().parents[2]


def test_binder_cli_contract_is_stable():
    violations = run_contract(ROOT)

    rendered = "\n".join(
        f"{v.code}: {v.message}\n{v.context}\n{v.suggestion}"
        for v in violations
    )
    assert not violations, rendered
    assert len(CASES) >= 10


def test_binder_concepts_is_retired_in_favor_of_taxonomy_cli():
    env = os.environ.copy()
    env["NO_COLOR"] = "1"
    proc = subprocess.run(
        [str(ROOT / "binder" / "binder"), "concepts", "check"],
        cwd=ROOT,
        env=env,
        text=True,
        capture_output=True,
        timeout=20,
        check=False,
    )
    assert proc.returncode == 1
    assert "./taxonomy/taxonomy" in (proc.stdout + proc.stderr)
