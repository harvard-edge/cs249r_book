"""
Timeout policy for non-interactive subprocess calls.
"""

import json
import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from tito.core import timeouts

# --- timeout policy ---

def test_timeout_env_override(monkeypatch):
    monkeypatch.setenv("TITO_TIMEOUT_NETWORK", "7")
    assert timeouts.timeout_for("NETWORK") == 7
    monkeypatch.setenv("TITO_TIMEOUT_NETWORK", "nonsense")
    assert timeouts.timeout_for("NETWORK") == 180
    monkeypatch.setenv("TITO_TIMEOUT_NETWORK", "-5")
    assert timeouts.timeout_for("NETWORK") == 180


def test_non_interactive_subprocess_calls_have_a_timeout():
    """Guard: no new untimed subprocess.run in the files covered by the policy."""
    import ast
    root = Path(__file__).parent.parent.parent / "tito"
    covered = [
        "commands/export_utils.py", "commands/setup.py", "commands/system/update.py",
        "commands/package/nbdev.py", "commands/nbgrader.py", "commands/module/workflow.py",
    ]
    missing = []
    for rel in covered:
        tree = ast.parse((root / rel).read_text(encoding="utf-8"))
        for n in ast.walk(tree):
            f = getattr(n, "func", None)
            if (isinstance(n, ast.Call) and isinstance(f, ast.Attribute) and f.attr == "run"
                    and getattr(f.value, "id", "") == "subprocess"
                    and not any(k.arg == "timeout" for k in n.keywords)):
                missing.append(f"{rel}:{n.lineno}")
    # workflow.py also launches Jupyter for the student; those are interactive by design.
    allowed = {m for m in missing if m.startswith("commands/module/workflow.py")}
    assert set(missing) - allowed == set(), f"subprocess.run without timeout: {sorted(set(missing) - allowed)}"


