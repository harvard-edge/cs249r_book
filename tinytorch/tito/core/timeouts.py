"""
One place that decides how long tito waits for an outside program.

A subprocess with no timeout can hang forever on a dead network connection, a
credential prompt, or a stuck tool, and the student sees a frozen terminal.
Non-interactive subprocess calls in the student-facing commands use these
values; tests/cli/test_subprocess_timeouts.py lists the files it checks and
fails on any untimed call in them. Programs the student is meant to watch or
interact with (milestone scripts, Jupyter) deliberately have no limit.

Each value can be overridden with an environment variable, in seconds, for
slow machines or networks: ``TITO_TIMEOUT_NETWORK=600``.
"""

from __future__ import annotations

import os

_DEFAULTS = {
    "QUICK": 30,       # --version, listings, small local queries
    "CONVERT": 180,    # jupytext / nbconvert / nbdev on one module
    "NETWORK": 180,    # git clone / fetch
    "INSTALL": 600,    # creating a venv, pip install
    "TEST": 900,       # a module's tests or an autograde run (student code may loop forever)
}


def timeout_for(kind: str) -> int:
    """Seconds to wait for a ``kind`` of subprocess, honoring TITO_TIMEOUT_<KIND>."""
    default = _DEFAULTS[kind]
    raw = os.environ.get(f"TITO_TIMEOUT_{kind}")
    if raw:
        try:
            value = int(raw)
            if value > 0:
                return value
        except ValueError:
            pass
    return default


QUICK = timeout_for("QUICK")
CONVERT = timeout_for("CONVERT")
NETWORK = timeout_for("NETWORK")
INSTALL = timeout_for("INSTALL")
TEST = timeout_for("TEST")
