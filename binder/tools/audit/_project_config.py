"""Bridge so binder/tools/audit/* can import binder.cli.core.project_config
even when run standalone with PYTHONPATH=binder/tools."""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from binder.cli.core.project_config import (  # noqa: E402, F401
    resolve_baseline_path,
    resolve_manifest_path,
    resolve_rule_path,
)
