"""Show problems on the page of a GitHub Actions run."""

from __future__ import annotations

import os


def annotate(file: str, line: int, code: str, message: str, severity: str = "error") -> None:
    """Print one problem in the form that GitHub shows. Outside GitHub Actions, do nothing."""
    if os.environ.get("GITHUB_ACTIONS") != "true":
        return
    level = "error" if severity == "error" else "warning"
    where = f"file={file}" + (f",line={line}" if line > 0 else "")
    text = message.replace("%", "%25").replace("\r", "%0D").replace("\n", "%0A")
    print(f"::{level} {where},title={code}::{text}")
