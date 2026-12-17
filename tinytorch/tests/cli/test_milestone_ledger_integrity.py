"""
A truncated .tito/milestones.json must be kept, not silently erased.
"""

import json
import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from tito.core import milestone_tracker

# --- milestones ledger ---

def test_truncated_milestone_file_is_kept_not_erased(tmp_path):
    """A truncated milestones.json used to load as empty and be overwritten silently."""
    path = tmp_path / milestone_tracker.MILESTONES_FILENAME
    path.write_text('{"schema_version": 2, "completed_milestones": ["0')
    data = milestone_tracker.load(tmp_path)
    assert data["completed_milestones"] == []
    assert milestone_tracker.save(tmp_path, data) is True
    kept = list(tmp_path.glob(f"{milestone_tracker.MILESTONES_FILENAME}.unreadable-*"))
    assert len(kept) == 1, "the damaged file must be preserved before it is overwritten"
    assert json.loads(path.read_text())["completed_milestones"] == []


def test_milestone_save_reports_failure(tmp_path):
    blocker = tmp_path / "file"
    blocker.write_text("x")
    assert milestone_tracker.save(blocker / "sub", {}) is False


