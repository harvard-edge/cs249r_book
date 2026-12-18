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


def test_failed_backup_leaves_damaged_ledger_untouched(tmp_path, monkeypatch):
    """If the damaged file can't be copied aside, saving must not overwrite it."""
    from tito.core import safe_io
    path = tmp_path / milestone_tracker.MILESTONES_FILENAME
    damaged = b'{"schema_version": 2, "completed_milestones": ["01", "0'
    path.write_bytes(damaged)

    def no_space(*a, **k):
        raise OSError("disk full")
    monkeypatch.setattr(safe_io.shutil, "copy2", no_space)
    assert milestone_tracker.save(tmp_path, milestone_tracker.load(tmp_path)) is False
    assert path.read_bytes() == damaged


def test_record_part_result_reports_unsaved_pass(tmp_path, monkeypatch):
    """A pass that never reached disk must not be reported as a new completion."""
    def no_space(*a, **k):
        raise OSError("disk full")
    monkeypatch.setattr(milestone_tracker, "atomic_write_json", no_space)
    result = milestone_tracker.record_part_result(tmp_path, "01", 1, True)
    assert result["saved"] is False
    assert result["newly_completed"] is False
    assert not (tmp_path / milestone_tracker.MILESTONES_FILENAME).exists()
