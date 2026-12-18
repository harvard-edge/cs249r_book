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


# --- unlock bookkeeping from `tito module complete` ---

def _workflow(root, completed):
    import io
    from rich.console import Console
    from tito.commands.module.workflow import ModuleWorkflowCommand
    from tito.core.config import CLIConfig
    (root / ".tito").mkdir(exist_ok=True)
    (root / ".tito" / "progress.json").write_text(json.dumps({"completed_modules": completed}))
    cmd = ModuleWorkflowCommand(CLIConfig.from_project_root(root))
    cmd.console = Console(file=io.StringIO(), force_terminal=False, color_system=None, width=200)
    return cmd


def test_unlock_on_damaged_ledger_keeps_a_copy_and_says_so(tmp_path, capsys):
    """Unlocking used to load a damaged ledger as {} and write over it."""
    cmd = _workflow(tmp_path, ["01", "02", "03"])
    path = tmp_path / ".tito" / milestone_tracker.MILESTONES_FILENAME
    damaged = b'{"schema_version": 2, "completed_milestones": ["01", "0'
    path.write_bytes(damaged)
    cmd._check_milestone_unlocks("03_layers")
    kept = list(path.parent.glob(f"{milestone_tracker.MILESTONES_FILENAME}.unreadable-*"))
    assert [k.read_bytes() for k in kept] == [damaged], "the damaged ledger must be preserved"
    assert "kept a copy of the damaged milestone file" in capsys.readouterr().err
    assert "01" in json.loads(path.read_text())["unlocked_milestones"]


def test_unlock_with_failed_backup_leaves_ledger_and_announces_nothing(tmp_path, monkeypatch):
    from tito.core import safe_io
    cmd = _workflow(tmp_path, ["01", "02", "03"])
    path = tmp_path / ".tito" / milestone_tracker.MILESTONES_FILENAME
    damaged = b'{"completed_milestones": ["01'
    path.write_bytes(damaged)

    def no_space(*a, **k):
        raise OSError("disk full")
    monkeypatch.setattr(safe_io.shutil, "copy2", no_space)
    cmd._check_milestone_unlocks("03_layers")
    assert path.read_bytes() == damaged
    out = cmd.console.file.getvalue()
    assert "could not update .tito/milestones.json" in out
    assert "Milestone ready to run" not in out


def test_concurrent_unlock_and_part_result_both_survive(tmp_path, monkeypatch):
    """`module complete` unlocking while `milestone run` records a part: neither is lost."""
    import threading
    cmd = _workflow(tmp_path, ["01", "02", "03"])
    tito_dir = tmp_path / ".tito"
    recorder_loaded, release = threading.Event(), threading.Event()
    real_load = milestone_tracker.load

    def load(d):
        data = real_load(d)
        if threading.current_thread().name == "recorder":
            recorder_loaded.set()           # the recorder has read the ledger...
            assert release.wait(10)         # ...and holds on before writing it back
        return data
    monkeypatch.setattr(milestone_tracker, "load", load)

    recorder = threading.Thread(name="recorder", target=milestone_tracker.record_part_result,
                                args=(tito_dir, "02", 1, True))
    unlocker = threading.Thread(name="unlocker", target=cmd._check_milestone_unlocks, args=("03_layers",))
    recorder.start()
    assert recorder_loaded.wait(10)
    unlocker.start()
    unlocker.join(0.5)   # without the shared lock the unlocker finishes here and is then overwritten
    release.set()
    recorder.join(10)
    unlocker.join(10)
    assert not recorder.is_alive() and not unlocker.is_alive(), "a writer hung"

    ledger = json.loads((tito_dir / milestone_tracker.MILESTONES_FILENAME).read_text())
    assert ledger["part_results"]["02"]["1"]["status"] == "passed"
    assert "01" in ledger["unlocked_milestones"], "the unlock was lost"
