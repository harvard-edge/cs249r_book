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

def _fail_backup_copies(monkeypatch):
    """Make every attempt to write a ``*.unreadable-*`` copy fail, however it is written."""
    import shutil
    real_write_bytes = Path.write_bytes

    def no_space(*a, **k):
        raise OSError("disk full")

    def write_bytes(self, data):
        if ".unreadable-" in self.name:
            raise OSError("disk full")
        return real_write_bytes(self, data)
    monkeypatch.setattr(shutil, "copy2", no_space)
    monkeypatch.setattr(Path, "write_bytes", write_bytes)


def test_truncated_milestone_file_is_kept_not_erased(tmp_path):
    """A truncated milestones.json used to load as empty and be overwritten silently."""
    path = tmp_path / milestone_tracker.MILESTONES_FILENAME
    damaged = b'{"schema_version": 2, "completed_milestones": ["0'
    path.write_bytes(damaged)
    assert milestone_tracker.load(tmp_path)["completed_milestones"] == []
    assert milestone_tracker.record_part_result(tmp_path, "01", 1, False)["saved"] is True
    kept = list(tmp_path.glob(f"{milestone_tracker.MILESTONES_FILENAME}.unreadable-*"))
    assert [k.read_bytes() for k in kept] == [damaged], "the damaged file must be preserved"
    assert json.loads(path.read_text())["completed_milestones"] == []


def test_milestone_save_reports_failure(tmp_path):
    blocker = tmp_path / "file"
    blocker.write_text("x")
    assert milestone_tracker.record_part_result(blocker / "sub", "01", 1, True)["saved"] is False


def test_failed_backup_leaves_damaged_ledger_untouched(tmp_path, monkeypatch):
    """If the damaged file can't be copied aside, saving must not overwrite it."""
    path = tmp_path / milestone_tracker.MILESTONES_FILENAME
    damaged = b'{"schema_version": 2, "completed_milestones": ["01", "0'
    path.write_bytes(damaged)
    _fail_backup_copies(monkeypatch)
    assert milestone_tracker.record_part_result(tmp_path, "01", 1, True)["saved"] is False
    assert path.read_bytes() == damaged


def test_transient_read_failure_never_overwrites_the_ledger(tmp_path, monkeypatch):
    """First read fails (e.g. a sync tool holds the file), the next succeeds: the
    valid ledger must not be replaced by one built from an empty stand-in."""
    path = tmp_path / milestone_tracker.MILESTONES_FILENAME
    good = json.dumps({"schema_version": 2, "completed_milestones": ["01"],
                       "unlocked_milestones": ["01"], "part_results": {"01": {"1": {
                           "status": "passed", "timestamp": "t", "passed_at": "t"}}}}).encode()
    path.write_bytes(good)
    reads = []
    real_bytes, real_text = Path.read_bytes, Path.read_text

    def flaky(real):
        def read(self, *a, **k):
            if self == path:
                reads.append(1)
                if len(reads) == 1:
                    raise PermissionError("file is busy")
            return real(self, *a, **k)
        return read
    monkeypatch.setattr(Path, "read_bytes", flaky(real_bytes))
    monkeypatch.setattr(Path, "read_text", flaky(real_text))
    result = milestone_tracker.record_part_result(tmp_path, "02", 1, True)
    assert result["saved"] is False
    assert path.read_bytes() == good, "valid progress was overwritten"


def test_valid_json_with_a_malformed_ledger_is_kept_before_rewrite(tmp_path):
    """Well-formed JSON whose part_results is a list would be normalized to {}: keep the original."""
    path = tmp_path / milestone_tracker.MILESTONES_FILENAME
    odd = json.dumps({"schema_version": 2, "completed_milestones": ["01"],
                      "part_results": [["01", 1, "passed"]]}).encode()
    path.write_bytes(odd)
    assert milestone_tracker.record_unlocks(tmp_path, ["02"])["saved"] is True
    kept = list(tmp_path.glob(f"{milestone_tracker.MILESTONES_FILENAME}.unreadable-*"))
    assert [k.read_bytes() for k in kept] == [odd]


def test_legacy_ledger_is_upgraded_without_a_backup(tmp_path):
    """The pre-schema layout is upgraded on purpose; that is not damage."""
    path = tmp_path / milestone_tracker.MILESTONES_FILENAME
    path.write_text(json.dumps({"completed_milestones": ["01"], "unlocked_milestones": ["01"]}))
    assert milestone_tracker.record_unlocks(tmp_path, ["02"])["saved"] is True
    assert not list(tmp_path.glob(f"{milestone_tracker.MILESTONES_FILENAME}.unreadable-*"))
    assert json.loads(path.read_text())["schema_version"] == milestone_tracker.SCHEMA_VERSION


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
    cmd = _workflow(tmp_path, ["01", "02", "03"])
    path = tmp_path / ".tito" / milestone_tracker.MILESTONES_FILENAME
    damaged = b'{"completed_milestones": ["01'
    path.write_bytes(damaged)
    _fail_backup_copies(monkeypatch)
    cmd._check_milestone_unlocks("03_layers")
    assert path.read_bytes() == damaged
    out = cmd.console.file.getvalue()
    assert "could not update .tito/milestones.json" in out
    assert "Milestone ready to run" not in out


def test_concurrent_unlock_and_part_result_both_survive(tmp_path, monkeypatch):
    """`module complete` unlocking while `milestone run` records a part: neither is lost."""
    import threading
    from .lock_probe import LockProbe, finish, run_in_thread
    cmd = _workflow(tmp_path, ["01", "02", "03"])
    tito_dir = tmp_path / ".tito"
    probe = LockProbe().install(monkeypatch, milestone_tracker)
    recorder_inside = threading.Event()
    real_normalize = milestone_tracker.normalize

    def normalize(raw):
        if threading.current_thread().name == "recorder" and probe.holds():
            recorder_inside.set()   # the recorder has read the ledger under the lock...
            assert probe.waiting("unlocker").wait(10), "the unlocker never tried for the lock"
        return real_normalize(raw)  # ...and writes it back only once the unlocker is trying
    monkeypatch.setattr(milestone_tracker, "normalize", normalize)

    recorder = run_in_thread("recorder", milestone_tracker.record_part_result, tito_dir, "02", 1, True)
    assert recorder_inside.wait(10)
    unlocker = run_in_thread("unlocker", cmd._check_milestone_unlocks, "03_layers")
    finish(recorder, unlocker)

    assert probe.log == ["recorder waits", "recorder holds", "unlocker waits",
                         "recorder releases", "unlocker holds", "unlocker releases"]
    ledger = json.loads((tito_dir / milestone_tracker.MILESTONES_FILENAME).read_text())
    assert ledger["part_results"]["02"]["1"]["status"] == "passed"
    assert "01" in ledger["unlocked_milestones"], "the unlock was lost"
