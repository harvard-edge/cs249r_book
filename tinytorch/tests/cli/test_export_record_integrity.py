"""
A damaged .tito/exports.json must be kept, not silently erased.
"""

import json
import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from tito.commands.module import workflow

# --- export record ---

def test_damaged_export_record_is_kept_on_next_save(tmp_path):
    rec = tmp_path / ".tito" / workflow.EXPORT_RECORD_FILE
    rec.parent.mkdir()
    rec.write_text('{"modules": {"01"')
    assert workflow.load_export_records(tmp_path) == {}
    nb_dir = tmp_path / "modules" / "01_tensor"
    nb_dir.mkdir(parents=True)
    nb = nb_dir / "tensor.ipynb"
    nb.write_text(json.dumps({"cells": [{"cell_type": "code", "source": "#| export\nx = 1"}]}))
    workflow.record_module_export(tmp_path, "01_tensor")
    assert list(rec.parent.glob("exports.json.unreadable-*")), "damaged record was erased"
    assert "01" in workflow.load_export_records(tmp_path)


def _notebook(project, module):
    nb_dir = project / "modules" / module
    nb_dir.mkdir(parents=True)
    (nb_dir / f"{module.split('_', 1)[1]}.ipynb").write_text(json.dumps(
        {"cells": [{"cell_type": "code", "source": f"#| export\nx = '{module}'"}]}))


def test_failed_backup_leaves_damaged_record_untouched(tmp_path, monkeypatch):
    from tito.core import safe_io
    rec = tmp_path / ".tito" / workflow.EXPORT_RECORD_FILE
    rec.parent.mkdir()
    damaged = b'{"modules": {"01"'
    rec.write_bytes(damaged)
    _notebook(tmp_path, "01_tensor")

    def no_space(*a, **k):
        raise OSError("disk full")
    monkeypatch.setattr(safe_io.shutil, "copy2", no_space)
    workflow.record_module_export(tmp_path, "01_tensor")
    assert rec.read_bytes() == damaged


def test_concurrent_exports_keep_both_records(tmp_path, monkeypatch):
    """Two exports that read the record at the same moment must not drop one."""
    import threading
    from .lock_probe import LockProbe, finish, run_in_thread
    _notebook(tmp_path, "01_tensor")
    _notebook(tmp_path, "02_activations")
    probe = LockProbe().install(monkeypatch)
    first_inside = threading.Event()
    real_load = workflow.load_export_records

    def load(root):
        records = real_load(root)
        if threading.current_thread().name == "first" and probe.holds():
            first_inside.set()   # the first export has read the record under the lock...
            assert probe.waiting("second").wait(10), "the second export never tried for the lock"
        return records           # ...and writes it back only once the second is trying
    monkeypatch.setattr(workflow, "load_export_records", load)

    first = run_in_thread("first", workflow.record_module_export, tmp_path, "01_tensor")
    assert first_inside.wait(10)
    second = run_in_thread("second", workflow.record_module_export, tmp_path, "02_activations")
    finish(first, second)

    assert probe.log == ["first waits", "first holds", "second waits",
                         "first releases", "second holds", "second releases"]
    assert set(real_load(tmp_path)) == {"01", "02"}


def test_export_record_does_not_import_the_student_package(tmp_path, monkeypatch):
    """Importing tinytorch runs the student's exported code; recording an export must not."""
    import builtins
    _notebook(tmp_path, "01_tensor")
    imported = []
    real_import = builtins.__import__

    def watching_import(name, *args, **kwargs):
        imported.append(name)
        return real_import(name, *args, **kwargs)
    monkeypatch.setattr(builtins, "__import__", watching_import)
    workflow.record_module_export(tmp_path, "01_tensor")
    monkeypatch.undo()
    assert "tinytorch" not in imported
    assert "01" in workflow.load_export_records(tmp_path)
