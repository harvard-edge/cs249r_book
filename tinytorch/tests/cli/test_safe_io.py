"""
Tests for the crash-safe write helpers in tito.core.safe_io.
"""

import json
import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from tito.core import safe_io

# --- safe_io ---

def test_atomic_write_failure_keeps_old_file(tmp_path, monkeypatch):
    """A crash during a write must leave the previous file whole, not truncated."""
    target = tmp_path / "state.json"
    safe_io.atomic_write_json(target, {"v": 1})

    def boom(*a, **k):
        raise OSError("disk full")
    monkeypatch.setattr(safe_io.os, "replace", boom)
    with pytest.raises(OSError):
        safe_io.atomic_write_json(target, {"v": 2})
    assert json.loads(target.read_text()) == {"v": 1}
    assert [p.name for p in tmp_path.iterdir()] == ["state.json"], "temp file leaked"


def test_set_aside_unreadable_keeps_a_copy(tmp_path):
    target = tmp_path / "state.json"
    target.write_text('{"half": ')
    kept = safe_io.set_aside_unreadable(target)
    assert kept is not None and kept.read_text() == '{"half": '
    good = tmp_path / "good.json"
    good.write_text("{}")
    assert safe_io.set_aside_unreadable(good) is None


