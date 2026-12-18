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


def test_failed_backup_raises_and_leaves_no_placeholder(tmp_path, monkeypatch):
    """A copy that fails must not look like 'nothing to back up' (returning None)."""
    target = tmp_path / "state.json"
    target.write_bytes(b'{"half": ')

    def no_space(*a, **k):
        raise OSError("disk full")
    monkeypatch.setattr(safe_io.shutil, "copy2", no_space)
    with pytest.raises(OSError):
        safe_io.set_aside_unreadable(target)
    assert target.read_bytes() == b'{"half": '
    assert [p.name for p in tmp_path.iterdir()] == ["state.json"], "empty backup left behind"


def test_two_damage_events_in_one_second_keep_both_copies(tmp_path, monkeypatch):
    """Backup names have one-second resolution; the second must not replace the first."""
    from datetime import datetime as real_datetime

    class FrozenClock(real_datetime):
        @classmethod
        def now(cls, tz=None):
            return real_datetime(2026, 12, 18, 12, 0, 0)
    monkeypatch.setattr(safe_io, "datetime", FrozenClock)

    target = tmp_path / "state.json"
    target.write_text('{"first": ')
    first = safe_io.set_aside_unreadable(target)
    target.write_text('{"second": ')
    second = safe_io.set_aside_unreadable(target)
    target.write_text('{"third": ')
    third = safe_io.set_aside_unreadable(target)

    assert len({first, second, third}) == 3
    assert third.name.endswith("-3")
    kept = sorted(p.read_text() for p in tmp_path.glob("state.json.unreadable-*"))
    assert kept == ['{"first": ', '{"second": ', '{"third": ']


def test_locked_serializes_a_read_modify_write(tmp_path):
    """While one holder has the lock, another waits instead of interleaving."""
    import threading
    import time
    target = tmp_path / "state.json"
    events = []

    def holder(name, hold):
        with safe_io.locked(target):
            events.append(f"{name} in")
            time.sleep(hold)
            events.append(f"{name} out")

    a = threading.Thread(target=holder, args=("a", 0.3))
    a.start()
    time.sleep(0.05)  # let a take the lock first
    b = threading.Thread(target=holder, args=("b", 0))
    b.start()
    a.join(); b.join()
    assert events == ["a in", "a out", "b in", "b out"]
