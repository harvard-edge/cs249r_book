"""
Tests for the crash-safe write helpers in tito.core.safe_io.
"""

import json
import os
import subprocess
import sys
import threading
import time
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


def _try_lock_in_thread(target):
    """Start a thread that takes the lock; returns (thread, acquired_event, release_event)."""
    acquired, release = threading.Event(), threading.Event()

    def contender():
        with safe_io.locked(target):
            acquired.set()
            release.wait(10)
    t = threading.Thread(target=contender, daemon=True)
    t.start()
    return t, acquired, release


def test_locked_excludes_a_second_holder_in_the_same_process(tmp_path):
    target = tmp_path / "state.json"
    first, first_in, first_release = _try_lock_in_thread(target)
    assert first_in.wait(10)
    second, second_in, second_release = _try_lock_in_thread(target)
    assert not second_in.wait(0.5), "two holders were inside the lock at once"
    first_release.set()
    assert second_in.wait(15), "the lock was never handed over"
    second_release.set()
    for t in (first, second):
        t.join(10)
        assert not t.is_alive()


def test_locked_excludes_another_process(tmp_path):
    """The lock is an OS file lock, so it also holds against a separate tito process."""
    target = tmp_path / "state.json"
    ready = tmp_path / "holder-ready"
    tito_root = str(Path(__file__).parent.parent.parent)
    holder = subprocess.Popen(
        [sys.executable, "-c",
         "import sys; sys.path.insert(0, sys.argv[1])\n"
         "from pathlib import Path\n"
         "from tito.core.safe_io import locked\n"
         "with locked(Path(sys.argv[2])):\n"
         "    Path(sys.argv[3]).write_text('x')\n"
         "    sys.stdin.readline()\n",
         tito_root, str(target), str(ready)],
        stdin=subprocess.PIPE, text=True)
    try:
        deadline = time.monotonic() + 20
        while not ready.exists():
            assert holder.poll() is None, "the holder process exited early"
            assert time.monotonic() < deadline, "the holder process never took the lock"
            time.sleep(0.05)
        contender, acquired, release = _try_lock_in_thread(target)
        assert not acquired.wait(0.5), "took a lock another process holds"
        holder.stdin.write("go\n")
        holder.stdin.flush()
        assert holder.wait(10) == 0
        assert acquired.wait(15), "the lock was not released when the holder exited"
        release.set()
        contender.join(10)
        assert not contender.is_alive()
    finally:
        if holder.poll() is None:
            holder.kill()
