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


def test_locked_excludes_a_second_holder_in_the_same_process(tmp_path):
    from .lock_probe import LockProbe, finish, run_in_thread
    target = tmp_path / "state.json"
    probe = LockProbe()
    first_inside = threading.Event()

    def first():
        with probe.locked(target):
            first_inside.set()
            # Hold the lock until the second thread is about to try for it.
            assert probe.waiting("second").wait(10), "the second thread never tried for the lock"

    def second():
        with probe.locked(target):
            pass

    t1 = run_in_thread("first", first)
    assert first_inside.wait(10)
    t2 = run_in_thread("second", second)
    finish(t1, t2)
    assert probe.log == ["first waits", "first holds", "second waits",
                         "first releases", "second holds", "second releases"]


def test_locked_excludes_another_process(tmp_path):
    """The lock is an OS file lock, so it also holds against a separate tito process."""
    from .lock_probe import LockProbe, finish, run_in_thread
    target = tmp_path / "state.json"
    holder_log = tmp_path / "holder-log"
    tito_root = str(Path(__file__).parent.parent.parent)
    holder = subprocess.Popen(
        [sys.executable, "-c",
         "import sys; sys.path.insert(0, sys.argv[1])\n"
         "from pathlib import Path\n"
         "from tito.core.safe_io import locked\n"
         "log = Path(sys.argv[3])\n"
         "with locked(Path(sys.argv[2])):\n"
         "    log.write_text('holds\\n')\n"
         "    sys.stdin.readline()\n"
         "    log.write_text('holds\\nreleases\\n')\n",
         tito_root, str(target), str(holder_log)],
        stdin=subprocess.PIPE, text=True)
    try:
        deadline = time.monotonic() + 20
        while not holder_log.exists():
            assert holder.poll() is None, "the holder process exited early"
            assert time.monotonic() < deadline, "the holder process never took the lock"
            time.sleep(0.05)
        probe = LockProbe()
        seen_when_acquired = []

        def contender():
            with probe.locked(target):
                seen_when_acquired.append(holder_log.read_text())

        thread = run_in_thread("contender", contender)
        assert probe.waiting("contender").wait(10)
        holder.stdin.write("go\n")   # only now may the holder let go
        holder.stdin.flush()
        assert holder.wait(10) == 0
        finish(thread)
        assert probe.log == ["contender waits", "contender holds", "contender releases"]
        assert seen_when_acquired == ["holds\nreleases\n"], "took a lock another process held"
    finally:
        if holder.poll() is None:
            holder.kill()


@pytest.mark.skipif(os.name == "nt", reason="Windows keeps only a read-only bit")
def test_atomic_copy_keeps_the_source_permissions(tmp_path):
    """The temp file starts private (0600); the copy must end up with the source's bits, as copy2 did."""
    src, dst = tmp_path / "src.sh", tmp_path / "dst.sh"
    src.write_text("echo hi\n")
    src.chmod(0o755)
    dst.write_text("old\n")
    dst.chmod(0o644)
    safe_io.atomic_copy(src, dst)
    assert dst.read_text() == "echo hi\n"
    assert dst.stat().st_mode & 0o777 == 0o755
