"""
Crash-safe reads and writes for the small state files tito keeps in ``.tito/``.

Why this exists: writing a JSON file in place leaves it truncated if the
process dies (Ctrl-C, full disk, power loss) halfway through. The next read then
fails and the old code treated that as "no data", so the next save quietly
erased everything the student had earned. These helpers write to a temporary
file and rename it over the old one, so a reader sees either the whole old file
or the whole new file, and they set an unreadable file aside before it can be
overwritten. ``locked`` serializes a read-modify-write across processes.
"""

from __future__ import annotations

import itertools
import json
import os
import shutil
import sys
import tempfile
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Iterator, Optional, Set, Tuple

_WARNED: Set[str] = set()


def warn_once(key: str, message: str) -> None:
    """Print a warning to stderr the first time ``key`` is seen in this process."""
    if key in _WARNED:
        return
    _WARNED.add(key)
    print(f"tito: {message}", file=sys.stderr)


def atomic_write_bytes(path: Path, content: bytes, mode_from: Optional[Path] = None) -> None:
    """Write ``content`` to ``path`` so an interruption never leaves a partial file.

    The bytes go to a temp file in the same directory, which then replaces
    ``path`` in one step (os.replace is atomic on POSIX and Windows). The temp
    file is created private (0600); ``mode_from`` gives it that file's
    permission bits instead.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(content)
            f.flush()
            os.fsync(f.fileno())
        if mode_from is not None:
            shutil.copymode(mode_from, tmp_name)
        os.replace(tmp_name, path)
    finally:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)


def atomic_write_text(path: Path, text: str) -> None:
    atomic_write_bytes(path, text.encode("utf-8"))


def atomic_copy(src: Path, dst: Path) -> None:
    """Copy ``src`` over ``dst`` so ``dst`` is always either the old file or the new one."""
    atomic_write_bytes(dst, Path(src).read_bytes(), mode_from=src)


def atomic_write_json(path: Path, data: Any) -> None:
    atomic_write_text(path, json.dumps(data, indent=2))


def read_json(path: Path) -> Tuple[Optional[Any], Optional[str]]:
    """Return (data, problem). problem is None when the file is fine or absent."""
    path = Path(path)
    if not path.exists():
        return None, None
    try:
        return json.loads(path.read_text(encoding="utf-8")), None
    except (OSError, ValueError) as e:
        return None, f"{path.name} can't be read ({type(e).__name__})"


def set_aside_unreadable(path: Path) -> Optional[Path]:
    """If ``path`` exists but can't be parsed, copy it to ``<name>.unreadable-<stamp>``.

    Call this before overwriting a state file. Returns the copy's path, or None
    if the file was fine or absent. Raises OSError if the copy could not be
    made: the caller must then not overwrite ``path``, because the damaged
    file would be the only copy of the student's record.
    """
    path = Path(path)
    if not path.exists() or read_json(path)[1] is None:
        return None
    backup = _claim_backup_name(path)
    try:
        shutil.copy2(path, backup)
    except BaseException:
        backup.unlink(missing_ok=True)  # don't leave an empty or partial "copy"
        raise
    return backup


def keep_copy(path: Path, content: bytes) -> Path:
    """Save ``content``, the bytes a caller just read from ``path``, as ``<name>.unreadable-<stamp>``.

    For callers that have already read and judged the file: copying the bytes
    they judged, rather than reading the file again, means a second read that
    happens to differ can't change what is kept. Raises OSError (leaving no
    partial copy) if the copy can't be written.
    """
    backup = _claim_backup_name(Path(path))
    try:
        backup.write_bytes(content)
    except BaseException:
        backup.unlink(missing_ok=True)
        raise
    return backup


def _claim_backup_name(path: Path) -> Path:
    """Create and return an empty, new ``<name>.unreadable-<stamp>[-N]`` file.

    Exclusive creation, so two damage events in the same second get -2, -3,
    ... instead of the second copy replacing the first.
    """
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    for n in itertools.count(1):
        backup = path.with_name(f"{path.name}.unreadable-{stamp}" + (f"-{n}" if n > 1 else ""))
        try:
            open(backup, "xb").close()
            return backup
        except FileExistsError:
            continue


@contextmanager
def locked(path: Path) -> Iterator[None]:
    """Hold an exclusive lock on ``<path>.lock`` for a read-modify-write of ``path``.

    Atomic writes stop a reader from seeing half a file, but two tito
    processes that both read, change, and write the same file can still lose
    one change. Wrap the whole read-modify-write in this. The OS drops the lock
    if the process dies, so a crash never leaves the file locked.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path.with_name(f"{path.name}.lock"), "a+b") as f:
        if os.name == "nt":
            import msvcrt
            f.seek(0)
            # LK_LOCK retries for about 10 s, then raises OSError.
            msvcrt.locking(f.fileno(), msvcrt.LK_LOCK, 1)
            try:
                yield
            finally:
                f.seek(0)
                msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl
            fcntl.flock(f.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(f.fileno(), fcntl.LOCK_UN)
