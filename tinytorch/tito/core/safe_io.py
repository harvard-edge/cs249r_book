"""
Crash-safe reads and writes for the small state files tito keeps in ``.tito/``.

Why this exists: writing a JSON file in place leaves it truncated if the
process dies (Ctrl-C, full disk, power loss) halfway through. The next read then
fails and the old code treated that as "no data", so the next save quietly
erased everything the student had earned. These helpers write to a temporary
file and rename it over the old one, so a reader sees either the whole old file
or the whole new file, and they set an unreadable file aside before it can be
overwritten.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Any, Optional, Set, Tuple

_WARNED: Set[str] = set()


def warn_once(key: str, message: str) -> None:
    """Print a warning to stderr the first time ``key`` is seen in this process."""
    if key in _WARNED:
        return
    _WARNED.add(key)
    print(f"tito: {message}", file=sys.stderr)


def atomic_write_text(path: Path, text: str) -> None:
    """Write ``text`` to ``path`` so an interruption never leaves a partial file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_name, path)
    finally:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)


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
    if the file was fine, absent, or could not be copied.
    """
    path = Path(path)
    if not path.exists() or read_json(path)[1] is None:
        return None
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    backup = path.with_name(f"{path.name}.unreadable-{stamp}")
    try:
        shutil.copy2(path, backup)
    except OSError:
        return None
    return backup
