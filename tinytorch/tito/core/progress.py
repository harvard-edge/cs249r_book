"""The student's progress record, .tito/progress.json: one reader, one writer.

Every command that asks "which modules are done?" should go through here, so
they all agree. The record a command gets is always clean: module IDs are
two-digit strings of real modules ("01"), with no duplicates, whatever the
file says ("1", "01_tensor", "99", or junk). A file that can't be used at all
(bad JSON, the wrong shape) reads as an empty record, and read_progress() says
why, so `tito system health` can report it and save_progress() can keep a copy
before replacing it (#2229 follow-ups).
"""

from __future__ import annotations

import json
import os
import re
import shutil
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Optional, Tuple

from .modules import curriculum_mapping, student_notebook_path

PROGRESS_FILE = Path(".tito") / "progress.json"
_ID_LISTS = ("started_modules", "completed_modules")
_ID_FIELDS = ("last_worked", "last_completed")


def empty_progress() -> dict:
    return {
        "started_modules": [],
        "completed_modules": [],
        "last_worked": None,
        "last_completed": None,
        "completion_dates": {},  # {"01": "<ISO time>"}, for completed modules only
        "last_updated": None,
    }


def module_id(entry) -> Optional[str]:
    """"01" for a real module given as "1", "01", 1 or "01_tensor"; None otherwise."""
    if isinstance(entry, bool) or not isinstance(entry, (int, str)):
        return None
    prefix = str(entry).split("_", 1)[0]
    # isascii(): str.isdigit() also accepts "²", which int() rejects; the length
    # cap keeps int() away from huge digit strings (it refuses past 4,300 digits).
    if not (prefix.isascii() and prefix.isdigit() and len(prefix) <= 3):
        return None
    candidate = f"{int(prefix):02d}"
    # The curriculum's modules, not src/'s: a missing folder must not erase progress.
    return candidate if candidate in curriculum_mapping() else None


def missing_prerequisites(mid: str, completed) -> list:
    """The modules before `mid` that are not complete yet: each module needs every earlier one."""
    return [m for m in sorted(curriculum_mapping()) if m < mid and m not in completed]


def rebuild_order(targets, completed) -> list:
    """The modules to (re)complete, in order, so every target ends up complete.

    That is the targets plus any earlier module not complete yet: after Module
    01 is reset, rebuilding 02 first would be refused (see missing_prerequisites).
    """
    if not targets:
        return []
    return sorted(set(targets) | set(missing_prerequisites(max(targets), completed)))


def complete_command(project_root: Path, mid: str) -> str:
    """How to complete a module from where the student is: start it first if its notebook is gone."""
    if student_notebook_path(project_root, curriculum_mapping()[mid]).exists():
        return f"tito module complete {mid}"
    return f"tito module start {mid}, then tito module complete {mid}"


def first_open_module(record: dict) -> Optional[str]:
    """The first module not complete ("03"), or None when every module is."""
    return next((m for m in sorted(curriculum_mapping()) if m not in record["completed_modules"]), None)


def next_step(project_root: Path, record: dict) -> Optional[str]:
    """The command to run next, or None when every module is complete.

    Modules unlock in order, so it is always about the first module not complete:
    complete it if the student started it, else start it.
    """
    first_open = first_open_module(record)
    if first_open is None:
        return None
    if first_open in record["started_modules"] or first_open == record["last_worked"]:
        return complete_command(project_root, first_open)
    return f"tito module start {first_open}"


def is_iso_time(value: object) -> bool:
    """Whether a recorded time is one. Sync uploads these, so nothing else may pass."""
    # fromisoformat() alone also accepts a bare date and any separator, such as "2026-01-01X12:00".
    if not isinstance(value, str) or not re.match(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}", value, re.ASCII):
        return False
    try:
        datetime.fromisoformat(value)
    except ValueError:
        return False
    return True


def _clean(data: dict) -> dict:
    """The record with every module reference normalized and unknown ones dropped."""
    record = {**empty_progress(), **data}
    for key in _ID_LISTS:
        ids = []
        for entry in record[key]:
            mid = module_id(entry)
            if mid and mid not in ids:
                ids.append(mid)
        record[key] = ids
    for key in _ID_FIELDS:
        record[key] = module_id(record[key]) if record[key] is not None else None
    dates = record["completion_dates"] if isinstance(record["completion_dates"], dict) else {}
    record["completion_dates"] = {
        module_id(entry): when for entry, when in dates.items()
        if module_id(entry) in record["completed_modules"] and is_iso_time(when)
    }
    return record


def read_progress(project_root: Path) -> Tuple[dict, Optional[str]]:
    """Return (clean record, problem). problem is None when the file is fine or absent."""
    progress_file = Path(project_root) / PROGRESS_FILE
    if not progress_file.exists():
        return empty_progress(), None
    restore = "Restore it from a backup, or delete it to start the record again"
    try:
        data = json.loads(progress_file.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        return empty_progress(), (
            f".tito/progress.json can't be read ({type(e).__name__}), so your "
            f"completed modules aren't being tracked. {restore}.")
    if not (isinstance(data, dict)
            and all(isinstance(data.get(key, []), list) for key in _ID_LISTS)):
        return empty_progress(), (
            ".tito/progress.json is not in the expected format, so your completed "
            f"modules aren't being tracked. {restore}.")
    return _clean(data), None


def save_progress(project_root: Path, record: dict, console) -> bool:
    """Write the record. Returns False (after telling the student why) if it couldn't."""
    from rich.markup import escape

    tito_dir = Path(project_root) / ".tito"
    progress_file = tito_dir / "progress.json"
    try:
        tito_dir.mkdir(parents=True, exist_ok=True)
        # Never overwrite a record we could not read without keeping it: the
        # caller got an empty stand-in, so writing now would erase every
        # completed module. If the copy fails, nothing is written.
        if read_progress(project_root)[1]:
            stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
            backup = tito_dir / f"progress.json.unreadable-{stamp}"
            shutil.copy2(progress_file, backup)
            console.print(
                f"[yellow]⚠️  .tito/progress.json could not be read; kept a copy at {backup.name}[/yellow]")
        record = {**record, "last_updated": datetime.now().isoformat()}
        # Write a uniquely named temp file and rename it over the old record:
        # an interrupted save leaves the previous record intact, and two tito
        # processes saving at once can't publish each other's half-written file
        # (the later save wins).
        fd, tmp_name = tempfile.mkstemp(dir=tito_dir, prefix="progress.", suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(record, f, indent=2)
            os.replace(tmp_name, progress_file)
        finally:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)
        return True
    except Exception as e:
        console.print(f"[red]❌ Could not save .tito/progress.json: {escape(str(e))}[/red]")
        return False
