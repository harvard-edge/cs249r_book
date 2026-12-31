"""
Milestone completion ledger: the one place that decides what "complete" means.

A milestone is a sequence of parts (scripts). Some parts are required, some
are optional extensions. The ledger in ``.tito/milestones.json`` records the
outcome of every part a student runs, and a milestone counts as complete only
when every one of its required parts has a recorded pass, from this run or an
earlier one.

Why per-part records: earlier versions recorded the whole milestone as soon
as *any* run exited 0, so ``tito milestone run 03`` marked Milestone 03 done
after the XOR part alone, and ``run 06 --part 2`` marked 06 done without
Part 1 ever running (2026-09-29 release audit).

File format (schema 2) adds two keys to the historical layout::

    "schema_version": 2,
    "part_results": {
        "03": {
            "1": {"status": "passed", "timestamp": "...", "passed_at": "..."},
            "2": {"status": "failed", "timestamp": "..."}
        }
    }

``status``/``timestamp`` describe the latest run of that part; ``passed_at``
is present only once the part has passed at least once. ``completed_milestones``
and ``completion_dates`` keep their old meaning, but are written only by
:func:`record_part_result` when the completion rule is satisfied. Every write
goes through :func:`_update_ledger` (lock, read once, change, write).

Legacy files (no ``schema_version``) are read without crashing and without
inventing part passes. A legacy completion is kept only for a milestone that
has a single script, because the old code could record those only after that
one script exited 0. Legacy completions of multi-part milestones are moved to
``unverified_legacy_completions`` and must be re-earned by running the
required parts.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .safe_io import atomic_write_json, keep_copy, locked, warn_once

SCHEMA_VERSION = 2
MILESTONES_FILENAME = "milestones.json"


def _registry() -> Dict[str, Dict[str, Any]]:
    from ..commands.milestone import MILESTONE_SCRIPTS  # lazy: avoid import cycle
    return MILESTONE_SCRIPTS


def _empty() -> Dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "completed_milestones": [],
        "completion_dates": {},
        "unlocked_milestones": [],
        "unlock_dates": {},
        "total_unlocked": 0,
        "achievements": [],
        "part_results": {},
    }


def part_count(milestone: Dict[str, Any]) -> int:
    """Number of runnable parts (a single-script milestone has one)."""
    return len(milestone["scripts"]) if "scripts" in milestone else 1


def required_parts(milestone: Dict[str, Any]) -> List[int]:
    """Sorted 1-based part numbers that must pass for the milestone to count."""
    return sorted(milestone.get("required_parts", [1]))


def part_name(milestone: Dict[str, Any], part: int) -> str:
    if "scripts" in milestone and 1 <= part <= len(milestone["scripts"]):
        return milestone["scripts"][part - 1]["name"]
    return milestone.get("name", f"Part {part}")


_LIST_KEYS = ("completed_milestones", "unlocked_milestones", "achievements")
_DICT_KEYS = ("completion_dates", "unlock_dates", "part_results")


def _structure_problem(data: Any) -> Optional[str]:
    """Why parsed JSON is not a ledger tito could have written, or None.

    Missing keys and the legacy (pre-schema) layout are not problems:
    normalize() upgrades those on purpose. A key of the wrong type is damage,
    and normalize() would replace it with an empty value.
    """
    if not isinstance(data, dict):
        return "is not a JSON object"
    for key in _LIST_KEYS:
        if key in data and not isinstance(data[key], list):
            return f"has a malformed {key}"
    for key in _DICT_KEYS:
        if key in data and not isinstance(data[key], dict):
            return f"has a malformed {key}"
    return None


def normalize(data: Any) -> Dict[str, Any]:
    """Return a schema-2 ledger from whatever was on disk (never raises)."""
    base = _empty()
    if not isinstance(data, dict):
        return base
    merged = dict(base)
    merged.update(data)
    for key in _LIST_KEYS:
        if not isinstance(merged.get(key), list):
            merged[key] = []
    for key in _DICT_KEYS:
        if not isinstance(merged.get(key), dict):
            merged[key] = {}

    if data.get("schema_version") is None:
        registry = _registry()
        kept, unverified = [], list(merged.get("unverified_legacy_completions", []))
        for mid in merged["completed_milestones"]:
            milestone = registry.get(mid) if isinstance(mid, str) else None
            if milestone is not None and part_count(milestone) == 1:
                kept.append(mid)
            elif mid not in unverified:
                unverified.append(mid)
        merged["completed_milestones"] = kept
        if unverified:
            merged["unverified_legacy_completions"] = unverified
        merged["schema_version"] = SCHEMA_VERSION
    return merged


def _read(path: Path) -> Tuple[Any, str, Optional[bytes], str]:
    """Read the ledger once: ``(parsed, status, content, reason)``.

    status is "ok", "absent", "io" (the file exists but could not be read:
    nothing about its contents is known), or "damaged" (read, but not valid
    JSON or not a valid ledger; ``content`` holds the exact bytes read).
    """
    try:
        content = path.read_bytes()
    except FileNotFoundError:
        return None, "absent", None, ""
    except OSError as e:
        return None, "io", None, f"can't be read ({type(e).__name__})"
    try:
        parsed = json.loads(content.decode("utf-8"))
    except ValueError as e:  # includes UnicodeDecodeError and JSONDecodeError
        return None, "damaged", content, f"can't be read ({type(e).__name__})"
    problem = _structure_problem(parsed)
    if problem:
        return parsed, "damaged", content, problem
    return parsed, "ok", content, ""


def load(tito_dir: Path) -> Dict[str, Any]:
    """Read and normalize ``<tito_dir>/milestones.json`` (unreadable -> empty).

    For reading only. Writers go through :func:`_update_ledger`, which reads
    the file itself, under the lock.
    """
    path = Path(tito_dir) / MILESTONES_FILENAME
    raw, status, _, reason = _read(path)
    if status == "io":
        warn_once(f"milestones:{path}",
                  f"{path.name} {reason}, so milestone progress isn't shown or saved until it can be.")
    elif status == "damaged":
        warn_once(
            f"milestones:{path}",
            f"{path.name} {reason}, so milestone progress isn't being tracked. "
            "The next save keeps a copy of the damaged file next to it.")
    return normalize(raw)


def _write(path: Path, data: Dict[str, Any], damaged: Optional[bytes]) -> bool:
    """Write the ledger atomically, first keeping ``damaged`` (the bytes it replaces) if given."""
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        if damaged is not None:
            kept = keep_copy(path, damaged)  # raises rather than lose the only copy
            warn_once(f"milestones-kept:{kept}", f"kept a copy of the damaged milestone file at {kept.name}")
        atomic_write_json(path, data)
        return True
    except OSError as e:
        warn_once(f"milestones-save:{e}", f"could not save {MILESTONES_FILENAME}: {e}")
        return False


def passed_parts(data: Dict[str, Any], milestone_id: str) -> List[int]:
    results = data.get("part_results", {}).get(milestone_id, {})
    passed = []
    for key, record in results.items():
        if isinstance(record, dict) and record.get("passed_at"):
            try:
                passed.append(int(key))
            except ValueError:
                continue
    return sorted(passed)


def missing_required_parts(data: Dict[str, Any], milestone_id: str) -> List[int]:
    milestone = _registry()[milestone_id]
    have = set(passed_parts(data, milestone_id))
    return [p for p in required_parts(milestone) if p not in have]


def is_complete(data: Dict[str, Any], milestone_id: str) -> bool:
    """Complete under the per-part rule (``completed_milestones`` is kept in step)."""
    return milestone_id in data.get("completed_milestones", [])


def completed_ids(data: Dict[str, Any]) -> List[str]:
    return list(data.get("completed_milestones", []))


def _update_ledger(tito_dir: Path, change) -> Tuple[Dict[str, Any], bool, Dict[str, Any]]:
    """Apply ``change`` to the ledger and save it, all under the ledger lock.

    Every writer of milestones.json goes through here, so two tito processes
    (a `milestone run` and a `module complete`, say) never drop each other's
    update, and a damaged ledger is always set aside before it is replaced.
    ``change(data)`` edits ``data`` in place and returns a dict of results for
    the caller, or None if it changed nothing (then nothing is written).
    Returns ``(data, saved, results)``.
    """
    path = Path(tito_dir) / MILESTONES_FILENAME
    try:
        with locked(path):
            # One read decides everything below; nothing reads the file again.
            raw, status, content, reason = _read(path)
            if status == "io":
                # Contents unknown: writing now could replace valid progress.
                warn_once(f"milestones-read:{path}",
                          f"{MILESTONES_FILENAME} {reason}, so nothing was saved")
                return normalize(None), False, {}
            data = normalize(raw)
            results = change(data)
            if results is None:
                return data, True, {}
            return data, _write(path, data, content if status == "damaged" else None), results
    except OSError as e:  # the lock itself (e.g. .tito/ not writable)
        warn_once(f"milestones-lock:{e}", f"could not save {MILESTONES_FILENAME}: {e}")
        return load(tito_dir), False, {}


def record_part_result(tito_dir: Path, milestone_id: str, part: int, passed: bool,
                       now: Optional[str] = None) -> Dict[str, Any]:
    """Persist one part's outcome and re-evaluate completion.

    Returns the updated ledger, ``saved`` (bool: the outcome reached disk), and
    ``newly_completed`` (bool, never True unless saved) so the caller can tell
    "the part passed" apart from "the pass was recorded".
    """
    now = now or datetime.now().isoformat()

    def change(data: Dict[str, Any]) -> Dict[str, Any]:
        parts = data["part_results"].setdefault(milestone_id, {})
        record = dict(parts.get(str(part), {}))
        record["status"] = "passed" if passed else "failed"
        record["timestamp"] = now
        if passed:
            record["passed_at"] = now
        parts[str(part)] = record

        newly_completed = False
        if not is_complete(data, milestone_id) and not missing_required_parts(data, milestone_id):
            data["completed_milestones"].append(milestone_id)
            data["completion_dates"][milestone_id] = now
            legacy = data.get("unverified_legacy_completions")
            if legacy and milestone_id in legacy:
                legacy.remove(milestone_id)
            _mark_unlocked(data, milestone_id, now)
            newly_completed = True
        return {"newly_completed": newly_completed}

    data, saved, results = _update_ledger(tito_dir, change)
    return {"data": data, "saved": saved,
            "newly_completed": saved and results.get("newly_completed", False)}


def record_unlocks(tito_dir: Path, milestone_ids: List[str],
                   now: Optional[str] = None) -> Dict[str, Any]:
    """Mark milestones as unlocked (runnable) unless already unlocked or complete.

    Returns the ledger, ``saved``, and ``newly_unlocked`` (the ids this call
    added). Nothing is written when there is nothing new.
    """
    now = now or datetime.now().isoformat()

    def change(data: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        new = [m for m in milestone_ids
               if m not in data["unlocked_milestones"] and m not in data["completed_milestones"]]
        if not new:
            return None
        for milestone_id in new:
            _mark_unlocked(data, milestone_id, now)
        return {"newly_unlocked": new}

    data, saved, results = _update_ledger(tito_dir, change)
    return {"data": data, "saved": saved, "newly_unlocked": results.get("newly_unlocked", [])}


def _mark_unlocked(data: Dict[str, Any], milestone_id: str, now: str) -> None:
    if milestone_id not in data["unlocked_milestones"]:
        data["unlocked_milestones"].append(milestone_id)
        data["unlock_dates"][milestone_id] = now
        data["total_unlocked"] = len(data["unlocked_milestones"])
