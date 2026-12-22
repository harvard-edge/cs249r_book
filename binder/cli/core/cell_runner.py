"""Run a page's Python cells and report the first one that fails.

A page that runs without error is remembered in ``.cache/binder``, so it is not run again
until its cells, its data files, or MLSysIM change. ``BINDER_NO_CACHE=1`` runs it anyway.
`cell_exec.py` runs cells to read the values they compute.
"""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import os
import re
import sys
import tempfile
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

from binder.cli.core.qmd import iter_fenced_blocks

_CACHE_VERSION = 1
_CACHE_FILENAME = "code_exec_v1.json"
_CACHE_MAX_ENTRIES = 2000
_CSV_LITERAL_RE = re.compile(r"""["']([^"'\n]+\.csv)["']""")
_MLSYSIM_TRACKED_EXTS = frozenset({".py", ".yaml", ".yml", ".json", ".csv"})

# In-process mirror of the on-disk clean-chapter cache keyed by (path, mtime_ns, size)
# so sweeping 89+ chapters in a single process avoids re-parsing JSON on every hit.
_MEM_CACHE_META: Optional[Tuple[str, int, int]] = None
_MEM_CACHE_KEYS: set[str] = set()


@dataclass(frozen=True)
class CellFailure:
    """The first cell on a page that raises an error. ``line`` is its opening fence."""

    line: int
    message: str
    context: str


def _cache_disabled() -> bool:
    """Return True when the user asked for a fresh run."""
    return os.environ.get("BINDER_NO_CACHE") == "1"


def _cache_path(repo_root: Path) -> Path:
    """Return the file that lists the pages known to run."""
    override = os.environ.get("BINDER_CACHE_DIR")
    base = Path(override) if override else (repo_root / ".cache" / "binder")
    return base / _CACHE_FILENAME


def _mlsysim_tree_digest(root_dir: Path) -> str:
    """Hash the name, size, and time of every MLSysIM source and data file."""
    h = hashlib.sha256()
    if not root_dir.is_dir():
        h.update(b"missing")
        return h.hexdigest()
    entries: List[Tuple[str, int, int]] = []
    root_str = str(root_dir)
    prefix_len = len(root_str) + 1
    for dirpath, dirnames, filenames in os.walk(root_str):
        dirnames[:] = sorted(d for d in dirnames if d != "__pycache__")
        for fname in filenames:
            dot = fname.rfind(".")
            if dot <= 0 or fname[dot:].lower() not in _MLSYSIM_TRACKED_EXTS:
                continue
            full = os.path.join(dirpath, fname)
            try:
                st = os.stat(full)
            except OSError:
                continue
            entries.append((full[prefix_len:], st.st_size, st.st_mtime_ns))
    entries.sort()
    for rel, size, mtime_ns in entries:
        h.update(f"{rel}:{size}:{mtime_ns}\n".encode("utf-8"))
    return h.hexdigest()


def _chapter_cache_key(
    path: Path,
    cells: List[Tuple[int, str]],
    repo_root: Path,
) -> str:
    """Content-addressed cache key covering Python version, mlsysim, cells, and chapter CSVs."""
    h = hashlib.sha256()
    h.update(sys.version.encode("utf-8"))
    h.update(b"\x00")
    try:
        h.update(Path(__file__).resolve().read_bytes())
    except OSError:
        pass
    h.update(b"\x00")
    h.update(_mlsysim_tree_digest(repo_root / "mlsysim" / "mlsysim").encode("utf-8"))
    h.update(b"\x00")
    h.update(str(path.resolve()).encode("utf-8"))
    h.update(b"\x00")

    csv_paths: set[Path] = set()
    data_dir = path.parent / "data"
    if data_dir.is_dir():
        for p in sorted(data_dir.glob("*.csv")):
            if p.is_file():
                csv_paths.add(p.resolve())

    books_dir = repo_root / "books"
    for _lineno, block in cells:
        h.update(block.encode("utf-8"))
        h.update(b"\x00")
        if ".csv" in block:
            for ref in _CSV_LITERAL_RE.findall(block):
                for base in (path.parent, books_dir, repo_root):
                    cand = base / ref
                    if cand.is_file():
                        csv_paths.add(cand.resolve())
                        break

    for csv_p in sorted(csv_paths):
        h.update(str(csv_p).encode("utf-8"))
        h.update(b"\x01")
        try:
            h.update(csv_p.read_bytes())
        except OSError:
            h.update(b"<unreadable>")
        h.update(b"\x00")

    return h.hexdigest()


def _load_clean_keys(path: Path) -> set[str]:
    """Return the keys of the pages known to run."""
    global _MEM_CACHE_META, _MEM_CACHE_KEYS
    try:
        st = path.stat()
    except OSError:
        _MEM_CACHE_META = None
        _MEM_CACHE_KEYS = set()
        return set()
    meta = (str(path), st.st_mtime_ns, st.st_size)
    if _MEM_CACHE_META == meta:
        return _MEM_CACHE_KEYS
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(payload, dict) and payload.get("version") == _CACHE_VERSION:
            entries = payload.get("clean_keys")
            if isinstance(entries, list):
                keys = {k for k in entries if isinstance(k, str)}
                _MEM_CACHE_META = meta
                _MEM_CACHE_KEYS = keys
                return keys
    except (OSError, ValueError, TypeError):
        pass
    _MEM_CACHE_META = meta
    _MEM_CACHE_KEYS = set()
    return set()


def _record_clean_key_atomic(path: Path, cache_key: str) -> None:
    """Add a key to the cache file in one step, so parallel runs never see half a file."""
    global _MEM_CACHE_META, _MEM_CACHE_KEYS
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        existing: List[str] = []
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(payload, dict) and payload.get("version") == _CACHE_VERSION:
                raw = payload.get("clean_keys")
                if isinstance(raw, list):
                    existing = [k for k in raw if isinstance(k, str)]
        except (OSError, ValueError, TypeError):
            existing = []
        if cache_key not in existing:
            existing.append(cache_key)
        if len(existing) > _CACHE_MAX_ENTRIES:
            existing = existing[-_CACHE_MAX_ENTRIES:]
        content = {"version": _CACHE_VERSION, "clean_keys": existing}
        data = json.dumps(content, separators=(",", ":"))
        fd, tmp_name = tempfile.mkstemp(prefix=".code_exec_", suffix=".tmp", dir=str(path.parent))
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(data)
            os.replace(tmp_name, path)
        except Exception:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            raise
        try:
            st = path.stat()
            _MEM_CACHE_META = (str(path), st.st_mtime_ns, st.st_size)
            _MEM_CACHE_KEYS = set(existing)
        except OSError:
            _MEM_CACHE_META = None
    except OSError:
        pass


def first_failure(path: Path, text: str) -> Optional[CellFailure]:
    """Run the cells of the page at *path* in order, stopping at the first that fails."""
    blocks = [b for b in iter_fenced_blocks(text) if b.info.startswith("{python}")]
    cells = [(block.start_line, block.body) for block in blocks]
    if not cells:
        return None
    repo_root = Path(__file__).resolve().parents[3]
    if _cache_disabled():
        return _run(cells, repo_root)
    cache, key = _cache_path(repo_root), _chapter_cache_key(path, cells, repo_root)
    if key in _load_clean_keys(cache):
        return None
    failure = _run(cells, repo_root)
    if failure is None:
        _record_clean_key_atomic(cache, key)
    return failure


def _run(cells: List[Tuple[int, str]], repo_root: Path) -> Optional[CellFailure]:
    """Run cells in one namespace from ``books/``, with their output hidden."""
    for folder in (str(repo_root / "mlsysim"), str(repo_root)):
        if folder not in sys.path:
            sys.path.insert(0, folder)
    os.environ.setdefault("MPLBACKEND", "Agg")
    namespace: dict = {}
    started_in = os.getcwd()
    try:
        os.chdir(repo_root / "books")
        for index, (line, code) in enumerate(cells):
            try:
                with (
                    warnings.catch_warnings(),
                    contextlib.redirect_stdout(io.StringIO()),
                    contextlib.redirect_stderr(io.StringIO()),
                ):
                    warnings.simplefilter("ignore")
                    exec(code, namespace)
            except (Exception, SystemExit) as exc:
                # Later cells use what this one defines, so running them says nothing.
                source = (text.strip() for text in code.splitlines())
                first = next((text for text in source if text and not text.startswith("#|")), "")
                message = f"Block {index} failed: {type(exc).__name__}: {exc}"
                return CellFailure(line, message, first)
        return None
    finally:
        pyplot = sys.modules.get("matplotlib.pyplot")
        if pyplot is not None:
            pyplot.close("all")
        os.chdir(started_in)
