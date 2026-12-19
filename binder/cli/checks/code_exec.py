"""
Execute Python blocks in QMD files to verify zero runtime errors.

This ensures every code cell in Quarto markdown runs cleanly under the
mlsysim environment without syntax errors, runtime exceptions, Pint unit
dimension mismatch, or failed check() invariant guards.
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
from typing import Dict, List, Optional, Tuple

_CACHE_VERSION = 1
_CACHE_FILENAME = "code_exec_v1.json"
_CACHE_MAX_ENTRIES = 2000
_CSV_LITERAL_RE = re.compile(r"""["']([^"'\n]+\.csv)["']""")
_MLSYSIM_TRACKED_EXTS = frozenset({".py", ".yaml", ".yml", ".json", ".csv"})

# In-process mirror of the on-disk clean-chapter cache keyed by (path, mtime_ns, size)
# so sweeping 89+ chapters in a single process avoids re-parsing JSON on every hit.
_MEM_CACHE_META: Optional[Tuple[str, int, int]] = None
_MEM_CACHE_KEYS: set[str] = set()


@dataclass
class CodeExecIssue:
    file: Path
    line: int
    block_index: int
    message: str
    context: str = ""


def _cache_disabled() -> bool:
    return os.environ.get("BINDER_NO_CACHE") == "1"


def _cache_path(repo_root: Path) -> Path:
    override = os.environ.get("BINDER_CACHE_DIR")
    base = Path(override) if override else (repo_root / ".cache" / "binder")
    return base / _CACHE_FILENAME


def _mlsysim_tree_digest(root_dir: Path) -> str:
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
        data = json.dumps({"version": _CACHE_VERSION, "clean_keys": existing}, separators=(",", ":"))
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


def check_code_exec(path: Path, text: str | None = None) -> List[CodeExecIssue]:
    """Execute all python blocks in a QMD file sequentially."""
    if text is None:
        try:
            text = path.read_text(encoding="utf-8")
        except Exception as exc:
            return [CodeExecIssue(file=path, line=1, block_index=0, message=f"Failed to read file: {exc}")]

    if "```{python}" not in text:
        return []

    lines = text.splitlines(keepends=True)
    in_cell = False
    cell_start_line = 0
    cell_lines: list[str] = []
    cells: list[tuple[int, str]] = []

    for lineno, line in enumerate(lines, 1):
        if line.startswith("```{python}"):
            in_cell = True
            cell_start_line = lineno
            cell_lines = []
        elif in_cell and line.startswith("```"):
            in_cell = False
            cells.append((cell_start_line, "".join(cell_lines)))
            cell_lines = []
        elif in_cell:
            cell_lines.append(line)

    if not cells:
        return []

    repo_root = Path(__file__).resolve().parents[3]
    use_cache = not _cache_disabled()
    cpath = _cache_path(repo_root) if use_cache else None
    cache_key: Optional[str] = None
    if use_cache and cpath is not None:
        cache_key = _chapter_cache_key(path, cells, repo_root)
        if cache_key in _load_clean_keys(cpath):
            return []

    issues: List[CodeExecIssue] = []
    scope: Dict = {}
    books_dir = repo_root / "books"
    mlsysim_dir = repo_root / "mlsysim"

    for p in (str(mlsysim_dir), str(repo_root)):
        if p not in sys.path:
            sys.path.insert(0, p)

    old_cwd = os.getcwd()
    os.environ.setdefault("MPLBACKEND", "Agg")

    try:
        os.chdir(books_dir if books_dir.is_dir() else repo_root)
        for idx, (lineno, block) in enumerate(cells):
            clean_lines = [line for line in block.splitlines() if not line.strip().startswith("#|")]
            code = "\n".join(clean_lines)
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                        exec(code, scope)
            except (Exception, SystemExit) as exc:
                first_code_line = next((l.strip() for l in clean_lines if l.strip()), "")
                issues.append(
                    CodeExecIssue(
                        file=path,
                        line=lineno,
                        block_index=idx,
                        message=f"Block {idx} failed: {type(exc).__name__}: {exc}",
                        context=first_code_line,
                    )
                )
                break  # Subsequent blocks in the file depend on earlier scope
    finally:
        plt_mod = sys.modules.get("matplotlib.pyplot")
        if plt_mod is not None:
            plt_mod.close("all")
        os.chdir(old_cwd)

    if not issues and use_cache and cpath is not None and cache_key is not None:
        _record_clean_key_atomic(cpath, cache_key)

    return issues
