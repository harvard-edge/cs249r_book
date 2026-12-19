"""Resolve source selections once, before any Binder checks run.

Code and JSON accept explicit files or a directory. Figure checks and other
specialized groups consume their own positional arguments. Only PDF checks
support a selection of multiple volumes, resolved by the PDF runner.
"""

from __future__ import annotations

from argparse import Namespace
from pathlib import Path
import subprocess

try:
    from ..core.discovery import VOLUME_DIRS
except ImportError:  # pragma: no cover - alternate import layouts
    try:
        from core.discovery import VOLUME_DIRS
    except ImportError:
        from binder.cli.core.discovery import VOLUME_DIRS

VOLUME_FLAGS = ("vol1", "vol2", "vol3", "vol4", "tinytorch")
DIRECT_SUFFIXES = {"code": ".qmd", "json": ".json"}
BATCH_GROUPS = frozenset({"code"})


def expand_qmd_roots(roots: list[Path]) -> list[Path]:
    """Expand validated .qmd files and directories into deduplicated target files."""
    files: list[Path] = []
    for root in roots:
        if root.is_file():
            if root.suffix == ".qmd":
                files.append(root)
        elif root.is_dir():
            files.extend(sorted(p for p in root.rglob("*.qmd") if is_chapter_qmd(p)))
    return list(dict.fromkeys(files))


def is_chapter_qmd(path: Path) -> bool:
    """Exclude Quarto scaffolding and partials within the manuscript tree."""
    if path.name.startswith("index-vol") or path.stem in {"index", "404"}:
        return False
    if path.parent.name in VOLUME_DIRS or "_shelved" in path.name:
        return False
    # A checkout may itself live under an underscored build or review folder.
    for part in reversed(path.parts[:-1]):
        if part == "books":
            break
        if part.startswith("_") or (part.startswith("vol") and part not in VOLUME_DIRS):
            return False
    return True


def _has_input(root: Path, suffix: str) -> bool:
    """Use the same eligibility test as the runner, excluding manuscript partials."""
    return any(
        path.is_file() and (suffix != ".qmd" or is_chapter_qmd(path))
        for path in root.rglob(f"*{suffix}")
    )


def _staged_deleted_paths(repo_root: Path) -> set[Path]:
    """Return resolved paths staged for git deletion under *repo_root*, or empty set."""
    if not (repo_root / ".git").exists():
        return set()
    try:
        proc = subprocess.run(
            ["git", "diff", "--cached", "--diff-filter=D", "--name-only", "-z"],
            cwd=repo_root,
            capture_output=True,
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return set()
    if proc.returncode != 0 or not proc.stdout:
        return set()
    return {
        (repo_root / entry).resolve()
        for entry in proc.stdout.decode("utf-8", errors="surrogateescape").split("\0")
        if entry
    }


def check_roots(book_dir: Path, ns: Namespace) -> list[Path]:
    """Validate a selection in the order given, stopping at the first eligible input per root."""
    volumes = [flag for flag in VOLUME_FLAGS if getattr(ns, flag, False)]
    if ns.subcommand != "pdf" and len(volumes) > 1:
        raise ValueError("Select one volume per check or omit volume flags to scan all volumes")

    if ns.subcommand == "pre-commit":
        if getattr(ns, "all_files", False):
            return [book_dir]
        if ns.files:
            repo_root = book_dir.parent if book_dir.name == "books" else book_dir
            resolved: list[Path] = []
            missing: list[tuple[str, tuple[Path, ...]]] = []
            for raw in ns.files:
                p = Path(raw)
                if p.is_absolute():
                    cand = p.resolve()
                    if cand.exists():
                        resolved.append(cand)
                    else:
                        missing.append((raw, (cand,)))
                else:
                    cand_repo = (repo_root / p).resolve()
                    cand_cwd = (Path.cwd() / p).resolve()
                    if cand_repo.exists():
                        resolved.append(cand_repo)
                    elif cand_cwd.exists():
                        resolved.append(cand_cwd)
                    else:
                        missing.append((raw, (cand_repo, cand_cwd)))
            if missing:
                staged_deleted = _staged_deleted_paths(repo_root)
                not_deleted = [
                    raw for raw, cands in missing if not any(c in staged_deleted for c in cands)
                ]
                if not_deleted:
                    raise ValueError(f"Path not found: {not_deleted[0]}")
            return list(dict.fromkeys(resolved)) if resolved else [book_dir]
        if ns.path:
            target = Path(ns.path).resolve()
            if not target.exists():
                raise ValueError(f"Path not found: {target}")
            return [target]
        return [book_dir / volumes[0] if volumes else book_dir]

    suffix = DIRECT_SUFFIXES.get(ns.subcommand)
    files = ns.files if suffix else []
    if suffix and sum(map(bool, (files, ns.path, volumes))) > 1:
        raise ValueError("Use positional paths, --path, or a volume selector separately")

    if files or ns.path:
        paths = files or [ns.path]
        roots = list(dict.fromkeys(Path(path).resolve() for path in paths))
    else:
        roots = [book_dir / volumes[0] if volumes else book_dir]

    for root in roots:
        if not root.exists():
            raise ValueError(f"Path not found: {root}")
        if not suffix:
            continue
        if root.is_file() and root.suffix != suffix:
            raise ValueError(f"Expected a {suffix} file or directory, got {root}")
        if root.is_dir() and (files or ns.path or volumes) and not _has_input(root, suffix):
            raise ValueError(f"No {suffix} files found in {root}")
    return roots
