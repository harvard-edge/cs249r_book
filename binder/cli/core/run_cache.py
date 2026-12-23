"""Remember what happened when a page's Python cells ran, so they need not run again.

Results are kept in ``.cache/binder``, or in ``$BINDER_CACHE_DIR``. A page's key changes with
its cells, its data files, MLSysIM, and the Python version, but not with its prose.
``BINDER_NO_CACHE=1`` runs everything anyway.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import tempfile
from functools import cached_property
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping, Optional, Sequence

_LARGEST = 2000
_CSV = re.compile(r"""["']([^"'\n]+\.csv)["']""")
_MLSYSIM_FILES = (".py", ".yaml", ".yml", ".json", ".csv")


class RunCache:
    """A JSON file of results by key. Change *version* when a result's form changes.

    *code* lists the files that produce the results; editing one discards them.
    """

    def __init__(self, name: str, version: int, repo_root: Path, code: Iterable[Path]) -> None:
        self.enabled = os.environ.get("BINDER_NO_CACHE") != "1"
        folder = os.environ.get("BINDER_CACHE_DIR")
        self._path = (Path(folder) if folder else repo_root / ".cache" / "binder") / name
        self._version = version
        self._repo_root = repo_root
        self._code = tuple(code)

    @cached_property
    def _surroundings(self) -> bytes:
        """Everything but the page that can change a result."""
        digest = hashlib.sha256(sys.version.encode())
        for file in self._code:
            digest.update(file.name.encode() + b"\0")
            digest.update(file.read_bytes() if file.is_file() else b"missing")
        for entry in _tree(self._repo_root / "mlsysim" / "mlsysim"):
            digest.update(entry.encode())
        return digest.digest()

    def key(self, page: Path, cells: Sequence[str]) -> str:
        """Return the key for running *cells*, which are all that matters of the page's text."""
        digest = hashlib.sha256(self._surroundings)
        digest.update(str(page.resolve()).encode())
        for cell in cells:
            digest.update(b"\0" + cell.encode())
        for file in _data_files(page, cells, self._repo_root):
            digest.update(f"\0{file}\0".encode() + file.read_bytes())
        return digest.hexdigest()

    def get(self, key: str) -> Optional[Any]:
        """Return the result kept under a key, or None."""
        return self._results.get(key)

    @cached_property
    def _results(self) -> dict[str, Any]:
        return self._read()

    def _read(self) -> dict[str, Any]:
        try:
            saved = json.loads(self._path.read_text(encoding="utf-8"))
            return dict(saved["results"]) if saved["version"] == self._version else {}
        except (OSError, ValueError, TypeError, KeyError):  # missing, damaged, or an older form
            return {}

    def add(self, new: Mapping[str, Any]) -> None:
        """Keep results. A cache that cannot be written is only slower, so that is no error."""
        if not new:
            return
        self._results.update(new)
        newest = list({**self._read(), **new}.items())[-_LARGEST:]
        text = json.dumps({"version": self._version, "results": dict(newest)})
        try:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            # Renaming a finished file means a parallel run never reads half of one.
            with tempfile.NamedTemporaryFile(
                "w", encoding="utf-8", dir=self._path.parent, suffix=".tmp", delete=False
            ) as file:
                file.write(text)
            os.replace(file.name, self._path)
        except OSError:
            pass


def _tree(folder: Path) -> Iterator[str]:
    """Yield the name, size, and time of each source and data file under a folder."""
    for parent, folders, names in os.walk(folder):
        folders[:] = sorted(name for name in folders if name != "__pycache__")
        for name in sorted(names):
            if name.endswith(_MLSYSIM_FILES):
                file = Path(parent, name)
                stat = file.stat()
                yield f"{file.relative_to(folder)}:{stat.st_size}:{stat.st_mtime_ns}\n"


def _data_files(page: Path, cells: Sequence[str], repo_root: Path) -> list[Path]:
    """Return the CSV files beside a page, and those that its cells name."""
    found = {file.resolve() for file in (page.parent / "data").glob("*.csv")}
    for cell in cells:
        for name in _CSV.findall(cell):
            for folder in (page.parent, repo_root / "books", repo_root):
                if (folder / name).is_file():
                    found.add((folder / name).resolve())
                    break
    return sorted(found)
