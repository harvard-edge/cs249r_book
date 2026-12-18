"""A student notebook read once, and fingerprints of its code.

`tito module complete` runs several checks on a notebook (unit tests, syntax
check, export, integration tests) while the student may still have it open in
Jupyter, which saves whenever it likes. Each check therefore works on one
NotebookSnapshot (the file's bytes, read once) rather than rereading the file,
so they all certify the same version.

The fingerprints hash the source of code cells only. Outputs, execution
counts and markdown are left out: running cells or editing prose changes
them, not the code that is tested and exported. Line endings are normalized
so a Windows re-save is not an edit.
"""

import ast
import hashlib
import json
import re
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from .notebook_runner import cell_source

_EXPORT_DIRECTIVES = ("default_exp", "export", "exporti", "exports")


def _is_export_cell(source: str) -> bool:
    """True if the cell's leading #| directives include an nbdev export."""
    for line in source.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if not stripped.startswith("#"):
            return False
        match = re.match(r"#\s*\|\s*(\w+)", stripped)
        if match and match.group(1) in _EXPORT_DIRECTIVES:
            return True
    return False


_CELL_TYPES = ("code", "markdown", "raw")  # every cell type nbformat 4 defines

# Metadata Jupyter writes on its own as cells run and the page is viewed: run
# timing, scroll and collapse state, and the kernel last used. Everything else
# in metadata (tags, nbgrader fields, a student's own notes, saved widget state,
# which can hold an answer typed into a text box) counts as authored, so a
# change to it keeps the backup.
_TRANSIENT_NOTEBOOK_METADATA = ("kernelspec", "language_info")
_TRANSIENT_CELL_METADATA = ("execution", "ExecuteTime", "collapsed", "scrolled")


def _is_cell(cell) -> bool:
    """A cell tito can read: a dict with a known cell_type and UTF-8 text (or lines of it) as source."""
    if not isinstance(cell, dict) or cell.get("cell_type") not in _CELL_TYPES:
        return False
    source = cell.get("source")
    if isinstance(source, list) and all(isinstance(line, str) for line in source):
        source = "".join(source)
    if not isinstance(source, str):
        return False
    try:  # JSON can spell a lone surrogate (\ud800), which no file can hold
        source.encode("utf-8")
    except UnicodeEncodeError:
        return False
    return True


def _is_notebook(notebook) -> bool:
    """The shape every check relies on: a dict whose "cells" is a list of readable cells."""
    cells = notebook.get("cells") if isinstance(notebook, dict) else None
    return isinstance(cells, list) and all(_is_cell(cell) for cell in cells)


def _normalized(source: str) -> str:
    return source.replace("\r\n", "\n")


def _authored_metadata(metadata, transient: tuple) -> object:
    """Metadata without the fields Jupyter rewrites on its own (anything else is kept as is)."""
    if not isinstance(metadata, dict):
        return metadata
    return {key: value for key, value in metadata.items() if key not in transient}


# Cell magics whose body is still Python; any other %% magic (%%bash, %%html,
# %%writefile, ...) makes the whole cell something other than Python.
_PYTHON_CELL_MAGICS = ("%%time", "%%timeit", "%%capture", "%%prun")


def _runs_code(source: str) -> bool:
    """True if the cell holds at least one Python statement, not only comments,
    #| directives or IPython magics (% and ! lines, or a non-Python %% cell).
    Code that doesn't parse counts: the syntax check is what reports it."""
    # Split only where Python ends a line; str.splitlines() also splits on
    # characters such as U+2028 that sit harmlessly inside a Python comment.
    lines = [line for line in re.split(r"\r\n|\r|\n", source)
             if not line.lstrip().startswith("#|")]
    first = next((line.strip() for line in lines if line.strip()), "")
    if first.startswith("%%"):
        if first.split()[0] not in _PYTHON_CELL_MAGICS:
            return False
        lines = lines[lines.index(next(l for l in lines if l.strip())) + 1:]
    python = "\n".join(line for line in lines if not line.lstrip().startswith(("%", "!")))
    try:
        return bool(ast.parse(python).body)
    # ValueError: a null byte; RecursionError/MemoryError: code too deeply
    # nested to parse here. All are left for the syntax check to report.
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return True


def _code_cells_fingerprint(notebook: dict, include: Callable[[str], bool]) -> str:
    """SHA-256 over the source of the code cells for which include(source) is true.

    The byte layout is fixed: .tito/exports.json stores these hashes, and a
    change would mark every student's earlier export stale.
    """
    digest = hashlib.sha256()
    for cell in notebook["cells"]:
        if cell.get("cell_type") != "code":
            continue
        source = cell_source(cell)
        if include(source):
            digest.update(_normalized(source).encode("utf-8"))
            digest.update(b"\n\x00cell\x00\n")
    return digest.hexdigest()


@dataclass(frozen=True)
class NotebookSnapshot:
    """One read of a notebook file: its exact bytes and the parsed notebook."""

    path: Path
    data: bytes
    notebook: dict

    @classmethod
    def read(cls, path: Path) -> "NotebookSnapshot | None":
        """The notebook as it is now, or None if it is missing or not a readable notebook."""
        try:
            data = Path(path).read_bytes()
        except OSError:
            return None
        return cls.parse(path, data)

    @classmethod
    def parse(cls, path: Path, data: bytes) -> "NotebookSnapshot | None":
        """A snapshot of these bytes, or None unless they are a notebook every check can read.

        The structure is checked here, once, so no fingerprint or gate can fail
        on a damaged file ({}, "cells": null, a null cell) and a damaged file is
        never certified, even when every gate is skipped.
        """
        try:
            notebook = json.loads(data.decode("utf-8"))
        except ValueError:  # UnicodeDecodeError is a ValueError
            return None
        if not _is_notebook(notebook):
            return None
        return cls(Path(path), data, notebook)

    @property
    def code_fingerprint(self) -> str:
        """Every code cell: what `module complete` runs and what export reads."""
        return _code_cells_fingerprint(self.notebook, lambda source: True)

    @property
    def export_fingerprint(self) -> str:
        """Only the cells nbdev exports into the package."""
        return _code_cells_fingerprint(self.notebook, _is_export_cell)

    @property
    def has_code(self) -> bool:
        """True if some code cell has a Python statement in it (see _runs_code)."""
        return any(cell["cell_type"] == "code" and _runs_code(cell_source(cell))
                   for cell in self.notebook["cells"])

    @property
    def authored_fingerprint(self) -> str:
        """Everything the student wrote: the notebook's metadata, then each cell's
        type, source, attachments and metadata, in order.

        Markdown and raw cells count (a student's written answers live there),
        and so do tags and other metadata. Left out is only what Jupyter
        rewrites on its own: outputs, execution counts, cell ids and the
        transient metadata fields above. Two notebooks with equal authored
        fingerprints differ in nothing a student would miss.
        """
        digest = hashlib.sha256()
        parts = [_authored_metadata(self.notebook.get("metadata"), _TRANSIENT_NOTEBOOK_METADATA)]
        parts += [[cell["cell_type"], _normalized(cell_source(cell)), cell.get("attachments"),
                   _authored_metadata(cell.get("metadata"), _TRANSIENT_CELL_METADATA)]
                  for cell in self.notebook["cells"]]
        for part in parts:
            # ensure_ascii (the default) escapes any lone surrogate in metadata, so this never raises
            digest.update(json.dumps(part, sort_keys=True).encode("utf-8"))
            digest.update(b"\n")
        return digest.hexdigest()


def notebook_code_fingerprint(notebook_path: Path) -> str | None:
    """Fingerprint of every code cell in the file now (None if missing or unreadable).

    Two equal fingerprints say the code was the same at those two reads; they
    say nothing about reads in between (an edit that was later undone). That is
    why the checks read a snapshot instead of the file.
    """
    snapshot = NotebookSnapshot.read(notebook_path)
    return snapshot.code_fingerprint if snapshot else None


def notebook_export_fingerprint(notebook_path: Path) -> str | None:
    """Fingerprint of the exported code cells in the file now (None if missing or unreadable)."""
    snapshot = NotebookSnapshot.read(notebook_path)
    return snapshot.export_fingerprint if snapshot else None
