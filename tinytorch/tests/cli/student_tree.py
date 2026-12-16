"""Build a fresh student checkout in a temp dir and run ``tito`` inside it.

Why this exists (issue #2229): every other suite runs against a tree where the
whole package has already been exported (``tests/conftest.py`` insists on it and
``tito dev test`` exports first). A student never starts there. They start with
``tinytorch/core/`` holding only ``__init__.py``. This helper rebuilds that
starting point from the current sources, whatever state the host tree is in, so
the student-state tests mean the same thing before and after CI's export step.

Commands run as real subprocesses through ``python -m tito.main``, the same
entry point as the installed ``tito`` console script.
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Iterable, List, Optional, Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[2]

# What a student's clone contains that tito needs. Generated content (exports,
# notebooks, progress) is removed after the copy.
COPY_DIRS = ("bin", "tito", "tinytorch", "src", "milestones", "tests", "datasets")
COPY_FILES = ("pyproject.toml", "settings.ini", "requirements.txt")
IGNORE = shutil.ignore_patterns(
    "__pycache__", ".pytest_cache", "*.pyc", "*.so", "*.egg-info", ".ipynb_checkpoints"
)

TRACEBACK = "Traceback (most recent call last)"


@dataclass
class Result:
    args: List[str]
    code: int
    out: str

    def __repr__(self) -> str:  # shown by pytest on failure
        tail = "\n".join(self.out.splitlines()[-40:])
        return f"<tito {' '.join(self.args)} → exit {self.code}>\n{tail}"


class StudentTree:
    """A fresh TinyTorch checkout in ``root`` with a simulated ``tito setup``."""

    def __init__(self, base: Path, setup_done: bool = True, _clone_of: "Optional[StudentTree]" = None):
        self.base = base
        self.root = base / "TinyTorch"
        self.home = base / "home"
        self.jupyter = base / "jupyter"
        self.setup_done = setup_done
        if _clone_of is not None:
            for name in ("TinyTorch", "home", "jupyter"):
                src = _clone_of.base / name
                if src.exists():
                    shutil.copytree(src, base / name, symlinks=True)
            return
        self._copy_sources()
        self.home.mkdir()
        if setup_done:
            self._simulate_setup()

    def clone(self, base: Path) -> "StudentTree":
        """Copy this tree (and its simulated setup) to ``base``; cheap way to reuse a built state."""
        return StudentTree(base, self.setup_done, _clone_of=self)

    # ── construction ────────────────────────────────────────────────────────
    def _copy_sources(self) -> None:
        self.root.mkdir(parents=True)
        for name in COPY_DIRS:
            shutil.copytree(PROJECT_ROOT / name, self.root / name, ignore=IGNORE)
        for name in COPY_FILES:
            shutil.copy2(PROJECT_ROOT / name, self.root / name)
        # Strip everything a student's work generates.
        pkg = self.root / "tinytorch"
        for sub in ("core", "perf"):
            for path in (pkg / sub).glob("*.py"):
                if path.name != "__init__.py":
                    path.unlink()
        (pkg / "olympics.py").unlink(missing_ok=True)
        for generated in ("modules", ".tito"):
            shutil.rmtree(self.root / generated, ignore_errors=True)

    def _simulate_setup(self) -> None:
        """What `tito setup` leaves behind: a venv and a registered kernel."""
        (self.root / ".venv").mkdir()
        spec = self.jupyter / "kernels" / "tinytorch"
        spec.mkdir(parents=True)
        (spec / "kernel.json").write_text(json.dumps({
            "argv": [sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}"],
            "display_name": "TinyTorch",
            "language": "python",
        }), encoding="utf-8")

    # ── running ─────────────────────────────────────────────────────────────
    def env(self) -> dict:
        """The environment of a student shell after ``source .venv/bin/activate``.

        Built from scratch, not copied: CI's TITO_ALLOW_SYSTEM, the developer's
        PYTHONPATH and HOME must not leak in. A student never has them.
        """
        # An activated venv puts its bin/ first; `python -m jupyter <sub>` finds
        # `jupyter-<sub>` on PATH, so without this a stray user-level Jupyter wins.
        env = {
            "PATH": os.pathsep.join([str(Path(sys.executable).parent), os.environ.get("PATH", "")]),
            "HOME": str(self.home),
            "USERPROFILE": str(self.home),
            "PYTHONPATH": str(self.root),
            "PYTHONIOENCODING": "utf-8",
            "PYTHONDONTWRITEBYTECODE": "1",
            "NO_COLOR": "1",
            "TERM": "dumb",
            "COLUMNS": "160",
            "JUPYTER_DATA_DIR": str(self.jupyter),
            "JUPYTER_PLATFORM_DIRS": "1",
        }
        if self.setup_done:
            env["VIRTUAL_ENV"] = str(self.root / ".venv")
        for key in ("SYSTEMROOT", "TEMP", "TMP", "LANG", "LC_ALL"):  # Windows / locale
            if key in os.environ:
                env[key] = os.environ[key]
        return env

    def _run(self, argv: Sequence[str], cwd: Optional[Path], timeout: int) -> subprocess.CompletedProcess:
        """Run in this tree with no terminal on stdin (so prompts can't hang a test)."""
        return subprocess.run(
            [sys.executable, *argv],
            cwd=cwd or self.root,
            env=self.env(),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
        )

    def tito(self, *args: str, cwd: Optional[Path] = None, timeout: int = 300) -> Result:
        """Run ``tito <args>`` as a student would; stderr is merged into ``out``."""
        proc = self._run(["-m", "tito.main", *args], cwd, timeout)
        return Result(list(args), proc.returncode, proc.stdout)

    def python(self, code: str) -> Result:
        """Run a Python snippet with this tree's environment (imports resolve here)."""
        proc = self._run(["-c", code], None, 120)
        return Result(["python", "-c", "…"], proc.returncode, proc.stdout)

    # ── state helpers ───────────────────────────────────────────────────────
    @property
    def progress_file(self) -> Path:
        return self.root / ".tito" / "progress.json"

    def progress(self) -> dict:
        return json.loads(self.progress_file.read_text(encoding="utf-8"))

    def write_progress(self, completed: Iterable[str] = (), started: Iterable[str] = ()) -> None:
        self.progress_file.parent.mkdir(exist_ok=True)
        self.progress_file.write_text(json.dumps({
            "started_modules": list(started),
            "completed_modules": list(completed),
            "last_worked": None, "last_completed": None, "last_updated": None,
        }), encoding="utf-8")

    def notebook(self, module: str = "01_tensor") -> Path:
        return self.root / "modules" / module / f"{module.split('_', 1)[1]}.ipynb"

    def export(self, rel: str = "core/tensor.py") -> Path:
        return self.root / "tinytorch" / rel

    def source(self, module: str = "01_tensor") -> Path:
        """The course's own module source, src/NN_name/NN_name.py."""
        return self.root / "src" / module / f"{module}.py"

    def add_code_cell(self, source: str, module: str = "01_tensor") -> None:
        """Append a code cell, as a student does when experimenting."""
        path = self.notebook(module)
        nb = json.loads(path.read_text(encoding="utf-8"))
        nb["cells"].append({"cell_type": "code", "execution_count": None, "metadata": {},
                            "outputs": [], "source": source})
        path.write_text(json.dumps(nb, indent=1), encoding="utf-8")

    def edit_notebook(self, old: str, new: str, module: str = "01_tensor", count: int = 1) -> None:
        """Replace text in the first code cell(s) that contain ``old``."""
        path = self.notebook(module)
        nb = json.loads(path.read_text(encoding="utf-8"))
        done = 0
        for cell in nb["cells"]:
            if cell["cell_type"] != "code" or done >= count:
                continue
            src = "".join(cell["source"])
            if old in src:
                cell["source"] = src.replace(old, new, 1)
                done += 1
        assert done, f"text not found in {path.name}: {old!r}"
        path.write_text(json.dumps(nb, indent=1), encoding="utf-8")


# ── output checks shared by every test ──────────────────────────────────────

# "tito" followed by subcommand/flag-shaped words, on one line.
_HINT = re.compile(r"\btito((?:[ \t]+(?:--?[a-z][\w-]*|[a-z0-9][\w.-]*))+)")

# Words that end a hint: prose resumes after the command ("tito system health for a check").
_PROSE = {
    "a", "an", "and", "after", "again", "before", "first", "for", "from", "if", "in",
    "is", "it", "next", "now", "on", "or", "the", "then", "to", "when", "will", "with",
    "cli", "command", "commands", "instead", "yourself",
}


def suggested_commands(output: str) -> List[List[str]]:
    """Every ``tito …`` command the output tells the student to run."""
    hints = []
    for match in _HINT.finditer(output):
        args = []
        for token in match.group(1).split():
            if token in _PROSE:
                break
            args.append(token)
        if args:
            hints.append(args)
    return hints


@lru_cache(maxsize=1)
def _cli_parser():
    """The real argparse parser, built once from this checkout's tito."""
    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))
    from tito.main import TinyTorchCLI

    return TinyTorchCLI().create_parser()


def unparseable_hints(output: str) -> List[str]:
    """Hints that the real CLI parser rejects (renamed or removed commands)."""
    parser = _cli_parser()
    bad = []
    for args in suggested_commands(output):
        try:
            with contextlib.redirect_stderr(io.StringIO()):  # argparse prints usage on error
                parser.parse_args(args)
        except SystemExit as exc:
            if exc.code not in (0, None):
                bad.append("tito " + " ".join(args))
    return bad


def assert_clean(result: Result, allow_traceback: bool = False) -> None:
    """No traceback, and every command the output suggests actually exists.

    ``allow_traceback`` is for runs that execute the student's own notebook,
    where a traceback from their code can be the useful part of the message.
    """
    if not allow_traceback:
        assert TRACEBACK not in result.out, result
    bad = unparseable_hints(result.out)
    assert not bad, f"output suggests commands the CLI rejects: {bad}\n{result!r}"
