"""Run a student's notebook the way Jupyter would, and report its inline tests.

This module has two halves.

In tito's own process, `cell_as_python` and `notebook_code` turn notebook
cells into the plain Python that Jupyter runs. `tito module complete` uses them
for its syntax and test-contract checks, and to build the code it sends to the
runner below.

As a child process (`python notebook_runner.py NOTEBOOK TESTS_JSON VERDICT`,
with the code on stdin), `main` runs that code once with a stand-in for
IPython's get_ipython(), then writes its verdict as JSON to the file VERDICT:
{"ok": true} only when the code ran to the end and every required test ran,
else {"ok": false, "test": ..., "error": ...}. The verdict travels in its own
file because the notebook owns stdout: a student (or TinyTorch's own error
messages) can print anything there, and code that kills the process early
(os._exit(0)) leaves no verdict at all, which tito treats as a failure.
Anything raised, even sys.exit(0), exits 1. stdout also gets one
`❌ <test>: <error>` line, for a person reading the output.

It is a separate process so that student code (sys.exit, a runaway loop under
a timeout, global state) cannot affect tito. The child imports only the
standard library and IPython, never tito.
"""

import json
import linecache
import sys
from pathlib import Path

# IPython's own %timeit option spec (IPython/core/magics/execution.py).
TIMEIT_OPTIONS = "n:r:tcp:qov:"


# ── In tito's process: notebook cells as Python ──────────────────────────────

def cell_source(cell: dict) -> str:
    """A notebook cell's source as one string (nbformat allows a list of lines)."""
    source = cell.get("source", "")
    return "".join(source) if isinstance(source, list) else str(source)


def cell_as_python(source: str) -> str:
    """A code cell as the plain Python that Jupyter actually runs.

    IPython's own transformer turns `%timeit x` into
    `get_ipython().run_line_magic('timeit', 'x')`, a whole `%%writefile` cell
    into one run_cell_magic call (its body stays a string), and `!pip ...` into
    get_ipython().system(...). The rest of the cell stays Python, apart from
    small fixes Jupyter also makes (a cell that is all indented is dedented).
    Without IPython the cell is returned unchanged.
    """
    try:
        from IPython.core.inputtransformer2 import TransformerManager
    except ImportError:
        return source
    return TransformerManager().transform_cell(source)


def notebook_code(notebook: dict) -> str:
    """The notebook's code cells, in order, as the Python Jupyter runs."""
    return "\n".join(
        cell_as_python(cell_source(cell))
        for cell in notebook.get("cells", []) if cell.get("cell_type") == "code"
    )


# ── In the child process: one run of the notebook ────────────────────────────

class _NotebookRun:
    """The notebook's namespace, the functions it called, and how its code is compiled."""

    def __init__(self, notebook: Path):
        self.filename = str(notebook)  # tracebacks name the notebook
        self.magic_prefix = f"{notebook} (magic"  # code run inside %time, %%capture, ...
        self.namespace = {"__name__": "__main__", "get_ipython": lambda: _StandInShell(self)}
        self.called = set()
        self._magic_runs = 0
        # The namespace code runs in now: a %timeit body gets a copy, and a magic
        # nested inside it (%%timeit holding %time x = 1) must use that copy too.
        self._active = [self.namespace]

    def is_ours(self, filename: str) -> bool:
        return filename == self.filename or filename.startswith(self.magic_prefix)

    def execute(self, source: str, filename: str, namespace: dict) -> None:
        # Tracebacks read source lines by filename; registering the code here
        # makes them quote the student's code, not lines of the .ipynb JSON.
        linecache.cache[filename] = (len(source), None, source.splitlines(True), filename)
        exec(compile(source, filename, "exec"), namespace)

    def execute_magic_code(self, source: str, namespace: dict = None) -> None:
        """Code a magic runs, in `namespace` or else the active one. It may hold
        magics itself, and each run gets its own filename, so a traceback quotes
        that code's own lines."""
        self._magic_runs += 1
        self._active.append(self._active[-1] if namespace is None else namespace)
        try:
            self.execute(cell_as_python(source), f"{self.magic_prefix} {self._magic_runs})",
                         self._active[-1])
        finally:
            self._active.pop()

    def copy_of_active_namespace(self) -> dict:
        return dict(self._active[-1])

    def record_call(self, frame, event, arg) -> None:
        """sys.setprofile hook: note every function the notebook's code calls."""
        if event == "call" and self.is_ours(frame.f_code.co_filename):
            self.called.add(frame.f_code.co_name)


class _StandInShell:
    """get_ipython() outside Jupyter.

    In Jupyter %time, %timeit and %%capture run the student's code, so it runs
    here once, as IPython would run it: options parsed by IPython, errors
    raised, and %timeit's assignments kept out of the notebook (IPython times
    code inside a function, so `x = 1` there leaves x unchanged). Every other
    magic and !shell line does nothing.
    """

    def __init__(self, run: _NotebookRun):
        self._run = run

    def run_line_magic(self, name, line, *args, **kwargs):
        if name == "time":
            self._run.execute_magic_code(line)
        elif name == "timeit":
            self._run.execute_magic_code(_timeit_statement(line), self._run.copy_of_active_namespace())

    def run_cell_magic(self, name, line, cell, *args, **kwargs):
        if name == "timeit":
            timing = self._run.copy_of_active_namespace()  # setup (the magic's line) and body share it
            self._run.execute_magic_code(_timeit_statement(line), timing)
            self._run.execute_magic_code(cell, timing)
        elif name in ("time", "capture"):
            self._run.execute_magic_code(cell)

    def __getattr__(self, name):
        return lambda *args, **kwargs: None


def _timeit_statement(line: str) -> str:
    """The statement of a %timeit line, its options removed by IPython's own parser."""
    from IPython.core.magic import Magics, magics_class

    @magics_class
    class _Options(Magics):
        pass

    return _Options(shell=None).parse_options(
        line, TIMEIT_OPTIONS, posix=False, strict=False, preserve_non_opts=True)[1]


def _describe_failure(exc: BaseException, run: _NotebookRun) -> tuple:
    """(test, error): the test it happened in (or "notebook code") and `<error> at `<line>``."""
    import traceback

    frames = [f for f in traceback.extract_tb(exc.__traceback__) if run.is_ours(f.filename)]
    test = next((f.name for f in reversed(frames) if f.name.startswith("test_")), None)
    line = frames[-1].line.strip() if frames and frames[-1].line else ""
    if isinstance(exc, SyntaxError) and exc.text:  # a magic's code that doesn't compile
        line = exc.text.strip()
    if isinstance(exc, SystemExit):
        reason = f"the notebook called sys.exit({exc.code if exc.code is not None else ''})"
    else:
        reason = f"{type(exc).__name__}: {exc}" if str(exc) else type(exc).__name__
    where = f" at `{line}`" if line else ""
    return test or "notebook code", f"{reason}{where}"


def _finish(verdict_file: Path, test: str = None, error: str = None) -> None:
    """Write the verdict and exit: 0 with no error, else 1 after a ❌ line on stdout."""
    verdict = {"ok": True} if error is None else {"ok": False, "test": test, "error": error}
    verdict_file.write_text(json.dumps(verdict), encoding="utf-8")
    if error is None:
        sys.exit(0)
    # Leading newline: student output may have left the cursor mid-line (print(..., end="")).
    print(f"\n❌ {test}: {error}", flush=True)
    sys.exit(1)  # never re-raise student exceptions: SystemExit(0) would exit 0


def main(argv: list) -> None:
    notebook, required_tests, verdict_file = Path(argv[1]), set(json.loads(argv[2])), Path(argv[3])
    # The code arrives as UTF-8 bytes whatever this process's stdin encoding;
    # stdin then hits EOF, so a stray input() in the notebook can't hang the run.
    code = sys.stdin.buffer.read().decode("utf-8")
    run = _NotebookRun(notebook)
    sys.setprofile(run.record_call)
    try:
        run.execute(code, run.filename, run.namespace)
    except BaseException as exc:  # SystemExit and KeyboardInterrupt from student code too
        sys.setprofile(None)
        import traceback
        traceback.print_exc()  # the full traceback, on stderr
        _finish(verdict_file, *_describe_failure(exc, run))
    sys.setprofile(None)
    missing = required_tests - run.called
    if missing:
        _finish(verdict_file, "notebook code",
                "Required inline tests did not run: " + ", ".join(sorted(missing)))
    _finish(verdict_file)


if __name__ == "__main__":
    # Run as a script, Python puts tito/core/ first on sys.path; drop it so
    # tito's own modules (config, progress, ...) can't shadow a student's imports.
    # Only that entry: under `python -P` it isn't there, and sys.path[0] is the
    # project root that tito put on PYTHONPATH.
    here = Path(__file__).resolve().parent
    sys.path[:] = [entry for entry in sys.path if not entry or Path(entry).resolve() != here]
    main(sys.argv)
