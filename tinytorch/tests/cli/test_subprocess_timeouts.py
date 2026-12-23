"""
Timeout policy for non-interactive subprocess calls.
"""

import io
import subprocess
import sys
from argparse import Namespace
from pathlib import Path

import pytest
from rich.console import Console

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from tito.core import timeouts
from tito.core.config import CLIConfig

# --- timeout policy ---

def test_timeout_env_override(monkeypatch):
    monkeypatch.setenv("TITO_TIMEOUT_NETWORK", "7")
    assert timeouts.timeout_for("NETWORK") == 7
    monkeypatch.setenv("TITO_TIMEOUT_NETWORK", "nonsense")
    assert timeouts.timeout_for("NETWORK") == 180
    monkeypatch.setenv("TITO_TIMEOUT_NETWORK", "-5")
    assert timeouts.timeout_for("NETWORK") == 180


# Files whose non-interactive subprocess calls must carry a timeout.
COVERED = [
    "commands/export_utils.py", "commands/setup.py", "commands/system/update.py",
    "commands/package/nbdev.py", "commands/nbgrader.py", "commands/module/workflow.py",
    "commands/module/test.py",
]
# Calls that may run without a limit because the student watches or drives
# them, as (file, enclosing function). Name each one; never exempt a whole file.
# Empty today: Jupyter is started with subprocess.Popen in
# ModuleWorkflowCommand._open_jupyter (workflow.py), which does not block and
# takes no timeout, so it needs no entry here.
INTERACTIVE = set()

BLOCKING_CALLS = {"run", "call", "check_call", "check_output"}


def _untimed_calls(rel, source):
    """(file, function, line) for each subprocess.<blocking call> without timeout=."""
    import ast
    tree = ast.parse(source)
    owner = {}
    # ast.walk is breadth-first, so an inner function overwrites its outer one.
    for fn in ast.walk(tree):
        if isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for n in ast.walk(fn):
                owner[id(n)] = fn.name
    found = []
    for n in ast.walk(tree):
        f = getattr(n, "func", None)
        if (isinstance(n, ast.Call) and isinstance(f, ast.Attribute) and f.attr in BLOCKING_CALLS
                and getattr(f.value, "id", "") == "subprocess"
                and not any(k.arg == "timeout" for k in n.keywords)):
            found.append((rel, owner.get(id(n), "<module>"), n.lineno))
    return found


def test_non_interactive_subprocess_calls_have_a_timeout():
    """Guard: no untimed blocking subprocess call in the files covered by the policy."""
    root = Path(__file__).parent.parent.parent / "tito"
    missing = []
    for rel in COVERED:
        missing += _untimed_calls(rel, (root / rel).read_text(encoding="utf-8"))
    bad = [f"{rel}:{line} in {fn}()" for rel, fn, line in missing if (rel, fn) not in INTERACTIVE]
    assert bad == [], f"subprocess call without timeout: {bad}"


def test_guard_catches_an_untimed_call_in_workflow():
    """workflow.py once had a whole-file exemption; an untimed call there must fail."""
    src = "import subprocess\ndef export():\n    subprocess.run(['jupytext'])\n"
    found = _untimed_calls("commands/module/workflow.py", src)
    assert found == [("commands/module/workflow.py", "export", 3)]
    assert ("commands/module/workflow.py", "export") not in INTERACTIVE


# --- a timeout at each real call site: exit status and an actionable message ---

def _quiet(command):
    command.console = Console(file=io.StringIO(), force_terminal=False, color_system=None, width=200)
    return command


def _demo_source(root):
    module = root / "src" / "01_demo"
    module.mkdir(parents=True)
    (module / "01_demo.py").write_text("# %%\nx = 1\n", encoding="utf-8")
    return module


def test_jupytext_probe_timeout_falls_back_to_system_jupytext(tmp_path, monkeypatch):
    """A venv jupytext that hangs on --version is skipped, like one that errors;
    the conversion's own timeout message (TITO_TIMEOUT_CONVERT) does not fire."""
    from tito.commands import export_utils
    monkeypatch.setattr("tito.core.virtual_env_manager.resolve_venv_tool",
                        lambda tool, venv=None: "/venv/bin/jupytext")
    calls = []

    def run(args, **kwargs):
        calls.append(args)
        if "--version" in args:
            raise subprocess.TimeoutExpired(args, kwargs["timeout"])
        return subprocess.CompletedProcess(args, 1, "", "conversion failed")
    monkeypatch.setattr(export_utils.subprocess, "run", run)
    out = io.StringIO()
    console = Console(file=out, width=200)
    assert export_utils.convert_py_to_notebook(
        _demo_source(tmp_path), tmp_path / ".venv", console, project_root=tmp_path) is False
    assert calls[-1][0] == "jupytext", "conversion should fall back to the system jupytext"
    text = out.getvalue()
    assert "falling back to system" in text
    assert "TITO_TIMEOUT_CONVERT" not in text


def test_jupytext_conversion_timeout_names_the_convert_limit(tmp_path, monkeypatch):
    from tito.commands import export_utils
    monkeypatch.setattr("tito.core.virtual_env_manager.resolve_venv_tool",
                        lambda tool, venv=None: "jupytext")

    def run(args, **kwargs):
        raise subprocess.TimeoutExpired(args, kwargs["timeout"])
    monkeypatch.setattr(export_utils.subprocess, "run", run)
    out = io.StringIO()
    assert export_utils.convert_py_to_notebook(
        _demo_source(tmp_path), tmp_path / ".venv", Console(file=out, width=200),
        project_root=tmp_path) is False
    assert "TITO_TIMEOUT_CONVERT" in out.getvalue()


@pytest.mark.parametrize("action", ["test", "build_docs"])
def test_nbdev_test_and_docs_get_the_test_budget(tmp_path, monkeypatch, action):
    from tito.commands.package import nbdev
    monkeypatch.setenv("TITO_TIMEOUT_TEST", "77")
    seen = []

    def run(args, **kwargs):
        seen.append(kwargs["timeout"])
        raise subprocess.TimeoutExpired(args, kwargs["timeout"])
    monkeypatch.setattr(nbdev.subprocess, "run", run)
    cmd = _quiet(nbdev.NbdevCommand(CLIConfig.from_project_root(tmp_path)))
    args = Namespace(export=False, build_docs=False, test=False, clean=False, all=False, module=None)
    setattr(args, action, True)
    assert cmd.run(args) == 1
    assert seen == [77]
    out = cmd.console.file.getvalue()
    assert "77s" in out and "TITO_TIMEOUT_TEST" in out


def test_nbgrader_timeout_returns_124_with_hint(tmp_path, monkeypatch):
    from tito.commands import nbgrader
    def run(args, **kwargs):
        raise subprocess.TimeoutExpired(args, kwargs["timeout"])
    monkeypatch.setattr(nbgrader.subprocess, "run", run)
    cmd = _quiet(nbgrader.NBGraderCommand(CLIConfig.from_project_root(tmp_path)))
    result = cmd._run_external(["nbgrader", "autograde", "01_tensor"])
    assert result.returncode == 124
    assert "TITO_TIMEOUT_TEST" in result.stderr


def test_update_download_timeout_changes_nothing(tmp_path, monkeypatch):
    from tito.commands.system import update
    def run(args, **kwargs):
        raise subprocess.TimeoutExpired(args, kwargs["timeout"])
    monkeypatch.setattr(update.subprocess, "run", run)
    cmd = _quiet(update.UpdateCommand(CLIConfig.from_project_root(tmp_path)))
    assert cmd._download_latest(tmp_path) is False
    out = cmd.console.file.getvalue()
    assert "Nothing was changed" in out and "TITO_TIMEOUT_NETWORK" in out


def test_module_test_command_uses_the_test_budget(tmp_path, monkeypatch):
    """`tito module test` honors TITO_TIMEOUT_TEST instead of a fixed 300 s."""
    from tito.commands.module import test as module_test
    (tmp_path / "tests" / "01_tensor").mkdir(parents=True)
    monkeypatch.setattr(timeouts, "TEST", 1234)
    seen = []

    def run(args, **kwargs):
        seen.append(kwargs["timeout"])
        raise subprocess.TimeoutExpired(args, kwargs["timeout"])
    monkeypatch.setattr(module_test.subprocess, "run", run)
    cmd = _quiet(module_test.ModuleTestCommand(CLIConfig.from_project_root(tmp_path)))
    ok, message = cmd.run_module_pytest("01_tensor", "01")
    assert ok is False
    assert seen == [1234]
    assert "TITO_TIMEOUT_TEST" in message


def test_module_test_run_prints_the_timeout_diagnostic(tmp_path, monkeypatch):
    """Through `tito module test 01`: a timed-out phase says why and how to raise the limit."""
    from tito.commands.module import test as module_test
    (tmp_path / "tests" / "01_tensor").mkdir(parents=True)
    # Phase 2 runs only for a module that has been exported.
    (tmp_path / "tinytorch" / "core").mkdir(parents=True)
    (tmp_path / "tinytorch" / "core" / "tensor.py").touch()

    def run(args, **kwargs):
        raise subprocess.TimeoutExpired(args, kwargs["timeout"])
    monkeypatch.setattr(module_test.subprocess, "run", run)
    cmd = _quiet(module_test.ModuleTestCommand(CLIConfig.from_project_root(tmp_path)))
    args = Namespace(module_number="01", all=False, verbose=False, unit_only=False,
                     no_integration=True, stop_on_fail=False)
    assert cmd.run(args) == 1
    out = cmd.console.file.getvalue()
    assert f"Module tests did not finish within {timeouts.TEST}s" in out
    assert "TITO_TIMEOUT_TEST" in out
    assert "Phase 2 FAILED" in out
