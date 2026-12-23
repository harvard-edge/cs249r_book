"""
The update copies version-bearing files last, only if every step worked.
"""

import io
import json
import re
import shutil
import subprocess
import sys
from argparse import Namespace
from pathlib import Path

import pytest
from rich.console import Console

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from tito.commands.system import update as update_mod
from tito.commands.system.update import UpdateCommand
from tito.core import safe_io
from tito.core.config import CLIConfig

# --- update version gate ---

def _make_updater(project_root):
    from tito.commands.system.update import UpdateCommand
    from types import SimpleNamespace
    cmd = UpdateCommand.__new__(UpdateCommand)
    cmd.config = SimpleNamespace(project_root=project_root)
    from rich.console import Console
    import os
    cmd.console = Console(file=open(os.devnull, "w"), force_terminal=False)
    return cmd


def test_version_files_not_in_regular_update_list():
    from tito.commands.system.update import UpdateCommand
    assert "pyproject.toml" not in UpdateCommand.UPDATE_FILES
    assert "pyproject.toml" in UpdateCommand.VERSION_FILES


def test_commit_version_stamps_install(tmp_path):
    src = tmp_path / "src_root"; (src / "tinytorch").mkdir(parents=True)
    (src / "pyproject.toml").write_text('[project]\nname = "tinytorch"\nversion = "9.9.9"\n')
    (src / "tinytorch" / "__init__.py").write_text("# new\n")
    proj = tmp_path / "proj"; (proj / "tinytorch").mkdir(parents=True)
    (proj / "pyproject.toml").write_text('[project]\nname = "tinytorch"\nversion = "1.0.0"\n')
    cmd = _make_updater(proj)
    assert cmd._commit_version(src, proj, "9.9.9") is True
    assert 'version = "9.9.9"' in (proj / "pyproject.toml").read_text()
    assert json.loads((proj / ".tito" / "install.json").read_text())["version"] == "9.9.9"


# --- a failed update is finished by running `tito system update` again ---

# Far from the repo's own version, so a version read from anywhere but the
# install under test cannot pass for it.
OLD, NEW = "98.0.0", "99.0.0"
UP_TO_DATE = "You're on the latest version"


def _pyproject(version):
    return f'[project]\nname = "tinytorch"\nversion = "{version}"\n'


def _version_of(root):
    """The test's own reading of the install's version (for assertions only)."""
    return re.search(r'version = "([^"]+)"', (root / "pyproject.toml").read_text()).group(1)


@pytest.fixture
def install(tmp_path):
    root = tmp_path / "install"
    for d in ("src", "tito", "tests", "modules", "tinytorch/core", ".tito"):
        (root / d).mkdir(parents=True)
    (root / "pyproject.toml").write_text(_pyproject(OLD))
    (root / "tinytorch" / "__init__.py").write_text(f"# tinytorch {OLD}\n")
    (root / "tinytorch" / "core" / "tensor.py").write_text("# student tensor\n")
    (root / "src" / "a.py").write_text("old\n")
    (root / "modules" / "work.ipynb").write_text("student notebook\n")
    (root / ".tito" / "progress.json").write_text(json.dumps({"completed_modules": []}))
    return root


def _download_into(temp_dir, drop=()):
    src = Path(temp_dir) / "repo" / "tinytorch"
    for d in ("src", "tito", "tests", "tinytorch/core"):
        (src / d).mkdir(parents=True)
    (src / "pyproject.toml").write_text(_pyproject(NEW))
    (src / "tinytorch" / "__init__.py").write_text(f"# tinytorch {NEW}\n")
    (src / "src" / "a.py").write_text("new\n")
    for rel in drop:
        (src / rel).unlink()
    return True


def _marker(root):
    return root / ".tito" / UpdateCommand.IN_PROGRESS_MARKER


def _update(root, monkeypatch, pip_rc=0, drop=(), pip_log=None):
    """Run `tito system update --yes` against ``root``.

    Only the network (tag lookup, download) and pip are faked; the installed
    version is discovered for real. Each pip call appends to ``pip_log``
    whether the in-progress marker existed at that moment.
    """
    cmd = UpdateCommand(CLIConfig.from_project_root(root))
    cmd.console = Console(file=io.StringIO(), force_terminal=False, color_system=None, width=200)
    monkeypatch.setattr(cmd, "_get_latest_version", lambda: (NEW, f"tinytorch-v{NEW}"))
    monkeypatch.setattr(cmd, "_download_latest", lambda temp, tag_name=None: _download_into(temp, drop))
    real_run = subprocess.run

    def run(args, **kwargs):
        if "pip" in args:
            if pip_log is not None:
                pip_log.append({"marker_present": _marker(root).exists()})
            return subprocess.CompletedProcess(args, pip_rc, "", "" if pip_rc == 0 else "pip: no network")
        return real_run(args, **kwargs)
    monkeypatch.setattr(update_mod.subprocess, "run", run)
    rc = cmd.run(Namespace(check=False, yes=True))
    return rc, cmd.console.file.getvalue()


def _break_src_copy(root, monkeypatch):
    real = shutil.copytree
    def copytree(src, dst, *a, **k):
        if Path(dst) == root / "src":
            raise OSError("disk full")
        return real(src, dst, *a, **k)
    monkeypatch.setattr(update_mod.shutil, "copytree", copytree)


def _interrupt_writes_to(target, monkeypatch):
    """Make replacing ``target`` die part-way, whichever way the update writes it.

    A plain copy (shutil.copy2) is left truncated, as a real interrupted copy
    can be; an atomic replace fails before the swap (os.replace).
    """
    import os
    real_copy2, real_replace = shutil.copy2, os.replace

    def copy2(src, dst, *a, **k):
        if Path(dst) == target:
            data = Path(src).read_bytes()
            Path(dst).write_bytes(data[: len(data) // 2])
            raise OSError("disk full")
        return real_copy2(src, dst, *a, **k)

    def replace(src, dst, *a, **k):
        if Path(dst) == target:
            raise OSError("disk full")
        return real_replace(src, dst, *a, **k)
    monkeypatch.setattr(update_mod.shutil, "copy2", copy2)
    monkeypatch.setattr(os, "replace", replace)


def _break_second_version_file(root, monkeypatch):
    _interrupt_writes_to(root / "tinytorch" / "__init__.py", monkeypatch)


def _break_stamp(root, monkeypatch):
    from tito.core import safe_io
    real = safe_io.atomic_write_json
    def write(path, data):
        if Path(path).name == "install.json":
            raise OSError("disk full")
        return real(path, data)
    monkeypatch.setattr(safe_io, "atomic_write_json", write)


@pytest.mark.parametrize("step,pip_rc", [
    ("directory copy", 0),
    ("second version file", 0),
    ("stamp", 0),
    ("pip", 1),
])
def test_failed_update_is_retried_not_reported_up_to_date(install, monkeypatch, step, pip_rc):
    breakers = {"directory copy": _break_src_copy, "second version file": _break_second_version_file,
                "stamp": _break_stamp, "pip": lambda root, mp: None}
    with monkeypatch.context() as broken:
        breakers[step](install, broken)
        failed_rc, failed_out = _update(install, broken, pip_rc=pip_rc)
    assert failed_rc == 1, failed_out
    assert (install / "tinytorch" / "core" / "tensor.py").read_text() == "# student tensor\n"
    assert (install / "modules" / "work.ipynb").read_text() == "student notebook\n"

    # The fault is gone. Running the update again must finish it, whatever the
    # version files say after the failed attempt, reinstalling before it
    # declares the update finished.
    pip_log = []
    rc, out = _update(install, monkeypatch, pip_log=pip_log)
    assert UP_TO_DATE not in out, f"after a failed {step}, the retry was refused:\n{out}"
    assert rc == 0, out
    assert pip_log == [{"marker_present": True}], "the retry must reinstall before clearing the marker"
    assert _version_of(install) == NEW
    assert (install / "src" / "a.py").read_text() == "new\n"
    assert json.loads((install / ".tito" / "install.json").read_text())["version"] == NEW

    # And once it has finished, the install is up to date.
    rc, out = _update(install, monkeypatch)
    assert rc == 0 and UP_TO_DATE in out

    # The failed run told the student how to recover, and nothing is left pending.
    assert "run `tito system update` again" in failed_out
    assert not _marker(install).exists()


@pytest.mark.parametrize("missing", ["pyproject.toml", "tinytorch/__init__.py"])
def test_incomplete_download_changes_nothing(install, monkeypatch, missing):
    rc, out = _update(install, monkeypatch, drop=[missing])
    assert rc == 1
    assert "Nothing was changed" in out
    assert _version_of(install) == OLD
    assert (install / "src" / "a.py").read_text() == "old\n"
    assert not _marker(install).exists()


def test_failed_backup_stops_the_update(install, monkeypatch):
    real = shutil.copytree
    def copytree(src, dst, *a, **k):
        if "backups" in Path(dst).parts:
            raise OSError("disk full")
        return real(src, dst, *a, **k)
    monkeypatch.setattr(update_mod.shutil, "copytree", copytree)
    rc, out = _update(install, monkeypatch)
    assert rc == 1
    assert "Nothing was changed" in out
    assert _version_of(install) == OLD
    assert (install / "src" / "a.py").read_text() == "old\n"


def test_failed_marker_creation_changes_nothing(install, monkeypatch):
    from tito.core import safe_io
    real = safe_io.atomic_write_json
    def write(path, data):
        if Path(path).name == UpdateCommand.IN_PROGRESS_MARKER:
            raise OSError("read-only file system")
        return real(path, data)
    monkeypatch.setattr(safe_io, "atomic_write_json", write)
    pip_log = []
    rc, out = _update(install, monkeypatch, pip_log=pip_log)
    assert rc == 1
    assert "Nothing was changed" in out
    assert _version_of(install) == OLD
    assert (install / "src" / "a.py").read_text() == "old\n"
    assert pip_log == []


def test_failed_marker_removal_says_installed_but_cleanup_failed(install, monkeypatch):
    real_unlink = Path.unlink
    def unlink(self, *a, **k):
        if self.name == UpdateCommand.IN_PROGRESS_MARKER:
            raise PermissionError("access denied")
        return real_unlink(self, *a, **k)
    monkeypatch.setattr(Path, "unlink", unlink)
    rc, out = _update(install, monkeypatch)
    assert rc == 1
    assert _version_of(install) == NEW
    assert "The new version is installed" in out
    assert "Delete this file yourself" in out and str(_marker(install)) in out
    assert "Update did not finish" not in out
    assert _marker(install).exists()


@pytest.fixture
def student_package_on_path(install, monkeypatch):
    """Make `import tinytorch` resolve to the install's own package, as it does for a student."""
    def ours(name):
        return name == "tinytorch" or name.startswith("tinytorch.")
    for name in [n for n in sys.modules if ours(n)]:
        monkeypatch.delitem(sys.modules, name)   # restored when monkeypatch undoes
    monkeypatch.syspath_prepend(str(install))
    yield
    for name in [n for n in sys.modules if ours(n)]:
        del sys.modules[name]                    # drop the broken install's modules


def test_marked_install_with_broken_student_code_still_retries(install, monkeypatch, student_package_on_path):
    """A SyntaxError in the student's exported code must not block the repair.

    The failed update got as far as the version files (so they say NEW) and
    left its marker. The version is discovered for real, not mocked.
    """
    import importlib
    (install / "pyproject.toml").write_text(_pyproject(NEW))
    (install / "tinytorch" / "__init__.py").write_text("from .core.tensor import Tensor\n")
    (install / "tinytorch" / "core" / "tensor.py").write_text("def Tensor(:\n")  # a student's typo
    _marker(install).write_text("{}")
    with pytest.raises(SyntaxError):
        importlib.import_module("tinytorch")   # the setup really is broken on import
    for name in [n for n in sys.modules if n == "tinytorch" or n.startswith("tinytorch.")]:
        del sys.modules[name]

    pip_log = []
    rc, out = _update(install, monkeypatch, pip_log=pip_log)
    assert UP_TO_DATE not in out
    assert rc == 0, out
    assert pip_log == [{"marker_present": True}]
    assert not _marker(install).exists()
    assert (install / "tinytorch" / "core" / "tensor.py").read_text() == "def Tensor(:\n"


def test_second_update_waits_and_then_finds_nothing_to_do(install, monkeypatch):
    """Updates are serialized; the one that waited reads the new version and does not reinstall."""
    import threading
    from .lock_probe import LockProbe, finish, run_in_thread
    probe = LockProbe().install(monkeypatch)
    first_inside = threading.Event()

    def first_update():
        with probe.locked(install / ".tito" / UpdateCommand.UPDATE_LOCK):
            first_inside.set()
            assert probe.waiting("second").wait(10), "the second update never tried for the lock"
            (install / "pyproject.toml").write_text(_pyproject(NEW))  # it installed NEW

    pip_log, result = [], {}
    first = run_in_thread("first", first_update)
    assert first_inside.wait(10)
    second = run_in_thread("second", lambda: result.update(
        zip(("rc", "out"), _update(install, monkeypatch, pip_log=pip_log))))
    finish(first, second)

    assert probe.log == ["first waits", "first holds", "second waits",
                         "first releases", "second holds", "second releases"]
    assert result["rc"] == 0
    assert UP_TO_DATE in result["out"]
    assert pip_log == [], "the second update reinstalled"


def test_update_running_meanwhile_is_finished_not_reported_current(install, monkeypatch):
    """Another update starts, copies the new version files, then fails at pip.

    An invocation that read the marker before that update wrote it, and the
    version after, would report "latest version" for an install that is
    half-updated. Reading both under the update lock rules that out.
    """
    import threading
    from .lock_probe import LockProbe, finish, run_in_thread
    probe = LockProbe().install(monkeypatch)
    second_moved = probe.waiting("second")   # set when it tries for the lock, or checks the marker
    first_inside, first_advanced = threading.Event(), threading.Event()
    real_unfinished = UpdateCommand._update_unfinished

    def update_unfinished(self):
        answer = real_unfinished(self)
        second_moved.set()
        assert first_advanced.wait(10)
        return answer
    monkeypatch.setattr(UpdateCommand, "_update_unfinished", update_unfinished)

    def first_update():
        with probe.locked(install / ".tito" / UpdateCommand.UPDATE_LOCK):
            first_inside.set()
            assert second_moved.wait(10)
            # Mid-update: marker written, version files committed, pip then fails.
            safe_io.atomic_write_json(_marker(install), {"target_version": NEW})
            (install / "pyproject.toml").write_text(_pyproject(NEW))
            first_advanced.set()

    pip_log, result = [], {}
    first = run_in_thread("first", first_update)
    assert first_inside.wait(10)
    second = run_in_thread("second", lambda: result.update(
        zip(("rc", "out"), _update(install, monkeypatch, pip_log=pip_log))))
    finish(first, second)

    assert UP_TO_DATE not in result["out"], "a half-finished update was reported as current"
    assert result["rc"] == 0 and pip_log == [{"marker_present": True}]
    assert not _marker(install).exists()
    assert probe.log == ["first waits", "first holds", "second waits",
                         "first releases", "second holds", "second releases"]


# --- update only ever modifies a TinyTorch install ---

def _unrelated_project(tmp_path):
    root = tmp_path / "other-project"
    for d in ("src", "tests"):
        (root / d).mkdir(parents=True)
    (root / "pyproject.toml").write_text('[project]\nname = "other-app"\nversion = "1.0.0"\n')
    (root / "src" / "app.py").write_text("print('mine')\n")
    (root / "tests" / "test_app.py").write_text("def test_ok(): pass\n")
    return root


def _snapshot(root):
    return {p.relative_to(root).as_posix(): p.read_bytes() for p in sorted(root.rglob("*")) if p.is_file()}


@pytest.mark.parametrize("argv", [["update", "--yes"], ["system", "update", "--yes"]],
                         ids=["tito update", "tito system update"])
def test_update_from_an_unrelated_project_changes_nothing(tmp_path, monkeypatch, capsys, argv):
    from tito.main import TinyTorchCLI
    other = _unrelated_project(tmp_path)
    (other / "sub").mkdir()
    before = _snapshot(other)
    monkeypatch.chdir(other / "sub")
    monkeypatch.setenv("TITO_ALLOW_SYSTEM", "1")
    monkeypatch.setattr(UpdateCommand, "_get_latest_version", lambda self: (NEW, f"tinytorch-v{NEW}"))
    monkeypatch.setattr(UpdateCommand, "_download_latest",
                        lambda self, temp, tag_name=None: _download_into(temp))
    pip_calls = []
    real_run = subprocess.run
    monkeypatch.setattr(update_mod.subprocess, "run",
                        lambda args, **k: pip_calls.append(args) if "pip" in args else real_run(args, **k))

    rc = TinyTorchCLI().run(argv)
    out = capsys.readouterr().out
    assert _snapshot(other) == before, "update modified an unrelated project"
    assert not (other / ".tito").exists() and pip_calls == []
    assert rc != 0
    assert "This folder is not a TinyTorch install" in out


def test_unrelated_project_with_tinytorch_shaped_folders_is_still_refused(tmp_path, monkeypatch):
    other = _unrelated_project(tmp_path)
    for d in ("tito", "tinytorch"):
        (other / d).mkdir()
    before = _snapshot(other)
    rc, out = _update(other, monkeypatch)
    assert _snapshot(other) == before, "update modified an unrelated project"
    assert rc == 1 and "not a TinyTorch install" in out


def test_another_projects_name_is_final_whatever_tito_recorded(tmp_path, monkeypatch):
    """A stale TinyTorch stamp and marker don't override a pyproject.toml naming another project."""
    other = _unrelated_project(tmp_path)
    for d in ("tito", "tinytorch", ".tito"):
        (other / d).mkdir()
    for record in ("install.json", UpdateCommand.IN_PROGRESS_MARKER):
        (other / ".tito" / record).write_text(json.dumps({"project": "tinytorch", "version": OLD}))
    before = _snapshot(other)
    rc, out = _update(other, monkeypatch)
    assert _snapshot(other) == before, "update modified an unrelated project"
    assert rc == 1 and "belongs to the project 'other-app'" in out


def test_interrupted_first_update_can_be_retried(install, monkeypatch):
    """No stamp yet (first update), and the update dies while replacing pyproject.toml."""
    assert not (install / ".tito" / "install.json").exists()
    _interrupt_writes_to(install / "pyproject.toml", monkeypatch)
    rc, _ = _update(install, monkeypatch)
    assert rc == 1 and _marker(install).exists()
    monkeypatch.undo()                      # the disk is fine again
    rc, out = _update(install, monkeypatch)
    assert rc == 0, out
    assert _version_of(install) == NEW and not _marker(install).exists()


@pytest.mark.parametrize("damaged", ["[project\nname = ", "", "[project]\n"],
                         ids=["invalid TOML", "empty file", "cut off after the header"])
def test_damaged_pyproject_is_vouched_for_by_an_update_in_progress(install, monkeypatch, damaged):
    """With no project name in pyproject.toml, the in-progress marker identifies the install."""
    safe_io.atomic_write_json(_marker(install), {"project": "tinytorch", "target_version": NEW})
    (install / "pyproject.toml").write_text(damaged)
    rc, out = _update(install, monkeypatch)
    assert rc == 0, out
    assert _version_of(install) == NEW and not _marker(install).exists()


def test_an_old_install_stamp_alone_does_not_vouch(install, monkeypatch):
    """install.json may predate what the folder holds now; only an update in progress counts."""
    safe_io.atomic_write_json(install / ".tito" / "install.json", {"project": "tinytorch", "version": OLD})
    (install / "pyproject.toml").write_text("[project\nname = ")
    before = _snapshot(install)
    rc, out = _update(install, monkeypatch)
    assert rc == 1 and "no TinyTorch update is in progress" in out
    assert _snapshot(install) == before


def test_without_a_toml_parser_update_refuses(install, monkeypatch):
    import tito.core.version as version
    monkeypatch.setattr(version, "toml_parser", lambda: None)
    before = _snapshot(install)
    rc, out = _update(install, monkeypatch)
    assert rc == 1 and "pip install tomli" in out
    assert _snapshot(install) == before


def test_damaged_pyproject_without_a_record_is_refused(install, monkeypatch):
    (install / "pyproject.toml").write_text("[project\nname = ")
    before = _snapshot(install)
    rc, out = _update(install, monkeypatch)
    assert _snapshot(install) == before
    assert rc == 1 and "not a TinyTorch install" in out


def test_install_without_tito_folder_is_refused(install, monkeypatch):
    shutil.rmtree(install / "tito")
    before = _snapshot(install)
    rc, out = _update(install, monkeypatch)
    assert rc == 1 and "no tito/ folder" in out
    assert _snapshot(install) == before


# --- pyproject.toml is parsed as TOML, not scanned line by line ---

def _stale_tinytorch_records(root):
    """What an old TinyTorch install left behind in a folder now holding another project."""
    for d in ("tito", "tinytorch", ".tito"):
        (root / d).mkdir(exist_ok=True)
    for record in ("install.json", UpdateCommand.IN_PROGRESS_MARKER):
        (root / ".tito" / record).write_text(json.dumps({"project": "tinytorch", "version": OLD}))


@pytest.mark.parametrize("pyproject", [
    '[project] # metadata\nname = "other-app"\nversion = "1.0.0"\n',
    '[project]\nname = "other-app"\nversion = "1.0.0"\n'
    'description = """\nA tool that is not TinyTorch.\nname = "tinytorch"\n"""\n',
], ids=["comment after the header", "name line inside a multiline string"])
def test_toml_details_cannot_disguise_another_project(tmp_path, monkeypatch, pyproject):
    other = _unrelated_project(tmp_path)
    (other / "pyproject.toml").write_text(pyproject)
    _stale_tinytorch_records(other)
    before = _snapshot(other)
    rc, out = _update(other, monkeypatch)
    assert _snapshot(other) == before, "update modified an unrelated project"
    assert rc == 1 and "belongs to the project 'other-app'" in out


def test_truncated_pyproject_defers_to_the_marker(install, monkeypatch):
    """Cut off mid-name, the file is damaged, not a project called "tiny"."""
    full = _pyproject(OLD)
    (install / "pyproject.toml").write_text(full[: full.index("tinytorch") + 4])
    safe_io.atomic_write_json(_marker(install), {"project": "tinytorch", "target_version": NEW})
    rc, out = _update(install, monkeypatch)
    assert rc == 0, out
    assert _version_of(install) == NEW and not _marker(install).exists()


def test_comment_after_the_project_header_still_reads_tinytorchs_version(tmp_path):
    from tito.core.version import version_from_pyproject
    path = tmp_path / "pyproject.toml"
    path.write_text('[project] # metadata\nname = "tinytorch"\nversion = "1.2.3"\n')
    assert version_from_pyproject(path) == "1.2.3"


def test_tito_version_of_this_checkout_is_its_pyproject_version():
    from tito.core.version import toml_parser
    from tito.main import _get_version
    tomllib = toml_parser()
    pyproject = Path(__file__).parent.parent.parent / "pyproject.toml"
    with open(pyproject, "rb") as f:
        assert _get_version() == tomllib.load(f)["project"]["version"]
