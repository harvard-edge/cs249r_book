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


def _break_second_version_file(root, monkeypatch):
    real = shutil.copy2
    def copy2(src, dst, *a, **k):
        if Path(dst) == root / "tinytorch" / "__init__.py":
            raise OSError("permission denied")
        return real(src, dst, *a, **k)
    monkeypatch.setattr(update_mod.shutil, "copy2", copy2)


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
    """Updates are serialized; the one that waited rechecks and does not reinstall."""
    import threading
    from tito.core.safe_io import locked
    holding, finish = threading.Event(), threading.Event()

    def first_update():
        with locked(install / ".tito" / UpdateCommand.UPDATE_LOCK):
            holding.set()
            assert finish.wait(10)
            (install / "pyproject.toml").write_text(_pyproject(NEW))  # it installed NEW

    first = threading.Thread(target=first_update, daemon=True)
    first.start()
    assert holding.wait(10)
    pip_log, result = [], {}
    second = threading.Thread(
        target=lambda: result.update(zip(("rc", "out"), _update(install, monkeypatch, pip_log=pip_log))),
        daemon=True)
    second.start()
    second.join(0.5)
    assert second.is_alive(), "the second update did not wait for the first"
    finish.set()
    first.join(10)
    second.join(20)
    assert not first.is_alive() and not second.is_alive()
    assert result["rc"] == 0
    assert "Nothing to do" in result["out"]
    assert pip_log == []
