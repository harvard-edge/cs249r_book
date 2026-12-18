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

OLD, NEW = "0.1.0", "0.2.0"
UP_TO_DATE = "You're on the latest version"


def _pyproject(version):
    return f'[project]\nname = "tinytorch"\nversion = "{version}"\n'


def _version_of(root):
    """What `tinytorch.__version__` reports for this install: pyproject.toml's [project].version."""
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


def _update(root, monkeypatch, pip_rc=0, drop=()):
    """Run `tito system update --yes` against ``root`` with the network and pip faked."""
    cmd = UpdateCommand(CLIConfig.from_project_root(root))
    cmd.console = Console(file=io.StringIO(), force_terminal=False, color_system=None, width=200)
    monkeypatch.setattr(cmd, "_get_current_version", lambda: _version_of(root))
    monkeypatch.setattr(cmd, "_get_latest_version", lambda: (NEW, f"tinytorch-v{NEW}"))
    monkeypatch.setattr(cmd, "_download_latest", lambda temp, tag_name=None: _download_into(temp, drop))
    real_run = subprocess.run

    def run(args, **kwargs):
        if "pip" in args:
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
    # version files say after the failed attempt.
    rc, out = _update(install, monkeypatch)
    assert UP_TO_DATE not in out, f"after a failed {step}, the retry was refused:\n{out}"
    assert rc == 0, out
    assert _version_of(install) == NEW
    assert (install / "src" / "a.py").read_text() == "new\n"
    assert json.loads((install / ".tito" / "install.json").read_text())["version"] == NEW

    # And once it has finished, the install is up to date.
    rc, out = _update(install, monkeypatch)
    assert rc == 0 and UP_TO_DATE in out

    # The failed run told the student how to recover, and nothing is left pending.
    assert "run `tito system update` again" in failed_out
    assert not (install / ".tito" / UpdateCommand.IN_PROGRESS_MARKER).exists()


@pytest.mark.parametrize("missing", ["pyproject.toml", "tinytorch/__init__.py"])
def test_incomplete_download_changes_nothing(install, monkeypatch, missing):
    rc, out = _update(install, monkeypatch, drop=[missing])
    assert rc == 1
    assert "Nothing was changed" in out
    assert _version_of(install) == OLD
    assert (install / "src" / "a.py").read_text() == "old\n"
    assert not (install / ".tito" / UpdateCommand.IN_PROGRESS_MARKER).exists()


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
