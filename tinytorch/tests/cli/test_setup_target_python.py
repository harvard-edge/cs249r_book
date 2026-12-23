"""`tito setup` must install into the .venv it tells the student to activate.

Before 2026-12-22 it created .venv and then installed into the interpreter that
ran it, so activating .venv gave "No module named 'rich'".
"""
import sys
from pathlib import Path

import pytest

from tito.commands.setup import SetupCommand
from tito.core.config import CLIConfig
from tito.core.virtual_env_manager import get_venv_bin_dir


@pytest.fixture
def project(tmp_path):
    bin_dir = get_venv_bin_dir(tmp_path / ".venv")
    bin_dir.mkdir(parents=True)
    python = bin_dir / ("python.exe" if sys.platform == "win32" else "python")
    python.write_text("", encoding="utf-8")
    return SetupCommand(CLIConfig.from_project_root(tmp_path)), str(python)


def test_uses_the_created_venv(project, monkeypatch):
    command, venv_python = project
    monkeypatch.setattr(sys, "prefix", sys.base_prefix)
    assert command._target_python() == venv_python


def test_uses_the_created_venv_from_inside_another_environment(project, monkeypatch):
    command, venv_python = project
    monkeypatch.setattr(sys, "prefix", "/some/active/venv")
    assert command._target_python() == venv_python


def test_skip_venv_uses_the_running_interpreter(project, monkeypatch):
    command, _ = project
    monkeypatch.setattr(sys, "prefix", sys.base_prefix)
    command._skip_venv = True
    assert command._target_python() == sys.executable


def test_a_venv_without_python_stops_setup(project):
    """It must not fall back to the interpreter that happens to run tito."""
    command, venv_python = project
    Path(venv_python).unlink()
    with pytest.raises(FileNotFoundError):
        command._target_python()


def test_kernel_of_another_environment_is_not_accepted(project, monkeypatch, tmp_path):
    command, venv_python = project
    other = tmp_path / "other" / "python"
    other.parent.mkdir()
    other.write_text("", encoding="utf-8")

    def registered(path):
        kernels = {"tinytorch": {"spec": {"argv": [str(path)]}}}
        monkeypatch.setattr("tito.core.virtual_env_manager.list_kernelspecs", lambda python: kernels)

    registered(other)
    assert not command.check_jupyter_kernel()
    registered(venv_python)
    assert command.check_jupyter_kernel()


def test_force_does_not_delete_the_environment_tito_runs_from(project, monkeypatch):
    command, venv_python = project
    monkeypatch.setattr(sys, "prefix", str(Path(venv_python).parent.parent))
    assert not command.create_virtual_environment(force=True)
    assert Path(venv_python).exists()


def test_an_existing_venv_under_another_name_is_reused(tmp_path):
    get_venv_bin_dir(tmp_path / "venv").mkdir(parents=True)
    command = SetupCommand(CLIConfig.from_project_root(tmp_path))
    assert command.create_virtual_environment()
    assert not (tmp_path / ".venv").exists()
