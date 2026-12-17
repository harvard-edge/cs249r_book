"""
The update copies version-bearing files last, only if every step worked.
"""

import json
import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from tito.core import safe_io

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
