"""The `binder` program starts from any folder and sets up what a build needs."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from binder.cli.main import MLSysBookCLI

REPO_ROOT = Path(__file__).resolve().parents[3]


def test_clean_pythonpath_main_import():
    """Verify entry-point import works without PYTHONPATH."""
    clean_env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    main_proc = subprocess.run(
        [sys.executable, "-c", "from binder.cli.main import main; assert callable(main)"],
        cwd=REPO_ROOT,
        env=clean_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert main_proc.returncode == 0, (
        f"from binder.cli.main import main failed without PYTHONPATH:\n"
        f"{main_proc.stdout}\n{main_proc.stderr}"
    )


def test_standalone_cli_and_canonical_imports(tmp_path: Path):
    """Verify standalone check CLIs and canonical binder.cli.* imports work cleanly."""
    clean_env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}

    for script in (
        "binder/tools/scripts/maintenance/bib_lint.py",
        "binder/cli/main.py",
    ):
        proc = subprocess.run(
            [sys.executable, script, "--help"],
            cwd=REPO_ROOT,
            env=clean_env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, (
            f"Standalone CLI failed: {script} --help\n{proc.stdout}\n{proc.stderr}"
        )

    outside_cwd = Path("/tmp") if Path("/tmp").is_dir() else tmp_path
    tmp_main_proc = subprocess.run(
        [sys.executable, str(REPO_ROOT / "binder" / "cli" / "main.py"), "--help"],
        cwd=outside_cwd,
        env=clean_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert tmp_main_proc.returncode == 0, (
        f"Standalone CLI failed from {outside_cwd}: binder/cli/main.py --help\n"
        f"{tmp_main_proc.stdout}\n{tmp_main_proc.stderr}"
    )

    canonical_modules = (
        "binder.tools.scripts.maintenance.bib_lint",
        "binder.topics.registry",
        "binder.cli.layout.table_audit",
        "binder.topics.pdf.verify",
        "binder.cli.core.cell_runner",
        "binder.cli.commands.info",
    )
    env = dict(clean_env)
    env["PYTHONPATH"] = str(REPO_ROOT)
    for mod_name in canonical_modules:
        proc = subprocess.run(
            [sys.executable, "-c", f"import {mod_name}"],
            cwd=REPO_ROOT / "binder" / "tests",
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, (
            f"Canonical import failed under PYTHONPATH={REPO_ROOT}: import {mod_name}\n"
            f"{proc.stdout}\n{proc.stderr}"
        )


def test_main_configures_texinputs(monkeypatch) -> None:
    """binder.cli.main:main configures TEXINPUTS with books/assets/tikz// for TeX builds."""
    expected_assets = f"{(REPO_ROOT / 'books' / 'assets' / 'tikz').resolve()}//"
    probe = (
        "import contextlib, io, json, os, sys\n"
        "from binder.cli.main import main\n"
        "sys.argv = ['binder', '--help']\n"
        "with contextlib.redirect_stdout(io.StringIO()):\n"
        "    try:\n"
        "        main()\n"
        "    except SystemExit as exc:\n"
        "        assert exc.code in (0, None), f'Unexpected exit code: {exc.code}'\n"
        "print(json.dumps({'texinputs': os.environ.get('TEXINPUTS', '')}))\n"
    )

    # Case 1: TEXINPUTS initially unset -> prepends assets// and keeps trailing separator.
    env_unset = {k: v for k, v in os.environ.items() if k not in ("TEXINPUTS", "PYTHONPATH")}
    proc_unset = subprocess.run(
        [sys.executable, "-c", probe],
        cwd=REPO_ROOT,
        env=env_unset,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_unset.returncode == 0, (
        f"main(--help) failed with TEXINPUTS unset:\n{proc_unset.stdout}\n{proc_unset.stderr}"
    )
    texinputs_unset = json.loads(proc_unset.stdout.strip().splitlines()[-1])["texinputs"]
    assert texinputs_unset, "TEXINPUTS was not configured by binder.cli.main:main"
    assert texinputs_unset.split(os.pathsep)[0] == expected_assets
    assert texinputs_unset.endswith(os.pathsep), (
        f"TEXINPUTS must retain trailing '{os.pathsep}' so TeX keeps default search paths: "
        f"{texinputs_unset!r}"
    )

    # Case 2: TEXINPUTS preset -> prepends assets// and preserves existing entries.
    env_preset = dict(env_unset)
    env_preset["TEXINPUTS"] = f"/custom/tex//{os.pathsep}"
    proc_preset = subprocess.run(
        [sys.executable, "-c", probe],
        cwd=REPO_ROOT,
        env=env_preset,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_preset.returncode == 0, (
        f"main(--help) failed with TEXINPUTS preset:\n{proc_preset.stdout}\n{proc_preset.stderr}"
    )
    texinputs_preset = json.loads(proc_preset.stdout.strip().splitlines()[-1])["texinputs"]
    parts_preset = texinputs_preset.split(os.pathsep)
    assert parts_preset[0] == expected_assets
    assert "/custom/tex//" in parts_preset

    # Case 3: TEXINPUTS already contains assets// -> idempotent (no duplicate entry).
    env_idem = dict(env_unset)
    env_idem["TEXINPUTS"] = texinputs_preset
    proc_idem = subprocess.run(
        [sys.executable, "-c", probe],
        cwd=REPO_ROOT,
        env=env_idem,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_idem.returncode == 0, (
        f"main(--help) failed on idempotent TEXINPUTS check:\n{proc_idem.stdout}\n{proc_idem.stderr}"
    )
    texinputs_idem = json.loads(proc_idem.stdout.strip().splitlines()[-1])["texinputs"]
    assert texinputs_idem.split(os.pathsep).count(expected_assets) == 1

    # Case 4: Relative repo_root (Path(".")) resolves to an absolute path in TEXINPUTS.
    from binder.cli.main import _configure_texinputs

    monkeypatch.chdir(REPO_ROOT)
    monkeypatch.delenv("TEXINPUTS", raising=False)
    _configure_texinputs(Path("."))
    rel_texinputs = os.environ.get("TEXINPUTS", "")
    first_entry = rel_texinputs.split(os.pathsep)[0]
    assert first_entry == expected_assets
    assert Path(first_entry.removesuffix("//")).is_absolute()


@pytest.mark.parametrize("target", ["--vol2", "-2", "vol2", "--vol4"])
def test_explicit_volume_excludes_all(target):
    with pytest.raises(ValueError, match="--all"):
        MLSysBookCLI._parse_build_args(None, ["html", target, "--all"])


def test_canonical_imports_succeed_without_shadow_roots() -> None:
    """binder.cli.main and command modules import cleanly under repo root with no shadow modules."""
    stmt = (
        "import sys; "
        "from binder.cli.main import main; "
        "import binder.cli.commands.validate, binder.cli.commands._validation_targets, "
        "binder.cli.commands._precommit_runner, binder.cli.commands.formatting, "
        "binder.topics.registry; "
        "shadows = [m for m in ('cli', 'core', 'commands', 'checks', 'layout') if m in sys.modules]; "
        "assert not shadows, f'Shadow modules loaded: {shadows}'"
    )
    pypath = str(REPO_ROOT)
    proc = subprocess.run(
        [sys.executable, "-I", "-c", f"import sys; sys.path.insert(0, {pypath!r}); {stmt}"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    # Fallback without -I if user site-packages (rich/yaml) are outside stdlib
    if proc.returncode != 0 and "No module named 'rich'" in proc.stderr:
        env = {k: v for k, v in __import__("os").environ.items() if k != "PYTHONPATH"}
        env["PYTHONPATH"] = pypath
        proc = subprocess.run(
            [sys.executable, "-c", stmt],
            cwd=REPO_ROOT,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
    assert proc.returncode == 0, f"Canonical import failed for PYTHONPATH={pypath}:\n{proc.stderr}"
