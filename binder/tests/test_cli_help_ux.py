"""Unit and CLI regression tests for Binder CLI help, UX, and safe scripts."""

from __future__ import annotations

import importlib.util
import os
import re
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
BINDER = REPO_ROOT / "binder" / "binder"
TAXONOMY = REPO_ROOT / "taxonomy" / "taxonomy"
REGEN_SCRIPT = (
    REPO_ROOT / "binder" / "tools" / "scripts" / "maintenance" / "regen_captions_baseline.py"
)
CAPTIONS_BASELINE = (
    REPO_ROOT / "books" / "config" / "binder" / "baselines" / "captions_baseline.json"
)

ANSI_ESCAPE = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")


def _run_binder(*args: str, columns: int = 120) -> tuple[int, str]:
    env = os.environ.copy()
    env["COLUMNS"] = str(columns)
    env["NO_COLOR"] = "1"
    proc = subprocess.run(
        [str(BINDER), *args],
        cwd=REPO_ROOT,
        env=env,
        text=True,
        capture_output=True,
        timeout=30,
        check=False,
    )
    output = ANSI_ESCAPE.sub("", proc.stdout + proc.stderr)
    return proc.returncode, output


@pytest.mark.parametrize("columns", (80, 120))
def test_format_help_does_not_truncate_targets_and_documents_check_flag(columns: int):
    code, out = _run_binder("format", "--help", columns=columns)
    assert code == 0
    assert "percent-tables" in out
    assert "mitpress-terms" in out
    assert "-c, --check" in out
    assert "…" not in out


def test_top_level_help_lists_four_volumes_and_omits_dead_figure_commands():
    code, out = _run_binder("help")
    assert code == 0
    for expected in (
        "build html --vol1..--vol4",
        "build pdf --vol1..--vol4",
        "build epub --vol1..--vol4",
        "list --vol1..--vol4",
    ):
        assert expected in out
    for removed in ("render figures", "build figures", "layout figures", "concepts build|check|refresh"):
        assert removed not in out


def test_build_layout_error_mentions_all_four_volumes():
    code, out = _run_binder("build", "html", "--vol1", "--layout")
    assert code == 1
    assert "--vol1..--vol4" in out
    assert "or ./binder/binder build pdf --vol2 --layout" not in out


@pytest.mark.parametrize("sub", ("figures", "diagrams"))
def test_build_figures_and_diagrams_fail_cleanly(sub: str):
    code, out = _run_binder("build", sub, "--vol2")
    assert code == 1
    assert f"binder build {sub}" in out
    assert "Traceback" not in out


def test_layout_help_reconciles_margins_and_overlaps_and_drops_dead_figures():
    code, out = _run_binder("layout", "--help")
    assert code == 0
    assert "anchor-based 'margins' scan is blind to" not in out
    assert "margins" in out and "overlaps" in out
    assert "--legacy" in out
    assert "--strict" in out
    assert "{chapter,collisions,check,margins,overlaps,release,purpose,tables}" in out

    bad_code, bad_out = _run_binder("layout", "figures", "--vol2")
    assert bad_code == 1
    assert "Traceback" not in bad_out
    assert "FigureContactSheetBuilder" not in bad_out


def test_render_help_and_dead_subcommands():
    code, out = _run_binder("render", "help")
    assert code == 0
    assert "all volumes" in out
    assert "both volumes" not in out
    assert "render figures" not in out

    for dead in ("figures", "diagrams"):
        bad_code, bad_out = _run_binder("render", dead, "--vol2")
        assert bad_code == 1
        assert "Traceback" not in bad_out
        assert "FigureContactSheetBuilder" not in bad_out


def test_audit_help_documents_flags_and_real_ledger_path():
    for argv in (("audit",), ("audit", "help"), ("audit", "--help")):
        code, out = _run_binder(*argv)
        assert code == 0
        for expected in (
            "--vol1..--vol4",
            "--all",
            "--list",
            "--report",
            "books/_build/audit/",
        ):
            assert expected in out


def test_concepts_retired_and_taxonomy_cli_prints_help_and_exits_zero():
    for argv in (("concepts",), ("concepts", "check")):
        code, out = _run_binder(*argv)
        assert code == 1
        assert "./taxonomy/taxonomy" in out

    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    env["NO_COLOR"] = "1"
    for argv in ((), ("help",), ("--help",)):
        proc = subprocess.run(
            [str(TAXONOMY), *argv],
            cwd=REPO_ROOT,
            env=env,
            text=True,
            capture_output=True,
            timeout=30,
            check=False,
        )
        out = ANSI_ESCAPE.sub("", proc.stdout + proc.stderr)
        assert proc.returncode == 0
        assert "usage: taxonomy" in out
        assert "build" in out and "check" in out

    bad_proc = subprocess.run(
        [str(TAXONOMY), "nonexistent-action"],
        cwd=REPO_ROOT,
        env=env,
        text=True,
        capture_output=True,
        timeout=30,
        check=False,
    )
    assert bad_proc.returncode == 1


def test_fix_help_and_bib_messages_are_accurate():
    code, out = _run_binder("fix", "help")
    assert code == 0
    assert "books/vol1/08_training/08_training.qmd" in out
    assert "books/vol1/training/training.qmd" not in out

    for argv in (("fix", "bib", "sync"), ("fix", "bib", "check", "--vol4")):
        bib_code, bib_out = _run_binder(*argv)
        assert bib_code == 1
        assert "books/shared/references.bib" not in bib_out
        assert "books/references.bib" in bib_out
        assert "invalid choice" not in bib_out


def test_hello_and_about_use_working_examples_and_accurate_counts():
    hello_code, hello_out = _run_binder("hello")
    assert hello_code == 0
    assert "./binder/binder build intro --vol1" in hello_out
    assert "./binder/binder preview vol1/01_introduction" in hello_out

    about_code, about_out = _run_binder("about")
    assert about_code == 0
    assert "10+" not in about_out
    assert "Volumes" in about_out


def test_regen_captions_baseline_help_does_not_mutate_disk():
    before = CAPTIONS_BASELINE.read_bytes()
    proc = subprocess.run(
        [sys.executable, str(REGEN_SCRIPT), "--help"],
        cwd=REPO_ROOT,
        text=True,
        capture_output=True,
        timeout=15,
        check=False,
    )
    assert proc.returncode == 0
    assert "--dry-run" in proc.stdout
    assert CAPTIONS_BASELINE.read_bytes() == before


def test_regen_captions_baseline_dry_run_skips_write(tmp_path: Path, monkeypatch, capsys):
    spec = importlib.util.spec_from_file_location("_test_regen_captions", REGEN_SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    target = tmp_path / "captions_baseline.json"
    target.write_text('{"sentinel": true}\n', encoding="utf-8")
    monkeypatch.setattr(mod, "CAPTIONS_BASELINE_PATH", target)
    monkeypatch.setattr(mod, "REPO_ROOT", tmp_path)

    fake_result = SimpleNamespace(issues=[SimpleNamespace(file="books/vol1/ch.qmd")])

    class _FakeValidate:
        def __init__(self, config_manager, chapter_discovery):
            pass

        def _run_table_caption_required(self, root):
            return fake_result

        def _run_figure_label_required(self, root):
            return SimpleNamespace(issues=[])

        def _run_listing_caption_required(self, root):
            return SimpleNamespace(issues=[])

    monkeypatch.setattr(mod, "ValidateCommand", _FakeValidate)

    rc = mod.main(["--dry-run"])
    assert rc == 0
    assert target.read_text(encoding="utf-8") == '{"sentinel": true}\n'
    out = capsys.readouterr().out
    assert "table_caption_required: 1 violations across 1 files" in out
    assert "Dry run:" in out
