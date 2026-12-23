"""Help pages: they open, exit cleanly, and name only commands that exist."""

from __future__ import annotations

import io
import os
import re
import subprocess
from pathlib import Path

import pytest
from rich.console import Console

from binder.cli.commands import _check_report as report
from binder.cli.commands._check_groups import Scope
from binder.cli.commands.validate import ValidateCommand

REPO_ROOT = Path(__file__).resolve().parents[3]
BINDER = REPO_ROOT / "binder" / "binder"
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


TAXONOMY = REPO_ROOT / "taxonomy" / "taxonomy"


def test_dedicated_check_help_panels():
    """Ensure dedicated help panels for structure, numbers, figures, prose, and refs render cleanly."""
    out = io.StringIO()
    test_console = Console(file=out, color_system=None, width=120)
    orig_console = report.console
    try:
        report.console = test_console

        # Test group help panels
        for grp in ["structure", "numbers", "figures", "prose", "refs", "epub"]:
            out.seek(0)
            out.truncate(0)
            report.print_group_help(grp, ValidateCommand.GROUPS)
            rendered = out.getvalue()
            assert f"binder check {grp} — scopes" in rendered
            assert "Error codes" in rendered
            assert "Common invocations:" in rendered

        # Test general check help
        out.seek(0)
        out.truncate(0)
        report.print_check_help(ValidateCommand.GROUPS)
        check_help = out.getvalue()
        assert "--json" in check_help
        assert "--plain" in check_help
        assert "machine-readable" in check_help
    finally:
        report.console = orig_console


@pytest.mark.parametrize("flag", ["--help", "-h", "help"])
def test_top_level_help_flags_exit_zero_and_show_active_commands(flag):
    code, output = _run_binder(flag)
    assert code == 0, output
    assert "MLSysBook CLI" in output
    assert "headings" in output
    assert "notation" in output
    assert "newsletter" not in output


def test_validate_alias_help_renders_rich_group_catalog():
    code, output = _run_binder("validate", "help")
    assert code == 0, output
    assert "binder check <group>" in output
    assert "notation" in output
    assert "smoke" in output


def test_print_group_help_includes_live_scopes_missing_from_catalog():
    augmented = dict(ValidateCommand.GROUPS)
    augmented["prose"] = [
        *ValidateCommand.GROUPS["prose"],
        Scope("live-uncataloged-default", default=True, note="uncataloged default check"),
        Scope("live-uncataloged-optin", default=False, note="uncataloged opt-in check"),
    ]

    buf = io.StringIO()
    test_console = Console(file=buf, color_system=None, width=140)
    orig_console = report.console
    try:
        report.console = test_console
        report.print_group_help("prose", augmented)
    finally:
        report.console = orig_console

    rendered = buf.getvalue()
    assert "live-uncataloged-default" in rendered
    assert "live-uncataloged-optin" in rendered
    assert "default" in rendered
    assert "opt-in" in rendered
    assert "uncataloged default check" in rendered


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
