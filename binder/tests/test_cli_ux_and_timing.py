"""Tests for Binder CLI ergonomics, --timing output, catalog parity, caching, and batching."""

from __future__ import annotations

import io
import json
import os
import subprocess
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import yaml
from rich.console import Console

import binder.cli.commands.validate as vmod
import binder.cli.main as main_mod
from binder.cli.commands.validate import Scope, ValidateCommand

ROOT = Path(__file__).resolve().parents[2]
BINDER = ROOT / "binder" / "binder"

EXTERNAL_EPUBCHECK_CODES = frozenset({
    "RSC-016 (FATAL)",
    "RSC-005",
    "RSC-020",
    "RSC-012",
    "OPF-014",
})


def _run_binder(*argv: str) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env.update({"NO_COLOR": "1", "TERM": "dumb", "PYTHONUNBUFFERED": "1"})
    return subprocess.run(
        [str(BINDER), *argv],
        cwd=ROOT,
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )


@pytest.mark.parametrize("flag", ["--help", "-h", "help"])
def test_top_level_help_flags_exit_zero_and_show_active_commands(flag):
    proc = _run_binder(flag)
    output = proc.stdout + proc.stderr
    assert proc.returncode == 0, output
    assert "MLSysBook CLI" in output
    assert "headings" in output
    assert "notation" in output
    assert "newsletter" not in output


def test_validate_alias_help_renders_rich_group_catalog():
    proc = _run_binder("validate", "help")
    output = proc.stdout + proc.stderr
    assert proc.returncode == 0, output
    assert "binder check <group>" in output
    assert "notation" in output
    assert "smoke" in output


def test_extract_global_flags_preserves_subcommand_output_flag():
    verbose, open_after, args = main_mod._extract_global_flags(
        ["check", "references", "--scope", "hallucinator", "-o", "report.md"]
    )
    assert verbose is False
    assert open_after is False
    assert args == ["check", "references", "--scope", "hallucinator", "-o", "report.md"]

    v2, o2, a2 = main_mod._extract_global_flags(
        ["validate", "references", "-o", "out.md", "-v"]
    )
    assert v2 is False
    assert o2 is False
    assert a2 == ["validate", "references", "-o", "out.md", "-v"]


def test_extract_global_flags_supports_build_trailing_and_leading_flags():
    verbose, open_after, args = main_mod._extract_global_flags(
        ["build", "pdf", "--vol1", "-v", "-o"]
    )
    assert verbose is True
    assert open_after is True
    assert args == ["build", "pdf", "--vol1"]

    v2, o2, a2 = main_mod._extract_global_flags(
        ["-v", "-o", "build", "html", "--vol2"]
    )
    assert v2 is True
    assert o2 is True
    assert a2 == ["build", "html", "--vol2"]


def test_check_references_receives_output_path_through_cli(tmp_path):
    captured = {}

    verbose, open_after, args = main_mod._extract_global_flags(
        ["check", "references", "--scope", "hallucinator", "-o", "report.md"]
    )
    assert verbose is False and open_after is False
    cli = main_mod.MLSysBookCLI(verbose=verbose, open_after=open_after)
    validate_cls = type(cli.validate_command)

    def fake_run_refs(self, root, ns=None):
        captured["refs_output"] = getattr(ns, "refs_output", None)
        captured["files"] = list(getattr(ns, "files", []))
        return vmod.ValidationRunResult(
            name="references",
            description="stub",
            files_checked=1,
            issues=[],
            elapsed_ms=1,
        )

    with patch.object(validate_cls, "_run_check_references", fake_run_refs):
        ok = cli.run(args)
    assert ok is True
    assert captured["refs_output"] == "report.md"
    assert captured["files"] == []


def test_check_cli_timing_exits_zero_and_displays_sorted_timing_table():
    proc = _run_binder("check", "cli", "--timing")
    output = proc.stdout + proc.stderr
    assert proc.returncode == 0, output
    assert "Binder Check Timing" in output
    assert "Scope" in output
    assert "Time (s)" in output
    assert "Total" in output
    assert "binder-canonical" in output


def test_check_json_includes_total_elapsed_ms():
    proc = _run_binder("check", "cli", "--scope", "binder-canonical", "--json")
    assert proc.returncode == 0, proc.stdout + proc.stderr
    payload = json.loads(proc.stdout)
    assert payload["status"] == "passed"
    assert "total_elapsed_ms" in payload
    assert isinstance(payload["total_elapsed_ms"], int)
    assert payload["total_elapsed_ms"] == sum(r["elapsed_ms"] for r in payload["runs"])


def test_print_group_help_includes_live_scopes_missing_from_catalog():
    cmd = object.__new__(ValidateCommand)
    augmented = dict(ValidateCommand.GROUPS)
    augmented["prose"] = [
        *ValidateCommand.GROUPS["prose"],
        Scope("live-uncataloged-default", "_run_dummy", default=True, note="uncataloged default check"),
        Scope("live-uncataloged-optin", "_run_dummy", default=False, note="uncataloged opt-in check"),
    ]
    cmd.GROUPS = augmented

    buf = io.StringIO()
    test_console = Console(file=buf, color_system=None, width=140)
    orig_console = vmod.console
    try:
        vmod.console = test_console
        cmd._print_group_help("prose")
    finally:
        vmod.console = orig_console

    rendered = buf.getvalue()
    assert "live-uncataloged-default" in rendered
    assert "live-uncataloged-optin" in rendered
    assert "default" in rendered
    assert "opt-in" in rendered
    assert "uncataloged default check" in rendered


def test_check_catalog_error_codes_and_default_scopes_match_codebase():
    catalog_path = ROOT / "binder" / "cli" / "data" / "check_catalog.yaml"
    catalog = yaml.safe_load(catalog_path.read_text(encoding="utf-8"))
    all_py = "\n".join(
        p.read_text(encoding="utf-8", errors="ignore")
        for p in (ROOT / "binder").rglob("*.py")
    )

    missing_codes = []
    for group_name, group_doc in catalog["groups"].items():
        for err in group_doc.get("error_codes", []):
            code = err["code"]
            if code in EXTERNAL_EPUBCHECK_CODES:
                continue
            if f'"{code}"' not in all_py and f"'{code}'" not in all_py:
                missing_codes.append(f"{group_name}.{code}")
    assert not missing_codes, f"Catalog error codes not emitted in binder/: {missing_codes}"

    missing_defaults = []
    for group_name, group_doc in catalog["groups"].items():
        catalog_scopes = {s["name"] for s in group_doc.get("scopes", [])}
        for live_scope in ValidateCommand.GROUPS[group_name]:
            if live_scope.default and live_scope.name not in catalog_scopes:
                missing_defaults.append(f"{group_name}.{live_scope.name}")
    assert not missing_defaults, f"Default scopes missing from check_catalog.yaml: {missing_defaults}"


def test_bold_definitions_is_registered_only_in_index():
    prose_scopes = {sc.name for sc in ValidateCommand.GROUPS["prose"]}
    index_scopes = {sc.name for sc in ValidateCommand.GROUPS["index"]}
    assert "bold-definitions" not in prose_scopes
    assert "bold-definitions" in index_scopes


def test_multi_file_batching_runs_code_group_once(tmp_path, capsys):
    qmds = []
    for idx in range(3):
        p = tmp_path / f"ch{idx}.qmd"
        p.write_text(f"# Chapter {idx}\n\nSimple prose.\n", encoding="utf-8")
        qmds.append(p)

    config = SimpleNamespace(root_dir=tmp_path, book_dir=tmp_path)
    cmd = ValidateCommand(config, None)
    call_count = 0
    orig_run_group = cmd._run_group

    def counting_run_group(*args, **kwargs):
        nonlocal call_count
        call_count += 1
        return orig_run_group(*args, **kwargs)

    with patch.object(cmd, "_run_group", side_effect=counting_run_group):
        ok = cmd.run(["code", "--scope", "python-echo", "--scope", "lego-units", *map(str, qmds), "--json"])

    assert ok is True
    assert call_count == 1
    summary = json.loads(capsys.readouterr().out)
    assert len(summary["runs"]) == 2
    assert [r["files_checked"] for r in summary["runs"]] == [3, 3]
    assert summary["paths"] == [str(p.resolve()) for p in qmds]


def test_bib_hygiene_and_style_share_parse_bib_within_one_run(tmp_path, capsys):
    bib = tmp_path / "references.bib"
    bib.write_text(
        "@article{smith2024test,\n"
        "  author = {Smith, Alice},\n"
        "  title = {Systems testing},\n"
        "  journal = {Journal of Systems},\n"
        "  year = {2024},\n"
        "  volume = {10},\n"
        "  pages = {1--10},\n"
        "}\n",
        encoding="utf-8",
    )
    config = SimpleNamespace(root_dir=tmp_path, book_dir=tmp_path)
    cmd = ValidateCommand(config, None)

    from binder.cli.checks import bib_lint

    with patch.object(bib_lint, "parse_bib", wraps=bib_lint.parse_bib) as spy_parse:
        ok = cmd.run(["bib", "--scope", "hygiene", "--scope", "style", "--path", str(bib), "--json"])
        assert ok is True
        assert spy_parse.call_count == 1

    # Next run starts with a cleared cache and parses fresh content.
    capsys.readouterr()
    with patch.object(bib_lint, "parse_bib", wraps=bib_lint.parse_bib) as spy_parse_2:
        ok2 = cmd.run(["bib", "--scope", "hygiene", "--path", str(bib), "--json"])
        assert ok2 is True
        assert spy_parse_2.call_count == 1


def test_case_study_sources_skips_vol1_edits_when_files_passed(tmp_path):
    (tmp_path / "books" / "vol1" / "01_intro").mkdir(parents=True)
    (tmp_path / "books" / "vol4" / "01_phys").mkdir(parents=True)
    (tmp_path / "books" / "references.bib").write_text(
        "@article{known2024,\n  title = {Known},\n}\n", encoding="utf-8"
    )
    vol1_qmd = tmp_path / "books" / "vol1" / "01_intro" / "01_intro.qmd"
    vol1_qmd.write_text("# Vol 1\n", encoding="utf-8")
    vol4_qmd = tmp_path / "books" / "vol4" / "01_phys" / "01_phys.qmd"
    vol4_qmd.write_text(
        '::: {.callout-case-study title="Uncited"}\nNo citation here.\n:::\n',
        encoding="utf-8",
    )

    config = SimpleNamespace(root_dir=tmp_path, book_dir=tmp_path / "books")
    cmd = ValidateCommand(config, None)

    # Editing only a Vol 1 file skips Vol 4 case-study scanning.
    ns_vol1 = SimpleNamespace(files=[str(vol1_qmd)])
    res_vol1 = cmd._run_case_study_sources(tmp_path / "books", ns_vol1)
    assert res_vol1.passed is True
    assert res_vol1.files_checked == 0

    # Passing the Vol 4 file directly catches the uncited case study.
    ns_vol4 = SimpleNamespace(files=[str(vol4_qmd)])
    res_vol4 = cmd._run_case_study_sources(tmp_path / "books", ns_vol4)
    assert res_vol4.passed is False
    assert any(i.code == "no-citation" for i in res_vol4.issues)


def test_the_case_study_check_covers_every_war_story_in_the_book():
    """The boxes were renamed once and the check went on passing without reading any."""
    from binder.cli.checks.case_study_provenance import REPO, collect

    chapters = (REPO / "books").glob("vol[1-4]/**/*.qmd")
    boxes = sum(page.read_text(encoding="utf-8").count(".callout-war-story") for page in chapters)
    checked, _ = collect()
    assert checked == boxes > 0


def test_web_requests_for_the_bibliography_name_no_person():
    from binder.cli.checks import bib_checks

    source = Path(bib_checks.__file__).read_text(encoding="utf-8")
    assert "@" not in bib_checks._USER_AGENT
    assert "mailto:" not in source


def test_figure_print_scale_filters_out_chapters_without_fig_divs(tmp_path):
    no_fig = tmp_path / "no_fig.qmd"
    no_fig.write_text("```{python}\nx = 1\n```\n", encoding="utf-8")
    with_fig = tmp_path / "with_fig.qmd"
    with_fig.write_text(
        "::: {#fig-demo}\n```{python}\nprint('plot')\n```\n:::\n",
        encoding="utf-8",
    )

    config = SimpleNamespace(root_dir=tmp_path, book_dir=tmp_path)
    cmd = ValidateCommand(config, None)
    seen = []

    def fake_check_chapters(qmds, repo_root, workers=4):
        seen.extend(qmds)
        return []

    from binder.cli.checks import figure_print_scale as fps

    with patch.object(fps, "check_chapters", side_effect=fake_check_chapters):
        res = cmd._run_figure_print_scale(
            tmp_path, SimpleNamespace(files=[str(no_fig), str(with_fig)])
        )
    assert res.passed is True
    assert res.files_checked == 1
    assert seen == [with_fig.resolve()]
