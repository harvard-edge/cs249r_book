"""Isolated 4-volume CLI tests across Wave A Binder commands."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from unittest.mock import Mock

import pytest

from binder.cli.commands.audit import AuditCommand
from binder.cli.commands.bib import BibCommand
from binder.cli.commands.build import BuildCommand
from binder.cli.commands.headings import HeadingsCommand
from binder.cli.commands.info import InfoCommand
from binder.cli.commands.layout import LayoutCommand
from binder.cli.commands.release import ReleaseCommand
from binder.cli.commands.render import RenderCommand
from binder.cli.commands.reset import ResetCommand
from binder.cli.core.config import ConfigManager
from binder.cli.core.discovery import ChapterDiscovery
from binder.cli.main import MLSysBookCLI


def _make_four_vol_repo(tmp_path: Path) -> tuple[Path, ConfigManager, ChapterDiscovery]:
    books = tmp_path / "books"
    cfg_dir = books / "config"
    cfg_dir.mkdir(parents=True)
    (tmp_path / "bibs").mkdir()
    (books / "references.bib").write_text(
        "@article{smith2024,\n  author = {Smith, Alice},\n  title = {Systems},\n  year = {2024},\n}\n",
        encoding="utf-8",
    )

    for vol in ("vol1", "vol2", "vol3", "vol4"):
        for fmt in ("html", "pdf", "epub"):
            (cfg_dir / f"_quarto-{fmt}-{vol}.yml").write_text(
                f"project:\n  output-dir: _build/{fmt}-{vol}\nbook:\n  chapters:\n    - {vol}/01_ch/01_ch.qmd\n",
                encoding="utf-8",
            )
        ch_dir = books / vol / "01_ch"
        ch_dir.mkdir(parents=True)
        (ch_dir / "01_ch.qmd").write_text(
            f"# Chapter {vol.upper()} {{#sec-{vol}-ch}}\n\n"
            f"Some prose about {vol} systems (GPU) and @smith2024.\n\n"
            "| Metric | Value |\n"
            "|--------|-------|\n"
            "| Latency | 10 ms |\n\n"
            f": Metrics for {vol}. {{#tbl-{vol}-metrics}}\n",
            encoding="utf-8",
        )

    # Also plant a generated _build QMD that should be ignored
    stale = books / "_build" / "pdf-vol3" / "stale.qmd"
    stale.parent.mkdir(parents=True)
    stale.write_text("# Stale Generated File\n", encoding="utf-8")

    cfg = ConfigManager(tmp_path)
    disc = ChapterDiscovery(cfg.book_dir)
    return tmp_path, cfg, disc


def test_config_manager_four_volume_helpers(tmp_path: Path):
    _, cfg, _ = _make_four_vol_repo(tmp_path)

    for vol in ("vol1", "vol2", "vol3", "vol4"):
        assert cfg.get_volume_config(vol, "pdf") == cfg.book_dir / "config" / f"_quarto-pdf-{vol}.yml"

    pdf_configs = cfg.iter_volume_configs("pdf")
    assert [p.name for p in pdf_configs] == [
        "_quarto-pdf-vol1.yml",
        "_quarto-pdf-vol2.yml",
        "_quarto-pdf-vol3.yml",
        "_quarto-pdf-vol4.yml",
    ]
    assert [p.name for p in cfg.iter_volume_configs("html", volumes=("vol3", "vol4"))] == [
        "_quarto-html-vol3.yml",
        "_quarto-html-vol4.yml",
    ]
    with pytest.raises(ValueError, match="Unsupported format"):
        cfg.get_volume_config("vol3", "docx")
    with pytest.raises(ValueError, match="Unsupported format"):
        cfg.iter_volume_configs("docx")


def test_reset_command_supports_vol3_vol4_volume_and_all(tmp_path: Path):
    _, cfg, _ = _make_four_vol_repo(tmp_path)
    build_cmd = Mock()
    build_cmd.config_manager = cfg
    build_cmd.reset_build_config = Mock(return_value=True)
    cmd = ResetCommand(build_cmd)

    assert cmd.run(["pdf", "--vol3"]) is True
    build_cmd.reset_build_config.assert_called_once_with("pdf", "vol3")

    build_cmd.reset_build_config.reset_mock()
    assert cmd.run(["html", "--volume", "vol4"]) is True
    build_cmd.reset_build_config.assert_called_once_with("html", "vol4")

    build_cmd.reset_build_config.reset_mock()
    assert cmd.run(["all", "--all"]) is True
    assert build_cmd.reset_build_config.call_args_list == [
        (("html", None),),
        (("pdf", None),),
        (("epub", None),),
    ]

    assert cmd.run(["pdf", "--bogus"]) is False
    assert cmd.run(["pdf", "--help"]) is True


def test_info_command_supports_vol3_and_vol4(tmp_path: Path, capsys):
    _, cfg, disc = _make_four_vol_repo(tmp_path)
    cmd = InfoCommand(cfg, disc)

    assert cmd.run(["stats", "--vol3", "--json"]) is True
    out = json.loads(capsys.readouterr().out)
    assert out["files"] == 1
    assert out["path"].endswith("vol3")

    assert cmd.run(["stats", "--volume", "vol4", "--json"]) is True
    out4 = json.loads(capsys.readouterr().out)
    assert out4["files"] == 1
    assert out4["path"].endswith("vol4")

    assert cmd.run(["stats", "--bad-flag"]) is False
    assert cmd.run(["stats", "--help"]) is True


def test_bib_command_supports_vol3_vol4_and_volume(tmp_path: Path):
    _, cfg, disc = _make_four_vol_repo(tmp_path)
    cmd = BibCommand(cfg, disc)

    assert cmd.run(["list", "--vol3"]) is True
    assert cmd.run(["list", "--vol4"]) is True
    assert cmd.run(["list", "--volume", "vol3"]) is True
    assert cmd.run(["list", "--bad-flag"]) is False
    assert cmd.run(["list", "--help"]) is True


def test_release_command_four_volume_plan(tmp_path: Path, capsys):
    _, cfg, disc = _make_four_vol_repo(tmp_path)
    cmd = ReleaseCommand(cfg, disc)

    # Default dry-run plans all 4 volumes
    assert cmd.run(["--dry-run", "--json"]) is True
    payload = json.loads(capsys.readouterr().out)
    stage_ids = [s["id"] for s in payload["stages"]]
    for vol in ("vol1", "vol2", "vol3", "vol4"):
        assert f"labels-{vol}" in stage_ids
        assert f"build-{vol}-pdf" in stage_ids
        assert f"pdf-{vol}-verify" in stage_ids
    assert "final-check-all" in stage_ids

    # Scoped to --vol4
    assert cmd.run(["--vol4", "--dry-run", "--json"]) is True
    payload4 = json.loads(capsys.readouterr().out)
    stage_ids4 = [s["id"] for s in payload4["stages"]]
    assert "labels-vol4" in stage_ids4
    assert "build-vol4-pdf" in stage_ids4
    assert "build-vol1-pdf" not in stage_ids4

    # Scoped via --volume vol3
    assert cmd.run(["--volume", "vol3", "--dry-run", "--json"]) is True
    payload3 = json.loads(capsys.readouterr().out)
    assert payload3["options"]["volumes"] == ["vol3"]


def test_layout_command_bare_exit_zero_and_four_volume_support(tmp_path: Path):
    _, cfg, disc = _make_four_vol_repo(tmp_path)
    cmd = LayoutCommand(cfg, disc)

    # Bare layout prints help and exits cleanly (True)
    assert cmd.run([]) is True
    assert cmd.run(["--help"]) is True
    assert cmd.run(["--bad-flag"]) is False

    # --vol3 --no-build reaches PDF existence check for Vol3 (not rejected as unknown volume)
    called_vols: list[str] = []
    orig_default = cmd._default_volume_pdf

    def spy_pdf(vol: str) -> Path:
        called_vols.append(vol)
        return orig_default(vol)

    cmd._default_volume_pdf = spy_pdf  # type: ignore[method-assign]
    assert cmd.run(["--vol3", "--no-build"]) is False
    assert called_vols == ["vol3"]

    # tables subcommand accepts --vol4 --no-render
    assert cmd.run(["tables", "--vol4", "--no-render"]) is True
    assert (tmp_path / "binder" / ".layout" / "tables" / "vol4" / "tables.json").is_file()


def test_render_command_resolves_vol3_vol4_and_skips_build_dir(tmp_path: Path):
    _, cfg, disc = _make_four_vol_repo(tmp_path)
    cmd = RenderCommand(cfg, disc)

    ns_vol3 = argparse.Namespace(
        chapters=None, vol1=False, vol2=False, vol3=True, vol4=False, volume=None
    )
    files3 = cmd._resolve_qmd_files(ns_vol3)
    assert [p.relative_to(cfg.book_dir).as_posix() for p in files3] == ["vol3/01_ch/01_ch.qmd"]

    ns_vol4 = argparse.Namespace(
        chapters=None, vol1=False, vol2=False, vol3=False, vol4=False, volume="vol4"
    )
    files4 = cmd._resolve_qmd_files(ns_vol4)
    assert [p.relative_to(cfg.book_dir).as_posix() for p in files4] == ["vol4/01_ch/01_ch.qmd"]

    ns_all = argparse.Namespace(
        chapters=None, vol1=False, vol2=False, vol3=False, vol4=False, volume=None
    )
    all_files = cmd._resolve_qmd_files(ns_all)
    assert not any("_build" in p.parts for p in all_files)
    assert len(all_files) == 4


def test_list_command_rejects_unknown_flags_and_accepts_four_volumes(tmp_path: Path):
    _, cfg, disc = _make_four_vol_repo(tmp_path)
    cli = MLSysBookCLI.__new__(MLSysBookCLI)
    cli.root_dir = tmp_path
    cli.config_manager = cfg
    cli.chapter_discovery = Mock()

    assert cli.handle_list_command(["--bogus"]) is False
    assert cli.handle_list_command(["--vol1", "--vol2"]) is False
    assert cli.handle_list_command(["--volume"]) is False
    assert cli.handle_list_command(["--volume", "nope"]) is False
    cli.chapter_discovery.show_chapters.assert_not_called()

    assert cli.handle_list_command(["--vol4"]) is True
    cli.chapter_discovery.show_chapters.assert_called_with(volume="vol4")

    assert cli.handle_list_command(["--volume", "vol3"]) is True
    cli.chapter_discovery.show_chapters.assert_called_with(volume="vol3")

    assert cli.handle_list_command(["--help"]) is True


def test_audit_command_handles_help_bad_flags_and_four_vol_list(tmp_path: Path, capsys):
    _, cfg, disc = _make_four_vol_repo(tmp_path)
    cmd = AuditCommand(cfg, disc)

    assert cmd.run(["chapter-pdf", "--help"]) is True
    help_out = capsys.readouterr().out
    assert "--vol3" in help_out
    assert "--vol4" in help_out
    assert "--volume" in help_out

    assert cmd.run(["chapter-pdf", "--bogus-flag"]) is False
    capsys.readouterr()

    assert cmd.run(["chapter-pdf", "--list"]) is True
    list_out = capsys.readouterr().out
    for vol in ("vol1:", "vol2:", "vol3:", "vol4:"):
        assert vol in list_out


def test_headings_command_supports_four_volumes_and_skips_build_dir(tmp_path: Path):
    _, cfg, disc = _make_four_vol_repo(tmp_path)
    # Plant a heading-case violation inside _build/ that must be ignored
    stale = cfg.book_dir / "_build" / "pdf-vol3" / "stale.qmd"
    stale.write_text("### Bad Title Case Heading\n", encoding="utf-8")

    cmd = HeadingsCommand(cfg, disc)
    assert cmd.run(["check", "--vol3"]) is True
    assert cmd.run(["check", "--volume", "vol4"]) is True
    assert cmd.run(["check", "--all"]) is True
    assert cmd.run(["--help"]) is True
    assert cmd.run(["check", "--bogus-flag"]) is False

    # Direct violation in vol4 is caught when scoped to --vol4
    vol4_qmd = cfg.book_dir / "vol4" / "01_ch" / "01_ch.qmd"
    vol4_qmd.write_text("# Chapter\n\n### Bad Title Case Heading\n", encoding="utf-8")
    assert cmd.run(["check", "--vol3"]) is True
    assert cmd.run(["check", "--vol4"]) is False
    assert cmd.run(["check", "--volume", "vol4"]) is False


def test_build_reset_config_supports_all_four_volumes(tmp_path: Path):
    _, cfg, disc = _make_four_vol_repo(tmp_path)
    for vol in ("vol1", "vol2", "vol3", "vol4"):
        pdf_cfg = cfg.get_volume_config(vol, "pdf")
        pdf_cfg.write_text(
            f"project:\n  output-dir: _build/pdf-{vol}\n"
            f"book:\n  chapters:\n    # - {vol}/01_ch/01_ch.qmd\n",
            encoding="utf-8",
        )

    build_cmd = BuildCommand(cfg, disc)
    # Single-volume reset on vol4 touches only vol4
    assert build_cmd.reset_build_config("pdf", "vol4") is True
    assert "# - vol4/01_ch/01_ch.qmd" not in cfg.get_volume_config("vol4", "pdf").read_text(encoding="utf-8")
    assert "# - vol3/01_ch/01_ch.qmd" in cfg.get_volume_config("vol3", "pdf").read_text(encoding="utf-8")

    # Full reset (volume=None) resets all remaining volumes (vol1..vol4)
    assert build_cmd.reset_build_config("pdf", None) is True
    for vol in ("vol1", "vol2", "vol3", "vol4"):
        content = cfg.get_volume_config(vol, "pdf").read_text(encoding="utf-8")
        assert f"# - {vol}/01_ch/01_ch.qmd" not in content
        assert f"- {vol}/01_ch/01_ch.qmd" in content


def test_reset_fails_when_one_config_cannot_be_reset(tmp_path):
    """A failure in one volume must not end in a success message for all of them."""
    configs = [tmp_path / "_quarto-html-vol1.yml", tmp_path / "_quarto-html-vol2.yml"]
    for config in configs:
        config.write_text("project:\n  type: book\n", encoding="utf-8")
    manager = Mock(book_dir=tmp_path)
    manager.iter_volume_configs.return_value = configs
    build = BuildCommand(manager, None)
    assert build.reset_build_config("html") is True
    configs[1].write_bytes(b"\xff\xfe")
    assert build.reset_build_config("html") is False
