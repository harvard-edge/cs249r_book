"""Binder must check the requested input or explain why it did not run."""

import json
from types import SimpleNamespace

import pytest

from binder.cli.commands.validate import ValidateCommand
from binder.cli.main import MLSysBookCLI


def check(tmp_path, capsys, *args):
    config = SimpleNamespace(root_dir=tmp_path, book_dir=tmp_path)
    ok = ValidateCommand(config, None).run([*args, "--json"])
    return ok, json.loads(capsys.readouterr().out)


@pytest.mark.parametrize("option", [[], ["--path"]])
def test_invalid_json_is_checked_as_a_single_file(tmp_path, capsys, option):
    path = tmp_path / "quiz.json"
    path.write_text("{")
    ok, summary = check(tmp_path, capsys, "json", *option, str(path))
    assert not ok
    assert summary["runs"][0]["files_checked"] == 1
    assert summary["runs"][0]["issues"][0]["code"] == "json-syntax"


def test_positional_files_select_only_the_requested_files(tmp_path, capsys):
    paths = [tmp_path / f"{name}.json" for name in ("one", "two")]
    for path in paths:
        path.write_text("[]")
    (tmp_path / "invalid.json").write_text("{")
    ok, summary = check(tmp_path, capsys, "json", *map(str, paths))
    assert ok
    assert summary["paths"] == list(map(str, paths))
    assert [run["files_checked"] for run in summary["runs"]] == [1, 1]


@pytest.mark.parametrize("args", [
    ["json", "--vol1", "--vol2"],
    ["content"], ["spelling"], ["all", "--scope", "syntax"],
    ["code", "--scope", "invalid"], ["code", "--scope", "lego-units", "missing.qmd"],
])
def test_empty_or_inconsistent_selection_returns_machine_readable_failure(tmp_path, capsys, args):
    ok, summary = check(tmp_path, capsys, *args)
    assert not ok
    assert summary["status"] == "error"
    assert summary["message"]


def test_empty_source_folder_is_not_a_success(tmp_path, capsys):
    ok, summary = check(tmp_path, capsys, "code", "--scope", "lego-units", "--path", str(tmp_path))
    assert not ok
    assert "No .qmd files" in summary["message"]


@pytest.mark.parametrize("target", ["--vol2", "-2", "vol2", "--tinytorch"])
def test_explicit_volume_excludes_all(target):
    with pytest.raises(ValueError, match="--all"):
        MLSysBookCLI._parse_build_args(None, ["html", target, "--all"])


@pytest.mark.parametrize("group", ["json", "code"])
def test_path_and_volume_cannot_silently_disagree(tmp_path, capsys, group):
    (tmp_path / "example.json").write_text("[]")
    (tmp_path / "example.qmd").write_text("# Title")
    ok, summary = check(tmp_path, capsys, group, "--path", str(tmp_path), "--vol1")
    assert not ok
    assert "separately" in summary["message"]


def test_explicit_volume_must_contain_requested_sources(tmp_path, capsys):
    (tmp_path / "vol1").mkdir()
    ok, summary = check(tmp_path, capsys, "json", "--vol1")
    assert not ok
    assert "No .json files" in summary["message"]


def test_only_quarto_scaffolding_does_not_count_as_a_chapter(tmp_path, capsys):
    (tmp_path / "index.qmd").write_text("# Landing")
    partials = tmp_path / "_includes"
    partials.mkdir()
    (partials / "sample.qmd").write_text("Fragment")
    ok, report = check(tmp_path, capsys, "code", "--scope", "lego-units", str(tmp_path))
    assert not ok
    assert "No .qmd files" in report["message"]


def test_parent_directory_does_not_hide_manuscript_inputs(tmp_path, capsys):
    root = tmp_path / "_build" / "books"
    chapter = root / "vol1" / "01_intro"
    chapter.mkdir(parents=True)
    (chapter / "01_intro.qmd").write_text("# Introduction")
    ok, report = check(root, capsys, "code", "--scope", "lego-units", "--vol1")
    assert ok
    assert report["runs"][0]["files_checked"] == 1
