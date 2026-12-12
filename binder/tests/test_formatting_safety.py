"""Formatter selection and check mode must never rewrite an unrequested chapter."""

from types import SimpleNamespace

import pytest

from binder.cli.commands.formatting import FormatCommand
from binder.tools.scripts.content import format_python_in_qmd as python_cells


@pytest.fixture
def formatter(tmp_path):
    return FormatCommand(SimpleNamespace(book_dir=tmp_path), None)


@pytest.mark.parametrize("flag", ["-h", "--help", "--chek", "--include-display"])
def test_target_flags_cannot_fall_through_to_every_chapter(formatter, monkeypatch, flag):
    def unexpected_write(*args):
        pytest.fail("formatter dispatched before options were validated")

    monkeypatch.setattr(formatter, "_run_prettify", unexpected_write)
    assert formatter.run(["prettify", flag]) == (flag in ("-h", "--help"))


def test_invalid_selection_cannot_partially_format_files(formatter, tmp_path):
    path = tmp_path / "chapter.qmd"
    original = "A\n\n\n\nB\n"
    path.write_text(original)
    assert not formatter.run(["blanks", str(path), str(tmp_path / "missing.qmd")])
    assert path.read_text() == original


def test_check_mode_reaches_python_formatter_without_writing(formatter, tmp_path, monkeypatch):
    # A deterministic stand-in for Black keeps the test independent of its version.
    monkeypatch.setattr(python_cells, "format_exec_cell", lambda text: "x = 1")
    path = tmp_path / "chapter.qmd"
    original = "```{python}\nx=1\n```\n"
    path.write_text(original)
    assert python_cells.main([str(path)], check=True) == 1
    assert path.read_text() == original
    assert python_cells.main([str(path)]) == 1
    assert "x = 1" in path.read_text()


@pytest.mark.parametrize("target", ["python", "divs", "tables"])
def test_delegated_checks_forward_each_path_and_the_check_flag(formatter, tmp_path, monkeypatch, target):
    paths = [tmp_path / "one.qmd", tmp_path / "two.qmd"]
    for path in paths:
        path.touch()
    calls = []

    def capture(command, **kwargs):
        calls.append(command)
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr("binder.cli.commands.formatting.subprocess.run", capture)
    assert formatter.run([target, *map(str, paths), "--check"])
    assert calls and all("--check" in command for command in calls)
    for path in paths:
        assert any(str(path) in command for command in calls)
    if target != "python":
        assert all(command.count("-f") == 1 for command in calls)


def test_incomplete_python_fence_keeps_every_line():
    fragment = "```{python}\n#| echo: false\nx = 1\n\n"
    assert python_cells.format_python_blocks(fragment) == fragment
