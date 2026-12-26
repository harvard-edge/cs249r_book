"""Formatter selection and check mode must never rewrite an unrequested chapter."""

from pathlib import Path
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


@pytest.mark.parametrize("target", ["python", "divs"])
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


def test_format_pre_commit_changes_layout_but_no_words(tmp_path: Path) -> None:
    qmd = tmp_path / "books" / "vol1" / "01_intro" / "01_intro.qmd"
    qmd.parent.mkdir(parents=True)
    dirty = (
        "# Introduction\n\n\n\n"
        "A tradeoff is unavoidable:\n"
        "- First item\n\n"
        "- Second item\n\n"
        "| Metric | Gain |\n"
        "|---|---|\n"
        "| Latency | 50 percent |\n\n"
        "```{python}\n"
        "#| echo: false\n"
        "x=1+2\n"
        "```\n"
    )
    qmd.write_text(dirty, encoding="utf-8")

    fmt = FormatCommand(SimpleNamespace(book_dir=tmp_path / "books"), None)

    # Check mode reports modifications needed without writing
    assert fmt.run(["pre-commit", str(qmd), "--check"]) is False
    assert qmd.read_text(encoding="utf-8") == dirty

    # Apply mode returns False (pre-commit mutator exit 1) and fixes the layout
    assert fmt.run(["pre-commit", str(qmd)]) is False
    fixed = qmd.read_text(encoding="utf-8")
    assert "\n\n\n" not in fixed
    assert "A tradeoff is" in fixed
    assert "unavoidable:\n\n- First item\n- Second item" in fixed
    assert "| Latency | 50 percent |" in fixed
    assert "x = 1 + 2" in fixed

    # Second run is a clean fixed point (returns True / exit 0)
    assert fmt.run(["pre-commit", str(qmd)]) is True
    assert qmd.read_text(encoding="utf-8") == fixed


def test_format_pre_commit_prints_escaped_stage_names(tmp_path: Path, monkeypatch) -> None:
    """Rich markup must not swallow [python, blanks, ...] stage names."""
    from rich.console import Console
    import binder.cli.commands.formatting as fmt_mod

    qmd = tmp_path / "books" / "vol1" / "01_intro" / "01_intro.qmd"
    qmd.parent.mkdir(parents=True)
    qmd.write_text("# Intro\n\n\n\nA list:\n- one\n", encoding="utf-8")

    rec_console = Console(record=True, width=200)
    monkeypatch.setattr(fmt_mod, "console", rec_console)

    fmt = FormatCommand(SimpleNamespace(book_dir=tmp_path / "books"), None)
    assert fmt.run(["pre-commit", str(qmd), "--check"]) is False
    rendered = rec_console.export_text()
    assert "[blanks, lists]" in rendered


def test_list_spacing_leaves_comments_as_written() -> None:
    # 2026-12-25: the formatter put a blank line inside contract blocks, after "Teaches:".
    block = "<!-- # SECTION CONTRACT\nTeaches:\n  - Iron law\n\n  - Roofline\n-->"
    prose = "Three costs follow:\n- time\n\n- energy"
    fixed = FormatCommand._fix_list_spacing(f"{block}\n\n{prose}\n")
    assert fixed == f"{block}\n\nThree costs follow:\n\n- time\n- energy\n"
    assert FormatCommand._fix_list_spacing("<!-- one line -->\nNote:\n- a\n") == (
        "<!-- one line -->\nNote:\n\n- a\n"
    )
