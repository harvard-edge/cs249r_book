"""Source checks must ignore render output and caches under books/."""

from pathlib import Path

from binder.cli.checks.generated_paths import is_generated


def test_is_generated_flags_build_trees(tmp_path: Path) -> None:
    assert is_generated(tmp_path / "_build" / "html-vol1" / "index.qmd", tmp_path)
    assert is_generated(tmp_path / ".quarto" / "idx" / "a.json", tmp_path)
    assert is_generated(tmp_path / "vol1" / "01_intro" / "01_intro_files" / "f.png", tmp_path)
    assert not is_generated(tmp_path / "vol1" / "01_intro" / "01_intro.qmd", tmp_path)
