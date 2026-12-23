"""`binder clean` deletes what a build leaves behind, and says so when it cannot."""

from pathlib import Path
from unittest.mock import Mock

from binder.cli.commands.clean import CleanCommand


def test_only_leftovers_are_deleted(tmp_path):
    chapter = tmp_path / "vol1" / "01_a"
    (chapter / "01_a_files").mkdir(parents=True)
    kept, log = chapter / "01_a.qmd", chapter / "01_a.log"
    for path in (kept, log):
        path.write_text("x")
    assert CleanCommand(Mock(book_dir=tmp_path), Mock())._clean_temp_files() is True
    assert [path.name for path in chapter.iterdir()] == [kept.name]


def test_a_file_that_cannot_be_deleted_is_a_failure(tmp_path, monkeypatch):
    (tmp_path / "a.log").write_text("x")

    def refuse(self):
        raise PermissionError("in use")

    monkeypatch.setattr(Path, "unlink", refuse)
    assert CleanCommand(Mock(book_dir=tmp_path), Mock())._clean_temp_files() is False
