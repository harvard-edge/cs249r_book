"""`binder preview` opens a chapter as part of its own volume."""

from unittest.mock import Mock

import pytest

from binder.cli.commands.preview import PreviewCommand


@pytest.mark.parametrize(
    "page, volume", [("vol1/01_a/01_a.qmd", "vol1"), ("vol4/02_b/02_b.qmd", "vol4"), ("404.qmd", None)]
)
def test_a_chapter_uses_the_configuration_of_its_volume(tmp_path, monkeypatch, page, volume):
    config, chapters = Mock(book_dir=tmp_path), Mock()
    chapters.find_chapter_file.return_value = tmp_path / page
    command = PreviewCommand(config, chapters)
    served = []
    monkeypatch.setattr(command, "_serve", lambda words: served.append(words) or True)
    assert command.preview_chapter("any")
    config.activate_config.assert_called_once_with("html", volume=volume)
    assert served == [["quarto", "preview", page]]
