"""A successful renderer exit alone cannot establish that the requested book exists."""

from unittest.mock import Mock

import pytest
import yaml

from binder.cli.commands.build import BuildCommand
from binder.cli.core.config import ConfigManager
from binder.cli.core.discovery import ChapterDiscovery


def volume_fixture(tmp_path, fmt):
    books = tmp_path / "books"
    (books / "config").mkdir(parents=True)
    (books / "vol1/frontmatter").mkdir(parents=True)
    (books / "vol1/frontmatter/about.qmd").write_text("# Preface")
    (books / "vol1/index.qmd").write_text("# Home")
    (books / "index.qmd").write_text("# Previous volume")
    output = books / "artifacts" / fmt
    config = {
        "project": {"output-dir": output.relative_to(books).as_posix()},
        "book": {"output-file": "Book.Edition"},
    }
    (books / f"config/_quarto-{fmt}-vol1.yml").write_text(yaml.safe_dump(config))
    command = BuildCommand(ConfigManager(books), ChapterDiscovery(books))
    command._open_output = Mock()
    return command, output


@pytest.mark.parametrize("fmt", ["html", "pdf", "epub"])
@pytest.mark.parametrize("outcome", ["missing", "empty", "wrong-file"])
def test_skip_validation_still_requires_requested_output(tmp_path, fmt, outcome):
    command, output = volume_fixture(tmp_path, fmt)

    def render(*args, **kwargs):
        if outcome == "empty":
            (output / ("index.html" if fmt == "html" else f"Book.Edition.{fmt}")).touch()
        elif outcome == "wrong-file":
            (output / f"Other.{fmt}").write_bytes(b"unrelated")
        return True

    command._run_command = render
    assert not command.build_volume("vol1", fmt, skip_hygiene=True, skip_validate=True)
    command._open_output.assert_not_called()


@pytest.mark.parametrize("fmt", ["html", "pdf", "epub"])
def test_default_build_selects_volume_one_index_and_postflight(tmp_path, fmt):
    command, output = volume_fixture(tmp_path, fmt)
    target = output / ("index.html" if fmt == "html" else f"Book.Edition.{fmt}")
    command._postflight_pdf_validation = Mock(return_value=False)
    command._postflight_epub_validation = Mock(return_value=False)
    command._preflight_epub_hygiene = Mock(return_value=True)

    def render(cmd, *, cwd, description):
        assert (cwd / "index.qmd").read_text() == ("# Home" if fmt == "html" else "# Preface")
        (output / f"Archive.{fmt}").write_bytes(b"old")
        target.write_bytes(b"built")
        return True

    command._run_command = render
    assert command.build_full(fmt) is (fmt == "html")
    command._open_output.assert_called_once_with(target)
    if fmt == "pdf":
        command._postflight_pdf_validation.assert_called_once_with("vol1", skip=False, log_path=None)
    elif fmt == "epub":
        command._preflight_epub_hygiene.assert_called_once_with(skip=False)
        command._postflight_epub_validation.assert_called_once_with(skip=False, output_dir=output)


@pytest.mark.parametrize("fmt", ["pdf", "epub"])
def test_existing_book_cannot_mask_a_missing_render(tmp_path, fmt):
    command, output = volume_fixture(tmp_path, fmt)
    output.mkdir(parents=True)
    (output / f"Book.Edition.{fmt}").write_bytes(b"previous edition")
    command._run_command = Mock(return_value=True)
    assert not command.build_volume("vol1", fmt, skip_hygiene=True, skip_validate=True)
    command._open_output.assert_not_called()
