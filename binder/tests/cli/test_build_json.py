"""`build --json` prints one JSON object and nothing else, also when it fails."""

import io
import json
from types import SimpleNamespace

from rich.console import Console

import binder.cli.main as m


def test_build_json_output_parseable_and_unwrapped(tmp_path):
    """Ensure `binder build --json` produces valid, parseable JSON without wrapping."""
    cli = object.__new__(m.MLSysBookCLI)
    # The build lock lives in book_dir, so point it at a scratch directory.
    cli.config_manager = SimpleNamespace(show_active_config=lambda: None, book_dir=tmp_path)
    cli.build_command = SimpleNamespace(
        build_volume=lambda *a, **kw: True,
        _last_build_log="/a/" + "x" * 100 + ".log",
    )
    f = io.StringIO()
    orig_console = m.console
    try:
        m.console = Console(file=f, width=80, color_system=None)
        ok = cli.handle_build_command(["html", "--vol1", "--json"])
        assert ok is True

        raw = f.getvalue()
        # The output in console must be directly parseable as JSON without errors
        data = json.loads(raw)
        assert data["success"] is True
        assert data["volume"] == "vol1"
        assert data["log_path"] == "/a/" + "x" * 100 + ".log"
        assert "\n" not in data["log_path"]
    finally:
        m.console = orig_console


def test_build_json_redirects_nested_output_to_stderr():
    """Ensure real BuildCommand output is directed to stderr leaving stdout clean JSON."""
    from contextlib import redirect_stdout
    from unittest.mock import patch

    buf = io.StringIO()
    cli = m.MLSysBookCLI()
    with patch.object(cli.build_command, "_preflight_epub_hygiene", return_value=False):
        with redirect_stdout(buf):
            cli.handle_build_command(["epub", "--vol1", "--json"])

    data = json.loads(buf.getvalue())
    assert data["success"] is False
    assert data["format"] == "epub"
    assert data["volume"] == "vol1"


def test_build_json_emits_json_on_conflicting_volumes():
    """Ensure conflicting volume arguments return valid JSON error payload."""
    from contextlib import redirect_stdout
    buf = io.StringIO()
    cli = m.MLSysBookCLI()
    with redirect_stdout(buf):
        ok = cli.handle_build_command(["pdf", "--vol1", "--vol2", "--json"])
    assert ok is False
    data = json.loads(buf.getvalue())
    assert data["success"] is False
    assert "Select only one volume" in data.get("error", "")


def test_build_json_emits_json_on_chapters_with_all():
    """Ensure combining explicit chapters with --all returns valid JSON error payload."""
    from contextlib import redirect_stdout
    buf = io.StringIO()
    cli = m.MLSysBookCLI()
    with redirect_stdout(buf):
        ok = cli.handle_build_command(["html", "01_intro", "--all", "--json"])
    assert ok is False
    data = json.loads(buf.getvalue())
    assert data["success"] is False
    assert "Cannot combine explicit chapters with --all" in data.get("error", "")
