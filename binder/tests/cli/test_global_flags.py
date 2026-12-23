"""Flags before the command stay apart from the flags of the command itself."""

from __future__ import annotations

from unittest.mock import patch

import binder.cli.commands.validate as vmod
import binder.cli.main as main_mod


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

    def fake_lookup(repo_root, options, console):
        captured.update(options)
        return vmod.ValidationRunResult(
            name="references",
            description="stub",
            files_checked=1,
            issues=[],
            elapsed_ms=1,
        )

    with patch.object(vmod, "check_references", fake_lookup):
        ok = cli.run(args)
    assert ok is True
    assert captured["refs_output"] == "report.md"
    assert captured["files"] == []
