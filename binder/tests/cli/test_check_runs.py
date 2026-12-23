"""One `binder check` run: its timing, its JSON, and how often each file is read."""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from binder.cli.commands.validate import ValidateCommand

ROOT = Path(__file__).resolve().parents[3]
BINDER = ROOT / "binder" / "binder"


def _run_binder(*argv: str) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env.update({"NO_COLOR": "1", "TERM": "dumb", "PYTHONUNBUFFERED": "1"})
    return subprocess.run(
        [str(BINDER), *argv],
        cwd=ROOT,
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )


def test_check_cli_timing_exits_zero_and_displays_sorted_timing_table():
    proc = _run_binder("check", "cli", "--timing")
    output = proc.stdout + proc.stderr
    assert proc.returncode == 0, output
    assert "Binder Check Timing" in output
    assert "Scope" in output
    assert "Time (s)" in output
    assert "Total" in output
    assert "binder-canonical" in output


def test_check_json_includes_total_elapsed_ms():
    proc = _run_binder("check", "cli", "--scope", "binder-canonical", "--json")
    assert proc.returncode == 0, proc.stdout + proc.stderr
    payload = json.loads(proc.stdout)
    assert payload["status"] == "passed"
    assert "total_elapsed_ms" in payload
    assert isinstance(payload["total_elapsed_ms"], int)
    assert payload["total_elapsed_ms"] == sum(r["elapsed_ms"] for r in payload["runs"])


def test_multi_file_batching_runs_code_group_once(tmp_path, capsys):
    qmds = []
    for idx in range(3):
        p = tmp_path / f"ch{idx}.qmd"
        p.write_text(f"# Chapter {idx}\n\nSimple prose.\n", encoding="utf-8")
        qmds.append(p)

    config = SimpleNamespace(root_dir=tmp_path, book_dir=tmp_path)
    cmd = ValidateCommand(config, None)
    call_count = 0
    orig_run_group = cmd._run_group

    def counting_run_group(*args, **kwargs):
        nonlocal call_count
        call_count += 1
        return orig_run_group(*args, **kwargs)

    with patch.object(cmd, "_run_group", side_effect=counting_run_group):
        ok = cmd.run(["code", "--scope", "python-echo", "--scope", "lego-units", *map(str, qmds), "--json"])

    assert ok is True
    assert call_count == 1
    summary = json.loads(capsys.readouterr().out)
    assert len(summary["runs"]) == 2
    assert [r["files_checked"] for r in summary["runs"]] == [3, 3]
    assert summary["paths"] == [str(p.resolve()) for p in qmds]


def test_bib_hygiene_and_style_share_parse_bib_within_one_run(tmp_path, capsys):
    bib = tmp_path / "references.bib"
    bib.write_text(
        "@article{smith2024test,\n"
        "  author = {Smith, Alice},\n"
        "  title = {Systems testing},\n"
        "  journal = {Journal of Systems},\n"
        "  year = {2024},\n"
        "  volume = {10},\n"
        "  pages = {1--10},\n"
        "}\n",
        encoding="utf-8",
    )
    config = SimpleNamespace(root_dir=tmp_path, book_dir=tmp_path)
    cmd = ValidateCommand(config, None)

    from binder.topics.bib import entries

    entries._parsed.cache_clear()

    with patch.object(entries, "parse_bib", wraps=entries.parse_bib) as spy_parse:
        ok = cmd.run(["bib", "--scope", "hygiene", "--scope", "style", "--path", str(bib), "--json"])
        assert ok is True
        assert spy_parse.call_count == 1
