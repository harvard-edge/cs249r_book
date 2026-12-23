"""Binder's commands answer as documented: `check cli --scope contract`."""

from pathlib import Path

from binder.topics.selfcheck import commands
from binder.topics.selfcheck.commands import Case

ROOT = Path(__file__).resolve().parents[4]


def _codes(case):
    return [finding.code for finding in commands._run(ROOT, case)]


def test_every_command_answers_as_documented():
    assert not list(commands.find_in_repo(ROOT))


def test_a_wrong_answer_is_reported():
    case = Case("bare reset", "reset", 1, ("no such text",), hides=("reset pdf --vol1",))
    assert _codes(case) == [
        "cli_contract_exit",
        "cli_contract_missing_output",
        "cli_contract_unexpected_output",
    ]


def test_a_command_that_takes_too_long_is_reported(monkeypatch):
    # After a timeout Python returns the output as bytes, which once broke the report (2026-12-22).
    monkeypatch.setattr(commands, "_SECONDS", 0.01)
    assert _codes(Case("help", "help", 0)) == ["cli_contract_timeout"]


def test_a_missing_binder_is_reported(tmp_path):
    ((path, finding),) = commands.find_in_repo(tmp_path)
    assert (path, finding.code) == ("binder/binder", "cli_contract_missing_entrypoint")


def test_removed_commands_are_covered():
    covered = {case.command.split()[0] for case in commands.CASES}
    assert {"reset", "pdf", "check", "format", "bib"} <= covered
