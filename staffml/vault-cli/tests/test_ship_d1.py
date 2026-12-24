"""Tests for the live D1 reload script. No network: wrangler calls are faked."""

from __future__ import annotations

import importlib.util
import subprocess
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "ship_d1.py"


@pytest.fixture
def ship(monkeypatch):
    spec = importlib.util.spec_from_file_location("ship_d1", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "generate_sql", lambda _db, _schema, out: out.write_text("--\n"))
    return module


def fake_wrangler(ship, monkeypatch, info_output: str) -> list[list[str]]:
    calls: list[list[str]] = []

    def run(cmd, **_kwargs):
        calls.append(cmd)
        return subprocess.CompletedProcess(cmd, 0, stdout=info_output)

    monkeypatch.setattr(ship.subprocess, "run", run)
    monkeypatch.setattr(ship.subprocess, "check_call", lambda cmd, **_kwargs: calls.append(cmd))
    return calls


@pytest.mark.parametrize(
    ("env", "db"), [("production", "staffml-vault"), ("staging", "staffml-vault-staging")]
)
def test_prints_restore_command_before_reload(ship, monkeypatch, capsys, env, db):
    calls = fake_wrangler(ship, monkeypatch, 'banner\n{"bookmark": "abc-123"}\n')
    monkeypatch.setattr("sys.argv", ["ship_d1.py", "--skip-build", "--env", env])

    assert ship.main() == 0

    info, execute = calls
    assert info[3:6] == ["time-travel", "info", db]
    assert execute[3:6] == ["execute", db, "--remote"]
    assert ("--env" in execute) == (env != "production")
    out = capsys.readouterr().out
    assert out.index(f"time-travel restore {db} --bookmark=abc-123") < out.index("d1 execute")


@pytest.mark.parametrize("output", ["", "not json", "{}", '{"bookmark": ""}'])
def test_no_bookmark_stops_before_reload(ship, monkeypatch, output):
    calls = fake_wrangler(ship, monkeypatch, output)
    monkeypatch.setattr("sys.argv", ["ship_d1.py", "--skip-build"])

    with pytest.raises(RuntimeError, match="bookmark"):
        ship.main()

    assert not any("execute" in cmd for cmd in calls)
