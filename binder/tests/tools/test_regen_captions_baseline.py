"""The script that rewrites the list of accepted caption problems."""

from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

REPO_ROOT = Path(__file__).resolve().parents[3]
REGEN_SCRIPT = (
    REPO_ROOT / "binder" / "tools" / "scripts" / "maintenance" / "regen_captions_baseline.py"
)


CAPTIONS_BASELINE = (
    REPO_ROOT / "books" / "config" / "binder" / "baselines" / "captions_baseline.json"
)


def test_regen_captions_baseline_help_does_not_mutate_disk():
    before = CAPTIONS_BASELINE.read_bytes()
    proc = subprocess.run(
        [sys.executable, str(REGEN_SCRIPT), "--help"],
        cwd=REPO_ROOT,
        text=True,
        capture_output=True,
        timeout=15,
        check=False,
    )
    assert proc.returncode == 0
    assert "--dry-run" in proc.stdout
    assert CAPTIONS_BASELINE.read_bytes() == before


def test_regen_captions_baseline_dry_run_skips_write(tmp_path: Path, monkeypatch, capsys):
    spec = importlib.util.spec_from_file_location("_test_regen_captions", REGEN_SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    target = tmp_path / "captions_baseline.json"
    target.write_text('{"sentinel": true}\n', encoding="utf-8")
    monkeypatch.setattr(mod, "CAPTIONS_BASELINE_PATH", target)
    monkeypatch.setattr(mod, "REPO_ROOT", tmp_path)

    fake_result = SimpleNamespace(issues=[SimpleNamespace(file="books/vol1/ch.qmd")])

    class _FakeValidate:
        def __init__(self, config_manager, chapter_discovery):
            pass

        def _run_group(self, group, scope, root, ns):
            return [fake_result if group == "tables" else SimpleNamespace(issues=[])]

    monkeypatch.setattr(mod, "ValidateCommand", _FakeValidate)

    rc = mod.main(["--dry-run"])
    assert rc == 0
    assert target.read_text(encoding="utf-8") == '{"sentinel": true}\n'
    out = capsys.readouterr().out
    assert "table_caption_required: 1 violations across 1 files" in out
    assert "Dry run:" in out
