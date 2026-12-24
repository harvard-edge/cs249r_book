"""``vault new`` must file a question where ``vault check`` accepts it."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml
from typer.testing import CliRunner

from vault_cli.commands import authoring
from vault_cli.exit_codes import ExitCode
from vault_cli.main import app
from vault_cli.models import Question
from vault_cli.paths import metadata_from_path

TAXONOMY = {"topics": [
    {"id": "kv-cache-management", "area": "memory"},
    {"id": "roofline-analysis", "area": "compute"},
]}


@pytest.fixture
def vault(tmp_path: Path, monkeypatch) -> Path:
    monkeypatch.setattr(authoring, "REGISTRY_PATH", tmp_path / "id-registry.yaml")
    (tmp_path / "schema").mkdir()
    (tmp_path / "schema" / "taxonomy_data.yaml").write_text(yaml.safe_dump(TAXONOMY))
    return tmp_path


def run_new(vault: Path, *extra: str, topic: str = "kv-cache-management"):
    return CliRunner().invoke(app, [
        "new", "--title", "Cache pressure", "--topic", topic, "--track", "cloud",
        "--level", "L4", "--zone", "diagnosis", "--vault-dir", str(vault),
        "--no-edit", "--skip-rebase", *extra,
    ])


@pytest.mark.parametrize(("extra", "area"), [((), "memory"), (("--area", "compute"), "compute")])
def test_new_question_is_valid_and_in_its_area_folder(vault, extra, area):
    result = run_new(vault, *extra)
    assert result.exit_code == 0, result.output

    [path] = (vault / "questions").rglob("*.yaml")
    assert metadata_from_path(path, vault) == ("cloud", area)
    assert Question.model_validate(yaml.safe_load(path.read_text())).competency_area == area


def test_same_title_gets_a_new_id(vault):
    assert run_new(vault).exit_code == 0
    assert run_new(vault, "--area", "compute").exit_code == 0
    assert len({p.stem for p in (vault / "questions").rglob("*.yaml")}) == 2


@pytest.mark.parametrize("args", [{"topic": "nope"}, {"extra": ("--area", "nope")}])
def test_unknown_topic_or_area_creates_nothing(vault, args):
    result = run_new(vault, *args.get("extra", ()), topic=args.get("topic", "kv-cache-management"))
    assert result.exit_code == ExitCode.USAGE_ERROR
    assert not list(vault.rglob("cloud-*.yaml"))
    assert not (vault / "id-registry.yaml").exists()
