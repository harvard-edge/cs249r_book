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


def test_ids_continue_from_the_highest_number_ever_used(vault):
    (vault / "id-registry.yaml").write_text(
        "entries:\n"
        "  - {id: cloud-0041, created_at: x, created_by: y}\n"
        "  - {id: cloud-202609-c7fe, created_at: x, created_by: y}\n"
        "  - {id: edge-0900, created_at: x, created_by: y}\n"
    )
    assert run_new(vault).exit_code == 0
    assert run_new(vault, "--area", "compute").exit_code == 0
    ids = {p.stem for p in (vault / "questions").rglob("*.yaml")}
    assert ids == {"cloud-0042", "cloud-0043"}


def renumber(vault: Path, path: Path):
    return CliRunner().invoke(app, ["renumber", str(path), "--vault-dir", str(vault)])


def test_renumber_moves_only_the_given_file(vault):
    assert run_new(vault).exit_code == 0
    [mine] = (vault / "questions").rglob("*.yaml")
    theirs = vault / "questions" / "cloud" / "compute" / mine.name
    theirs.parent.mkdir()
    theirs.write_text(mine.read_text())

    result = renumber(vault, mine)

    assert result.exit_code == 0, result.output
    assert theirs.exists() and not mine.exists()
    moved = mine.with_name("cloud-0002.yaml")
    assert yaml.safe_load(moved.read_text())["id"] == "cloud-0002"
    assert "id: cloud-0002" in (vault / "id-registry.yaml").read_text()


def test_renumber_refuses_a_published_question(vault):
    assert run_new(vault).exit_code == 0
    [path] = (vault / "questions").rglob("*.yaml")
    path.write_text(path.read_text().replace("status: draft", "status: published"))
    assert renumber(vault, path).exit_code == ExitCode.USER_ABORTED
    assert path.exists()


@pytest.mark.parametrize("args", [{"topic": "nope"}, {"extra": ("--area", "nope")}])
def test_unknown_topic_or_area_creates_nothing(vault, args):
    result = run_new(vault, *args.get("extra", ()), topic=args.get("topic", "kv-cache-management"))
    assert result.exit_code == ExitCode.USAGE_ERROR
    assert not list(vault.rglob("cloud-*.yaml"))
    assert not (vault / "id-registry.yaml").exists()
