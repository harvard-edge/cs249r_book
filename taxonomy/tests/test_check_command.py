"""The `./taxonomy/taxonomy` command and its check of the files in a commit."""

from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path

import yaml

from taxonomy.src.book import commands

REPO_ROOT = Path(__file__).resolve().parents[2]
TAXONOMY = REPO_ROOT / "taxonomy" / "taxonomy"
ANSI_ESCAPE = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")


def test_help_exits_zero_and_an_unknown_action_fails():
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    env["NO_COLOR"] = "1"
    for argv in ((), ("help",), ("--help",)):
        proc = subprocess.run(
            [str(TAXONOMY), *argv],
            cwd=REPO_ROOT,
            env=env,
            text=True,
            capture_output=True,
            timeout=30,
            check=False,
        )
        out = ANSI_ESCAPE.sub("", proc.stdout + proc.stderr)
        assert proc.returncode == 0
        assert "usage: taxonomy" in out
        assert "build" in out and "check" in out

    bad_proc = subprocess.run(
        [str(TAXONOMY), "nonexistent-action"],
        cwd=REPO_ROOT,
        env=env,
        text=True,
        capture_output=True,
        timeout=30,
        check=False,
    )
    assert bad_proc.returncode == 1


def _build_mini_taxonomy_chapter(tmp_path: Path) -> tuple[Path, Path, Path]:
    ch_dir = tmp_path / "books" / "vol1" / "01_intro"
    ch_dir.mkdir(parents=True)
    qmd = ch_dir / "01_intro.qmd"
    qmd.write_text(
        "# Introduction\n\n"
        "## Overview {#sec-intro-overview}\n\n"
        "Machine learning systems balance latency, throughput, and memory bandwidth carefully.\n\n"
        "## Trade-offs {#sec-intro-tradeoffs}\n\n"
        "Hardware utilization depends on arithmetic intensity and memory hierarchy design.\n",
        encoding="utf-8",
    )
    concept_yml = ch_dir / "01_intro_concepts.yml"
    concept_yml.write_text(
        yaml.safe_dump(
            {
                "concept_map": {
                    "schema_version": 2,
                    "source": "01_intro.qmd",
                    "primary_concepts": ["Arithmetic intensity"],
                    "secondary_concepts": [],
                    "claims": {"Arithmetic intensity": "Arithmetic intensity governs compute vs memory bottlenecks."},
                    "learner_graph": {
                        "schema_version": 1,
                        "concepts": [
                            {
                                "id": "vol1.arithmetic-intensity",
                                "label": "Arithmetic intensity",
                                "teaches": "Arithmetic intensity",
                                "summary": "Ratio of operations to bytes moved.",
                                "section": "sec-intro-tradeoffs",
                            }
                        ],
                        "relationships": [
                            {
                                "id": "vol1.rel-1",
                                "source": "vol1.arithmetic-intensity",
                                "target": "vol1.arithmetic-intensity",
                                "predicate": "depends on",
                                "explanation": "Hardware utilization links to arithmetic intensity.",
                                "conditions": "Memory-bound regimes.",
                                "status": "draft",
                                "evidence": {
                                    "section": "sec-intro-tradeoffs",
                                    "quote": "Hardware utilization depends on arithmetic intensity and memory hierarchy design.",
                                },
                            }
                        ],
                        "field_example": {
                            "question": "What governs hardware utilization?",
                            "links": [
                                {
                                    "relationship": "rel.example",
                                    "context": "Roofline context",
                                    "section": "sec-intro-overview",
                                    "quote": "Machine learning systems balance latency, throughput, and memory bandwidth carefully.",
                                }
                            ],
                        },
                    },
                }
            }
        ),
        encoding="utf-8",
    )
    ledger = tmp_path / "taxonomy" / "coverage-ledger.yml"
    ledger.parent.mkdir(parents=True)
    ledger.write_text(
        yaml.safe_dump(
            {
                "schema_version": 1,
                "decisions": [
                    {
                        "inventory_id": "vol1/01_intro:deadbeef",
                        "chapter": "vol1/01_intro",
                        "label": "Arithmetic intensity",
                        "role": "primary",
                        "evidence": [
                            {
                                "section": "sec-intro-overview",
                                "quote": "Machine learning systems balance latency, throughput, and memory bandwidth carefully.",
                            }
                        ],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    return qmd, concept_yml, ledger


def test_fast_path_checks_anchors_learner_graph_field_example_and_ledger(
    tmp_path: Path, capsys
) -> None:
    qmd, _, _ = _build_mini_taxonomy_chapter(tmp_path)
    rel = "books/vol1/01_intro/01_intro.qmd"

    # Clean chapter passes via fast path without needing taxonomy/taxonomy.yml
    assert commands.run(tmp_path, ["check", "--files", rel]) is True
    assert "fast check valid" in capsys.readouterr().out

    base_text = qmd.read_text(encoding="utf-8")

    # 1. Duplicate section anchor caught
    qmd.write_text(base_text + "\n## Again {#sec-intro-overview}\n", encoding="utf-8")
    assert commands.run(tmp_path, ["check", "--files", rel]) is False
    assert "Duplicate section anchor" in capsys.readouterr().out

    # 2. Missing learner_graph concept section caught
    qmd.write_text(base_text.replace("{#sec-intro-tradeoffs}", "{#sec-renamed}"), encoding="utf-8")
    assert commands.run(tmp_path, ["check", "--files", rel]) is False
    assert "missing section sec-intro-tradeoffs" in capsys.readouterr().out

    # 3. Broken learner_graph relationship quote caught
    qmd.write_text(base_text.replace("memory hierarchy design", "cache coherence"), encoding="utf-8")
    assert commands.run(tmp_path, ["check", "--files", rel]) is False
    assert "evidence quote changed or is absent" in capsys.readouterr().out

    # 4. Broken field_example quote caught
    qmd.write_text(base_text.replace("memory bandwidth carefully", "storage capacity"), encoding="utf-8")
    assert commands.run(tmp_path, ["check", "--files", rel]) is False
    out = capsys.readouterr().out
    assert "needs a supporting quote" in out

    # 5. Broken coverage-ledger.yml quote caught (when field_example matches a different quote)
    qmd.write_text(
        base_text.replace(
            "Machine learning systems balance latency, throughput, and memory bandwidth carefully.",
            "Different sentence entirely.",
        ),
        encoding="utf-8",
    )
    # Remove field_example to isolate coverage-ledger check
    concept_yml = qmd.parent / "01_intro_concepts.yml"
    raw = yaml.safe_load(concept_yml.read_text(encoding="utf-8"))
    raw["concept_map"]["learner_graph"].pop("field_example")
    concept_yml.write_text(yaml.safe_dump(raw), encoding="utf-8")
    assert commands.run(tmp_path, ["check", "--files", rel]) is False
    assert "broken references in coverage-ledger.yml" in capsys.readouterr().out


def test_escalates_to_full_check_when_yaml_changes(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    qmd, concept_yml, _ = _build_mini_taxonomy_chapter(tmp_path)
    full_called = False

    import taxonomy.src.book.concept_graph as cg_mod

    orig_load_graph = cg_mod.load_graph

    def spy_load_graph(*args, **kwargs):
        nonlocal full_called
        full_called = True
        return orig_load_graph(*args, **kwargs)

    monkeypatch.setattr(cg_mod, "load_graph", spy_load_graph)
    commands.run(
        tmp_path,
        [
            "check",
            "--files",
            "books/vol1/01_intro/01_intro.qmd",
            "books/vol1/01_intro/01_intro_concepts.yml",
        ],
    )
    capsys.readouterr()
    assert full_called is True


def test_catches_staffml_json_drift(monkeypatch, capsys) -> None:
    staffml_json = (REPO_ROOT / "staffml/app/src/data/mlsys-taxonomy.json").resolve()
    orig_read_bytes = Path.read_bytes

    def mutated_read_bytes(self: Path) -> bytes:
        data = orig_read_bytes(self)
        if self.resolve() == staffml_json:
            return data + b" "
        return data

    monkeypatch.setattr(Path, "read_bytes", mutated_read_bytes)
    ok = commands.run(REPO_ROOT, ["check", "--files", "staffml/app/src/data/mlsys-taxonomy.json"])
    out = capsys.readouterr().out
    assert ok is False
    assert "mlsys-taxonomy.json is missing or out of sync" in out
    assert "./taxonomy/taxonomy build" in out
