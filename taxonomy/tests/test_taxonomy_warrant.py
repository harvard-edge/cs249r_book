"""Source records for the evidence counts in taxonomy downloads."""
from pathlib import Path

import pytest
import yaml

from mlsys_taxonomy.book.concept_coverage import _lookup_key
from mlsys_taxonomy.evaluation.warrant import compute_warrant, warrant_evidence


def write(path: Path, text: str):
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(text, encoding="utf-8")


def chapter(root, name, text):
    folder = root / "books/vol3" / name
    write(folder / "topic_concepts.yml", "concept_map:\n  source: lesson.qmd\n")
    write(folder / "lesson.qmd", text)


def test_operator_and_notation_preserve_distinct_metrics(tmp_path):
    terms = [{"id": "any", "label": "pass@k"}, {"id": "all", "label": "Consistency", "aliases": ["pass^k"]}]
    write(tmp_path / "mlsysim/mlsysim/notation/data/agentic.yaml",
          "symbols:\n- macro: \\Attempts\n  latex: k\n")
    chapter(tmp_path, "a", r"pass@$\Attempts$ and pass@k.")
    chapter(tmp_path, "b", r"pass$^{\Attempts}$")
    chapter(tmp_path, "c", "pass-k. pass k. @sec-pass-k. pass@1.")
    chapter(tmp_path, "d", "pass^k and pass@$k$.")
    records = warrant_evidence(tmp_path, terms, [])
    assert records["any"]["corpus_chapters"] == ["books/vol3/a/lesson.qmd", "books/vol3/d/lesson.qmd"]
    assert records["all"]["corpus_chapters"] == ["books/vol3/b/lesson.qmd", "books/vol3/d/lesson.qmd"]
    assert _lookup_key("Pass@k") == _lookup_key("pass@k") != _lookup_key("pass^k")


def test_count_distinct_declared_chapters_and_exclude_scaffolding(tmp_path):
    terms = [{"id": "shard", "label": "State sharding", "aliases": ["ZeRO", "FSDP"]}]
    write(tmp_path / "books/vol3/frontmatter/notation.qmd", "State sharding")
    chapter(tmp_path, "a", "FSDP with ZeRO. State-sharding.")
    chapter(tmp_path, "b", "zero errors. fsdp. State\n\nSharding.")
    chapter(tmp_path, "c", "---\ntitle: ZeRO\n---\n# First {#sec-state-sharding}\n"
            "<!-- FSDP -->\n~~~py\nZeRO\n~~~\n[More](state-sharding.qmd) @fig-state-sharding")
    chapter(tmp_path, "d", "State\nsharding")
    assert warrant_evidence(tmp_path, terms, [])["shard"]["corpus_chapters"] == [
        "books/vol3/a/lesson.qmd", "books/vol3/d/lesson.qmd"]
    write(tmp_path / "books/vol3/a/lesson.qmd", "zero errors")
    assert compute_warrant(tmp_path, terms, [])["shard"]["corpus_chapters"] == 1


def test_assignments_and_topic_counts_have_distinct_units(tmp_path):
    terms = [{"id": "mlsys.a", "label": "Alpha"}]
    tags = tmp_path / "staffml/vault/questions/group/q.yaml"
    write(tags, 'taxonomy_concepts: ["mlsys.a", "mlsys.a"]\n')
    write(tags.with_name("other.yaml"), "explanation: mlsys.a\ntaxonomy_concepts: []\n")
    topic = {"status": "covered", "concepts": ["mlsys.a", "mlsys.a"]}
    for kind in ["mlsysbook-vol3", "workshop"]:
        write(tmp_path / f"taxonomy/coverage/{kind}.yml", yaml.safe_dump({
            "id": kind, "topics": [topic, {"status": "partial", "concepts": ["mlsys.a"]}]}))
    links = [{"concept": "mlsys.a", "book_concept": "vol3.chapter.alpha"}]
    assert compute_warrant(tmp_path, terms, links)["mlsys.a"] == {
        "literary": 1, "corpus_chapters": 0, "organizational": 2, "user_proxy": 1}
    write(tags, "taxonomy_concepts:\n  - mlsys.b\n")
    assert compute_warrant(tmp_path, terms, links)["mlsys.a"]["user_proxy"] == 0
    write(tags, "taxonomy_concepts: mlsys.a\n")
    with pytest.raises(ValueError, match="taxonomy_concepts"):
        compute_warrant(tmp_path, terms, links)
