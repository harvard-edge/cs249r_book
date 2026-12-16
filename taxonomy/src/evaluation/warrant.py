"""Evidence behind per-concept counts in the taxonomy downloads.

Each count is the size of a set of named records. Text matches indicate
vocabulary use in chapter sources, not depth of instruction. Assignment
frequency in StaffML is a proxy and supplies no evidence about search queries.
"""
from __future__ import annotations

from pathlib import Path
import re

import yaml


# Keep operators joining a metric name and its cutoff: pass@k and pass^k
# ask different questions. Dashes and underscores still separate words.
WORD = re.compile(r"[^\W_]+(?:[@^][^\W_]+)*")
FENCE = re.compile(r"^\s*([~]{3,}|[\x60]{3,})")
NON_TEXT = re.compile(
    r"<!--.*?-->|\\index\{[^{}]*\}|\{#[^}]*\}|@(?:sec|eq|fig|lst|tbl)-[\w.-]+"
    r"|\]\([^)\n]*\)|https?://\S+", re.DOTALL
)
METRIC = re.compile(
    r"(?<!\w)(pass|recall|precision)\$?([@^])\$?\{?(\\[A-Za-z]+|k)\b\}?\$?", re.I
)
LOADER = getattr(yaml, "CSafeLoader", yaml.SafeLoader)


def _read(path: Path):
    return yaml.load(path.read_bytes(), Loader=LOADER)


def _chapter_sources(root: Path):
    """Use the same source declarations as the book concept graph."""
    for path in sorted((root / "books").glob("vol[1-4]/*/*_concepts.yml")):
        source = path.parent / _read(path)["concept_map"]["source"]
        if source.resolve().parent != path.parent.resolve():
            raise ValueError(f"Chapter source must stay in its directory: {path}")
        yield source


def _chapter_text(text: str, k_macros: set[str]) -> str:
    """Exclude source scaffolding and normalize the book's inline metric notation."""
    lines = []
    fence = None
    header = text.startswith("---\n")
    for i, line in enumerate(text.splitlines()):
        if header:
            if i and line.strip() in {"---", "..."}:
                header = False
            continue
        if fence:
            stripped = line.strip()
            if stripped.startswith(fence) and not stripped.strip(fence[0]):
                fence = None
            continue
        opening = FENCE.match(line)
        if opening:
            fence = opening[1]
            lines.append("")
        else:
            lines.append(line)

    def metric(match):
        name, operator, var = match.groups()
        if var.lower() == "k" or var in k_macros:
            return f"{name.lower()}{operator}k"
        return match[0]

    return METRIC.sub(metric, NON_TEXT.sub(" ", "\n".join(lines)))


def _chapter_matches(root: Path, concepts: list[dict]):
    registry = root / "mlsysim/mlsysim/notation/data/agentic.yaml"
    k_macros = {s["macro"] for s in _read(registry)["symbols"] if s.get("latex") == "k"} if registry.exists() else set()
    folded, exact = {}, {}
    for concept in concepts:
        for name in [concept["label"], *concept.get("aliases", [])]:
            words = tuple(WORD.findall(name))
            if not words:
                continue
            # A mixed-case name such as ZeRO, RoPE, or STaR can otherwise
            # match an ordinary word with a different meaning.
            if name.isupper() or len(name) <= 3 or re.search(r"[a-z][A-Z]", name):
                exact.setdefault(words, set()).add(concept["id"])
            else:
                folded.setdefault(tuple(w.lower() for w in words), set()).add(concept["id"])
    sizes = {len(key) for key in (*folded, *exact)}
    for path in _chapter_sources(root):
        text = _chapter_text(path.read_text(encoding="utf-8"), k_macros)
        seen = set()
        for paragraph in re.split(r"\n\s*\n", text):
            words = WORD.findall(paragraph)
            lower = [word.lower() for word in words]
            for n in sizes:
                for i in range(len(words) - n + 1):
                    seen.update(folded.get(tuple(lower[i:i + n]), ()))
                    seen.update(exact.get(tuple(words[i:i + n]), ()))
        yield path.relative_to(root).as_posix(), seen


def question_tags(root: Path):
    """Read the YAML field, independent of quoting and list formatting."""
    for path in sorted((root / "staffml/vault/questions").rglob("*.yaml")):
        tags = _read(path).get("taxonomy_concepts", [])
        if not isinstance(tags, list) or not all(isinstance(tag, str) for tag in tags):
            raise ValueError(f"Invalid taxonomy_concepts in {path}")
        yield path.relative_to(root).as_posix(), set(tags)


def warrant_evidence(root: Path, concepts: list[dict], book_links: list[dict]) -> dict:
    """Index supporting records by permanent concept ID, preserving the counting unit."""
    evidence = {c["id"]: dict(literary=[], corpus_chapters=[], organizational=[], user_proxy=[]) for c in concepts}
    for path in sorted((root / "taxonomy/coverage").glob("*.yml")):
        record = _read(path)
        bucket = "organizational" if record["id"].startswith("mlsysbook-") else "literary"
        for index, topic in enumerate(record["topics"], start=1):
            if topic["status"] == "covered":
                for cid in set(topic["concepts"]):
                    if cid in evidence:
                        evidence[cid][bucket].append(f"{path.relative_to(root).as_posix()}#topic-{index}")
    for link in book_links:
        evidence[link["concept"]]["organizational"].append(link["book_concept"])
    for chapter, hits in _chapter_matches(root, concepts):
        for cid in hits:
            evidence[cid]["corpus_chapters"].append(chapter)
    for question, tags in question_tags(root):
        for cid in tags.intersection(evidence):
            evidence[cid]["user_proxy"].append(question)
    return evidence


def compute_warrant(root: Path, concepts: list[dict], book_links: list[dict]) -> dict[str, dict[str, int]]:
    """Count the same records provided to editors in the review inventory."""
    return {cid: {key: len(records) for key, records in buckets.items()}
            for cid, buckets in warrant_evidence(root, concepts, book_links).items()}
