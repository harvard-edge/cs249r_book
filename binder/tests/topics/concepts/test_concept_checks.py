"""The concept map checks, on small volumes that break one rule each."""

from pathlib import Path

import pytest
import yaml

from binder.cli.core.concept_maps import read_concept_maps, render_volume_map
from binder.cli.core.qmd import iter_qmd_files
from binder.topics import concepts as topic
from binder.topics.check import run_check
from binder.topics.concepts import maps, order


def owns(*first, second=(), **fields):
    names = (*first, *second)
    return {
        "schema_version": 2,
        "primary_concepts": list(first),
        "secondary_concepts": list(second),
        "claims": {name: f"{name} claim." for name in names},
        **fields,
    }


def mention(concept, owner):
    return [{"concept": concept, "owner": owner}]


def write_volume(books, chapters):
    """Write a chapter folder for each {name: concept_map fields, or the whole file's text}."""
    for name, fields in chapters.items():
        folder = books / "vol1" / name
        folder.mkdir(parents=True)
        front_matter = f"---\nconcepts: {name}_concepts.yml\n---\n"
        (folder / f"{name}.qmd").write_text(front_matter, encoding="utf-8")
        if isinstance(fields, dict):
            fields = yaml.safe_dump({"concept_map": {"source": f"{name}.qmd", **fields}})
        (folder / f"{name}_concepts.yml").write_text(fields, encoding="utf-8")


def run(check, books, *paths):
    result = run_check(
        check,
        paths or iter_qmd_files(books),
        read_text=lambda path: path.read_text(encoding="utf-8"),
        display_path=lambda path: path.relative_to(books).as_posix(),
    )
    return [(issue.file, issue.message) for issue in result.issues]


INTRO, HARDWARE = "01_intro", "02_hw"
# name: (the maps of 01_intro and 02_hw, parts of the messages that maps.py must report)
# fmt: off
CASES = {
    "agreeing maps": (
        owns("Iron law", previews=mention("Roofline", HARDWARE)),
        owns("Roofline", touches=mention("Iron law", INTRO)), []),
    "older schema": ({"primary_concepts": ["A"], "secondary_concepts": ["B"]}, owns("C"), []),
    "bad YAML": ("a: [", owns("C"), ["not valid YAML"]),
    "no object": ("a: 1", owns("C"), ["missing top-level"]),
    "wrong object": ("concept_map: []", owns("C"), ["must be a mapping"]),
    "wrong keywords": (
        "keywords: a\nconcept_map: {source: 01_intro.qmd, primary_concepts: [], "
        "secondary_concepts: []}", owns("C"), ["top-level keywords"]),
    "missing field": ({"primary_concepts": ["A"]}, owns("C"), ["secondary_concepts is required"]),
    "wrong field": (owns("A", formulas="x"), owns("C"), ["formulas must be a list"]),
    "listed twice": (owns("A", formulas=["x", "X"]), owns("C"), ["lists 'x' twice"]),
    "no source": (owns("A", source=""), owns("C"), ["must be the file name"]),
    "wrong source": (owns("A", source="b.qmd"), owns("C"), ["source does not exist"]),
    "source is a map": (
        owns("A", source="01_intro_concepts.yml"), owns("C"), ["is not a chapter"]),
    "both orders": (owns("A", second=["a"]), owns("C"), ["both first-order"]),
    "no claims": (owns("A", claims={}), owns("C"), ["'A' has no claim"]),
    "stray claim": (
        owns("A", claims={"A": "x", "B": "y"}), owns("C"), ["claim for 'B', which this chapter"]),
    "wrong claims": (owns("A", claims=["x"]), owns("C"), ["must map each concept"]),
    "too many": (owns(*"ABDEFGHIJ"), owns("C"), ["may be two chapters"]),
    "wrong previews": (owns("A", previews="x"), owns("C"), ["previews must be a list"]),
    "no owner": (owns("A", touches=[{"concept": "C"}]), owns("C"), ["need concept and owner"]),
    "touches its own": (owns("A", touches=mention("A", INTRO)), owns("C"), [
        "which this chapter owns"]),
    "bad split": (owns("A", splits=[{"concept": "C"}]), owns("C"), ["splits entries need"]),
    "two owners": (owns("A"), owns("A"), ["'A' is also owned by 01_intro"]),
    "unknown folder": (owns("A", touches=mention("C", "03_ops")), owns("C"), [
        "'03_ops' is not a chapter folder"]),
    "nobody owns it": (owns("A", touches=mention("D", HARDWARE)), owns("C"), [
        "no chapter owns it"]),
    "someone else owns it": (owns("A"), owns("C", touches=mention("A", HARDWARE)), [
        "its owner is 01_intro"]),
    "preview of the past": (owns("A"), owns("C", previews=mention("A", INTRO)), [
        "list it under touches"]),
    "learner graph": (owns("A", learner_graph=[]), owns("C"), ["unsupported learner_graph"]),
}
# fmt: on


@pytest.mark.parametrize(("intro", "hardware", "expected"), CASES.values(), ids=CASES)
def test_concept_maps(intro, hardware, expected, tmp_path):
    books = tmp_path / "books"
    write_volume(books, {INTRO: intro, HARDWARE: hardware})
    found = [message for _, message in run(maps.CHECK, books)]
    assert len(found) == len(expected), found
    assert all(part in message for part, message in zip(expected, found))


def test_chapters_and_maps_must_name_each_other(tmp_path):
    books = tmp_path / "books"
    write_volume(books, {INTRO: owns("A"), HARDWARE: owns("C")})
    chapter = books / "vol1" / INTRO / f"{INTRO}.qmd"

    chapter.write_text("# Intro\n", encoding="utf-8")
    messages = [message for _, message in run(maps.CHECK, books)]
    assert messages[0].endswith("names no map, not 01_intro_concepts.yml")
    assert messages[1] == "no chapter's front matter names this concept map"

    for reference, problem in (("[a]", "must be a file name"), ("b.yml", "does not exist")):
        chapter.write_text(f"---\nconcepts: {reference}\n---\n", encoding="utf-8")
        path, message = run(maps.CHECK, books)[0]
        assert path == f"vol1/{INTRO}/{INTRO}.qmd" and problem in message


def test_one_chapter_is_judged_against_its_volume_and_reported_alone(tmp_path):
    books = tmp_path / "books"
    write_volume(books, {INTRO: owns("A", claims={}), HARDWARE: owns("A")})
    found = run(maps.CHECK, books, books / "vol1" / HARDWARE / f"{HARDWARE}.qmd")
    assert [path for path, _ in found] == [f"vol1/{HARDWARE}/{HARDWARE}_concepts.yml"]
    assert "also owned by 01_intro" in found[0][1]


def test_a_map_without_a_chapter_is_reported(tmp_path):
    books = tmp_path / "books"
    write_volume(books, {INTRO: owns("A"), HARDWARE: owns("C")})
    (books / "vol1" / HARDWARE / f"{HARDWARE}.qmd").unlink()
    assert {path for path, _ in run(maps.CHECK, books)} == {
        f"vol1/{HARDWARE}/{HARDWARE}_concepts.yml"
    }


def test_concept_order(tmp_path):
    books = tmp_path / "books"
    intro = owns("A", touches=mention("C", HARDWARE))
    write_volume(books, {INTRO: intro, HARDWARE: owns("C", touches=mention("A", INTRO))})
    assert not run(maps.CHECK, books)
    [(path, message)] = run(order.CHECK, books)
    assert path == f"vol1/{INTRO}/{INTRO}_concepts.yml"
    assert "'C' is owned by later chapter 02_hw; used before it is taught" in message


def test_every_check_is_tested_here():
    assert set(topic.CHECKS) == {maps.CHECK, order.CHECK}


def test_built_copies_are_not_read(tmp_path):
    write_volume(tmp_path, {"_build": owns("A"), INTRO: owns("C")})
    assert [found.chapter for found in read_concept_maps(tmp_path / "vol1")] == [INTRO]


def test_volume_map_follows_the_printed_order(tmp_path: Path):
    books = tmp_path / "books"
    write_volume(
        books,
        {
            INTRO: owns("Iron law", previews=mention("Roofline", HARDWARE)),
            HARDWARE: owns("Roofline", second=["Ridge"], touches=mention("Iron law", INTRO)),
        },
    )
    config = tmp_path / "_quarto-pdf-vol1.yml"
    config.write_text(
        "    # Part I: Hardware\n    - vol1/02_hw/02_hw.qmd\n    - vol1/01_intro/01_intro.qmd\n",
        encoding="utf-8",
    )
    text = render_volume_map(books / "vol1", config)
    assert "2 chapters own 2 first-order and 1 second-order" in text
    assert text.index("## Part I: Hardware") < text.index("### 02_hw") < text.index("### 01_intro")
    assert "- **Roofline**: Roofline claim." in text
    assert "*Touches* (1): 01_intro: Iron law" in text
