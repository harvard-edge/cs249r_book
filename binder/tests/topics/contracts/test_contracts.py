"""The contract block check, on small chapters that break one rule each."""

import json
from pathlib import Path
import shutil
import subprocess

import pytest
import yaml

from binder.topics.check import Page
from binder.topics.contracts import check as contracts
from binder.topics.contracts.blocks import read_contract, write_block
from binder.topics.contracts.export import contract_data, contract_markdown
from binder.topics.contracts.load_template import SPECS, expected_fields

FILTER = Path(__file__).resolve().parents[4] / "books/shared/filters/strip_contracts.lua"
CHAPTER = write_block(
    "CHAPTER",
    {
        "Answer": "Time is work over the rate delivered.",
        "Assumes": "One training step.",
        "Argument": "Price the run, then find what limits it.",
        "Leaves out": ["Training across machines"],
    },
)


def section(*teaches, job="Price a run."):
    return write_block(
        "SECTION", {"Job": job, "Teaches": list(teaches), "Reader can": "Estimate run time."}
    )


def chapter(*parts, top=CHAPTER):
    """Return a chapter whose body is ``parts``, under a title, subtitle, and chapter block."""
    head = ["# Training {#sec-training}", "", "::: {.chapter-subtitle}", "How long?", ":::", ""]
    return "\n".join([*head, top, "", "## Purpose {.unnumbered .unlisted}", "", "Why.", "", *parts])


def heading(title, tail="ab12"):
    return f"## {title} {{#sec-training-{tail}}}\n"


@pytest.fixture(autouse=True)
def _earlier_form(monkeypatch):
    """Cases use the earlier block form unless a test says the volume is outlined."""
    monkeypatch.setattr(contracts, "is_outlined", lambda path: False)


def findings(tmp_path, text, first=("Iron law",), second=("Bubbles",), strict=False):
    folder = tmp_path / "vol1" / "08_training"
    folder.mkdir(parents=True, exist_ok=True)
    fields = {
        "schema_version": 2,
        "source": "08_training.qmd",
        "primary_concepts": list(first),
        "secondary_concepts": list(second),
        "claims": {name: "A claim." for name in (*first, *second)},
    }
    (folder / "training_concepts.yml").write_text(yaml.safe_dump({"concept_map": fields}))
    file = folder / "08_training.qmd"
    file.write_text(text)
    page = Page("vol1/08_training/08_training.qmd", text, file)
    return [found.message for found in contracts.find(page, strict=strict)]


GOOD = chapter(heading("The Law"), section("Iron law"), "", "Prose.", "", "## Summary {#sec-s}", "")
# name: (chapter text, parts of the messages the check must report)
CASES = {
    "complete": (GOOD, []),
    "second-order concept may stay unplaced": (GOOD, []),
    "section without a block": (
        chapter(heading("The Law"), section("Iron law"), "", heading("Cost", "cd34"), "Prose."),
        ["section 'Cost' has no contract"],
    ),
    "block after prose is misplaced": (
        chapter(heading("The Law"), "Prose first.", "", section("Iron law")),
        ["section 'The Law' has no contract", "follows neither"],
    ),
    "no chapter block": (
        chapter(heading("The Law"), section("Iron law"), top=""),
        ["no chapter contract"],
    ),
    "concept the chapter does not own": (
        chapter(heading("The Law"), section("Iron law", "Roofline")),
        ["teaches 'Roofline'"],
    ),
    "first-order concept with no home": (
        chapter(heading("The Law"), section()),
        ["'Iron law' is taught by no section"],
    ),
    "concept with two homes": (
        chapter(heading("The Law"), section("Iron law"), heading("Cost", "cd34"), section("Iron law")),
        ["already has a home"],
    ),
    "block on a fixed section": (
        GOOD + "\n" + section(),
        ["'Summary' takes no contract"],
    ),
    "fields out of order": (
        chapter(heading("The Law"), "<!-- # SECTION CONTRACT\nTeaches:\n  - Iron law\nJob:\n  x\n-->"),
        ["fields must be Job, Teaches, Reader can"],
    ),
    "cross-reference inside a block": (
        chapter(heading("The Law"), section("Iron law", job="Price the run of @sec-x.")),
        ["a cross-reference"],
    ),
    "unclosed block": (
        chapter(heading("The Law"), section("Iron law").replace("\n-->", "")),
        ["never closed"],
    ),
}


@pytest.mark.parametrize("name", CASES)
def test_contract_cases(tmp_path, name):
    text, expected = CASES[name]
    found = findings(tmp_path, text)
    assert len(found) >= len(expected), found
    for part in expected:
        assert any(part in message for message in found), (part, found)
    if not expected:
        assert not found


def test_chapter_without_blocks_fails_only_when_strict(tmp_path):
    text = "# Training {#sec-training}\n\n## The Law {#sec-training-ab12}\n\nProse.\n"
    assert findings(tmp_path, text) == []
    assert findings(tmp_path, text, strict=True) == ["the chapter has no contract blocks"]


def test_other_pages_are_not_chapters():
    page = Page("vol1/frontmatter/preface.qmd", "# Preface\n\n## Thanks\n")
    assert list(contracts.find(page, strict=True)) == []


def test_block_round_trip_and_outline():
    contract = read_contract(GOOD)
    assert contract.subtitle == "How long?"
    assert contract.chapter.items("Leaves out") == ["Training across machines"]
    law = contract.sections[1]
    assert (law.title, law.identifier) == ("The Law", "sec-training-ab12")
    assert law.block.items("Teaches") == ["Iron law"]
    assert read_contract(chapter(heading("A"), section())).sections[1].block.items("Teaches") == []
    page = contract_markdown("vol1/08_training/08_training.qmd", contract)
    assert "1. **The Law**" in page and "Summary" not in page


def test_long_values_wrap_and_read_back():
    long = "Decide which limit binds before choosing a remedy. " * 6
    block = write_block("SECTION", {"Job": long.strip(), "Teaches": [], "Reader can": "x"})
    assert max(map(len, block.splitlines())) <= 100
    assert read_contract(chapter(heading("A"), block)).sections[1].block.text("Job") == long.strip()


@pytest.mark.skipif(not shutil.which("quarto"), reason="requires Quarto's Pandoc")
def test_filter_removes_contracts_and_keeps_other_comments():
    source = GOOD + "\n<!-- a note to keep -->\n"
    html = subprocess.run(
        ["quarto", "pandoc", "-f", "markdown", "-t", "html", "-L", str(FILTER)],
        input=source, text=True, capture_output=True, check=True,
    ).stdout
    assert "CONTRACT" not in html and "Iron law" not in html
    assert "a note to keep" in html and "Prose." in html


# 2026-12-25: cases from an independent audit of the first version.
AUDIT = {
    "unclosed subtitle": (
        "# T {#sec-t}\n\n::: {.chapter-subtitle}\nHow long?\n\n" + CHAPTER + "\n",
        ["no closed ::: {.chapter-subtitle}"],
    ),
    "unclosed block at the end of the file": (
        chapter(heading("The Law"), "<!-- # SECTION CONTRACT\nJob: x\nTeaches: none\nReader can: y\n"),
        ["never closed"],
    ),
    "field given twice": (
        chapter(heading("The Law"), section("Iron law").replace("Job:", "Job: Wrong.\nJob:")),
        ["Job appears twice"],
    ),
    "citation inside a block": (
        chapter(heading("The Law"), section("Iron law", job="Compare against @smith2024.")),
        ["a cross-reference or citation"],
    ),
    "chapter block with no body sections": (chapter(), ["'Iron law' is taught by no section"]),
}


@pytest.mark.parametrize("name", AUDIT)
def test_audit_cases(tmp_path, name):
    text, expected = AUDIT[name]
    found = findings(tmp_path, text)
    for part in expected:
        assert any(part in message for message in found), (part, found)


def test_examples_in_fenced_code_are_not_blocks(tmp_path):
    example = "~~~markdown\n## Example {#sec-x}\n\n" + section("Roofline") + "\n~~~\n"
    assert findings(tmp_path, GOOD + "\n" + example) == []
    assert findings(tmp_path, GOOD + "\n" + example.replace("~~~", "````")) == []


def test_a_longer_closing_fence_ends_the_subtitle(tmp_path):
    assert findings(tmp_path, GOOD.replace("How long?\n:::", "How long?\n::::")) == []


def test_long_names_are_never_split():
    name = "x" * 110
    block = write_block("SECTION", {"Job": "a-b " * 40, "Teaches": [name], "Reader can": "y"})
    assert read_contract(chapter(heading("A"), block)).sections[1].block.items("Teaches") == [name]
    assert "a-\nb" not in block


@pytest.mark.skipif(not shutil.which("quarto"), reason="requires Quarto's Pandoc")
def test_filter_keeps_a_comment_that_only_starts_like_a_contract():
    source = "<!-- # SECTION CONTRACT NOTES\nkeep me\n-->\n\nProse.\n"
    html = subprocess.run(
        ["quarto", "pandoc", "-f", "markdown", "-t", "html", "-L", str(FILTER)],
        input=source, text=True, capture_output=True, check=True,
    ).stdout
    assert "keep me" in html


# 2026-12-26: the block format comes from the contract template, and a section may carry the
# question it answers and its answer.
def asked(question="How long does a run take?", answer="Time is work over rate.", *teaches):
    return write_block(
        "SECTION",
        {
            "Question": question,
            "Answer": answer,
            "Job": "Price a run.",
            "Teaches": list(teaches),
            "Reader can": "Estimate run time.",
        },
    )


TEMPLATE_CASES = {
    "question and answer are accepted": (
        chapter(heading("The Law"), asked("How long does a run take?", "Time is work over rate.", "Iron law")),
        [],
    ),
    "a question that is a statement": (
        chapter(heading("The Law"), asked("The run takes a while.", "Time is work over rate.", "Iron law")),
        ["Question must be one question that ends with '?'"],
    ),
    "two questions in one": (
        chapter(heading("The Law"), asked("How long? And at what cost?", "Time is work over rate.", "Iron law")),
        ["Question must be one question, not 2"],
    ),
    "a question that runs long": (
        chapter(heading("The Law"), asked("How " + "very " * 16 + "long is it?", "Time is work over rate.", "Iron law")),
        ["Question is longer than 16 words"],
    ),
    "an answer that asks": (
        chapter(heading("The Law"), asked("How long does a run take?", "Who can say?", "Iron law")),
        ["Answer must be one sentence that ends with '.'"],
    ),
    "two sections ask the same question": (
        chapter(
            heading("The Law"),
            asked("How long does a run take?", "Time is work over rate.", "Iron law"),
            heading("Cost", "cd34"),
            asked("How long does a  run take?", "It costs what it uses."),
        ),
        ["asks the same question as 'The Law'"],
    ),
    "answer before question": (
        chapter(
            heading("The Law"),
            "<!-- # SECTION CONTRACT\nAnswer:\n  x.\nQuestion:\n  y?\nJob:\n  z\nTeaches:\n  - Iron law\nReader can:\n  w.\n-->",
        ),
        ["fields must be Job, Teaches, Reader can, in that order (optional: Question, Answer, Supplies, Builds)"],
    ),
    "a subtitle that is not a question": (
        chapter(heading("The Law"), section("Iron law")).replace("How long?", "Training takes a while."),
        ["the subtitle must be one question"],
    ),
}


@pytest.mark.parametrize("name", TEMPLATE_CASES)
def test_template_cases(tmp_path, name):
    text, expected = TEMPLATE_CASES[name]
    found = findings(tmp_path, text)
    for part in expected:
        assert any(part in message for message in found), (part, found)
    if not expected:
        assert not found, found


def test_the_template_defines_the_blocks():
    from binder.topics.contracts import load_template as blocks

    assert blocks.expected_fields("CHAPTER", False) == ("Answer", "Assumes", "Argument", "Leaves out")
    assert blocks.FIELDS["SECTION"] == ("Question", "Answer", "Supplies", "Builds", "Job", "Teaches", "Reader can")
    assert blocks.LISTS["CHAPTER"] == {"Answer", "Leaves out"} and blocks.LISTS["SECTION"] == {"Supplies", "Teaches"}
    assert blocks.FIELDS["CHAPTER"][0] == "Question"
    assert blocks.expected_fields("SECTION", False) == ("Job", "Teaches", "Reader can")
    assert blocks.expected_fields("SECTION", True) == ("Question", "Answer", "Supplies", "Builds", "Teaches", "Reader can")
    with pytest.raises(ValueError):
        blocks.read_template(
            {"chapter": {"fields": [{"name": "Answer", "form": "essay"}]}, "section": {"fields": []}}
        )


def test_the_template_needs_a_guide_for_every_field():
    from binder.topics.contracts.load_template import read_template

    with pytest.raises(ValueError, match="needs a guide"):
        read_template({"chapter": {"fields": [{"name": "Answer", "form": "prose"}]}, "section": {"fields": []}})


@pytest.mark.parametrize(
    "kind, name", [(kind, name) for kind, spec in SPECS.items() for name, rules in spec.items() if rules.get("when") != "legacy"]
)
def test_the_examples_in_the_template_meet_its_rules(kind, name):
    rules = SPECS[kind][name]
    example = rules["example"]
    value = [str(entry) for entry in example] if isinstance(example, list) else example
    assert not list(contracts._form(name, value, rules, True))


def test_a_message_about_a_field_says_what_the_field_should_give(tmp_path, monkeypatch):
    monkeypatch.setattr(contracts, "is_outlined", lambda path: True)
    guide = f"Builds should give {SPECS['SECTION']['Builds']['guide']}"
    good = "Takes the count of work. Hands on a pace to meet."
    long = findings(tmp_path, GOOD_OUTLINE.replace(good, "word " * 50, 1))
    assert any("Builds is longer than 45 words" in message and guide in message for message in long), long
    missing = findings(tmp_path, GOOD_OUTLINE.replace(f"Builds: >-\n  {good}\n", "", 1))
    assert any("fields must be" in message and guide in message for message in missing), missing


def test_outline_shows_question_and_answer():
    text = chapter(heading("The Law"), asked("How long does a run take?", "Time is work over rate.", "Iron law"))
    page = contract_markdown("vol1/08_training/08_training.qmd", read_contract(text))
    assert "1. **The Law**: *How long does a run take?*" in page
    assert "   - Answer: Time is work over rate." in page


# 2026-12-26: in an outlined volume the chapter's Answer is numbered parts, each section names
# the parts it supplies, and the check tests that the two cover each other.
PARTS = ["Time is the work of the run over the rate.", "A step must fit before it can run."]


def outlined(*sections, parts=PARTS):
    block = write_block(
        "CHAPTER",
        {
            "Question": "How long?",
            "Answer": list(parts),
            "Assumes": "Tensors.",
            "Argument": "Count, then fit.",
            "Leaves out": ["Fleets"],
        },
    )
    return "# Training {#sec-training}\n\n::: {.chapter-subtitle}\nHow long?\n:::\n\n" + block + "\n\n" + "\n\n".join(
        heading(title, tag) + "\n\n" + body + "\n\nProse." for title, tag, body in sections
    ) + "\n"


def supplying(question, supplies, *teaches, job=None):
    values = {
        "Question": question,
        "Answer": "Time is work over rate.",
        "Supplies": supplies,
        "Builds": "Takes the count of work. Hands on a pace to meet.",
        "Teaches": list(teaches),
        "Reader can": "Estimate run time.",
    }
    if job:
        values["Job"] = job
    return write_block("SECTION", values)


GOOD_OUTLINE = outlined(
    ("The Law", "ab12", supplying("How long does a run take?", [1], "Iron law")),
    ("Memory", "cd34", supplying("Will a step fit?", [2])),
)
OUTLINE_CASES = {
    "a complete outline": (GOOD_OUTLINE, []),
    "a part no section supplies": (
        GOOD_OUTLINE.replace("Supplies: [2]", "Supplies: [1]"),
        ["part 2 of the Answer is supplied by no section"],
    ),
    "a section that supplies nothing": (
        GOOD_OUTLINE.replace("Supplies: [2]", "Supplies: none"),
        ["Supplies must list part numbers", "supplies no part of the chapter's Answer"],
    ),
    "a part that does not exist": (
        GOOD_OUTLINE.replace("Supplies: [2]", "Supplies: [2, 3]"),
        ["supplies part 3, but the chapter's Answer has 2 parts"],
    ),
    "an answer of one part": (
        outlined(("The Law", "ab12", supplying("How long does a run take?", [1], "Iron law")), parts=PARTS[:1]),
        ["Answer must have 2 to 5 numbered parts, not 1"],
    ),
    "a chapter question that differs from the subtitle": (
        GOOD_OUTLINE.replace("Question: >-\n  How long?", "Question: >-\n  How long is it?"),
        ["Question must repeat the subtitle word for word"],
    ),
    "a part of two sentences": (
        GOOD_OUTLINE.replace("A step must fit before it can run.", "A step must fit. Then it runs."),
        ["Answer part 2 must be one sentence, not 2"],
    ),
    "the retired field": (
        outlined(
            ("The Law", "ab12", supplying("How long does a run take?", [1], "Iron law", job="Price a run.")),
            ("Memory", "cd34", supplying("Will a step fit?", [2])),
        ),
        ["fields must be Question, Answer, Supplies, Builds, Teaches, Reader can, in that order"],
    ),
    "a block still in the earlier form": (
        outlined(("The Law", "ab12", section("Iron law")), ("Memory", "cd34", supplying("Will a step fit?", [1, 2]))),
        ["fields must be Question, Answer, Supplies, Builds, Teaches, Reader can, in that order"],
    ),
}


@pytest.mark.parametrize("name", OUTLINE_CASES)
def test_outline_cases(tmp_path, monkeypatch, name):
    monkeypatch.setattr(contracts, "is_outlined", lambda path: True)
    text, expected = OUTLINE_CASES[name]
    found = findings(tmp_path, text)
    for part in expected:
        assert any(part in message for message in found), (part, found)
    if not expected:
        assert not found, found


def test_a_volume_not_yet_outlined_may_carry_the_outline_early(tmp_path, monkeypatch):
    monkeypatch.setattr(contracts, "is_outlined", lambda path: False)
    mixed = GOOD_OUTLINE.replace("Supplies: [2]", "Supplies: [1]")
    assert not any("supplied by no section" in message for message in findings(tmp_path, mixed))


def test_parts_and_supplies_read_back_and_print():
    contract = read_contract(GOOD_OUTLINE)
    assert contract.chapter.fields["Answer"] == PARTS
    assert contract.sections[0].block.fields["Supplies"] == ["1"]
    page = contract_markdown("vol1/08_training/08_training.qmd", contract)
    assert "2. A step must fit before it can run." in page and "   - Supplies: part 1" in page


# 2026-12-26: a block body is YAML, so any YAML reader gets what the check read.
def test_written_blocks_are_yaml_that_reads_back_the_same():
    import yaml

    values = {
        "Question": "How long: and at what cost #1?",
        "Answer": 'It is "work over rate": no more.',
        "Job": "- Price a run: time, then cost.",
        "Teaches": ["Iron law"],
        "Reader can": "Estimate run time.",
    }
    block = write_block("SECTION", values)
    assert yaml.safe_load("\n".join(block.splitlines()[1:-1])) == values
    read = read_contract(chapter(heading("A"), block)).sections[1].block
    assert read.problems == () and read.text("Job") == values["Job"]


YAML_CASES = {
    "a colon in a plain value": "<!-- # SECTION CONTRACT\nJob:\n  Decide two things: which and when.\nTeaches:\n  - Iron law\nReader can:\n  x.\n-->",
    "a hash in a plain value": "<!-- # SECTION CONTRACT\nJob:\n  Count item #1 first.\nTeaches:\n  - Iron law\nReader can:\n  x.\n-->",
}


@pytest.mark.parametrize("name", YAML_CASES)
def test_a_value_yaml_would_misread_fails(tmp_path, name):
    found = findings(tmp_path, chapter(heading("The Law"), YAML_CASES[name]))
    assert any("folded form" in message for message in found), found
    folded = YAML_CASES[name].replace("Job:\n", "Job: >-\n")
    assert findings(tmp_path, chapter(heading("The Law"), folded)) == []


# 2026-12-26: each section's question is printed under its heading, from the block.
QUESTION = FILTER.with_name("section_question.lua")


@pytest.mark.skipif(shutil.which("quarto") is None, reason="needs Quarto")
@pytest.mark.parametrize("target", ["html", "latex"])
def test_section_question_is_printed_once_under_its_heading(target):
    long = "How can a team that shares one fleet tell whether a slower job is waiting for data?"
    source = "\n".join(
        [
            chapter(heading("The Law"), asked(long, "The secret answer."), "", "Prose."),
            "",
            heading("Plain", "cd34"),
            section("Bubbles"),
            "",
            "More.",
        ]
    )
    page = subprocess.run(
        ["quarto", "pandoc", "-f", "markdown", "-t", target, "--wrap=none", "-L", str(QUESTION), "-L", str(FILTER)],
        input=source, text=True, capture_output=True, check=True,
    ).stdout
    assert page.count(long) == 1 and "secret answer" not in page
    assert page.index("The Law") < page.index(long) < page.index("Prose.")
    marker = "section-question" if target == "html" else "\\sectionquestion{"
    assert page.count(marker) == 1


# 2026-12-27: other tools read the contracts as data, so binder is the only reader of the blocks.
def test_contract_data_has_every_template_field_and_the_book_numbers():
    text = GOOD_OUTLINE.replace("## The Law", "## Purpose {.unnumbered}\n\nProse.\n\n## The Law", 1)
    data = contract_data("08_training", read_contract(text))
    assert data["title"] == "Training" and data["fields"]["Answer"] == PARTS
    law, memory = data["sections"]
    assert (law["number"], law["title"], law["id"]) == (1, "The Law", "sec-training-ab12")
    assert (memory["number"], memory["fields"]["Supplies"], memory["fields"]["Teaches"]) == (2, [2], [])
    assert tuple(law["fields"]) == expected_fields("SECTION", outlined=True)


def _contracts_json(tmp_path, monkeypatch, capsys, text):
    from types import SimpleNamespace

    from binder.cli.commands.info import InfoCommand

    monkeypatch.setattr(contracts, "is_outlined", lambda path: True)
    folder = tmp_path / "vol1" / "08_training"
    folder.mkdir(parents=True)
    (folder / "08_training.qmd").write_text(text, encoding="utf-8")
    command = InfoCommand(SimpleNamespace(book_dir=tmp_path), None)
    done = command._run_contracts(tmp_path / "vol1", SimpleNamespace(json=True, output=None))
    return done, capsys.readouterr()


def test_contracts_json_is_only_json(tmp_path, monkeypatch, capsys):
    done, printed = _contracts_json(tmp_path, monkeypatch, capsys, GOOD_OUTLINE)
    volume = json.loads(printed.out)["volumes"]["vol1"]
    assert done and volume["fields"]["Question"].endswith("?")
    assert [chapter["chapter"] for chapter in volume["chapters"]] == ["08_training"]


def test_contracts_json_refuses_a_chapter_that_fails_the_check(tmp_path, monkeypatch, capsys):
    done, printed = _contracts_json(tmp_path, monkeypatch, capsys, GOOD_OUTLINE.replace("Supplies: [2]", "Supplies: [3]"))
    assert not done and printed.out == ""
    assert "supplies part 3" in printed.err
