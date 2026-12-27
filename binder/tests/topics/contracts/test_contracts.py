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
from binder.topics.contracts.export import contract_data, contract_markdown, volumes_data
from binder.topics.contracts.load_template import FIELDS, read_fields

FILTER = Path(__file__).resolve().parents[4] / "books/shared/filters/strip_contracts.lua"
PARTS = ["Time is the work of the run over the rate.", "A step must fit before it can run."]


def chapter_block(parts=PARTS):
    """Return the chapter's own block, whose Answer is ``parts``."""
    return write_block(
        "CHAPTER",
        {
            "Question": "How long?",
            "Answer": list(parts),
            "Assumes": "One training step.",
            "Argument": "Price the run, then find what limits it.",
            "Leaves out": ["Training across machines"],
        },
    )


CHAPTER = chapter_block()


def section(*teaches, **changed):
    """Return a section block that supplies both parts of the chapter's Answer."""
    values = {
        "Question": "How long does a run take?",
        "Answer": "Time is work over rate.",
        "Supplies": [1, 2],
        "Builds": "Takes the count of work. Hands on a pace to meet.",
        "Teaches": list(teaches),
        "Reader can": "Estimate run time.",
    }
    return write_block("SECTION", values | {name.replace("_", " "): value for name, value in changed.items()})


def chapter(*parts, top=CHAPTER):
    """Return a chapter whose body is ``parts``, under a title, subtitle, and chapter block."""
    head = ["# Training {#sec-training}", "", "::: {.chapter-subtitle}", "How long?", ":::", ""]
    return "\n".join([*head, top, "", "## Purpose {.unnumbered .unlisted}", "", "Why.", "", *parts])


def heading(title, tail="ab12"):
    return f"## {title} {{#sec-training-{tail}}}\n"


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
        chapter(heading("The Law"), "<!-- # SECTION CONTRACT\nTeaches:\n  - Iron law\nBuilds:\n  x\n-->"),
        ["fields must be Question, Answer, Supplies, Builds, Teaches, Reader can, in that order"],
    ),
    "cross-reference inside a block": (
        chapter(heading("The Law"), section("Iron law", Builds="Price the run of @sec-x.")),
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


def test_block_round_trip_and_markdown():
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
    block = section(Builds=long.strip())
    assert max(map(len, block.splitlines())) <= 100
    assert read_contract(chapter(heading("A"), block)).sections[1].block.text("Builds") == long.strip()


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
        chapter(heading("The Law"), "<!-- # SECTION CONTRACT\nBuilds: x\nTeaches: none\nReader can: y\n"),
        ["never closed"],
    ),
    "field given twice": (
        chapter(heading("The Law"), section("Iron law").replace("Builds:", "Builds: Wrong.\nBuilds:")),
        ["Builds appears twice"],
    ),
    "citation inside a block": (
        chapter(heading("The Law"), section("Iron law", Builds="Compare against @smith2024.")),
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
    block = section(name, Builds="a-b " * 40)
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


# 2026-12-26: a section carries the question it answers and its answer.
def law(**changed):
    """Return a chapter with one section, some of whose fields are changed."""
    return chapter(heading("The Law"), section("Iron law", **changed))


FORM_CASES = {
    "a question that is a statement": (
        law(Question="The run takes a while."),
        ["Question must be one question that ends with '?'"],
    ),
    "two questions in one": (law(Question="How long? And at what cost?"), ["Question must be one question, not 2"]),
    "a question that runs long": (
        law(Question="How " + "very " * 16 + "long is it?"),
        ["Question is longer than 16 words"],
    ),
    "an answer that asks": (law(Answer="Who can say?"), ["Answer must be one sentence that ends with '.'"]),
    "an empty field": (law().replace("Time is work over rate.", ""), ["Answer is empty"]),
    "two sections ask the same question": (
        chapter(heading("The Law"), section("Iron law"), heading("Cost", "cd34"), section(Question="How long does a  run take?")),
        ["asks the same question as 'The Law'"],
    ),
    "a subtitle that is not a question": (
        law().replace("How long?", "Training takes a while."),
        ["Question must be one question"],
    ),
}


@pytest.mark.parametrize("name", FORM_CASES)
def test_form_cases(tmp_path, name):
    text, expected = FORM_CASES[name]
    found = findings(tmp_path, text)
    for part in expected:
        assert any(part in message for message in found), (part, found)


def test_the_template_defines_the_blocks():
    assert tuple(FIELDS["CHAPTER"]) == ("Question", "Answer", "Assumes", "Argument", "Leaves out")
    assert tuple(FIELDS["SECTION"]) == ("Question", "Answer", "Supplies", "Builds", "Teaches", "Reader can")


@pytest.mark.parametrize(
    "rules, message",
    [
        ({"form": "essay"}, "needs a form"),
        ({"form": "prose"}, "'guide'"),
        ({"form": "prose", "guide": "the reason"}, "'example'"),
    ],
)
def test_a_template_field_must_be_complete(rules, message):
    template = {"chapter": {"fields": [{"name": "Answer", **rules}]}, "section": {"fields": []}}
    with pytest.raises(ValueError, match=message):
        read_fields(template)


@pytest.mark.parametrize("kind, name", [(kind, name) for kind, fields in FIELDS.items() for name in fields])
def test_the_examples_in_the_template_meet_its_rules(kind, name):
    rules = FIELDS[kind][name]
    example = rules["example"]
    entries = [str(entry) for entry in example] if isinstance(example, list) else [example]
    assert list(contracts._form(name, entries, rules)) == []


def test_a_message_about_a_field_says_what_the_field_should_give(tmp_path):
    guide = f"Builds should give {FIELDS['SECTION']['Builds']['guide']}"
    long = findings(tmp_path, law(Builds="word " * 50))
    assert any("Builds is longer than 45 words" in message and guide in message for message in long), long
    missing = findings(tmp_path, law().replace("Builds: >-\n  Takes the count of work. Hands on a pace to meet.\n", ""))
    assert any("fields must be" in message and guide in message for message in missing), missing


# 2026-12-26: the chapter's Answer is numbered parts, each section names the parts it supplies,
# and the check tests that the two cover each other.
def two_sections(parts=PARTS):
    """Return a chapter of two sections, each of which supplies one part of its Answer."""
    return chapter(
        heading("The Law"),
        section("Iron law", Supplies=[1]),
        "\nProse.\n",
        heading("Memory", "cd34"),
        section(Question="Will a step fit?", Supplies=[2]),
        "\nProse.\n",
        top=chapter_block(parts),
    )


GOOD_OUTLINE = two_sections()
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
        two_sections(PARTS[:1]),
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
    "a field the template does not have": (
        GOOD_OUTLINE.replace("Teaches:", "Job: Price a run.\nTeaches:"),
        ["fields must be Question, Answer, Supplies, Builds, Teaches, Reader can, in that order"],
    ),
}


@pytest.mark.parametrize("name", OUTLINE_CASES)
def test_outline_cases(tmp_path, name):
    text, expected = OUTLINE_CASES[name]
    found = findings(tmp_path, text)
    for part in expected:
        assert any(part in message for message in found), (part, found)
    if not expected:
        assert not found, found


def test_parts_and_supplies_read_back_and_print():
    contract = read_contract(GOOD_OUTLINE)
    assert contract.chapter.fields["Answer"] == PARTS
    assert contract.sections[1].block.fields["Supplies"] == ["1"]
    page = contract_markdown("vol1/08_training/08_training.qmd", contract)
    assert "2. A step must fit before it can run." in page and "   - Supplies: part 1" in page


# 2026-12-26: a block body is YAML, so any YAML reader gets what the check read.
def test_written_blocks_are_yaml_that_reads_back_the_same():
    values = {
        "Question": "How long: and at what cost #1?",
        "Answer": 'It is "work over rate": no more.',
        "Supplies": [1, 2],
        "Builds": "- Price a run: time, then cost.",
        "Teaches": ["Iron law", "A name: with a colon"],
        "Reader can": "Estimate run time.",
    }
    block = write_block("SECTION", values)
    assert yaml.safe_load("\n".join(block.splitlines()[1:-1])) == values
    read = read_contract(chapter(heading("A"), block)).sections[1].block
    assert read.problems == () and read.text("Builds") == values["Builds"]


@pytest.mark.parametrize("text", ["Decide two things: which and when.", "Count item #1 first."])
def test_a_value_yaml_would_misread_fails(tmp_path, text):
    folded = law(Builds=text)
    assert findings(tmp_path, folded) == []
    found = findings(tmp_path, folded.replace("Builds: >-", "Builds:"))
    assert any("folded form" in message for message in found), found


# 2026-12-26: each section's question is printed under its heading, from the block.
QUESTION = FILTER.with_name("section_question.lua")


@pytest.mark.skipif(shutil.which("quarto") is None, reason="needs Quarto")
@pytest.mark.parametrize("target", ["html", "latex"])
def test_section_question_is_printed_once_under_its_heading(target):
    long = "How can a team that shares one fleet tell whether a slower job is waiting for data?"
    source = "\n".join(
        [
            chapter(heading("The Law"), section(Question=long, Answer="The secret answer."), "", "Prose."),
            "",
            heading("Plain", "cd34"),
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
    data = contract_data("08_training", read_contract(GOOD_OUTLINE))  # Purpose, unnumbered, is left out
    assert data["title"] == "Training" and data["fields"]["Answer"] == PARTS
    law, memory = data["sections"]
    assert (law["number"], law["title"], law["id"]) == (1, "The Law", "sec-training-ab12")
    assert (memory["number"], memory["fields"]["Supplies"], memory["fields"]["Teaches"]) == (2, [2], [])
    assert tuple(law["fields"]) == tuple(FIELDS["SECTION"])


def _contracts_json(tmp_path, capsys, text):
    from types import SimpleNamespace

    from binder.cli.commands.info import InfoCommand

    folder = tmp_path / "vol1" / "08_training"
    folder.mkdir(parents=True)
    (folder / "08_training.qmd").write_text(text, encoding="utf-8")
    command = InfoCommand(SimpleNamespace(book_dir=tmp_path), None)
    done = command._run_contracts(tmp_path / "vol1", SimpleNamespace(json=True, output=None))
    return done, capsys.readouterr()


def test_contracts_json_is_only_json(tmp_path, capsys):
    done, printed = _contracts_json(tmp_path, capsys, GOOD_OUTLINE)
    volume = json.loads(printed.out)["volumes"]["vol1"]
    assert done and volume["fields"]["Question"].endswith("?")
    assert [chapter["chapter"] for chapter in volume["chapters"]] == ["08_training"]


def test_contracts_json_refuses_a_chapter_that_fails_the_check(tmp_path, capsys):
    done, printed = _contracts_json(tmp_path, capsys, GOOD_OUTLINE.replace("Supplies: [2]", "Supplies: [3]"))
    assert not done and printed.out == ""
    assert "supplies part 3" in printed.err


# 2026-12-27: cases from an independent audit of the merged code.
ODD_CASES = {
    "a digit that is not a number": (law().replace("[1, 2]", "[1, ²]"), "Supplies must list part numbers"),
    "a list as a field name": (law().replace("Supplies: [1, 2]", "? [a, b]\n: x"), "a field name must be text"),
    "an unknown field": (law().replace("Teaches:", "Job: Price a run.\nTeaches:"), "'Job' is not a field"),
    "a section with no identifier": (law().replace(" {#sec-training-ab12}", ""), "no {#sec-...} identifier"),
    "two sections with one identifier": (GOOD_OUTLINE.replace("cd34", "ab12"), "the same identifier as 'The Law'"),
    "an empty entry in a list": (
        law().replace("  - Training across machines", "  - Training across machines\n  -"),
        "Leaves out has an empty entry",
    ),
}


@pytest.mark.parametrize("name", ODD_CASES)
def test_odd_cases_are_reported(tmp_path, name):
    text, expected = ODD_CASES[name]
    found = findings(tmp_path, text)
    assert any(expected in message for message in found), found


def test_an_unclosed_block_is_the_only_thing_reported(tmp_path):
    closing = GOOD_OUTLINE.index("-->", GOOD_OUTLINE.index("SECTION CONTRACT"))
    text = GOOD_OUTLINE[:closing] + GOOD_OUTLINE[closing + 3 :]
    assert findings(tmp_path, text) == ["the block is never closed with a line that is only -->"]


@pytest.mark.parametrize(
    "answered, problem",
    [
        (None, "needs a Question and an Answer"),
        ("abc", "needs a Question and an Answer"),
        ({"Question": "Not a question", "Answer": PARTS}, "Question must be one question"),
        ({"Question": ["How?"], "Answer": PARTS}, "Question must be one question"),
        ({"Question": "How?", "Answer": "One sentence."}, "Answer must be a list"),
        ({"Question": "How?", "Answer": ["One sentence.", None]}, "Answer must be a list"),
        ({"Brief": " "}, "needs a Brief"),
        ({"Next": None}, "Next must give one line"),
        ({"Next": {"Part I: Foundations": ""}}, "Next must give one line"),
    ],
)
def test_a_malformed_volume_question_is_a_problem(monkeypatch, answered, problem):
    if isinstance(answered, dict):
        answered = {"Question": "How?", "Answer": PARTS, "Brief": "In short.", "Next": {}} | answered
    monkeypatch.setattr("binder.topics.contracts.export.load_volume_questions", lambda: {"vol1": answered})
    _, problems = volumes_data([Page("vol1/08_training/08_training.qmd", GOOD_OUTLINE)])
    assert len(problems) == 1 and problem in problems[0], problems
