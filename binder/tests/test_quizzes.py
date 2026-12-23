"""Inline self-check questions: the website shows them, print formats drop them, and a malformed one stops the build."""

from pathlib import Path
import shutil
import subprocess
import zipfile

import pytest

FILTER = Path(__file__).resolve().parents[2] / "books/shared/filters/quizzes.lua"
pytestmark = pytest.mark.skipif(not shutil.which("quarto"), reason="requires Quarto's Pandoc")

OBJECTIVE = "\n\n*Learning Objective*: Explain it.\n"
MCQ = """::: {.quiz type="mcq" answer="B"}
Which is **right**, $x$ or $y$?

a. First
b. Second

::: {.answer}
Second wins.

*Learning Objective*: Choose it.
:::
:::
"""


def question(kind="short", text="Why?", answer="Because." + OBJECTIVE, extra=""):
    return f'::: {{.quiz type="{kind}"{extra}}}\n{text}\n\n::: {{.answer}}\n{answer}\n:::\n:::\n'


def run(tmp_path, questions, website=True, before="## Practice {#sec-example}\n\nBody.\n\n", after=""):
    stub = tmp_path / "quarto_stub.lua"
    stub.write_text(f"quarto = {{doc = {{is_format = function(f) return f == 'html:js' and {str(website).lower()} end}}}}\n"
                    f"return dofile({str(FILTER)!r})\n")
    return subprocess.run(["quarto", "pandoc", "--lua-filter", str(stub), "-f", "markdown", "-t", "html"],
                          input=before + questions + "\n" + after, text=True, capture_output=True)


def test_website_groups_a_sections_questions_in_one_callout(tmp_path):
    result = run(tmp_path, MCQ + "\n" + question(), after="## Next {#sec-next}\n\nMore.\n")
    assert result.returncode == 0, result.stderr
    page = result.stdout
    assert page.count('id="quiz-question-sec-example"') == 1
    assert page.count('class="quiz-item"') == page.count('<details class="quiz-reveal">') == 2
    assert page.count("data-key") == 1 and 'data-key="2"' in page
    assert "The correct answer is B. Second wins." in page
    assert page.index("Because.") < page.index("Next")


@pytest.mark.parametrize("questions", [MCQ, question()])
def test_other_formats_print_nothing_of_a_question(tmp_path, questions):
    result = run(tmp_path, questions, website=False)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip().endswith("<p>Body.</p>")


def test_answer_may_open_with_an_escaped_number(tmp_path):
    result = run(tmp_path, question("fill", "Growth is ____.", "16\\. It is quadratic." + OBJECTIVE))
    assert "<p>16. It is quadratic.</p>" in result.stdout


BROKEN = {
    "unknown type": (question("mqc"), "unknown question type"),
    "no answer block": ('::: {.quiz type="short"}\nWhy?\n:::\n', "no .answer block"),
    "no question text": (MCQ.replace("Which is **right**, $x$ or $y$?\n\n", ""), "open with its text"),
    "no objective": (question(answer="Because."), "Learning Objective"),
    "answer read as a list": (question("fill", answer="16. It is quadratic." + OBJECTIVE), "open with a sentence"),
    "choices not from a": (MCQ.replace("b. Second", "c. Second").replace("a. First", "b. First"), "lettered"),
    "numbered choices": (MCQ.replace("a. First", "1. First").replace("b. Second", "2. Second"), "lettered"),
    "repeated choice": (MCQ.replace("Second\n\n", "First\n\n"), "repeated"),
    "too many choices": (MCQ.replace("b. Second", "b. Second\nc. Third\nd. Fourth\ne. Fifth"), "2 to 4"),
    "key without a choice": (MCQ.replace('answer="B"', 'answer="C"'), "capital letter"),
    "no key": (MCQ.replace(' answer="B"', ""), "capital letter"),
    "key on a recall question": (question(extra=' answer="A"'), "only an mcq"),
    "second key in the answer": (MCQ.replace("Second wins", "The correct answer is A. No"), "leave out"),
    "blank line between choices": (MCQ.replace("a. First\n", "a. First\n\n"), "no blank line"),
    "misspelled setting": (question(extra=' key="A"'), "unknown setting"),
    "value never filled in": (question(text="Is it `{python} Cell.value_str`?"), "never filled in"),
    "raw html": (question(answer="Because. </details> More." + OBJECTIVE), "raw HTML"),
    "footnote": (question(answer="Because.^[Secret.]" + OBJECTIVE), "footnote"),
    "text after the answer": (question().rstrip().removesuffix(":::") + "\nMore.\n:::\n", "after the .answer"),
    "misspelled wrapper": (question().replace(".quiz", ".quzi"), "misplaced"),
    "answer inside a quotation": (question(text="Why?\n\n> ::: {.answer}\n> Leak.\n> :::"), "nested"),
    "question inside another block": (":::: {.note}\n" + question() + "::::\n", "misplaced"),
}


@pytest.mark.parametrize("website", [True, False])
@pytest.mark.parametrize("name", BROKEN)
def test_malformed_question_stops_every_build(tmp_path, name, website):
    questions, message = BROKEN[name]
    result = run(tmp_path, questions, website)
    assert result.returncode != 0, result.stdout
    assert message in result.stderr


def test_only_quartos_own_hidden_blocks_may_follow_a_question(tmp_path):
    kept = run(tmp_path, MCQ, after="::: {#quarto-meta-markdown .hidden}\nKept.\n:::\n")
    assert kept.returncode == 0, kept.stderr
    assert kept.stdout.index("Second wins") < kept.stdout.index("Kept.")
    early = run(tmp_path, MCQ, before="## Practice {#sec-example}\n\n::: {#quarto-x .hidden}\nEarly.\n:::\n\nBody.\n\n")
    assert early.stdout.index("Early.") < early.stdout.index("Body.")
    assert run(tmp_path, MCQ, after="::: {.hidden}\nB is right.\n:::\n").returncode != 0


def render_book(folder, output, questions):
    """Render a book whose chapters end with questions, through Quarto itself."""
    (folder / "_quarto.yml").write_text(
        "project:\n  type: book\nbook:\n  title: Book\n  author: Author\n  chapters: [index.qmd, one.qmd, two.qmd]\n"
        f'filters: ["{FILTER}"]\nformat: {{html: {{theme: none}}}}\n')
    (folder / "index.qmd").write_text("# Preface\n\nHello.\n")
    for name, block in (("one", questions), ("two", MCQ)):
        (folder / f"{name}.qmd").write_text(
            f"Opening of {name}.\n\n# Chapter {name} {{#sec-{name}}}\n\n## Practice {{#sec-{name}-last}}\n\nBody of {name}.\n\n{block}")
    return subprocess.run(["quarto", "render", "--to", output], cwd=folder, text=True, capture_output=True)


def book_text(folder, output):
    if output == "epub":
        with zipfile.ZipFile(next(folder.glob("_book/*.epub"))) as book:
            return "".join(book.read(name).decode() for name in book.namelist() if name.endswith(".xhtml"))
    pattern = "_book/*.html" if output == "html" else "**/*.tex"
    return "".join(path.read_text(encoding="utf-8") for path in folder.glob(pattern))


# The PDF is made from the LaTeX output, which needs no TeX installation.
@pytest.mark.parametrize("output", ["html", "latex", "epub"])
def test_quarto_puts_questions_only_on_the_website(tmp_path, output):
    result = render_book(tmp_path, output, MCQ)
    assert result.returncode == 0, result.stderr
    text = book_text(tmp_path, output)
    assert "Body of one." in text and "Body of two." in text
    for part in ("quiz-item", "Which is", "Second wins", "correct answer is", "Learning Objective"):
        assert text.count(part) == (2 if output == "html" else 0), part


@pytest.mark.parametrize("output", ["html", "latex", "epub"])
def test_malformed_question_stops_quarto_itself(tmp_path, output):
    """Quarto can report an error raised by a filter and still publish the page."""
    result = render_book(tmp_path, output, BROKEN["repeated choice"][0])
    assert result.returncode != 0
    assert "[Quiz] sec-one-last: a choice is empty or repeated" in result.stderr
    assert "Second wins" not in book_text(tmp_path, output) if output != "epub" else not list(tmp_path.glob("_book/*.epub"))


@pytest.mark.parametrize("arguments", [
    {"after": "More body.\n"}, {"after": "::: {#refs}\n:::\n"}, {"after": "### Deeper {#sec-deep}\n"}, {"before": "Body.\n\n"}, {"before": "# Title {#sec-t}\n\n"}])
def test_question_must_close_a_section(tmp_path, arguments):
    assert run(tmp_path, question(), **arguments).returncode != 0


@pytest.mark.parametrize("output", ["html", "pdf", "epub"])
def test_every_format_runs_the_filter(output):
    """A format that skips it would print questions and answers as ordinary text."""
    filters = FILTER.parents[2] / f"config/shared/{output}/filters.yml"
    assert "  - shared/filters/quizzes.lua\n" in filters.read_text(encoding="utf-8")
