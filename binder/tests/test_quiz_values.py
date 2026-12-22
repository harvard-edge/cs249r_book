"""Quiz text can take values from the chapter, and fails loudly when it cannot."""

import json
from pathlib import Path
import shutil
import subprocess

import pytest

from binder.tools.quizzes import emit_quiz, resolve_text

FILTER = Path(__file__).resolve().parents[2] / "books/shared/filters/inject_quizzes.lua"
needs_quarto = pytest.mark.skipif(not shutil.which("quarto"), reason="requires Quarto's Pandoc")


class Cell:
    rate = 64
    rate_str = "64 GB/s"
    count_str = "576"


NAMESPACE = {"Cell": Cell}
QUESTION = {"question": "At `{python} Cell.rate_str`, what is $`{python} Cell.count_str` \\times 2$?",
            "question_type": "MCQ", "choices": ["`{python} Cell.count_str`", "Two"],
            "answer": "The correct answer is A. See ~~~~~~~~ and ```.", "learning_objective": "Compute."}


def write_quiz(tmp_path):
    path = tmp_path / "quiz.json"
    path.write_text(json.dumps({"metadata": {}, "sections": [
        {"section_id": "#sec-example", "quiz_data": {"quiz_needed": True, "questions": [QUESTION]}}]}))
    return path


def pandoc(tmp_path, body):
    return subprocess.run(
        ["quarto", "pandoc", "--lua-filter", str(FILTER), "-f", "markdown", "-t", "html"],
        input="---\nquiz: quiz.json\n---\n\n## Practice {#sec-example}\n\nBody.\n\n" + body,
        cwd=tmp_path, text=True, capture_output=True)


def test_resolves_text_and_math():
    assert resolve_text(QUESTION["question"], NAMESPACE) == "At 64 GB/s, what is $576 \\times 2$?"


@pytest.mark.parametrize("reference, error", [
    ("Missing.x_str", NameError), ("Cell.missing_str", AttributeError),
    ("Cell.rate", TypeError), ("Cell.rate + 1", ValueError)])
def test_bad_reference_raises(reference, error):
    with pytest.raises(error):
        resolve_text(f"`{{python}} {reference}`", NAMESPACE)


@needs_quarto
def test_filter_places_the_resolved_quiz(tmp_path, capsys):
    emit_quiz(write_quiz(tmp_path), NAMESPACE)
    result = pandoc(tmp_path, capsys.readouterr().out)
    assert result.returncode == 0, result.stderr
    assert "64 GB/s" in result.stdout and 'data-key="1"' in result.stdout
    assert "{python}" not in result.stdout
    assert "quiz-data" not in result.stdout and "section_id" not in result.stdout


@needs_quarto
def test_filter_rejects_an_unresolved_quiz(tmp_path):
    write_quiz(tmp_path)
    result = pandoc(tmp_path, "")
    assert result.returncode != 0
    assert "no emit_quiz cell" in result.stderr
