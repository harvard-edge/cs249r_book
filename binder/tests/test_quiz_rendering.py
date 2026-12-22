"""Exercise the HTML quiz filter on Markdown that can break a flat list."""

import json
from pathlib import Path
import shutil
import subprocess

import pytest


FILTER = Path(__file__).resolve().parents[2] / "books/shared/filters/inject_quizzes.lua"


def render(tmp_path, questions, body="## Practice {#sec-example}\n\nBody.\n"):
    quiz = {"metadata": {}, "sections": [{
        "section_id": "#sec-example",
        "quiz_data": {"quiz_needed": True, "questions": questions},
    }]}
    (tmp_path / "quiz.json").write_text(json.dumps(quiz))
    return subprocess.run(
        ["quarto", "pandoc", "--lua-filter", str(FILTER), "-f", "markdown", "-t", "html"],
        input="---\nquiz: quiz.json\n---\n\n" + body,
        cwd=tmp_path, text=True, capture_output=True, check=True,
    ).stdout


@pytest.mark.parametrize("steps", ["\n\n1. Later\n2. Earlier", "\n(1) Later\n(2) Earlier", "\n1. Later\n2. Earlier"])
@pytest.mark.skipif(not shutil.which("quarto"), reason="requires Quarto's Pandoc")
def test_prompt_markup_stays_with_its_question(tmp_path, steps):
    prompt = {"question": "Put **these** in order." + steps,
              "question_type": "ORDER", "answer": "Earlier, later.", "learning_objective": "Sequence."}
    choice = {"question": "Select $x$.", "question_type": "MCQ", "choices": ["One", "Two"],
              "answer": "The correct answer is B. Two.", "learning_objective": "Select."}
    result = render(tmp_path, [prompt, choice])
    assert "**" not in result
    assert result.count("Put ") == result.count("Later") == 1
    assert result.count('<ol type="a">') == 1
    assert result.count('<ol type="1">') == 1
    assert result.count('class="quiz-item"') == 2
    assert result.count('<details class="quiz-reveal">') == 2
    assert 'data-key="2"' in result
    assert 'id="quiz-question-sec-example"' in result
    assert "Self-Check Answers" not in result


@pytest.mark.skipif(not shutil.which("quarto"), reason="requires Quarto's Pandoc")
def test_quiz_lands_before_quiz_end_marker(tmp_path):
    question = {"question": "Why?", "question_type": "SHORT", "answer": "Because.",
                "learning_objective": "Explain."}
    body = "## Practice {#sec-example}\n\nBody.\n\n::: { .quiz-end }\n:::\n\nAfter the marker.\n"
    result = render(tmp_path, [question], body)
    assert "quiz-end" not in result
    assert result.index("quiz-question-sec-example") < result.index("After the marker.")


@pytest.mark.skipif(not shutil.which("quarto"), reason="requires Quarto's Pandoc")
def test_answer_that_opens_with_its_value_is_not_a_list(tmp_path):
    question = {"question": "Memory grows by a factor of ____.", "question_type": "FILL",
                "answer": "16. Scores grow with length squared.", "learning_objective": "Scale."}
    result = render(tmp_path, [question])
    assert "<p>16. Scores grow with length squared.</p>" in result
    assert '<ol start="16"' not in result
