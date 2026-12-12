"""Exercise the HTML quiz filter on Markdown that can break a flat list."""

import json
from pathlib import Path
import shutil
import subprocess

import pytest


FILTER = Path(__file__).resolve().parents[2] / "books/shared/filters/inject_quizzes.lua"


@pytest.mark.parametrize("steps", ["\n\n1. Later\n2. Earlier", "\n(1) Later\n(2) Earlier", "\n1. Later\n2. Earlier"])
@pytest.mark.skipif(not shutil.which("quarto"), reason="requires Quarto's Pandoc")
def test_prompt_markup_stays_with_its_question(tmp_path, steps):
    prompt = {"question": "Put **these** in order." + steps,
              "question_type": "ORDER", "answer": "Earlier, later.", "learning_objective": "Sequence."}
    choice = {**prompt, "question": "Select $x$.", "question_type": "MCQ", "choices": ["One", "Two"]}
    questions = [prompt, {**prompt, "hidden": True}, choice]
    (tmp_path / "quiz.json").write_text(json.dumps({"#sec-example": questions}))
    result = subprocess.run(
        ["quarto", "pandoc", "--lua-filter", str(FILTER), "-f", "markdown", "-t", "html"],
        input="---\nquiz: quiz.json\n---\n\n## Practice {#sec-example}\n\nBody.\n",
        cwd=tmp_path, text=True, capture_output=True, check=True,
    ).stdout
    assert "**" not in result
    assert result.count("Put ") == result.count("Later") == 2
    assert result.count("<em>Answer</em>") == 2
    assert result.count('<ol type="a">') == 2
    assert result.count('<ol type="1">') == 2
    assert result.count("<ol>") == 2
    for section in ("answer", "question"):
        target = f"quiz-{section}-sec-example"
        assert f'id="{target}"' in result and f'href="#{target}"' in result
