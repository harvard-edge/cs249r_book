"""Answer choices in the source: computed questions type no numbers, and the letters run in order."""

import pytest

from binder.cli.checks.lego_prose_literals import quiz_choice_issues as problems

COMPUTED = "`{python} SelfCheckX.total_str`"


def question(*choices, stem="How long?", answer="Add the parts."):
    listed = "\n".join(choices)
    return f'::: {{.quiz type="mcq" answer="A"}}\n{stem}\n\n{listed}\n\n::: {{.answer}}\n{answer}\n:::\n:::\n'


@pytest.mark.parametrize("typed", ["12 hours", "About $10^{-3}$", "\\$40", "1.6 times", "-5 ms", ".5 s", "${10}$ s", "x2 speed"])
def test_typed_number_beside_a_computed_one_is_reported(typed):
    found = list(problems("Body.\n\n" + question(f"a. {COMPUTED} hours", f"b. {typed}")))
    assert [line for line, _, _ in found] == [7]
    assert found[0][1].startswith("b. ")


def test_typed_number_is_reported_when_only_the_answer_computes():
    assert list(problems(question("a. 12 hours", "b. Never", answer=f"It takes {COMPUTED}.")))


@pytest.mark.parametrize("choices", [
    (f"a. {COMPUTED} hours", "b. FP16 on the H100"),
    (f"a. {COMPUTED} hours", "b. Fine-tune GPT-2"),
    (f"a. {COMPUTED} hours", "b. The norm $L_{2}$"),
])
def test_names_with_digits_are_not_quantities(choices):
    assert not list(problems(question(*choices)))


def test_question_without_computed_values_may_type_numbers():
    assert not list(problems(question("a. 12 hours", "b. 24 hours")))


def test_skipped_letter_is_reported():
    assert "lettered a, c" in problems(question("a. First", "c. Second"))[0][2][0]
