from binder.cli.core.inline_python import (
    python_beside_operator,
    python_in_math,
)


def test_inline_python_between_math_spans_is_not_inside_math():
    line = "Training distribution $P_0$: `{python} KLDrift.P0_vec_str`. Serving distribution $P_t$."
    assert python_in_math(line) == []


def test_inline_python_inside_dollar_math_is_flagged():
    line = "The value is $x = `{python} Example.x_str`$."
    assert python_in_math(line) == ["$x = `{python} Example.x_str`$"]


def test_inline_python_inside_paren_math_is_flagged():
    line = r"The value is \(x = `{python} Example.x_str`\)."
    assert python_in_math(line) == [r"\(x = `{python} Example.x_str`\)"]


def test_qualified_str_ref_adjacent_to_latex_operator_is_not_raw():
    line = r"`{python} Example.x_str` $\times$ `{python} Example.y_str`"
    assert python_beside_operator(line) == []


def test_noncanonical_ref_adjacent_to_latex_operator_is_warned():
    line = r"`{python} Example.x` $\times$ `{python} Example.y_str`"
    assert python_beside_operator(line) == ["`{python} Example.x`"]
