"""Checks for the Python in a page: the cells that compute its numbers, and the values it shows.

See ``README.md`` for the list of rules.
"""

from binder.topics.code import (
    exec as exec_,
)
from binder.topics.code import (
    inline,
    inline_order,
    inline_python,
    lego_cell_architecture,
    lego_dead_code,
    lego_equations,
    lego_guard_strength,
    lego_load_pint,
    lego_prose_literals,
    lego_prose_units,
    lego_stage4_purity,
    lego_units,
    listing_caption,
    python_dollar_collision,
    python_echo,
    python_syntax,
    quiz_choices,
    rendered_doubled_words,
    rendered_python_leak,
    str_latex_leak,
)

CHECKS = (
    # check refs
    python_syntax.CHECK,
    inline_python.CHECK,
    inline.CHECK,
    # check code
    exec_.CHECK,
    inline_order.CHECK,
    python_echo.CHECK,
    str_latex_leak.CHECK,
    lego_dead_code.CHECK,
    lego_prose_literals.CHECK,
    quiz_choices.CHECK,
    lego_prose_units.CHECK,
    rendered_doubled_words.CHECK,
    lego_load_pint.CHECK,
    lego_equations.CHECK,
    lego_units.CHECK,
    lego_guard_strength.CHECK,
    lego_cell_architecture.CHECK,
    lego_stage4_purity.CHECK,
    python_dollar_collision.CHECK,
    rendered_python_leak.CHECK,
    # check listings
    listing_caption.CHECK,
)
