# Code

The Python cells that compute the book's numbers, and the inline references that show them:

````markdown
```{python}
#| echo: false
# ┌── LEGO ───────────────
class Transfer:
    # ┌── 1. LOAD ──
    size = 2 * GB
    rate = 500 * MB / second
    # ┌── 2. EXECUTE ──
    duration = (size / rate).to(second)
    # ┌── 3. GUARD ──
    check(3.9 < duration.magnitude < 4.1, "prose says four seconds")
    # ┌── 4. OUTPUT ──
    duration_str = fmt_time(duration, unit=second)
```

The copy takes `{python} Transfer.duration_str`.
````

`binder/docs/LEGO_CELLS.md` explains how to write these cells.

## Cells

| Run with | File | Rule |
|---|---|---|
| `check refs --scope python-syntax` | `python_syntax.py` | Every cell compiles |
| `check code --scope exec` | `exec.py` | Every cell runs |
| `check code --scope python-echo` | `python_echo.py` | Every cell hides its code |
| `check code --scope lego-cell-architecture` | `lego_cell_architecture.py` | One class per cell, with all stages inside it (opt-in) |

## Listings

| Run with | File | Rule |
|---|---|---|
| `check listings --scope caption-required` | `listing_caption.py` | Every `#lst-` listing has an `lst-cap` |

## Inside a LEGO cell

| Run with | File | Rule |
|---|---|---|
| `check code --scope lego-load-pint` | `lego_load_pint.py` | Physical inputs carry their unit (opt-in) |
| `check code --scope lego-units` | `lego_units.py` | Units stay attached from input to output |
| `check code --scope lego-guard-strength` | `lego_guard_strength.py` | Guards protect what the prose claims (opt-in) |
| `check code --scope lego-stage4-purity` | `lego_stage4_purity.py` | OUTPUT only formats (opt-in) |
| `check code --scope lego-dead-code` | `lego_dead_code.py` | Every exported string is displayed |
| `check code --scope str-latex-leak` | `str_latex_leak.py` | `_str` values hold no LaTeX |

## Inline references

| Run with | File | Rule |
|---|---|---|
| `check refs --scope inline` | `inline.py` | The name is defined in a cell on the page |
| `check code --scope inline-order` | `inline_order.py` | The cell comes before the reference |
| `check refs --scope inline-python` | `inline_python.py` | Well formed, and where Quarto can fill it in (opt-in) |
| `check code --scope python-dollar-collision` | `python_dollar_collision.py` | The backtick goes after `\$` |
| `check code --scope rendered-python-leak` | `rendered_python_leak.py` | No literal `{python}` in the built site (opt-in) |

## Prose around the values

| Run with | File | Rule |
|---|---|---|
| `check code --scope lego-prose-literals` | `lego_prose_literals.py` | Worked examples have no typed numbers |
| `check code --scope quiz-choices` | `quiz_choices.py` | Self-check choices are in order, with no typed number beside a computed one |
| `check code --scope lego-prose-units` | `lego_prose_units.py` | Prose does not repeat a value's unit (opt-in) |
| `check code --scope rendered-doubled-words` | `rendered_doubled_words.py` | No doubled words once values are filled in (opt-in) |
| `check code --scope lego-equations` | `lego_equations.py` | Divisions shown in prose work out (opt-in) |

`cells.py` finds cells, the names they define, and their stages. `exec`,
`rendered-doubled-words`, and `lego-equations` run the cells, through
`binder/cli/core/cell_runner.py` and `cell_exec.py`. The rest only read them.
