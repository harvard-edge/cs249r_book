"""Regression tests for layout-safe QMD Python formatting."""

import subprocess

import pytest

from binder.tools.scripts.content import format_python_in_qmd as fpiq
from binder.tools.scripts.content.format_python_in_qmd import format_python_blocks


def test_display_block_is_preserved_by_default() -> None:
    source = """```{.python}
def first():
    return 1

def second():
    # This intentionally long displayed comment must remain on one source line for layout.
    return 2
```
"""

    assert format_python_blocks(source) == source


def test_executable_cell_is_formatted_by_default() -> None:
    source = """```{python}
#| echo: false
value=1
```
"""

    formatted = format_python_blocks(source)

    assert "#| echo: false" in formatted
    assert "value = 1" in formatted


def test_display_block_formatting_requires_explicit_opt_in() -> None:
    source = """```{.python}
value=1
```
"""

    formatted = format_python_blocks(source, include_display=True)

    assert "value = 1" in formatted


def test_format_python_in_qmd_in_process_black_behavior() -> None:
    assert fpiq.run_black("x=1", 88) == "x = 1"
    assert fpiq.run_black("x = 'keep'", 150, skip_string_normalization=True) == "x = 'keep'"
    assert fpiq.run_black("x = 'norm'", 88, skip_string_normalization=False) == 'x = "norm"'
    with pytest.raises(subprocess.CalledProcessError):
        fpiq.run_black("def broken(:", 88)
