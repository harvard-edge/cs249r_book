"""What counts as student code when `tito module complete` checks a notebook.

2026-12-18: review found notebooks that passed with both skip flags while
holding no Python at all (a %%bash cell, a comment broken by U+2028), and a
long expression that crashed the check before the syntax gate could run.
"""

import pytest

from tito.core.notebook_snapshot import _runs_code


@pytest.mark.parametrize("source", [
    "# just a note",
    "#| default_exp core.tensor\n%matplotlib inline\n!pip install numpy",
    "%%bash\necho hello",
    "%%html\n<b>hello</b>",
    "%%writefile answer.txt\nhello",
    "# notes more notes",          # U+2028 is not a line break in Python
    "#| export\n%%bash\nls",
])
def test_cells_without_python_do_not_count(source):
    assert not _runs_code(source)


@pytest.mark.parametrize("source", [
    "x = 1",
    "#| export\ndef f():\n    return 1",
    "%%time\ny = sum(range(10))",
    "%matplotlib inline\nimport numpy as np",
    "def broken(:\n    pass",               # the syntax gate reports this one
    "x = " + " + ".join(["1"] * 200_000),     # too deep to parse here; still code
])
def test_cells_with_python_count(source):
    assert _runs_code(source)
