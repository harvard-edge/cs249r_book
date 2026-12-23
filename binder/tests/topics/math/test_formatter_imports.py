"""Formatters used before a cell imports them, from ``check math --scope canonical``."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

from binder.topics.check import Page
from binder.topics.math.canonical import find
from binder.topics.math.markdown import split_cells

ROOT = Path(__file__).resolve().parents[4]
FMT = "from mlsysim.fmt import fmt"
F = "from mlsysim.fmt import"

# name: (the page's cells, the (formatter, code line) pairs it must report)
CASES = {
    "imported": ([f"{FMT}\nfmt(1)"], []),
    "imported in an earlier cell": ([FMT, "fmt(1)"], []),
    "imported in a later cell": (["fmt(1)", FMT], ["fmt(1)"]),
    "imported in parentheses": ([f"{F} (\n    fmt_int,\n    fmt,\n)\nfmt(1)"], []),
    "imported without spaces": ([f"{F}( fmt )\nfmt(1)"], []),
    "imported with everything": ([f"{F} *\nfmt_int(1)\nsci_latex(1)"], []),
    "imported from the package": (["from mlsysim import *\nfmt_count(1)\nfmt_memory(1)"], []),
    "not exported by the package": (["from mlsysim import *\nsci_latex(1)"], ["sci_latex(1)"]),
    "newer formatters": (
        ["fmt_sci_qty(1)\nfmt_percent_range(1, 2)\nfmt_multiple_range(1, 2)"],
        ["fmt_sci_qty(1)", "fmt_percent_range(1, 2)", "fmt_multiple_range(1, 2)"],
    ),
    "imported under another name": ([f"{FMT} as render\nfmt(1)"], ["fmt(1)"]),
    "called through a module": (["import mlsysim.fmt as f\nf.fmt_int(1)"], []),
    "deleted": ([f"{FMT}\ndel fmt\nfmt(1)"], ["fmt(1)"]),
    "import after the call on a line": ([f"fmt(1); {FMT}"], [f"fmt(1); {FMT}"]),
    "import before the call on a line": ([f"{FMT}; fmt(1)"], []),
    # Comments and strings are not code.
    "name in a comment": ([f"{F} (\n    fmt_int,  # fmt is absent\n)\nfmt(1)"], ["fmt(1)"]),
    "parenthesis in a comment": ([f"{F} (\n    fmt,  # fmt()\n)\nfmt(1)"], []),
    "import in a comment": ([f"# {FMT}\nfmt(1)"], ["fmt(1)"]),
    "star import in a comment": (["# from mlsysim import *\nfmt_int(3)"], ["fmt_int(3)"]),
    "call in a comment": ([f"x = 1  # {FMT} to use fmt()"], []),
    "hash in a string": ([f'color = "#fff"; {FMT}\nfmt(1)'], []),
    "comment after a long string": ([f'x = """text\n""" # {FMT}\nfmt(1)'], ["fmt(1)"]),
    "import in a string": (['x = "# from mlsysim import *"\nfmt_int(1)'], ["fmt_int(1)"]),
    "code in a long string": ([f'doc = """\nfmt(1)\n{FMT}\n"""\nfmt(2)'], ["fmt(2)"]),
    "form feed in a comment": ([f"# comment\x0c{FMT}\nfmt(1)"], ["fmt(1)"]),
    "line separator in a comment": ([f"# comment\u2028{FMT}\nfmt(1)"], ["fmt(1)"]),
    # Functions and classes have their own names.
    "import inside a function": ([f"def f():\n    {FMT}", "fmt(1)"], ["fmt(1)"]),
    "import later in a function": (
        [f"def f(x):\n    y = fmt(x)\n    {FMT}\n    return y"], ["y = fmt(x)"]),
    "function above the import": (["def f():\n    return fmt(1)", FMT], ["return fmt(1)"]),
    "function below the import": ([f"{FMT}\ndef f():\n    return fmt(1)"], []),
    "default argument": ([f"def f(x=fmt(1)):\n    return x\n{FMT}"], ["def f(x=fmt(1)):"]),
    "import inside a class": ([f"class C:\n    {FMT}\n    x = fmt(1)\nfmt(2)"], ["fmt(2)"]),
    "method and its class's import": (
        [f"class C:\n    {FMT}\n    def f(self, x):\n        return fmt(x)"], ["return fmt(x)"]),
    # Notebook magics are not Python, so these cells are read line by line.
    "magic": (["%matplotlib inline\nfmt_int(1)"], ["fmt_int(1)"]),
    "magic and an import": ([f"%matplotlib inline\n{F} (\n    fmt,  # a\n)\nfmt(1)"], []),
}


@pytest.mark.parametrize("cells, expected", CASES.values(), ids=CASES)
def test_missing_imports(cells, expected):
    text = "".join(f"\n```{{python}}\n{code}\n```\n" for code in cells)
    lines = text.split("\n")
    found = [f for f in find(Page("a.qmd", text)) if f.code == "missing_fmt_import"]
    assert [finding.context for finding in found] == expected
    assert [lines[finding.line - 1].strip() for finding in found] == expected


def test_indented_and_unclosed_cells_are_read():
    page = Page("a.qmd", "- Item\n\n  ```{python}\n  if x:\n      y = 1\n  ```\n\n```{python}\nz = 2")
    cells, others = split_cells(page)
    assert [(cell.first, cell.lines, cell.tree is not None) for cell in cells] == [
        (4, ("if x:", "    y = 1"), True),
        (9, ("z = 2",), True),
    ]
    assert [number for number, _ in others] == [1, 2, 7]


def test_loading_the_checks_leaves_mlsysim_importable():
    """From the repository root, ``import mlsysim`` finds the folder around the package."""
    code = (
        "import sys; sys.path.insert(0, '.'); import binder.cli.commands.validate; "
        "sys.path.insert(0, 'mlsysim'); import mlsysim.notation"
    )
    env = {name: value for name, value in os.environ.items() if name != "PYTHONPATH"}
    subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=env, check=True)
