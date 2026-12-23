"""Tests for ``figures --scope cell-provenance``."""

import pytest
from dataset_repo import Repo

from binder.topics.check import Page
from binder.topics.datasets.cell_provenance import find
from binder.topics.datasets.manifest import MANIFEST

MEASURED = "# Provenance: measured throughput across cluster sizes on eight nodes.\n"
STUB, UNBACKED = "figure_stub_cell_provenance", "figure_unbacked_measured_cell"

# The code in the figure, and the code reported for it.
CASES = [
    ("import matplotlib", "figure_missing_cell_provenance"),
    ("# Provenance: ok", STUB),
    ("# Provenance: some words here that say nothing at all", STUB),
    ("# Provenance: modeled TODO from the equations in the text", STUB),
    ("# Provenance: genuine measured values from the power meter", STUB),
    ("# │ Provenance: modeled from the iron law with\n# │ the inputs of the chapter", None),
    ("# Provenance: the rows of data/x.csv in this chapter", None),
    ("# Provenance: not measured, a schematic of the usual curve", None),
    (MEASURED + "xs = [1, 2, 4, 8]", UNBACKED),
    (MEASURED + 'rows = load_series("data/x.csv")', None),
    (MEASURED + "rows = mlsysim.Models", None),
    (MEASURED + "rows = Literature.x\nys = [61.2, 68.4, 74.9, 81.3, 88.7]", UNBACKED),
    (MEASURED + "rows = Literature.x\nyticks = [61.2, 68.4, 74.9, 81.3, 88.7]", None),
    (MEASURED + "rows = Literature.x\nsizes = [0.1, 1, 10, 100, 1000]", None),
    (MEASURED + "rows = Literature.x\nsizes = [8.0, 16.0, 24.0, 32.0, 40.5]", None),
]


@pytest.mark.parametrize("code, expected", CASES)
def test_cell_provenance(tmp_path, code, expected):
    text = f"# X\n\n::: {{#fig-x}}\n```{{python}}\n#| echo: false\n{code}\n```\n:::\n"
    found = list(find(Page("vol1/a/a.qmd", text, tmp_path / "books/vol1/a/a.qmd")))
    assert [(f.line, f.code) for f in found] == ([(6, expected)] if expected else [])


def test_a_sealed_dataset_that_lists_the_figure_backs_it(tmp_path):
    repo = Repo(tmp_path)
    record = '{"resources": [{"path": "x.csv", "custom": {"figures": ["vol1:fig-x"]}}]}'
    repo.write(f"books/{MANIFEST}", record)
    text = f"::: {{#fig-x}}\n```{{python}}\n{MEASURED}```\n:::\n"
    assert list(find(Page("vol1/a/a.qmd", text, repo.books / "vol1/a/a.qmd"))) == []


def test_only_figures_drawn_by_code_need_the_comment():
    text = "::: {#fig-x}\n![](x.svg)\n:::\n\n```{python}\nx = 1\n```\n"
    assert list(find(Page("a.qmd", text))) == []
