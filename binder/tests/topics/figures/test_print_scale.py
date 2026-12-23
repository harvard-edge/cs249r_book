"""Tests for measuring figures, and for the check that reads the measurements."""

from pathlib import Path

import pytest

from binder.cli.core import figure_runner
from binder.topics.check import Page
from binder.topics.figures.print_scale import CHECK

STYLED = "import matplotlib.pyplot as plt\nfrom mlsysim.viz import style\nstyle.set_book_style()\n"


def figure(name: str, code: str, attributes: str = "") -> str:
    return f"::: {{#fig-{name}{attributes}}}\n```{{python}}\n{code}\nplt.show()\n```\n:::\n\n"


def canvas(width: float) -> str:
    return f"fig, ax = plt.subplots(figsize=({width}, 3))\nax.plot([0, 1])"


@pytest.fixture
def check(tmp_path: Path, monkeypatch):
    """Return a function that writes pages and checks them, with an empty cache."""
    monkeypatch.setenv("BINDER_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.delenv("BINDER_NO_CACHE", raising=False)

    def run(*texts: str) -> list[tuple[str, int, str]]:
        pages = []
        for number, text in enumerate(texts):
            file = tmp_path / f"{number}.qmd"
            file.write_text(text, encoding="utf-8")
            pages.append(Page(file.name, text, file))
        return [(page.path, found.line, found.code) for page, found in CHECK.find_across(pages)]

    return run


@pytest.fixture
def runs(monkeypatch) -> list[int]:
    """Collect how many pages each call really runs."""
    counts = []
    run = figure_runner._run
    monkeypatch.setattr(
        figure_runner, "_run", lambda pages: counts.append(len(pages)) or run(pages)
    )
    return counts


def test_each_problem_is_reported_at_its_figure(check):
    page = "".join(
        [
            figure("good", STYLED + canvas(6.5)),
            figure("wide", STYLED + canvas(12)),
            figure("narrow", STYLED + canvas(3)),
            figure("small-text", STYLED + canvas(6.5) + "\nax.text(0, 0, 'x', fontsize=5)"),
            figure("reserved-room", STYLED + canvas(6.5) + "\nax.text(0, 0, 'x', size=2, alpha=0)"),
            figure("unstyled", canvas(6.5)),
            figure("margin", canvas(2), " .column-margin"),
            figure("broken", "raise ValueError('boom')"),
            figure("quits", "raise SystemExit"),
        ]
    )

    def line(name: str) -> int:
        return page[: page.index(f"#fig-{name}")].count("\n") + 1

    assert check(page) == [
        ("0.qmd", line("wide"), "print-scale"),
        ("0.qmd", line("narrow"), "print-scale"),
        ("0.qmd", line("small-text"), "figure-font"),
        ("0.qmd", line("unstyled"), "raw-figure"),
        ("0.qmd", line("broken"), "figure-exec"),
        ("0.qmd", line("quits"), "figure-exec"),
    ]


def test_figures_use_values_from_earlier_cells(check):
    assert check("```{python}\nWIDTH = 6.5\n```\n\n" + figure("a", STYLED + canvas("WIDTH"))) == []


def test_a_cell_that_kills_python_is_reported_and_other_pages_are_still_measured(check):
    kills = "```{python}\nimport os\nos._exit(3)\n```\n\n" + figure("a", canvas(6.5))
    wide = figure("b", STYLED + canvas(12))
    assert check(kills, wide) == [("0.qmd", 1, "figure-exec"), ("1.qmd", 1, "print-scale")]


def test_pages_without_plots_do_not_run(check, runs):
    assert check("```{python}\nraise ValueError\n```\n", "::: {#fig-a}\n![](a.svg)\n:::\n") == []
    assert runs == []


def test_a_page_runs_again_only_when_its_code_or_data_changes(check, runs, tmp_path, monkeypatch):
    data = tmp_path / "data" / "series.csv"
    data.parent.mkdir()
    data.write_text("1\n")
    wide = figure("a", STYLED + canvas(12))

    assert check(wide) == [("0.qmd", 1, "print-scale")]
    assert check("New prose.\n\n" + wide) == [("0.qmd", 3, "print-scale")]
    assert runs == [1, 0]
    data.write_text("2\n")
    check(wide)
    assert check(figure("a", STYLED + canvas(6.5))) == []
    assert runs == [1, 0, 1, 1]
    monkeypatch.setenv("BINDER_NO_CACHE", "1")
    check(wide)
    assert runs[-1] == 1


def test_a_page_with_an_error_is_not_remembered(check, runs):
    broken = figure("a", "raise ValueError('boom')")
    assert check(broken) == check(broken) == [("0.qmd", 1, "figure-exec")]
    assert runs == [1, 1]
