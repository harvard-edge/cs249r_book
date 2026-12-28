"""slides/tools/calc.py: a wrong formula, number, unit, or version line must be reported."""

import importlib.util
import shutil
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
SPEC = importlib.util.spec_from_file_location("slide_calc", ROOT / "slides" / "tools" / "calc.py")
calc = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(calc)

GOOD = [
    r"\text{bill: } 1{,}000{,}000 \times 50 \times 365 \times \$0.001 = \$18.25\ \text{million}",
    r"(640 - 141.2 - 20)\ \text{GB} / (131{,}072 \times 327{,}680\ \text{B}) \approx 11.1",
    r"2\ \text{ms} / 1\ \text{ms} = 2 \qquad 40\ \text{ms} / 0.5\ \text{ms} = 80",
    r"1 - 0.99^{100} \approx 63\%",
    r"1.5 \times 10^{21} / (989 \times 10^{12}\ /\text{s} \times 0.50) \approx 843\ \text{h}",
    r"0.700\ \text{kW} \times 842.6\ \text{h} \approx 590\ \text{kWh}",
    r"-\ln(0.1) \approx 2.30",
    r"\lfloor 478.8 / 42.95 \rfloor = 11",
    r"\max(1, 3) + 2 = 5",
    r"2 - 3.2 (0.40)^6 \approx 1.99",
    r"80\ \text{GB} / 40\ \text{GB/s} = 2\ \text{s}",
]
BAD = [
    r"1{,}000{,}000 + 50 \times 365 \times \$0.001 = \$18.25\ \text{million}",  # the wrong operation
    r"478.8 / 42.9 \approx 11.1",  # a printed term that gives 11.2
    r"30 / 4.35 = 6.9",  # rounded, so not "="
    r"(30 / 8 + 2 \times 0.3)\ \text{ms} = 4.35\ \text{s}",  # the wrong unit prefix
    r"0.700\ \text{kW} \times 842.6\ \text{h} \approx 590\ \text{kW}",  # power where energy belongs
    r"5\ \text{GB} + 3\ \text{s} = 8",  # unlike units
    r"80\ \text{GB} / 40\ \text{Gb/s} = 2\ \text{s}",  # bits for bytes
    r"7 > 9",
]


@pytest.mark.parametrize("line", GOOD)
def test_correct_lines_pass(line):
    """Correct arithmetic is read and accepted."""
    problems, checked = calc.arithmetic_problems(line)
    assert checked and not problems


@pytest.mark.parametrize("line", BAD)
def test_wrong_lines_fail(line):
    """Each kind of mistake is reported."""
    assert calc.arithmetic_problems(line)[0]


def test_words_are_not_checked():
    """A formula in words has nothing to compute."""
    assert calc.arithmetic_problems(r"\text{time} = \text{bytes} / \text{bandwidth}") == ([], 0)


@pytest.mark.parametrize("entry, message", [
    ({"values": {"x": "5"}, "lines": ["<x> = 5"]}, "typed number"),
    ({"values": {"x": {"given": 5, "source": ""}}, "lines": ["<x> + 1 = 6"]}, "source"),
    ({"values": {"x": {"given": 5, "source": "slide"}}, "lines": [r"<x> \times 7 = 35"]}, "typed into a line"),
    ({"values": {"x": {"given": 5, "source": "slide"}}, "lines": [r"T = <x>\ \text{ms}"]}, "not part of any equation"),
    ({"values": {"x": "nothing_here"}, "lines": ["<x> = 1"]}, "cannot be computed"),
])
def test_entries_without_a_source_or_an_equation_fail(entry, message):
    """A number needs a source and a place in a checked equation."""
    with pytest.raises(calc.CalcError, match=message):
        calc.render(entry, {})


@pytest.fixture()
def deck(tmp_path):
    """A one-slide deck that matches its file."""
    folder = tmp_path / "vol1" / "01_demo"
    folder.mkdir(parents=True)
    (folder / "calculations.yml").write_text(
        "calculations:\n  - id: double\n    values:\n      x: {given: 21, source: the slide}\n      y: x * 2\n"
        "    lines:\n      - '<x> \\times 2 = <y>'\n")
    (folder / "01_demo.tex").write_text(
        "\\begin{frame}{Twice}\n  \\[\\begin{gathered}% calc: double\n  \\end{gathered}\\]\n"
        "  Worked calculations: MLSysIM 0.0.1, except\n\\end{frame}\n")
    problems, changes = calc.run_deck(folder, True)
    assert not problems and "Twice" in changes[0]
    assert calc.run_deck(folder, False) == ([], [])
    return folder


def test_update_writes_the_formula_and_the_version(deck):
    """The notes hold the finished line and the current version."""
    text = (deck / "01_demo.tex").read_text()
    assert r"21 \times 2 = 42" in text and f"MLSysIM {calc.version()}, except" in text


@pytest.mark.parametrize("old, new", [("= 42", "= 43"), (calc.version(), "0.0.2")])
def test_check_reports_a_hand_edit_and_leaves_it(deck, old, new):
    """An edited result or version line is reported, and check writes nothing."""
    tex = deck / "01_demo.tex"
    tex.write_text(tex.read_text().replace(old, new))
    edited = tex.read_text()
    assert calc.run_deck(deck, False)[1] and tex.read_text() == edited


def test_a_missing_marker_is_a_problem(deck, tmp_path):
    """A calculation with no place in the notes is reported."""
    copy = shutil.copytree(deck, tmp_path / "vol1" / "02_demo")
    (copy / "01_demo.tex").rename(copy / "02_demo.tex")
    tex = copy / "02_demo.tex"
    tex.write_text(tex.read_text().replace("% calc: double", ""))
    assert any("0 times" in p for p in calc.run_deck(copy, False)[0])
