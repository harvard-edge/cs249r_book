"""Each registry check, on something that breaks its rule and something that follows it."""

import pytest

from binder.topics import mlsysim as topic
from binder.topics.check import Page
from binder.topics.mlsysim import anchors, appendix, drift_table, physics, pins, sources, tests

ROOT = "vol1/a.qmd"


def cell(*lines):
    return "\n".join(["```{python}", *lines, "```", ""])


# name: (page path, page text, the (line, code) pairs it must report)
# fmt: off
CASES = {
    "old import": (ROOT, cell("from mlsysim.core.constants import MILLION"), [
        (2, "legacy_constant_import")]),
    "old import over several lines": (
        ROOT, cell("x = 1", "from mlsysim.core.constants import (", "    H100_TDP,", ")"),
        [(3, "legacy_constant_import")]),
    "aliases": (ROOT, cell("x = Systems.Tiers.Cloud", "y = defaults.PUE"), [
        (2, "registry_source"), (2, "unresolved_registry_path"), (3, "registry_source")]),
    "renamed": (ROOT, cell("RATE = Literature.Scaling"), [
        (2, "registry_source"), (2, "unresolved_registry_path")]),
    "old names": (
        ROOT, cell('H100_TDP_str = "3"', "    MOBILE_TDP_W = 3", "x = constants.PUE_BEST"),
        [(2, "registry_source"), (3, "registry_source"), (4, "registry_source")]),
    "typed values": (
        ROOT, cell("l2_cache = 50", "grid_ci = 0.429", "mnist_train_examples = 60_000",
                   "params = 175 * BILLION"),
        [(line, "registry_source") for line in (2, 3, 4, 5)]),
    "values from the registry": (
        ROOT, cell("power = Hardware.Cloud.H100.tdp.to(watt)", "hours = constants.HOURS_PER_DAY",
                   "params = 3 * MILLION", "if H100_TDP == 3: pass"), []),
    "typed in an example": (ROOT, "````markdown\n" + cell("pue = 1.2") + "````\n", []),
    "path in prose": (ROOT, "\nSee Hardware.Cloud.Nope for it.\n", [
        (2, "unresolved_registry_path")]),
    "path outside a volume": ("shared/a.qmd", "See Hardware.Cloud.Nope for it.\n", []),
    "shorthand path": (ROOT, "See Hardware.Cloud.{H100,A100} for them.\n", []),
}
# fmt: on


@pytest.mark.parametrize(("path", "text", "expected"), CASES.values(), ids=CASES)
def test_sources(path, text, expected):
    found = sorted((f.line, f.code) for f in sources.CHECK.find(Page(path, text)))
    assert found == sorted(expected)


def repo_with(folder, path, program):
    file = folder / path
    file.parent.mkdir(parents=True, exist_ok=True)
    (folder / "mlsysim").mkdir(exist_ok=True)
    file.write_text(program, encoding="utf-8")
    return folder


# (module, what its program prints before it fails, the (path, code, message) it must report)
# fmt: off
PROGRAMS = [
    (appendix, "SPEC ERROR: a: b\n  FAIL books/a.qmd:Cost: no such name\nother", [
        (appendix._SCRIPT, "appendix_interconnect", "a: b"),
        ("books/a.qmd", "appendix_lego", "Cost: no such name")]),
    (appendix, "Traceback", [(appendix._SCRIPT, "appendix_lego", "Traceback")]),
    (anchors, "B1: 3% off", [(anchors._SCRIPT, "paper_anchors", "B1: 3% off")]),
    (drift_table, "✗ tdp: table 3\n1 row", [
        (drift_table._SCRIPT, "drift_table", "tdp: table 3")]),
    (drift_table, "Traceback", [(drift_table._SCRIPT, "drift_table", "Traceback")]),
    (pins, "✗ books/quiz.json: quote is gone: x", [
        ("books/quiz.json", "registry_pin", "quote is gone: x")]),
    (pins, "", [(pins._SCRIPT, "registry_pin", "failed without any output")]),
]
# fmt: on


@pytest.mark.parametrize(("module", "output", "expected"), PROGRAMS)
def test_programs(module, output, expected, tmp_path):
    root = repo_with(tmp_path, module._SCRIPT, f"import sys\nprint({output!r})\nsys.exit(1)\n")
    found = module.CHECK.find_in_repo(root)
    assert [(path, f.code, f.message) for path, f in found] == expected

    root = repo_with(tmp_path, module._SCRIPT, f"print({output!r})\n")
    assert not list(module.CHECK.find_in_repo(root))


def test_failing_tests_are_named(tmp_path):
    path = "mlsysim/tests/units/test_units_book_contract.py"
    root = repo_with(tmp_path, path, "def test_a():\n    assert 1 == 2, 'no'\ndef test_b(): ...\n")
    [(file, found)] = physics.CHECK.find_in_repo(root)
    assert (file, found.code) == (path, "unit_test")
    assert found.message.startswith("test_a: AssertionError: no")

    repo_with(tmp_path, path, "import nothing_like_this\n")
    [(file, found)] = physics.CHECK.find_in_repo(root)
    assert (file, found.message.split(":")[0]) == (path, "the file")

    repo_with(tmp_path, path, "def test_b(): ...\n")
    assert not list(physics.CHECK.find_in_repo(root))


def test_a_missing_test_file_is_reported(tmp_path):
    (tmp_path / "mlsysim").mkdir()
    [(_, found)] = tests.CHECK.find_in_repo(tmp_path)
    assert found.code == "registry_pytest" and "not found" in found.message


def test_every_check_is_tested_here():
    tested = {sources, appendix, anchors, drift_table, pins, physics, tests}
    assert set(topic.CHECKS) == {module.CHECK for module in tested}
