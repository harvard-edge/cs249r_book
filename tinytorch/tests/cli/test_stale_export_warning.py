"""
Stale-export detection and milestone registry provenance.

`tito milestone run` only proves each required symbol is exported; without a
fingerprint it silently runs an OLD package after the student edits a
notebook. These tests pin the fingerprint record written at export time and
the warning `milestone run` prints. All state lives in a temp project, never
the checkout's real .tito/.
"""

import io
import json
import shutil
from pathlib import Path

import pytest
from rich.console import Console

from tito.commands.milestone import MILESTONE_SCRIPTS, _warn_on_stale_exports
from tito.commands.module.workflow import (
    ModuleWorkflowCommand,
    notebook_export_fingerprint,
    record_module_export,
    stale_export_report,
)
from tito.core.config import CLIConfig
from tito.core.modules import student_notebook_path


TINYTORCH_ROOT = Path(__file__).resolve().parents[2]
MODULE = "02_activations"


def _notebook(cells):
    return {"cells": cells, "metadata": {}, "nbformat": 4, "nbformat_minor": 5}


def _code(source, outputs=None, count=None):
    return {"cell_type": "code", "source": source, "metadata": {},
            "outputs": outputs or [], "execution_count": count}


def _write_student_notebook(root: Path, cells) -> Path:
    path = root / "modules" / MODULE / "activations.ipynb"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_notebook(cells)), encoding="utf-8")
    return path


def _base_cells():
    return [
        _code("#| default_exp core.activations"),
        _code("#| export\nclass ReLU:\n    pass\n"),
        _code("def test_unit_relu():\n    assert True\n"),
        {"cell_type": "markdown", "source": "notes", "metadata": {}},
    ]


def _console():
    buf = io.StringIO()
    return Console(file=buf, force_terminal=False, width=200), buf


# ---------------------------------------------------------------- fingerprint

def test_fingerprint_ignores_outputs_tests_and_markdown(tmp_path):
    nb = _write_student_notebook(tmp_path, _base_cells())
    before = notebook_export_fingerprint(nb)

    cells = _base_cells()
    cells[1] = _code("#| export\nclass ReLU:\n    pass\n",
                     outputs=[{"output_type": "stream", "name": "stdout", "text": "hi"}], count=7)
    cells[2] = _code("def test_unit_relu():\n    assert 1 == 1\n")
    cells[3] = {"cell_type": "markdown", "source": "edited notes", "metadata": {}}
    _write_student_notebook(tmp_path, cells)

    assert notebook_export_fingerprint(nb) == before


def test_fingerprint_changes_when_exported_code_changes(tmp_path):
    nb = _write_student_notebook(tmp_path, _base_cells())
    before = notebook_export_fingerprint(nb)
    cells = _base_cells()
    cells[1] = _code("#| export\nclass ReLU:\n    scale = 2\n")
    _write_student_notebook(tmp_path, cells)
    assert notebook_export_fingerprint(nb) != before


def test_fingerprint_missing_notebook_is_none(tmp_path):
    assert notebook_export_fingerprint(tmp_path / "nope.ipynb") is None


# --------------------------------------------------------------- stale report

def test_no_warning_on_fresh_checkout_without_notebooks(tmp_path):
    """Fresh checkout: no student notebooks, no record -> nothing to report."""
    assert stale_export_report(tmp_path, [1, 2, 3]) == {"stale": [], "unrecorded": []}
    assert not (tmp_path / ".tito").exists()


def test_recorded_then_unchanged_is_clean(tmp_path):
    _write_student_notebook(tmp_path, _base_cells())
    record_module_export(tmp_path, MODULE)
    data = json.loads((tmp_path / ".tito" / "exports.json").read_text())
    assert data["modules"]["02"]["notebook"] == "modules/02_activations/activations.ipynb"
    assert stale_export_report(tmp_path, [1, 2]) == {"stale": [], "unrecorded": []}


def test_edit_after_export_is_stale(tmp_path):
    _write_student_notebook(tmp_path, _base_cells())
    record_module_export(tmp_path, MODULE)
    cells = _base_cells()
    cells[1] = _code("#| export\nclass ReLU:\n    def forward(self, x):\n        return x\n")
    _write_student_notebook(tmp_path, cells)
    assert stale_export_report(tmp_path, [2])["stale"] == ["02"]


def test_stale_check_does_not_depend_on_src(tmp_path, monkeypatch):
    """The check reads student notebooks; a missing src/ folder must not hide an edit."""
    import tito.commands.module.workflow as workflow
    monkeypatch.setattr(workflow, "get_module_mapping", lambda: {})  # as if src/ were gone
    _write_student_notebook(tmp_path, _base_cells())
    record_module_export(tmp_path, MODULE)
    cells = _base_cells()
    cells[1] = _code("#| export\nclass ReLU:\n    def forward(self, x):\n        return x\n")
    _write_student_notebook(tmp_path, cells)
    assert stale_export_report(tmp_path, [2])["stale"] == ["02"]


def test_notebook_without_record_is_unrecorded_not_stale(tmp_path):
    _write_student_notebook(tmp_path, _base_cells())
    assert stale_export_report(tmp_path, [2]) == {"stale": [], "unrecorded": ["02"]}


def test_corrupt_record_file_degrades_to_unrecorded(tmp_path):
    _write_student_notebook(tmp_path, _base_cells())
    (tmp_path / ".tito").mkdir()
    (tmp_path / ".tito" / "exports.json").write_text("{not json", encoding="utf-8")
    assert stale_export_report(tmp_path, [2]) == {"stale": [], "unrecorded": ["02"]}


# ------------------------------------------------------------ milestone output

def test_milestone_warning_text_for_stale_module(tmp_path):
    _write_student_notebook(tmp_path, _base_cells())
    record_module_export(tmp_path, MODULE)
    cells = _base_cells()
    cells[1] = _code("#| export\nclass ReLU:\n    changed = True\n")
    _write_student_notebook(tmp_path, cells)

    console, buf = _console()
    report = _warn_on_stale_exports(console, tmp_path, [1, 2])
    out = buf.getvalue()
    assert report["stale"] == ["02"]
    assert "Module 02 changed since you last exported" in out
    assert "tito module complete 02" in out


def test_milestone_prints_nothing_when_fresh(tmp_path):
    console, buf = _console()
    _warn_on_stale_exports(console, tmp_path, [1, 2, 3])
    assert buf.getvalue() == ""


# ------------------------------------------------------- export writes record

def _export_project(root: Path, module: str = MODULE) -> Path:
    """A temp project holding a module's tracked source and its notebook; returns the notebook.

    The notebook is built from src/ with jupytext, as `tito dev export` builds
    it, so the test never depends on the checkout's generated (gitignored) notebooks.
    """
    pytest.importorskip("nbdev")
    jupytext = pytest.importorskip("jupytext")
    source = TINYTORCH_ROOT / "src" / module / f"{module}.py"
    (root / "src" / module).mkdir(parents=True)
    shutil.copy(source, root / "src" / module)
    notebook = student_notebook_path(root, module)
    notebook.parent.mkdir(parents=True)
    jupytext.write(jupytext.read(source), notebook)
    return notebook


def _export_command(tmp_path) -> ModuleWorkflowCommand:
    cmd = ModuleWorkflowCommand(CLIConfig.from_project_root(tmp_path))
    cmd.console = Console(file=io.StringIO())
    return cmd


def _add_export_cell(notebook: Path, source: str) -> None:
    """Save the notebook with one more exported cell, as the student would in Jupyter."""
    nb = json.loads(notebook.read_text(encoding="utf-8"))
    nb["cells"].append(_code(f"#| export\n{source}\n"))
    notebook.write_text(json.dumps(nb), encoding="utf-8")


def test_export_module_records_fingerprint(tmp_path):
    """The real export path (used by `tito module complete`) writes the record."""
    _export_project(tmp_path)
    cmd = _export_command(tmp_path)
    assert cmd.export_module(MODULE) == 0
    assert (tmp_path / "tinytorch" / "core" / "activations.py").is_file()

    record = json.loads((tmp_path / ".tito" / "exports.json").read_text())["modules"]["02"]
    assert record["sha256"] == notebook_export_fingerprint(
        tmp_path / "modules" / MODULE / "activations.ipynb")
    assert stale_export_report(tmp_path, [2]) == {"stale": [], "unrecorded": []}


def test_export_module_exports_the_snapshot_not_the_live_notebook(tmp_path):
    """`module complete` exports the version it tested, even if Jupyter saved since."""
    from tito.core.notebook_snapshot import NotebookSnapshot

    notebook = _export_project(tmp_path)
    snapshot = NotebookSnapshot.read(notebook)
    _add_export_cell(notebook, "SAVED_AFTER_THE_SNAPSHOT = 1")
    assert _export_command(tmp_path).export_module(MODULE, snapshot) == 0

    exported = (tmp_path / "tinytorch" / "core" / "activations.py").read_text(encoding="utf-8")
    assert "SAVED_AFTER_THE_SNAPSHOT" not in exported
    assert "class ReLU" in exported
    # nbdev names the real notebook, not the staged copy it read.
    assert "File to edit: ../../modules/02_activations/activations.ipynb." in exported
    # The staged copy never lands in modules/, and the staging folder is gone.
    assert [p.relative_to(tmp_path).as_posix() for p in (tmp_path / "modules").rglob("*.ipynb")] \
        == ["modules/02_activations/activations.ipynb"]
    assert not list(tmp_path.glob("tinytorch-export-*"))


def test_a_save_during_export_is_not_recorded_as_exported(tmp_path, monkeypatch):
    """The export record describes the code that was exported, not a later save."""
    nbdev_export = pytest.importorskip("nbdev.export")

    notebook = _export_project(tmp_path)
    exported_fingerprint = notebook_export_fingerprint(notebook)
    real_nb_export = nbdev_export.nb_export

    def export_then_save(*args, **kwargs):
        real_nb_export(*args, **kwargs)
        _add_export_cell(notebook, "SAVED_DURING_EXPORT = 1")

    monkeypatch.setattr(nbdev_export, "nb_export", export_then_save)
    assert _export_command(tmp_path).export_module(MODULE) == 0

    package = (tmp_path / "tinytorch" / "core" / "activations.py").read_text(encoding="utf-8")
    assert "SAVED_DURING_EXPORT" not in package
    record = json.loads((tmp_path / ".tito" / "exports.json").read_text())["modules"]["02"]
    assert record["sha256"] == exported_fingerprint, "the record claims code that was never exported"
    assert stale_export_report(tmp_path, [2])["stale"] == ["02"], "the newer notebook is not flagged"


@pytest.mark.parametrize("module", ["01_tensor", "02_activations", "03_layers", "20_capstone"])
def test_export_module_writes_what_a_direct_nbdev_export_writes(tmp_path, module):
    """Exporting from a staged snapshot changes nothing in the package file: same
    "File to edit" line, same tinytorch.* imports made relative (02 and 03 import
    earlier modules; 20 exports to the package root)."""
    staged_root, direct_root = tmp_path / "staged", tmp_path / "direct"
    notebook = _export_project(staged_root, module)
    shutil.copytree(staged_root, direct_root)  # one notebook: jupytext gives each build new cell ids
    direct_notebook = direct_root / notebook.relative_to(staged_root)
    from nbdev.export import nb_export  # importorskip'd by _export_project

    from tito.commands.export_utils import export_file_path, get_export_target

    assert _export_command(staged_root).export_module(module) == 0
    nb_export(direct_notebook, lib_path=direct_root / "tinytorch")
    target = export_file_path(get_export_target(staged_root / "src" / module))
    assert (staged_root / target).read_bytes() == (direct_root / target).read_bytes()


# ------------------------------------------------------------------- registry

# Measured provenance (cProfile per part, 2026-09) plus each running module's
# declared Prerequisites. A module that neither runs nor is such a
# prerequisite must not gate a milestone.
EXPECTED_PARTS = {
    ("03", 0): [1, 2, 3, 4, 6, 7],
    ("03", 1): [1, 2, 3, 4, 5, 6, 7],
    ("04", 0): [1, 2, 3, 4, 5, 6, 7, 9],
    ("04", 1): [1, 2, 3, 4, 5, 6, 7, 9],
    ("05", 0): [1, 2, 3, 4, 5, 6, 7, 8, 10, 11, 12, 13],
    ("05", 1): [1, 2, 3, 4, 5, 6, 7, 11, 12, 13],
    ("05", 2): [1, 2, 3, 4, 5, 6, 7, 8, 10, 11, 12, 13],
    ("06", 0): [1, 2, 3, 4, 6, 7, 9, 11, 12, 13, 14, 15, 16, 17, 18, 19],
    ("06", 1): [1, 2, 3, 4, 6, 11, 12, 13, 14, 18],
}


@pytest.mark.parametrize("key,expected", sorted(EXPECTED_PARTS.items()))
def test_part_requirements_match_measured_provenance(key, expected):
    milestone_id, index = key
    assert MILESTONE_SCRIPTS[milestone_id]["scripts"][index]["required_modules"] == expected


@pytest.mark.parametrize("milestone_id", ["03", "04", "05", "06"])
def test_top_level_is_union_of_parts(milestone_id):
    milestone = MILESTONE_SCRIPTS[milestone_id]
    union = sorted({m for s in milestone["scripts"] for m in s["required_modules"]})
    assert milestone["required_modules"] == union


def test_milestone_07_keeps_module_17_prerequisites():
    assert MILESTONE_SCRIPTS["07"]["required_modules"] == [1, 6, 9, 14, 17]


def test_cnn_highlight_does_not_claim_every_gradient():
    from tito.commands.milestone import MILESTONE_ACHIEVEMENT_HIGHLIGHTS
    lines = " ".join(MILESTONE_ACHIEVEMENT_HIGHLIGHTS["04"])
    assert "Every gradient" not in lines


def test_gpt_has_no_main_module_fallback():
    source = (TINYTORCH_ROOT / "tinytorch" / "models" / "transformer.py").read_text()
    assert "sys.modules" not in source
    assert "getattr(_main" not in source


@pytest.mark.parametrize("name", ["simd_ops", "mps_ops", "triton_gelu"])
def test_extensions_are_not_labelled_autogenerated(name):
    head = (TINYTORCH_ROOT / "tinytorch" / "extensions" / f"{name}.py").read_text().splitlines()[:6]
    text = "\n".join(head)
    assert "AUTOGENERATED" not in text
    assert "Hand-maintained" in text


def _dev_export_all(tmp_path, monkeypatch, nb_export) -> tuple:
    """`tito dev export --all` over 01_good and 02_bad, both converted, with this
    nb_export. 02_bad's package file is left from an earlier export.
    Returns (exit code, package folder, that earlier file)."""
    nbdev_export = pytest.importorskip("nbdev.export")
    from tito.commands.dev.export import DevExportCommand

    for module, target in (("01_good", "core.good"), ("02_bad", "core.bad")):
        (tmp_path / "src" / module).mkdir(parents=True)
        (tmp_path / "src" / module / f"{module}.py").write_text(f"#| default_exp {target}\n", encoding="utf-8")
    package = tmp_path / "tinytorch" / "core"
    package.mkdir(parents=True)
    earlier = package / "bad.py"
    earlier.write_text("BAD = 'from an earlier export'\n", encoding="utf-8")

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(nbdev_export, "nb_export", nb_export)
    command = DevExportCommand(CLIConfig.from_project_root(tmp_path))
    command.console = Console(file=io.StringIO())
    monkeypatch.setattr(command, "_convert_all_modules", lambda: ["01_good", "02_bad"])
    return command._export_all_modules(command.console), package, earlier


def _export_only_good(notebook, lib_path, bad_export) -> None:
    if "02_bad" in str(notebook):
        bad_export()
    else:
        (Path(lib_path) / "core" / "good.py").write_text("GOOD = 1\n", encoding="utf-8")


def _raise() -> None:
    raise RuntimeError("nbdev could not export this notebook")


@pytest.mark.parametrize("bad_export", [_raise, lambda: None], ids=["raises", "writes-nothing"])
def test_dev_export_all_fails_on_any_export_error_and_stamps_only_what_it_exported(
        tmp_path, monkeypatch, bad_export):
    """02_bad's nbdev export fails (raises, or returns having written nothing, as
    nbdev does when no cell is exported): the command fails, and 02_bad's existing
    package file is not passed off as this run's with a DO NOT EDIT header."""
    code, package, earlier = _dev_export_all(
        tmp_path, monkeypatch, lambda notebook, lib_path: _export_only_good(notebook, lib_path, bad_export))
    assert code == 1
    assert earlier.read_text(encoding="utf-8") == "BAD = 'from an earlier export'\n"
    assert "DO NOT EDIT" in (package / "good.py").read_text(encoding="utf-8")
