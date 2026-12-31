"""What a student sees, in the states a student is actually in.

Issue #2229 (2026-12-15): on a fresh install `tito system health` called the
package "corrupted" and exited 1. Every existing suite missed it because they
all run in a tree where the whole package is already exported. These tests
build a fresh student checkout in a temp dir (see ``student_tree.py``), drive it
with the real CLI as a subprocess, and check the exit code *and* what the
student is told, for the mistakes students most often make.

Tests are grouped by scenario (M1-M20, in the section headers) so a failure
names the student situation. When a new student-facing failure is reported,
add the state here first, watch it fail, then fix it.
"""

import json
import os
import re
import shutil
import sys
from datetime import datetime
from unittest.mock import MagicMock, patch

import pytest

from tito.core.config import CLIConfig
from tito.core.progress import read_progress
from tito.core.submission import SubmissionHandler

from .student_tree import StudentTree, assert_clean

pytestmark = pytest.mark.student_states

CORRUPT_WORDING = re.compile(r"corrupt", re.I)


# ── shared states (built once, cloned per test) ─────────────────────────────

@pytest.fixture(scope="module")
def _started(tmp_path_factory):
    tree = StudentTree(tmp_path_factory.mktemp("started"))
    result = tree.tito("module", "start", "01", "--no-jupyter")
    assert result.code == 0, result
    return tree


@pytest.fixture(scope="module")
def _completed(tmp_path_factory, _started):
    tree = _started.clone(tmp_path_factory.mktemp("completed"))
    result = tree.tito("module", "complete", "01")
    assert result.code == 0, result
    return tree


@pytest.fixture
def fresh(tmp_path):
    return StudentTree(tmp_path)


@pytest.fixture
def started(tmp_path, _started):
    return _started.clone(tmp_path)


@pytest.fixture
def completed(tmp_path, _completed):
    return _completed.clone(tmp_path)


def _recorded(tree) -> list:
    if not tree.progress_file.exists():
        return []
    return tree.progress().get("completed_modules", [])


# ── the harness itself ──────────────────────────────────────────────────────

def test_fresh_tree_imports_its_own_code(fresh):
    """The subprocess must import the temp tree, not the developer's checkout."""
    result = fresh.python("import tinytorch, tito; print(tinytorch.__file__); print(tito.__file__)")
    assert result.code == 0, result
    lines = result.out.strip().splitlines()
    assert len(lines) == 2, result
    for line in lines:
        assert line.startswith(str(fresh.root)), result
    assert list((fresh.root / "tinytorch" / "core").glob("*.py")) == [fresh.export("core/__init__.py")]


# ── M1, M2: first commands after setup ──────────────────────────────────────

def test_m1_health_on_fresh_install_is_clean(fresh):
    result = fresh.tito("system", "health")
    assert result.code == 0, result
    assert not CORRUPT_WORDING.search(result.out), result
    assert "Cannot import Tensor" not in result.out, result
    assert "Not built yet" in result.out, result
    assert_clean(result)


def test_m1_health_before_setup_points_at_setup(tmp_path):
    tree = StudentTree(tmp_path, setup_done=False)
    result = tree.tito("system", "health")
    assert result.code == 1, result
    assert "tito setup" in result.out, result
    assert not CORRUPT_WORDING.search(result.out), result
    assert_clean(result)


@pytest.mark.parametrize("args", [
    ("module", "status"),
    ("module", "list"),
    ("milestone", "list"),
    ("milestone", "status"),
    ("system", "info"),
])
def test_m2_overview_commands_on_fresh_install(fresh, args):
    result = fresh.tito(*args)
    assert result.code == 0, result
    assert not CORRUPT_WORDING.search(result.out), result
    assert_clean(result)


def test_m2_module_list_json_is_valid(fresh):
    result = fresh.tito("module", "list", "--json")
    assert result.code == 0, result
    data = json.loads(result.out)
    assert [entry["number"] for entry in data] == [f"{n:02d}" for n in range(1, 21)], result
    assert {entry["status"] for entry in data} == {"not_started"}, result


def test_m8_module_list_json_reports_only_what_was_completed(completed):
    result = completed.tito("module", "list", "--json")
    status = {entry["number"]: entry["status"] for entry in json.loads(result.out)}
    assert status["01"] == "completed" and status["02"] == "not_started", result


def test_m2_status_points_at_module_01(fresh):
    result = fresh.tito("module", "status")
    assert "tito module start 01" in result.out, result


# ── M3-M7: completing a module that isn't ready ─────────────────────────────

def test_m3_complete_before_start_says_start_first(fresh):
    result = fresh.tito("module", "complete", "01")
    assert result.code != 0, result
    assert "tito module start 01" in result.out, result
    assert "Restore the module's header" not in result.out, result
    assert _recorded(fresh) == []
    assert_clean(result)


def test_m4_complete_with_unfinished_stubs_is_refused(tmp_path):
    tree = StudentTree(tmp_path)
    assert tree.tito("module", "start", "01", "--no-jupyter", "--exercise").code == 0
    result = tree.tito("module", "complete", "01")
    assert result.code != 0, result
    assert not tree.export().exists(), "stub code was exported"
    assert _recorded(tree) == []
    assert_clean(result, allow_traceback=True)


def test_m5_complete_with_wrong_answer_names_the_failing_test(started):
    started.edit_notebook("        return a + b\n        ### END SOLUTION",
                          "        return a - b\n        ### END SOLUTION")
    result = started.tito("module", "complete", "01")
    assert result.code != 0, result
    # The failing test is named, with the student's line, not a notebook-JSON line.
    assert "❌ test_unit_arithmetic_operations" in result.out, result
    assert "np.array([5, 7, 9]" in result.out, result
    assert not started.export().exists()
    assert _recorded(started) == []
    assert_clean(result, allow_traceback=True)


def test_m5_error_text_with_brackets_is_shown_verbatim(started):
    """Rich reads `[index]` as a markup tag; the student's own message must survive."""
    started.edit_notebook("        return a + b\n        ### END SOLUTION",
                          "        raise ValueError('bad value at x[index]')\n        ### END SOLUTION")
    result = started.tito("module", "complete", "01")
    assert result.code != 0, result
    assert "bad value at x[index]" in result.out, result
    assert_clean(result, allow_traceback=True)


def test_m6_complete_with_syntax_error_is_refused_before_export(started):
    started.edit_notebook("        return a + b\n        ### END SOLUTION",
                          "        return a + (b\n        ### END SOLUTION")
    result = started.tito("module", "complete", "01")
    assert result.code != 0, result
    assert "syntax error" in result.out, result
    assert "return a + (b" in result.out, result
    assert "Restore" not in result.out, result
    assert not started.export().exists()
    assert _recorded(started) == []
    assert_clean(result, allow_traceback=True)


def test_m6_syntax_error_in_course_source_is_not_blamed_on_the_student(started):
    with open(started.source(), "a", encoding="utf-8") as f:
        f.write("\ndef broken(:\n")
    result = started.tito("module", "complete", "01")
    assert result.code != 0, result
    assert "course source" in result.out, result
    assert "Your notebook" not in result.out, result
    assert_clean(result, allow_traceback=True)


def test_m6_notebook_magics_do_not_break_completion(started):
    """Students add %timeit / !pip cells; tito runs them as Jupyter would, and runs no shell lines."""
    shell_marker = started.base / "shell-ran.txt"
    started.add_code_cell(f"%timeit Tensor([1, 2]) + Tensor([3, 4])\n!touch {shell_marker}")
    marker = started.base / "writefile-ran.txt"
    # A %%writefile body is text to write, not code to run, even when it is valid Python.
    started.add_code_cell(f"%%writefile {started.base / 'out.py'}\nopen(r'{marker}', 'w').write('ran')")
    started.add_code_cell('note = """\n!not a shell line, just text\n"""\nassert note.startswith("\\n!")')
    started.add_code_cell("mixed = 41\n%timeit pass\nmixed += 1")  # Python and a magic in one cell
    started.add_code_cell("assert mixed == 42")
    started.add_code_cell("%%timeit -n 1 -r 1 setup = 5\nassert setup == 5")  # setup line runs first
    result = started.tito("module", "complete", "01")
    assert result.code == 0, result
    assert "01" in _recorded(started)
    assert not marker.exists(), "an IPython cell magic's body was executed"
    assert not shell_marker.exists(), "a !shell line was executed"
    assert_clean(result)


RAN = "the Python in this cell ran"


# Each magic case end to end once; the rest run against the runner directly in
# test_cli_hardening.py (test_notebook_runner_runs_magic_code_as_jupyter_does).
@pytest.mark.parametrize("cell, error", [
    (f"%time assert False, '{RAN}'", "AssertionError"),                 # a line magic
    (f"%%timeit -n 1 -r 1 x = 1\nassert x == 2, '{RAN}'", "AssertionError"),
    (f"%%capture\nif True print('{RAN}')", "SyntaxError"),
])
def test_m6_a_failure_inside_a_magic_fails_completion(started, cell, error):
    started.add_code_cell(cell)
    result = started.tito("module", "complete", "01")
    assert result.code != 0, result
    assert f"{error}: " in result.out and RAN in result.out, result
    assert "default_exp" not in result.out, "the failure quoted the wrong line"
    assert_clean(result, allow_traceback=True)


# The other %timeit forms run against the runner directly (test_cli_hardening.py).
@pytest.mark.parametrize("args", [("module", "complete", "01"), ("module", "complete", "--all")])
def test_m6_timeit_does_not_change_the_notebooks_variables(started, args):
    """IPython times code inside a function: its assignments never reach the notebook."""
    started.add_code_cell("prediction = -1")
    started.add_code_cell("%%timeit -n1 -r1 prediction = 42\nassert prediction == 42")
    started.add_code_cell("assert prediction == 42, 'BAD PREDICTION'")
    result = started.tito(*args)
    assert result.code != 0, result
    assert "BAD PREDICTION" in result.out, result
    assert "01" not in _recorded(started)
    assert_clean(result, allow_traceback=True)


@pytest.mark.parametrize("args", [("module", "complete", "01"), ("module", "complete", "--all")])
def test_m6_a_notebook_that_calls_sys_exit_is_not_complete(started, args):
    """sys.exit(0) ends the run 'successfully'; it must not certify the module."""
    started.add_code_cell('print("loading...", end="")\nimport sys\nsys.exit(0)')
    result = started.tito(*args)
    assert result.code != 0, result
    assert "sys.exit(0)" in result.out, result
    assert "01" not in _recorded(started)
    assert_clean(result, allow_traceback=True)


@pytest.mark.parametrize("args", [("module", "complete", "01"), ("module", "complete", "--all")])
def test_m6_a_notebook_that_kills_its_process_is_not_complete(started, args):
    """os._exit(0) skips every check; with no verdict from the runner, nothing is certified."""
    started.add_code_cell("import os\nos._exit(0)")
    result = started.tito(*args)
    assert result.code != 0, result
    assert "stopped before its tests were checked" in result.out, result
    assert "01" not in _recorded(started)
    assert_clean(result, allow_traceback=True)


def test_m6_tinytorch_error_messages_printed_by_the_notebook_do_not_fail_it(started):
    """Tensor's own errors start with ❌; printing one from a handled exception is not a failure."""
    started.add_code_cell("try:\n    Tensor([1, 2]).reshape(3)\nexcept ValueError as exc:\n    print(exc)")
    started.add_code_cell("print('❌ test_unit_fake: printed by the student')")
    result = started.tito("module", "complete", "01")
    assert result.code == 0, result
    assert "01" in _recorded(started)
    assert_clean(result)


def test_m6_a_failure_inside_a_magic_quotes_its_own_line(started):
    started.add_code_cell("%%capture\ndef fails():\n    assert False, 'the failing line'")
    started.add_code_cell("%%capture\nunrelated = 72\nfails()")
    result = started.tito("module", "complete", "01")
    assert result.code != 0, result
    assert "at `assert False, 'the failing line'`" in result.out, result
    assert "unrelated = 72" not in result.out, result
    assert_clean(result, allow_traceback=True)


def test_m6_non_ascii_student_code_survives_a_non_utf8_terminal(started):
    """A strict cp1252 terminal: neither tito's emoji nor the student's é may crash anything."""
    started.add_code_cell('assert "é" == chr(233)')
    result = started.tito("module", "complete", "01", extra_env={"PYTHONIOENCODING": "cp1252"})
    assert result.code == 0, result
    assert "01" in _recorded(started)


def test_m7_complete_with_locked_test_removed_is_refused(started):
    started.edit_notebook("def test_unit_tensor_creation():", "def my_renamed_test():")
    result = started.tito("module", "complete", "01")
    assert result.code != 0, result
    assert "test_unit_tensor_creation" in result.out, result
    assert _recorded(started) == []
    assert_clean(result, allow_traceback=True)


# ── M8: the happy path, and what every overview says after it ───────────────

def test_m8_completed_module_is_exported_and_recorded(completed):
    assert completed.export().exists()
    assert "01" in _recorded(completed)


def test_m8_completion_date_is_recorded_and_uploaded(completed):
    """Community sync says it uploads when each module was completed, so the record must hold it."""
    dates = completed.progress()["completion_dates"]
    assert list(dates) == ["01"], dates
    datetime.fromisoformat(dates["01"])
    config = CLIConfig.from_project_root(completed.root)
    with patch("tito.core.auth.get_user_email", return_value="student@example.com"):
        payload = SubmissionHandler(config, MagicMock()).assemble_payload()
    assert payload["module_progress"]["completion_dates"] == dates


@pytest.mark.parametrize("bad", [{"notes": "private"}, ["x"], 42, None, "yesterday", "2026-01-01", "2026-01-01X12:00:00"])
def test_only_real_times_are_kept_as_completion_dates(tmp_path, bad):
    """Sync uploads these values, so a damaged record must not send anything else."""
    record = {"completed_modules": ["01", "02"], "completion_dates": {"01": bad, "02": "2026-12-30T10:00:00"}}
    (tmp_path / ".tito").mkdir()
    (tmp_path / ".tito" / "progress.json").write_text(json.dumps(record), encoding="utf-8")
    cleaned = read_progress(tmp_path)[0]
    assert cleaned["completed_modules"] == ["01", "02"]
    assert cleaned["completion_dates"] == {"02": "2026-12-30T10:00:00"}


def test_sync_sends_only_real_milestones_and_times(tmp_path):
    """The upload is built from files on disk, which can be damaged or edited."""
    tito = tmp_path / ".tito"
    tito.mkdir()
    (tito / "progress.json").write_text(json.dumps(
        {"completed_modules": ["01"], "last_updated": {"notes": "private"}, "streak": "private"}), encoding="utf-8")
    (tito / "milestones.json").write_text(json.dumps({
        "schema_version": 2, "total_unlocked": "private",
        "unlocked_milestones": ["01", "02", "private", {"notes": "private"}], "completed_milestones": ["01"],
        "unlock_dates": {"01": "2026-12-30T10:00:00", "02": {"notes": "private"}},
        "completion_dates": {"01": "private"}}), encoding="utf-8")
    with patch("tito.core.auth.get_user_email", return_value=None):
        payload = SubmissionHandler(CLIConfig.from_project_root(tmp_path), MagicMock()).assemble_payload()
    assert "private" not in json.dumps(payload)
    sent = payload["milestone_progress"]
    assert sent["unlocked_count"] == 2
    assert [(m["id"], m["unlocked_at"], m["completed_at"]) for m in sent["unlocked_milestones"]] == [
        ("01", "2026-12-30T10:00:00", None), ("02", None, None)]


def test_a_damaged_old_milestone_record_does_not_stop_the_upload():
    from tito.core.milestone_tracker import normalize
    assert normalize({"completed_milestones": [{}, "01"]})["completed_milestones"] == ["01"]


def test_true_is_not_a_count_of_synced_modules(tmp_path):
    handler = SubmissionHandler(CLIConfig.from_project_root(tmp_path), MagicMock())
    assert not handler._interpret_2xx(True, 1).ok
    assert handler._interpret_2xx(1, 1).ok


def test_error_text_with_brackets_is_shown_whole(capsys):
    """Rich reads [draft] as formatting and crashes on [/b], so error text must be escaped."""
    from rich.console import Console
    from tito.commands.base import BaseCommand

    class Broken(BaseCommand):
        name = description = "broken"

        def __init__(self):
            self.console = Console(width=200)

        def add_arguments(self, parser):
            pass

        def run(self, args):
            raise RuntimeError("no such file: hw[draft]/a[/b].ipynb")

    assert Broken().execute(MagicMock()) == 1
    assert "hw[draft]/a[/b].ipynb" in capsys.readouterr().out


def test_m8_health_after_completing_01_is_green(completed):
    result = completed.tito("system", "health")
    assert result.code == 0, result
    assert "Not built yet" not in result.out, result
    assert_clean(result)


def test_m8_status_after_completing_01_points_at_02(completed):
    result = completed.tito("module", "status")
    assert result.code == 0, result
    assert "tito module start 02" in result.out, result
    assert_clean(result)


# ── M9, M10: doing things out of order ──────────────────────────────────────

def test_m9_milestone_01_after_only_module_01_names_what_is_missing(completed):
    result = completed.tito("milestone", "run", "01", "--non-interactive")
    assert result.code != 0, result
    assert "02" in result.out and "03" in result.out, result
    assert_clean(result)


def test_m10_complete_out_of_order_names_the_module_to_do_first(fresh):
    result = fresh.tito("module", "complete", "03")
    assert result.code != 0, result
    assert "complete module 01 first" in result.out, result
    assert _recorded(fresh) == []
    assert_clean(result)


def test_m10_a_gap_in_earlier_modules_locks_later_ones(completed):
    """Module 01 reset after 02 was done: 03 stays locked in every command."""
    completed.progress_file.write_text('{"completed_modules": ["01", "02"]}', encoding="utf-8")
    assert completed.tito("module", "start", "03", "--no-jupyter").code == 0
    shutil.rmtree(completed.notebook().parent)  # Module 01 is gone...
    completed.progress_file.write_text(  # ...and no longer recorded
        '{"completed_modules": ["02"], "started_modules": ["03"]}', encoding="utf-8")
    for args in (("module", "complete", "03"), ("module", "complete", "--all"),
                 ("module", "start", "04", "--no-jupyter")):
        result = completed.tito(*args)
        assert result.code != 0, result
        if args[1] == "complete":  # names the first missing module
            assert "module 01 first" in result.out.lower(), result
        else:  # start's lock panel lists every missing module
            assert "Missing Prerequisites" in result.out and "01_tensor" in result.out, result
        assert_clean(result)
    assert _recorded(completed) == ["02"]
    status = completed.tito("module", "status")
    for mid in ("03", "04"):  # started or not, a module after the gap is locked
        row = next(line for line in status.out.splitlines() if line.split()[:1] == [mid])
        assert "Locked" in row and "Complete module 01 first" in row, row
    assert "Next: tito module start 01" in status.out, status
    # Recovery advice must start at the gap, not at the first lost export.
    for args in (("system", "health"), ("package", "reset", "--force", "package")):
        result = completed.tito(*args)
        steps = re.findall(r"tito module (?:start|complete) (\d\d)", result.out)
        assert steps and steps[0] == "01", result
        assert_clean(result)


# ── M11: typos in the module number ─────────────────────────────────────────

def test_m11_single_digit_module_number_works(fresh):
    result = fresh.tito("module", "start", "1", "--no-jupyter")
    assert result.code == 0, result
    assert fresh.notebook().exists()


@pytest.mark.parametrize("bad", ["21", "00", "tensor", "1x"])
def test_m11_invalid_module_number_is_a_clean_error(fresh, bad):
    result = fresh.tito("module", "start", bad, "--no-jupyter")
    assert result.code != 0, result
    assert not (fresh.root / "modules").exists() or not any((fresh.root / "modules").iterdir())
    assert_clean(result)


# ── M12: running tito from a subfolder ──────────────────────────────────────

def test_m12_commands_from_a_module_folder_use_the_project(completed):
    sub = completed.root / "modules" / "01_tensor"
    result = completed.tito("module", "status", cwd=sub)
    assert result.code == 0, result
    assert "tito module start 02" in result.out, result
    assert not (sub / ".tito").exists(), "a second progress folder was created in the subfolder"
    assert_clean(result)


def test_m12_complete_from_the_module_folder_exports_into_the_project(started):
    """A Jupyter terminal opens in modules/01_tensor/; completing from there must still work."""
    sub = started.root / "modules" / "01_tensor"
    result = started.tito("module", "complete", "01", cwd=sub)
    assert result.code == 0, result
    assert started.export().exists(), "export did not land in the project's tinytorch/core/"
    assert "01" in _recorded(started)
    assert not (sub / ".tito").exists() and not (sub / "tinytorch").exists(), \
        "files were written relative to the subfolder"
    assert_clean(result)


# ── M13-M16: exports and progress that disagree ─────────────────────────────

def test_m13_recorded_complete_but_export_missing_says_rebuild(completed):
    completed.export().unlink()
    result = completed.tito("system", "health")
    assert result.code == 1, result
    assert "tito module complete 01" in result.out, result
    assert not CORRUPT_WORDING.search(result.out), result
    assert_clean(result)


def test_m13_started_module_with_its_notebook_deleted_recovers(completed):
    """The folder is kept, the .ipynb is gone: the advice must lead somewhere that works."""
    assert completed.tito("module", "start", "02", "--no-jupyter").code == 0
    notebook = completed.root / "modules" / "02_activations" / "activations.ipynb"
    notebook.unlink()
    status = completed.tito("module", "status")
    assert "Next: tito module start 02, then tito module complete 02" in status.out, status
    for args in (("module", "start", "02", "--no-jupyter"), ("module", "complete", "02")):
        step = completed.tito(*args)
        assert step.code == 0, step
        assert_clean(step)
    assert notebook.exists() and _recorded(completed) == ["01", "02"]


def test_m14_reset_keep_progress_then_following_healths_advice_recovers(completed):
    reset = completed.tito("system", "reset", "--force", "--keep-progress")
    assert reset.code == 0, reset
    assert "01" in _recorded(completed), "--keep-progress lost the record"
    assert "tito module start 01" in reset.out and "complete --all" not in reset.out, reset
    assert_clean(reset)

    health = completed.tito("system", "health")
    assert health.code == 1, health
    assert not CORRUPT_WORDING.search(health.out), health
    assert_clean(health)
    # The reset removed the notebook too, so the advice must start it again.
    assert "tito module start 01, then tito module complete 01" in health.out, health
    for args in (("module", "start", "01", "--no-jupyter"), ("module", "complete", "01")):
        step = completed.tito(*args)
        assert step.code == 0, step
    after = completed.tito("system", "health")
    assert after.code == 0, after


def test_m14_package_reset_then_following_its_advice_recovers_every_module(started):
    """Two modules done, package reset, run exactly what it says: everything imports again."""
    hints = []
    for args in (("module", "complete", "01"), ("module", "start", "02", "--no-jupyter"),
                 ("module", "complete", "02")):
        step = started.tito(*args)
        assert step.code == 0, step
        hints += re.findall(r">>> ([^│\n]+)", step.out)  # up to the panel's border
    assert len(hints) == 2, hints
    for hint in hints:  # the completion panel's import line must really import
        assert started.python(hint.strip()).code == 0, hint

    reset = started.tito("package", "reset", "--force", "package")
    assert reset.code == 0, reset
    advice = re.findall(r"tito module complete (\d\d)", reset.out)
    assert advice == ["01", "02"], reset
    health = started.tito("system", "health")
    assert health.code == 1 and "tinytorch/core/activations.py" in health.out, health
    assert "Next: rebuild your modules" in health.out, "health's footer contradicts its advice"

    for mid in advice:
        step = started.tito("module", "complete", mid)
        assert step.code == 0, step
        if mid == "01":  # tensor.py is back, but activations.py is still missing
            health = started.tito("system", "health")
            assert health.code == 1 and "tinytorch/core/activations.py" in health.out, health
    health = started.tito("system", "health")
    assert health.code == 0, health
    assert started.python(hints[1].strip()).code == 0
    assert_clean(health)


@pytest.mark.parametrize("content", [
    "{not json", "[]", '{"completed_modules": 1}', '{"started_modules": "02"}',
])
def test_m15_health_reports_a_corrupted_progress_file(completed, content):
    completed.progress_file.write_text(content, encoding="utf-8")
    result = completed.tito("system", "health")
    assert result.code == 1, result
    assert "progress.json" in result.out, result
    assert_clean(result)


def test_m15_corrupted_progress_is_kept_and_a_new_record_started(completed):
    """Whatever a command does with an unreadable record, the original survives."""
    completed.progress_file.write_text("{not json", encoding="utf-8")
    # start 02 refuses (01 now looks incomplete); complete --skip-tests saves a record.
    for args in (("module", "start", "02", "--no-jupyter"),
                 ("module", "complete", "01", "--skip-tests")):
        completed.tito(*args)
        kept = [p for p in completed.progress_file.parent.iterdir()
                if p.name.startswith("progress.json") and p.read_text(encoding="utf-8") == "{not json"]
        assert kept, f"`tito {' '.join(args)}` overwrote the unreadable record with no copy"
    assert "01" in _recorded(completed), "completing 01 again did not start a new record"


@pytest.mark.parametrize("record", [
    {"completed_modules": ["01", "99", "\u00b2"]},                     # unknown ids
    {"completed_modules": ["1"]},                                        # short form
    {"completed_modules": ["01_tensor", "01"], "last_worked": "01_tensor"},  # folder form, duplicate
    {"completed_modules": ["01"], "last_worked": 42, "last_completed": "nope"},
    {"completed_modules": ["01", None, {}], "started_modules": [2]},  # junk entries are dropped
    {"completed_modules": ["01"], "completion_dates": ["01"]},           # dates in the wrong shape
    {"completed_modules": ["01", "9" * 5000]},                           # a huge number
])
def test_m15_every_command_reads_a_messy_record_the_same_way(completed, record):
    """health, status, start and complete must agree on what is done, and none may crash."""
    completed.progress_file.write_text(json.dumps(record), encoding="utf-8")
    for args in (("system", "health"), ("module", "status"), ("module", "start", "02", "--no-jupyter")):
        result = completed.tito(*args)
        assert result.code == 0, result
        assert_clean(result)
    status = completed.tito("module", "status")
    assert "1/20" in status.out.replace(" ", ""), status
    assert _recorded(completed) == ["01"], "the saved record should be normalized"


def test_m15_module_reset_removes_the_module_however_it_was_recorded(completed):
    completed.progress_file.write_text('{"completed_modules": ["1", "01_tensor"]}', encoding="utf-8")
    result = completed.tito("module", "reset", "01", "--force")
    assert result.code == 0, result
    assert _recorded(completed) == []
    assert_clean(result)


def test_m15_complete_with_no_module_and_a_bad_last_worked_is_a_clean_error(fresh):
    fresh.progress_file.parent.mkdir(exist_ok=True)
    fresh.progress_file.write_text('{"completed_modules": [], "last_worked": 42}', encoding="utf-8")
    result = fresh.tito("module", "complete")
    assert result.code != 0, result
    assert "tito module start 01" in result.out, result
    assert_clean(result)


@pytest.mark.skipif(sys.platform == "win32" or (hasattr(os, "geteuid") and os.geteuid() == 0),
                    reason="needs POSIX directory permissions that apply to this user")
@pytest.mark.parametrize("args", [("module", "complete", "01"), ("module", "start", "02", "--no-jupyter"),
                                  ("module", "reset", "01", "--force"),
                                  ("package", "reset", "--force", "progress")])
def test_m15_progress_that_cannot_be_saved_is_not_reported_as_success(completed, args):
    before = completed.progress_file.read_bytes()
    tito_dir = completed.progress_file.parent
    tito_dir.chmod(0o555)  # e.g. a read-only folder or a full disk
    try:
        result = completed.tito(*args)
    finally:
        tito_dir.chmod(0o755)
    assert result.code != 0, result
    assert "Could not save .tito/progress.json" in result.out, result
    assert "successfully" not in result.out, result
    assert completed.progress_file.read_bytes() == before
    assert_clean(result)


def test_m15_module_reset_keeps_a_backup_of_the_students_notebook(completed):
    completed.add_code_cell("# my own notes, written by the student")
    before = completed.notebook().read_bytes()
    result = completed.tito("module", "reset", "01", "--force")
    assert result.code == 0, result
    backups = list(completed.notebook().parent.glob("tensor.ipynb.backup-*"))
    assert len(backups) == 1 and backups[0].read_bytes() == before, backups
    assert "my own notes" not in completed.notebook().read_text(encoding="utf-8")
    assert_clean(result)


@pytest.mark.skipif(os.name == "nt" or os.geteuid() == 0, reason="needs POSIX permissions, non-root")
def test_m15_reset_all_changes_nothing_when_a_backup_fails(started):
    # A later module's backup fails, so 01 must not have been reset already.
    started.add_code_cell("# my own notes, written by the student")
    before = started.notebook().read_bytes()
    folder = started.root / "modules" / "02_activations"
    folder.mkdir(parents=True)
    (folder / "activations.ipynb").write_text("{}", encoding="utf-8")
    folder.chmod(0o555)  # the backup can't be written next to the notebook
    try:
        result = started.tito("module", "reset", "--all", "--force")
    finally:
        folder.chmod(0o755)
    assert result.code != 0 and "nothing was reset" in result.out, result
    assert started.notebook().read_bytes() == before, "01 was reset before 02's backup failed"
    assert "01" in started.progress()["started_modules"], "progress was cleared"
    assert_clean(result)


def test_m15_reset_all_resets_every_notebook_and_clears_progress(completed):
    """The whole command (about a minute: it rebuilds all 20 notebooks)."""
    completed.add_code_cell("# my own notes, written by the student")
    milestones = completed.root / ".tito" / "milestones.json"
    milestones.write_text(json.dumps({"version": "1.0", "completed_milestones": ["01"],
                                      "completion_dates": {"01": "2026-01-01"}}), encoding="utf-8")
    result = completed.tito("module", "reset", "--all", "--force")
    assert result.code == 0, result
    assert json.loads(milestones.read_text(encoding="utf-8"))["completed_milestones"] == []
    record = completed.progress()
    assert record["completed_modules"] == [] and record["started_modules"] == [], record
    assert "my own notes" not in completed.notebook().read_text(encoding="utf-8")
    assert list(completed.notebook().parent.glob("tensor.ipynb.backup-*")), "no backup was kept"
    assert len(list((completed.root / "modules").glob("*/*.ipynb"))) == 20
    assert_clean(result)


def test_m15_after_resetting_a_module_every_command_agrees_on_the_next_step(completed):
    """A reset module is not 'last worked': status, health and resume must not send the student back to it."""
    assert completed.tito("module", "start", "02", "--no-jupyter").code == 0
    assert completed.tito("module", "reset", "02", "--force").code == 0
    assert completed.progress()["last_worked"] is None and completed.progress()["last_completed"] == "01"
    for args in (("module", "status"), ("system", "health")):
        result = completed.tito(*args)
        assert "Next: tito module start 02" in result.out, result
        assert "complete 02" not in result.out, result
    for args in (("module", "resume"), ("module", "complete")):  # no module worked on: they say so
        result = completed.tito(*args)
        assert "not started yet" not in result.out and "Next: tito module start 02" in result.out, result
        assert_clean(result)


def test_m15_resetting_a_completed_module_clears_last_completed(completed):
    assert completed.tito("module", "reset", "01", "--force").code == 0
    assert completed.progress()["last_completed"] is None
    assert completed.progress()["completion_dates"] == {}


def test_m15_reset_all_without_a_module_source_keeps_progress(started):
    (started.root / "src" / "05_dataloader").rename(started.root / "src-05-moved")
    result = started.tito("module", "reset", "--all", "--force")
    assert result.code != 0 and "nothing was reset" in result.out, result
    assert "01" in started.progress()["started_modules"], "progress was cleared"


def test_m15_resetting_all_progress_empties_the_record(completed):
    result = completed.tito("package", "reset", "--force", "progress")
    assert result.code == 0, result
    assert _recorded(completed) == []
    assert_clean(result)


def test_m16_a_missing_module_source_neither_erases_nor_skips_that_module(completed):
    assert completed.tito("module", "start", "02", "--no-jupyter").code == 0
    completed.add_code_cell("assert False, 'unfinished'", module="02_activations")
    (completed.root / "src" / "02_activations").rename(completed.root / "src-02-moved")
    # Commands that build from src/ name the missing folder instead of skipping 02,
    # and the fix restores only that folder (git checkout -- src would drop other edits).
    for args in (("module", "start", "03", "--no-jupyter"), ("module", "complete", "--all"),
                 ("module", "resume", "02"), ("module", "test", "02")):
        result = completed.tito(*args)
        assert result.code != 0 and "git checkout -- src/02_activations" in result.out, result
        assert_clean(result)
    status = completed.tito("module", "status")  # all 20 rows, the missing one marked, restore first
    assert status.code == 0 and "1/20" in status.out.replace(" ", ""), status
    assert "No source" in status.out and "Next: restore the missing source" in status.out, status
    assert_clean(status)
    reset = completed.tito("module", "reset", "02", "--force")
    assert reset.code != 0 and "src/02_activations" in reset.out and "Invalid module" not in reset.out, reset
    record = completed.progress()
    record["completed_modules"] = ["01", "02"]
    completed.progress_file.write_text(json.dumps(record), encoding="utf-8")
    health = completed.tito("system", "health")  # names the missing folder instead of crashing on it
    assert health.code == 1 and "src/02_activations" in health.out, health
    assert "Next: restore the missing module sources" in health.out, health
    assert_clean(health)
    assert completed.tito("module", "reset", "01", "--force").code == 0
    assert completed.progress()["completed_modules"] == ["02"], "02's completion was dropped"


def test_m16_a_copied_source_folder_does_not_stand_in_for_the_module(completed):
    """src/02_activations_backup next to the real folder: 02 is still the real one, and unfinished."""
    assert completed.tito("module", "start", "02", "--no-jupyter").code == 0
    completed.add_code_cell("assert False, 'unfinished'", module="02_activations")
    shutil.copytree(completed.root / "src" / "02_activations", completed.root / "src" / "02_activations_backup")
    result = completed.tito("module", "complete", "--all")
    assert result.code != 0 and "unfinished" in result.out, result
    assert "02" not in _recorded(completed)


def test_m16_completing_an_earlier_module_again_points_to_the_first_open_one(completed):
    record = completed.progress()
    record["completed_modules"] = ["01", "02"]
    completed.progress_file.write_text(json.dumps(record), encoding="utf-8")
    assert completed.tito("module", "reset", "01", "--force").code == 0
    assert completed.tito("module", "start", "01", "--no-jupyter").code == 0
    result = completed.tito("module", "complete", "01")
    assert result.code == 0, result
    assert "Next: tito module start 03" in result.out and "Build Layers" in result.out, result


@pytest.mark.parametrize("content, shown", [
    ("raise ImportError('half-written export')\n", "half-written export"),
    ("raise RuntimeError('boom at import')\n", "boom at import"),
    ("def broken(:\n", "SyntaxError"),
    ("raise SystemExit(0)\n", "SystemExit"),
])
def test_m16_present_but_broken_export_is_reported_before_completion(fresh, content, shown):
    fresh.export().write_text(content, encoding="utf-8")
    result = fresh.tito("system", "health")
    assert result.code == 1, result
    assert re.search(r"Tensor import\s*│\s*❌ Failed", result.out), result
    assert "present but does not import" in result.out, result
    assert shown in result.out, result
    assert_clean(result)


# ── M17, M18: flags and resets that could lose or fake work ─────────────────

def test_m17_skip_tests_and_export_does_not_fake_completion(started):
    result = started.tito("module", "complete", "01", "--skip-tests", "--skip-export")
    assert result.code != 0, result
    assert "--skip-export" in result.out and "tito module complete 01" in result.out, result
    assert _recorded(started) == []
    assert_clean(result)


def test_m17_skip_export_without_an_export_stops_before_running_anything(started):
    marker = started.base / "notebook-ran.txt"
    started.add_code_cell(f"open(r'{marker}', 'w').write('ran')")
    result = started.tito("module", "complete", "01", "--skip-export")
    assert result.code != 0, result
    assert "Not recording Module 01" in result.out, result
    assert not marker.exists(), "student code ran before the --skip-export check"
    assert_clean(result)


def test_m17_complete_all_with_both_skips_does_not_fake_completion(started):
    result = started.tito("module", "complete", "--all", "--skip-tests", "--skip-export")
    assert result.code != 0, result
    assert _recorded(started) == []
    assert_clean(result)


UNUSABLE_EXPORTS = {
    "empty": "", "comments": "# nothing here\n", "syntax": "def (:\n",
    "return outside a function": "return 1\n", "no definitions": "__all__ = []\n",
    "docstring only": '"""Nothing yet."""\n',
}


@pytest.mark.parametrize("broken", [*UNUSABLE_EXPORTS, "directory"])
def test_m17_skip_export_with_an_unusable_export_is_refused(started, broken):
    export = started.export()
    if broken == "directory":
        export.mkdir()
    else:
        export.write_text(UNUSABLE_EXPORTS[broken], encoding="utf-8")
    result = started.tito("module", "complete", "01", "--skip-tests", "--skip-export")
    assert result.code != 0, result
    assert "Not recording Module 01" in result.out, result
    assert _recorded(started) == []
    assert_clean(result)


def test_m17_complete_all_keeps_the_module_order(completed):
    """--all must not record Module 02 while Module 01 is not complete."""
    assert completed.tito("module", "start", "02", "--no-jupyter").code == 0
    shutil.rmtree(completed.notebook().parent)  # Module 01's notebook is gone...
    completed.progress_file.write_text('{"completed_modules": []}', encoding="utf-8")  # ...and unrecorded
    result = completed.tito("module", "complete", "--all")
    assert result.code != 0, result
    assert "complete Module 01 first" in result.out, result
    assert _recorded(completed) == []
    assert_clean(result)


def test_m17_complete_all_with_nothing_to_complete_says_so(fresh):
    result = fresh.tito("module", "complete", "--all")
    assert result.code != 0, result
    assert "tito module start 01" in result.out, result
    assert_clean(result)


def test_m17_complete_all_names_the_failing_test(started):
    started.edit_notebook("        return a + b\n        ### END SOLUTION",
                          "        return a - b\n        ### END SOLUTION")
    result = started.tito("module", "complete", "--all")
    assert result.code != 0, result
    assert "test_unit_arithmetic_operations" in result.out, result
    assert_clean(result, allow_traceback=True)


def test_m18_package_reset_keeps_hand_written_files(completed):
    result = completed.tito("package", "reset", "--force", "package")
    assert result.code == 0, result
    assert not completed.export().exists(), "the generated export should be removed"
    assert (completed.root / "tinytorch" / "models" / "transformer.py").exists(), \
        "package reset deleted the hand-maintained reference model"
    assert_clean(result)


def test_m18_package_reset_ignores_an_edited_export_target(completed):
    """Even if a default_exp line points at a hand-written file, reset leaves it alone."""
    src = completed.source()
    src.write_text(src.read_text(encoding="utf-8").replace(
        "#| default_exp core.tensor", "#| default_exp models.transformer"), encoding="utf-8")
    result = completed.tito("package", "reset", "--force", "package")
    assert result.code == 0, result
    assert (completed.root / "tinytorch" / "models" / "transformer.py").exists(), \
        "package reset deleted the hand-maintained reference model"
    assert not completed.export().exists(), "the generated export should still be removed"
    assert_clean(result)


def test_m18_system_reset_removes_every_generated_file(completed):
    from tito.commands.export_utils import SOURCE_MAPPINGS, export_file_path

    for parts in SOURCE_MAPPINGS:  # as if every module had been completed
        path = export_file_path(".".join(parts), completed.root / "tinytorch")
        if not path.exists():
            path.write_text("def placeholder():\n    pass\n", encoding="utf-8")
    result = completed.tito("system", "reset", "--force")
    assert result.code == 0, result
    left = [parts for parts in SOURCE_MAPPINGS
            if export_file_path(".".join(parts), completed.root / "tinytorch").exists()]
    assert left == [], f"system reset left generated files: {left}"
    assert (completed.root / "tinytorch" / "models" / "transformer.py").exists()
    assert_clean(result)


@pytest.mark.skipif(sys.platform == "win32" or (hasattr(os, "geteuid") and os.geteuid() == 0),
                    reason="needs POSIX directory permissions that apply to this user")
def test_m18_package_reset_that_cannot_delete_says_so(completed):
    core = completed.export().parent
    core.chmod(0o555)
    try:
        result = completed.tito("package", "reset", "--force", "package")
    finally:
        core.chmod(0o755)
    assert result.code != 0, result
    assert "could not be removed" in result.out, result
    assert completed.export().exists()
    assert_clean(result)


def test_m18_start_exercise_keeps_a_backup_of_the_students_notebook(started):
    """--exercise rebuilds the notebook from src/; the student's version must survive it."""
    started.add_code_cell("# my own notes, written by the student")
    before = started.notebook().read_bytes()
    result = started.tito("module", "start", "01", "--exercise", "--no-jupyter")
    assert result.code == 0, result
    backups = list(started.notebook().parent.glob("tensor.ipynb.backup-*"))
    assert len(backups) == 1 and backups[0].read_bytes() == before, backups
    assert backups[0].name in result.out, "the student was not told where their notebook went"
    assert "my own notes" not in started.notebook().read_text(encoding="utf-8")
    assert_clean(result)


def test_m18_dev_export_keeps_a_backup_of_an_edited_notebook(started):
    """`tito dev export` (also run by `tito dev test`) rebuilds notebooks from src/."""
    started.add_code_cell("my_own_helper = 1  # written by the student")
    before = started.notebook().read_bytes()
    result = started.tito("dev", "export", "01")
    assert result.code == 0, result
    backups = list(started.notebook().parent.glob("tensor.ipynb.backup-*"))
    assert len(backups) == 1 and backups[0].read_bytes() == before, backups
    assert backups[0].name in result.out, "the student was not told where their notebook went"
    assert_clean(result)


@pytest.mark.skipif(os.name == "nt" or os.geteuid() == 0, reason="needs POSIX permissions, non-root")
def test_m18_dev_export_all_fails_when_a_notebook_cannot_be_backed_up(started):
    """A module left unconverted is reported, its notebook untouched, and the command fails."""
    started.add_code_cell("# my own notes, written by the student")
    before = started.notebook().read_bytes()
    folder = started.notebook().parent
    folder.chmod(0o555)  # the backup can't be written next to the notebook
    try:
        result = started.tito("dev", "export", "--all")
    finally:
        folder.chmod(0o755)
    assert result.code != 0, result
    assert "01_tensor" in result.out and "not rebuilt" in result.out, result
    assert started.notebook().read_bytes() == before
    assert not started.export().exists(), "the unconverted notebook was exported anyway"
    assert_clean(result)


def test_m18_dev_export_of_an_unedited_notebook_leaves_no_backup(started):
    result = started.tito("dev", "export", "01")
    assert result.code == 0, result
    assert not list(started.notebook().parent.glob("tensor.ipynb.backup-*"))
    assert_clean(result)


# ── M19: running the same thing twice ───────────────────────────────────────

def test_m19_resume_after_completing_points_forward(completed):
    for args, code in ((("module", "resume"), 1), (("module", "resume", "01"), 0), (("module", "complete"), 1)):
        result = completed.tito(*args)
        assert result.code == code and "not started yet" not in result.out, result
        assert "Next: tito module start 02" in result.out, result
        assert_clean(result)


def test_m19_start_twice_keeps_the_students_notebook(started):
    started.edit_notebook("def test_unit_tensor_creation():",
                          "def test_unit_tensor_creation():  # my note")
    before = started.notebook().read_bytes()
    result = started.tito("module", "start", "01", "--no-jupyter")
    assert started.notebook().read_bytes() == before, "start overwrote the student's notebook"
    assert "resume" in result.out.lower(), result
    assert_clean(result)


def test_m19_complete_twice_stays_complete(completed):
    first_date = completed.progress()["completion_dates"]["01"]
    result = completed.tito("module", "complete", "01")
    assert result.code == 0, result
    assert "01" in _recorded(completed)
    assert completed.progress()["completion_dates"] == {"01": first_date}
    assert completed.export().exists()


# ── M21: the student saves the notebook while `module complete` runs ────────

# A notebook cell that rewrites the notebook file while tito is running it, as
# Jupyter does when the student saves mid-run. `change` edits the parsed JSON.
SAVE_DURING_COMPLETE = """\
import json, pathlib
_nb = pathlib.Path("modules/01_tensor/tensor.ipynb")  # the runner works in the project root
_data = json.loads(_nb.read_text(encoding="utf-8"))
{change}
_nb.write_text(json.dumps(_data, indent=1), encoding="utf-8")
"""


def test_m21_code_saved_during_complete_is_not_certified(started):
    """The record must certify the code that was tested, not a newer save."""
    started.add_code_cell(SAVE_DURING_COMPLETE.format(change=(
        '_data["cells"].append({"cell_type": "code", "execution_count": None, "metadata": {}, '
        '"outputs": [], "source": "edited_after_the_tests_read_the_notebook = True"})'
    )))
    result = started.tito("module", "complete", "01")
    assert result.code != 0, result
    assert _recorded(started) == [], "a newer, untested notebook was recorded complete"
    assert "changed while" in result.out and "tito module complete 01" in result.out, result
    assert_clean(result)


def test_m21_an_edit_undone_before_the_last_check_is_not_certified(started):
    """Tests ran version A, the save B reached the export, then the file went back to A.

    B's exported cell undoes the edit when the package is imported (by the
    integration tests), so comparing the file only before and after would see A
    both times and certify a package built from code that was never tested.
    """
    saved = started.base / "notebook-before-the-edit.ipynb"
    undo = (f"#| export\nimport shutil as _shutil  # EDITED WHILE TITO RAN\n"
            f"_shutil.copyfile({str(saved)!r}, {str(started.notebook())!r})\n")
    started.add_code_cell(SAVE_DURING_COMPLETE.format(change=(
        f"pathlib.Path({str(saved)!r}).write_bytes(_nb.read_bytes())\n"
        '_data["cells"].append({"cell_type": "code", "execution_count": None, "metadata": {}, '
        f'"outputs": [], "source": {undo!r}}})'
    )))
    result = started.tito("module", "complete", "01")
    assert result.code != 0, result
    assert _recorded(started) == [], "certified although the export held untested code"
    export = started.export()
    assert not export.exists() or "EDITED WHILE TITO RAN" not in export.read_text(encoding="utf-8")
    assert "changed while" in result.out, result
    assert_clean(result)


def _started_again(tree) -> None:
    """Module 01 started but not complete, while its export stays usable for --skip-export."""
    record = tree.progress()
    record["completed_modules"], record["started_modules"] = [], ["01"]
    tree.progress_file.write_text(json.dumps(record), encoding="utf-8")


def test_m21_both_skip_flags_with_no_notebook_are_refused(completed):
    """--skip-tests --skip-export still needs the student's notebook to certify."""
    _started_again(completed)
    completed.notebook().unlink()
    result = completed.tito("module", "complete", "01", "--skip-tests", "--skip-export")
    assert result.code != 0, result
    assert _recorded(completed) == [], "recorded with no notebook at all"
    assert "Notebook not found" in result.out, result
    assert_clean(result)


_INVALID, _NO_CODE = "not a valid notebook", "has no code in it"


@pytest.mark.parametrize("content, refusal", [
    ("{}", _INVALID), ('{"cells": null}', _INVALID), ('{"cells": [null]}', _INVALID),
    ('{"cells": [{"cell_type": "code"}]}', _INVALID),
    ('{"cells": [{"cell_type": "code", "source": [1]}]}', _INVALID), ("[]", _INVALID),
    ('{"cells": [{"cell_type": "heading", "source": "x = 1"}]}', _INVALID),
    ('{"cells": [{"cell_type": "code", "source": "x = \\ud800"}]}', _INVALID),
    ('{"cells": []}', _NO_CODE),
    (('{"cells": [{"cell_type": "markdown", "source": "notes"}, '
      '{"cell_type": "code", "source": ["  ", "\\n"]}]}'), _NO_CODE),
    ('{"cells": [{"cell_type": "code", "source": "# my notes\\n# x = 1"}]}', _NO_CODE),
    (('{"cells": [{"cell_type": "code", "source": "#| default_exp core.tensor"}, '
      '{"cell_type": "code", "source": "%matplotlib inline\\n!pip list"}]}'), _NO_CODE),
], ids=["no-cells", "cells-null", "null-cell", "no-source", "non-text-source", "not-an-object",
        "unknown-cell-type", "lone-surrogate", "empty", "blank-code", "comments-only",
        "directives-and-magics-only"])
def test_m21_both_skip_flags_with_a_damaged_notebook_are_refused(completed, content, refusal):
    """A file that is not a notebook, or a notebook with no code, is neither certified nor a crash."""
    _started_again(completed)
    completed.notebook().write_text(content, encoding="utf-8")
    result = completed.tito("module", "complete", "01", "--skip-tests", "--skip-export")
    assert result.code == 1, result
    assert _recorded(completed) == [], "a damaged notebook was recorded complete"
    assert refusal in result.out, result
    assert_clean(result)


def test_m21_every_gate_checks_the_snapshot_not_the_live_notebook(started, monkeypatch):
    """Between the change checks the file holds the tested code, but while each gate
    runs it holds a different save. A gate that rereads the file trips over it.

    Runs the gates in-process (not `tito module complete`) so a save can be timed
    to each gate; nothing is recorded and nothing is synced.
    """
    import io

    from rich.console import Console

    from tito.commands.module.workflow import ModuleWorkflowCommand
    from tito.core.config import CLIConfig

    notebook = started.notebook()
    tested = notebook.read_bytes()

    def saved_with(source: str) -> bytes:
        data = json.loads(tested)
        data["cells"].append({"cell_type": "code", "execution_count": None, "metadata": {},
                              "outputs": [], "source": source})
        return json.dumps(data, indent=1).encode("utf-8")

    # What each gate would trip over if it read the live notebook.
    saves = {
        "_run_inline_unit_tests": saved_with("raise RuntimeError('THE UNIT TESTS RAN THE LIVE NOTEBOOK')"),
        "_check_notebook_syntax": saved_with("def the_syntax_check_read_the_live_notebook(:"),
        "export_module": saved_with("#| export\nTHE_EXPORT_READ_THE_LIVE_NOTEBOOK = 1"),
    }
    for gate, save in saves.items():
        real_gate = getattr(ModuleWorkflowCommand, gate)

        def during_gate(self, *args, _real=real_gate, _save=save, **kwargs):
            notebook.write_bytes(_save)  # Jupyter saves as the gate starts...
            try:
                return _real(self, *args, **kwargs)
            finally:
                notebook.write_bytes(tested)  # ...and the save is undone before the next check
        monkeypatch.setattr(ModuleWorkflowCommand, gate, during_gate)

    command = ModuleWorkflowCommand(CLIConfig.from_project_root(started.root))
    output = io.StringIO()
    command.console = Console(file=output, width=200)
    result = command._run_completion_gates("01_tensor", "01", skip_tests=False, skip_export=False,
                                           verbose=True)
    assert result == 0, output.getvalue()
    assert "THE_EXPORT_READ_THE_LIVE_NOTEBOOK" not in started.export().read_text(encoding="utf-8")


def test_m21_saving_only_cell_outputs_during_complete_still_certifies(started):
    """Running cells changes outputs, not code: that save must not block completion."""
    started.add_code_cell(SAVE_DURING_COMPLETE.format(change=(
        'for _cell in _data["cells"]:\n'
        '    if _cell["cell_type"] == "code":\n'
        '        _cell["execution_count"] = 1\n'
        '        _cell["outputs"] = [{"output_type": "stream", "name": "stdout", "text": "ran\\n"}]'
    )))
    result = started.tito("module", "complete", "01")
    assert result.code == 0, result
    assert "01" in _recorded(started)
    assert_clean(result)


# ── M20: prompts with no terminal attached (CI, pipes) ──────────────────────

@pytest.mark.parametrize("args", [
    ("system", "reset"),
    ("package", "reset", "package"),
    ("module", "reset", "01"),
])
def test_m20_confirmation_prompts_cancel_cleanly_without_a_terminal(completed, args):
    before = completed.export().read_bytes()
    notebook = completed.notebook().read_bytes()
    result = completed.tito(*args, timeout=60)
    assert completed.export().read_bytes() == before, "work was reset without confirmation"
    assert completed.notebook().read_bytes() == notebook, "the notebook was reset without confirmation"
    assert "01" in _recorded(completed)
    assert_clean(result)
