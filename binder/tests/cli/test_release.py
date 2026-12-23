"""`binder release`: the stages it plans, how it judges each one, and its report."""

import json
import subprocess
from types import SimpleNamespace

import pytest

from binder.cli.commands import build, layout, release
from binder.cli.commands._build_args import parse_build_args
from binder.cli.commands._check_args import check_parser
from binder.cli.commands.release import ReleaseCommand
from binder.cli.commands.validate import ValidateCommand
from binder.cli.core.pdf import default_pdf_path
from binder.cli.layout import plan
from binder.topics.pdf import purpose_overflow, verify


@pytest.fixture
def command(tmp_path):
    books = tmp_path / "books"
    books.mkdir()
    return ReleaseCommand(SimpleNamespace(root_dir=tmp_path, book_dir=books), None)


@pytest.fixture
def stages(monkeypatch):
    """Replace each stage's run. ``stages[words]`` is the result of commands with those words."""
    results = {}
    ran = []

    def run(argv, **options):
        if argv[0] == "git":
            return subprocess.CompletedProcess(argv, 0, "abc\n")
        line = " ".join(argv[2:])
        ran.append(line)
        code, output = next((r for words, r in results.items() if words in line), (0, "fine"))
        if code == "timeout":
            raise subprocess.TimeoutExpired(argv, options["timeout"], output=output)
        return subprocess.CompletedProcess(argv, code, output)

    monkeypatch.setattr(release.subprocess, "run", run)
    return SimpleNamespace(results=results, ran=ran)


def report(command, capsys, *args):
    ok = command.run([*args, "--json"])
    return ok, json.loads(capsys.readouterr().out)


def ids(payload):
    return [stage["id"] for stage in payload["stages"]]


def test_a_dry_run_runs_nothing_and_writes_nothing(command, stages, capsys, tmp_path):
    ok, payload = report(command, capsys, "--vol1", "--dry-run")
    assert ok and payload["status"] == "planned"
    assert {stage["status"] for stage in payload["stages"]} == {"planned"}
    assert stages.ran == [] and list((tmp_path / "books").iterdir()) == []


def test_the_pdf_is_built_before_it_is_checked(command, capsys):
    _, payload = report(command, capsys, "--vol1", "--dry-run")
    order = ids(payload)
    built = order.index("build-vol1-pdf")
    assert order[0] == "labels-vol1" and order[-1] == "final-check-all"
    assert all(order.index(f"pdf-vol1-{s}") > built for s in ("verify", "numbering"))


@pytest.mark.parametrize(
    ("option", "left_out", "kept"),
    [
        ("--source-only", {"build-vol1-pdf", "pdf-vol1-verify", "final-check-all"}, "refs-inline"),
        ("--skip-build", {"build-vol1-pdf"}, "pdf-vol1-verify"),
        ("--no-layout", set(), "build-vol1-pdf"),
    ],
)
def test_options_leave_stages_out(command, capsys, option, left_out, kept):
    _, everything = report(command, capsys, "--vol1", "--dry-run")
    _, payload = report(command, capsys, "--vol1", "--dry-run", option)
    assert left_out <= set(ids(everything))
    assert not left_out & set(ids(payload)) and kept in ids(payload)


def test_no_layout_builds_without_the_planner(command, capsys):
    for options, expected in (((), True), (("--no-layout",), False)):
        _, payload = report(command, capsys, "--vol1", "--dry-run", *options)
        [stage] = [s for s in payload["stages"] if s["id"] == "build-vol1-pdf"]
        assert ("--layout" in stage["command"]) is expected


def test_network_checks_run_only_on_request(command, capsys):
    _, payload = report(command, capsys, "--vol1", "--dry-run")
    assert "bib-links" not in ids(payload)
    _, payload = report(command, capsys, "--vol1", "--dry-run", "--include-network")
    assert ids(payload)[-2:] == ["bib-links", "references-hallucinator"]


def test_every_stage_is_a_command_that_binder_accepts(command):
    """A renamed scope or option would otherwise fail only in the middle of a release."""
    parser = check_parser(ValidateCommand.GROUPS)
    for stage in command._build_stage_plan(["vol1"], include_layout=True):
        if stage.argv[0] == "build":
            parsed = parse_build_args(list(stage.argv[1:]))
            assert parsed[:4] == ("pdf", "vol1", False, None)
            continue
        options = parser.parse_intermixed_args(stage.argv[1:])
        if options.subcommand != "all":
            scopes = {scope.name for scope in ValidateCommand.GROUPS[options.subcommand]}
            assert set(options.scope or []) <= scopes, stage.id


def test_a_required_failure_stops_the_release(command, stages, capsys):
    stages.results["--scope inline"] = (1, "broken")
    ok, payload = report(command, capsys, "--vol1", "--source-only")
    assert not ok and payload["status"] == "failed"
    assert payload["summary"]["required_failures"] == 1
    [failed] = [s for s in payload["stages"] if s["status"] == "failed"]
    assert (failed["id"], failed["exit_code"], failed["output_excerpt"]) == (
        "refs-inline", 1, "broken")
    assert len(stages.ran) == len(payload["stages"])  # the other stages still run


def test_an_advisory_failure_stops_it_only_on_request(command, stages, capsys):
    stages.results["--scope flow"] = (1, "advice")
    assert report(command, capsys, "--vol1", "--source-only")[0]
    ok, payload = report(command, capsys, "--vol1", "--source-only", "--fail-on-advisory")
    assert not ok and payload["summary"]["advisory_failures"] == 1


def test_a_report_file_is_written(command, stages, capsys, tmp_path):
    _, payload = report(command, capsys, "--vol1", "--source-only")
    [file] = (tmp_path / "books" / "_build" / "release").glob("release-*.json")
    assert payload["report_path"] == str(file) and json.loads(file.read_text()) == payload
    report(command, capsys, "--vol1", "--dry-run", "--output", "out/plan.json")
    assert (tmp_path / "out" / "plan.json").is_file()


def test_a_timeout_fails_and_keeps_the_output(command, stages, capsys):
    # subprocess gives the output so far as bytes, even when text was asked for
    stages.results["--scope inline"] = ("timeout", b"Reading chapter 5")
    ok, payload = report(command, capsys, "--vol1", "--source-only", "--timeout", "7")
    [failed] = [s for s in payload["stages"] if s["status"] == "failed"]
    assert not ok and failed["exit_code"] is None
    assert failed["skipped_reason"] == "timed out after 7s"
    assert failed["output_excerpt"] == "Reading chapter 5"


def test_a_long_output_keeps_its_end(command, stages, capsys):
    stages.results["--scope inline"] = (1, "start " + "x" * 100 + " the error")
    _, payload = report(command, capsys, "--vol1", "--source-only", "--output-limit", "9")
    [failed] = [s for s in payload["stages"] if s["status"] == "failed"]
    assert failed["output_excerpt"] == "[truncated] ...\nthe error"
    assert command._excerpt("abc", 0) == "[truncated] ...\n"


def layout_output(monkeypatch, capsys, tmp_path, purpose_faults=()):
    """What ``build pdf --layout`` prints when the PDF is sound and the planner has advice."""
    config = SimpleNamespace(root_dir=tmp_path, book_dir=tmp_path / "books")
    pdf = default_pdf_path(config.book_dir, "vol1")
    pdf.parent.mkdir(parents=True, exist_ok=True)
    pdf.touch()
    sound = SimpleNamespace(errors=[], findings=[], margins=None)
    monkeypatch.setattr(verify, "examine", lambda *a: sound)
    for step in ("examine_geometry", "examine_table_spacing"):
        monkeypatch.setattr(verify, step, lambda report: None)
    monkeypatch.setattr(verify, "checklist", lambda *a: "")
    print("✅ Volume I PDF build completed: books/_build/pdf-vol1/")
    assert build.BuildCommand(config, None)._postflight_pdf_validation("vol1")
    item = dict(
        phase="1", channel="main", strategy="move", sheet=3, confidence="high", automatable=True,
        ready=True, deferred=False, source_file="a.qmd", source_line=2, suggested_fix="Move it",
    )
    counts = {"total": 1, "ready": 1, "deferred": 0}
    plan.print_plan(
        {"items": [item], "counts": counts, "pdf": str(pdf), "workflow": {"next_phase": "1"},
         "pages_scanned": 3}
    )
    faults = [SimpleNamespace(code=code, message=text) for code, text in purpose_faults]
    monkeypatch.setattr(purpose_overflow, "faults", lambda *a, **k: iter(faults))
    layout.LayoutCommand(config, None)._purpose(pdf, "vol1")
    return capsys.readouterr().out


def test_layout_advice_does_not_fail_a_sound_pdf(command, monkeypatch, capsys, tmp_path):
    [stage] = [s for s in command._build_stage_plan(["vol1"], include_layout=True)
               if s.build_stage]
    advice = layout_output(monkeypatch, capsys, tmp_path)
    assert command._classify_status(stage, 1, advice) == "passed_with_advisory"
    assert command._classify_status(stage, 2, advice) == "failed"
    broken = advice + "Build artifact written but PDF validation failed."
    assert command._classify_status(stage, 1, broken) == "failed"
    too_long = layout_output(
        monkeypatch, capsys, tmp_path, [("purpose-overflow", "reaches sheet 9")])
    assert command._classify_status(stage, 1, too_long) == "failed"


def test_a_missing_html_build_is_skipped(command):
    [stage] = release.ARTIFACT_ADVISORY_STAGES
    assert command._classify_status(stage, 1, "x [html_audit_missing] y") == "skipped"
    assert command._classify_status(stage, 1, "a leak") == "failed"
