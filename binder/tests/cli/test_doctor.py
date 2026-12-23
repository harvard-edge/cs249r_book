"""`binder doctor`: what it calls healthy, and what it tells the author to fix."""

import subprocess
from types import SimpleNamespace

import pytest

from binder.cli.commands import _epub, doctor
from binder.cli.commands.doctor import DoctorCommand
from binder.cli.core.config import ConfigManager
from binder.cli.core.discovery import ChapterDiscovery

CONFIG = "project:\n  type: book\nbook:\n  chapters:\n    - vol1/01_a/01_a.qmd\n"


@pytest.fixture
def machine(tmp_path, monkeypatch):
    """A healthy book on a computer that has every program. A test takes one thing away."""
    books = tmp_path / "books"
    (books / "config").mkdir(parents=True)
    for kind in ("html", "pdf", "epub"):
        (books / "config" / f"_quarto-{kind}-vol1.yml").write_text(CONFIG)
    chapter = books / "vol1" / "01_a" / "01_a.qmd"
    chapter.parent.mkdir(parents=True)
    chapter.write_text("# A\n")
    program = tmp_path / "binder" / "binder"
    program.parent.mkdir()
    program.touch(mode=0o755)

    state = SimpleNamespace(
        root=tmp_path, books=books, chapter=chapter, program=program,
        missing=set(), failing=set(), changes="", epub_issues=[],
    )

    def run(command, **options):
        name = "python" if command[0] == doctor.sys.executable else command[0].split("/")[-1]
        if name in state.missing:
            raise FileNotFoundError(name)
        for broken in {name, command[1]} & state.failing:
            return subprocess.CompletedProcess(command, 1, "", f"{broken} is broken\n")
        output = {"status": state.changes, "branch": "dev"}.get(command[1], f"{name} 1.0\nmore")
        return subprocess.CompletedProcess(command, 0, output, "")

    monkeypatch.setattr(doctor.subprocess, "run", run)
    monkeypatch.setattr(
        doctor.shutil, "which", lambda name: None if name in state.missing else f"/bin/{name}"
    )
    monkeypatch.setattr(
        _epub, "check_sources", lambda root: SimpleNamespace(
            issues=state.epub_issues, files_checked=3)
    )
    return state


def examine(machine):
    """Run the command; return its verdict and its checks by name."""
    config = ConfigManager(machine.root)
    command = DoctorCommand(config, ChapterDiscovery(config.book_dir))
    healthy = command.run_health_check()
    return healthy, {check["name"]: check for check in command.checks}


def failed(checks):
    return {name for name, check in checks.items() if not check["passed"]}


def test_a_healthy_book_passes(machine, capsys):
    healthy, checks = examine(machine)
    assert (healthy, failed(checks)) == (True, set())
    assert checks["Quarto"]["message"] == "✅ quarto 1.0"
    assert "health checks passed" in capsys.readouterr().out


def test_a_missing_program_fails_unless_it_is_optional(machine):
    machine.missing = {"node"}
    assert examine(machine)[0]
    machine.missing = {"quarto"}
    healthy, checks = examine(machine)
    assert not healthy and failed(checks) == {"Quarto"}


def test_a_program_that_does_not_run_fails(machine):
    machine.failing = {"quarto", "java"}
    _, checks = examine(machine)
    assert failed(checks) == {"Quarto", "Java runtime"}
    assert checks["Java runtime"]["details"] == "java is broken"


def test_a_missing_java_says_how_to_install_it(machine):
    machine.missing = {"java"}
    _, checks = examine(machine)
    assert failed(checks) == {"Java runtime"}
    assert "brew install" in checks["Java runtime"]["details"]


@pytest.mark.parametrize(
    ("text", "message"),
    [("project: {}\n", "Missing sections"), ("a: [\n", "Parse error"), (None, "Not found")],
)
def test_a_bad_configuration_fails(machine, text, message):
    config = machine.books / "config" / "_quarto-pdf-vol1.yml"
    config.unlink() if text is None else config.write_text(text)
    healthy, checks = examine(machine)
    assert not healthy and message in checks["PDF Config"]["message"]


def test_a_configured_chapter_without_a_file_fails(machine):
    config = machine.books / "config" / "_quarto-pdf-vol1.yml"
    config.write_text(CONFIG + "    - vol1/02_b/02_b.qmd\n")
    _, checks = examine(machine)
    assert failed(checks) == {"Configured Chapters"}
    assert "vol1/02_b" in checks["Configured Chapters"]["details"]


def test_a_long_chapter_is_mentioned_and_is_not_a_fault(machine):
    machine.chapter.write_text("# A\n" + "x" * 600 * 1024)
    healthy, checks = examine(machine)
    assert healthy and "1 chapters over 500KB" in checks["Large Chapters"]["message"]


def test_a_config_that_binder_did_not_write_fails(machine):
    (machine.books / "_quarto.yml").write_text(CONFIG)
    _, checks = examine(machine)
    assert failed(checks) == {"Active Config"}
    assert "binder switch" in checks["Active Config"]["details"]


def test_unsaved_work_is_counted_and_is_not_a_fault(machine):
    machine.changes = " M a.qmd\n?? b.qmd"
    healthy, checks = examine(machine)
    assert healthy and "2 uncommitted" in checks["Working Tree"]["message"]


@pytest.mark.parametrize("step", ["branch", "status"])
def test_a_git_command_that_fails_is_reported(machine, step):
    machine.failing = {step}
    _, checks = examine(machine)
    assert failed(checks) == {"Status Check"}
    assert checks["Status Check"]["details"] == f"{step} is broken"


def test_a_program_file_that_cannot_run_fails(machine):
    machine.program.chmod(0o644)
    _, checks = examine(machine)
    assert failed(checks) == {"binder"}
    assert checks["binder"]["details"] == "chmod +x binder"


def test_epub_faults_are_counted_by_kind(machine, capsys):
    machine.epub_issues = [SimpleNamespace(code=code) for code in ("svg", "bib", "svg")]
    healthy, checks = examine(machine)
    assert not healthy and checks["Source hygiene"]["details"].startswith("bib:1, svg:2.")
    assert "EPUB / Source hygiene" in " ".join(capsys.readouterr().out.replace("│", "").split())
