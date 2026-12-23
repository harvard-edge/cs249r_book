"""
Regression tests for the tito CLI release hardening pass.

Unit-level only: no real sockets, no network, no login, no student-module
changes. Each test names the defect it guards.
"""

import os
import ssl
import stat
import sys
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import parse_qs, urlparse

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from rich.console import Console

from tito.core import auth
from tito.core import submission
from tito.core.config import CLIConfig
from tito.core.submission import SubmissionHandler, SyncResult, auto_sync_after_completion


def _quiet_console():
    return Console(file=open(os.devnull, "w"), force_terminal=False)


@pytest.fixture
def creds_dir(tmp_path, monkeypatch):
    """Point credentials + sync settings at a temp dir (never the real ~)."""
    d = tmp_path / "tinytorch-home"
    monkeypatch.setattr(auth, "CREDENTIALS_DIR", str(d))
    return d


# ---------------------------------------------------------------------------
# 1. Local auth callback server: loopback bind + state nonce
# ---------------------------------------------------------------------------

class _FakeServer:
    def __init__(self, mode="login", expected_state="s3cret"):
        self.mode = mode
        self.expected_state = expected_state
        self.auth_data = None
        self.logout_requested = False
        self.save_error = None


def _call_handler(path, server):
    """Drive CallbackHandler.do_GET without any socket."""
    h = auth.CallbackHandler.__new__(auth.CallbackHandler)
    h.path = path
    h.server = server
    h.sent = {"status": None, "headers": {}}

    def send_error(code, message=None):
        h.sent["status"] = code

    def send_response(code, message=None):
        h.sent["status"] = code

    def send_header(k, v):
        h.sent["headers"][k] = v

    h.send_error = send_error
    h.send_response = send_response
    h.send_header = send_header
    h.end_headers = lambda: None
    h.do_GET()
    return h.sent


TOKENS = "access_token=AT&refresh_token=RT&email=a%40b.edu"


def test_callback_with_wrong_state_is_rejected(creds_dir):
    server = _FakeServer()
    sent = _call_handler(f"/callback?{TOKENS}&state=attacker", server)
    assert sent["status"] == 403
    assert server.auth_data is None
    assert not (creds_dir / "credentials.json").exists()


def test_callback_with_matching_state_is_accepted(creds_dir):
    server = _FakeServer()
    sent = _call_handler(f"/callback?{TOKENS}&state=s3cret", server)
    assert sent["status"] == 302
    assert server.auth_data["access_token"] == "AT"
    assert (creds_dir / "credentials.json").exists()


def test_callback_without_state_rejected_when_required(creds_dir, monkeypatch):
    monkeypatch.setenv("TITO_AUTH_REQUIRE_STATE", "1")
    server = _FakeServer()
    sent = _call_handler(f"/callback?{TOKENS}", server)
    assert sent["status"] == 403
    assert server.auth_data is None


def test_callback_accepted_only_once(creds_dir):
    server = _FakeServer()
    _call_handler(f"/callback?{TOKENS}&state=s3cret", server)
    sent = _call_handler("/callback?access_token=EVIL&refresh_token=EVIL&state=s3cret", server)
    assert sent["status"] == 409
    assert server.auth_data["access_token"] == "AT"


def test_callback_save_failure_is_surfaced(creds_dir, monkeypatch):
    def boom(data):
        raise PermissionError("read-only")
    monkeypatch.setattr(auth, "save_credentials", boom)
    server = _FakeServer()
    sent = _call_handler(f"/callback?{TOKENS}&state=s3cret", server)
    assert sent["status"] == 500
    assert server.auth_data is None
    assert "read-only" in server.save_error


def test_logout_requires_logout_mode_and_state():
    login_server = _FakeServer(mode="login")
    assert _call_handler("/logout?state=s3cret", login_server)["status"] == 403
    assert login_server.logout_requested is False

    logout_server = _FakeServer(mode="logout")
    assert _call_handler("/logout", logout_server)["status"] == 403
    assert _call_handler("/logout?state=nope", logout_server)["status"] == 403
    assert logout_server.logout_requested is False

    assert _call_handler("/logout?state=s3cret", logout_server)["status"] == 302
    assert logout_server.logout_requested is True


def test_callback_not_served_in_logout_mode(creds_dir):
    server = _FakeServer(mode="logout")
    assert _call_handler(f"/callback?{TOKENS}&state=s3cret", server)["status"] == 404
    assert server.auth_data is None


def test_bind_host_is_loopback_except_wsl(monkeypatch):
    monkeypatch.setattr(auth, "_is_wsl", lambda: False)
    assert auth._server_bind_host() == "127.0.0.1"
    monkeypatch.setattr(auth, "_is_wsl", lambda: True)
    assert auth._server_bind_host() == "0.0.0.0"


def test_login_url_carries_fresh_state():
    r1, r2 = auth.AuthReceiver(), auth.AuthReceiver()
    r1.port = r2.port = 54321
    q = parse_qs(urlparse(r1.get_login_url()).query)
    assert q["redirect_port"] == ["54321"]
    assert q["state"] == [r1.state]
    assert len(r1.state) >= 32 and r1.state != r2.state

    r1_logout = auth.AuthReceiver(mode="logout")
    r1_logout.port = 1
    assert parse_qs(urlparse(r1_logout.get_logout_url()).query)["state"] == [r1_logout.state]


# ---------------------------------------------------------------------------
# 2. Credential file is owner-only from creation
# ---------------------------------------------------------------------------

@pytest.mark.skipif(sys.platform == "win32", reason="POSIX permissions")
def test_credentials_file_mode_is_0600(creds_dir, monkeypatch):
    opened = []
    real_open = os.open

    def spy_open(path, flags, mode=0o777, *a, **k):
        opened.append((str(path), mode))
        return real_open(path, flags, mode, *a, **k)

    monkeypatch.setattr(auth.os, "open", spy_open)
    old = os.umask(0)
    try:
        auth.save_credentials({"access_token": "x", "refresh_token": "y"})
    finally:
        os.umask(old)

    p = creds_dir / "credentials.json"
    assert stat.S_IMODE(p.stat().st_mode) == 0o600
    assert opened and all(mode == 0o600 for _, mode in opened)
    assert not list(creds_dir.glob("*.tmp"))


# ---------------------------------------------------------------------------
# 3. Update check never disables TLS verification
# ---------------------------------------------------------------------------

def _update_cmd():
    from tito.commands.system.update import UpdateCommand
    cmd = UpdateCommand(CLIConfig.from_project_root(Path.cwd()))
    cmd.console = _quiet_console()
    return cmd


def test_update_check_verifies_tls(monkeypatch):
    import urllib.request
    seen = {}

    class _Resp:
        def __enter__(self):
            return self
        def __exit__(self, *a):
            return False
        def read(self):
            return b"[]"

    def fake_urlopen(req, timeout=None, context=None):
        seen["ctx"] = context
        return _Resp()

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    _update_cmd()._get_latest_version_urllib()
    ctx = seen["ctx"]
    assert ctx.verify_mode == ssl.CERT_REQUIRED
    assert ctx.check_hostname is True


def test_update_check_failure_reports_and_returns_none(monkeypatch):
    import urllib.request

    def fail(*a, **k):
        raise ssl.SSLCertVerificationError("bad cert")

    monkeypatch.setattr(urllib.request, "urlopen", fail)
    cmd = _update_cmd()
    cmd.console = Console(record=True, file=open(os.devnull, "w"))
    assert cmd._get_latest_version_urllib() == (None, None)
    assert "Couldn't check for updates" in cmd.console.export_text()


def test_update_module_has_no_cert_none():
    src = (Path(__file__).parents[2] / "tito" / "commands" / "system" / "update.py").read_text(encoding="utf-8")
    assert "CERT_NONE" not in src
    assert "check_hostname = False" not in src


# ---------------------------------------------------------------------------
# 4. Sync: opt-out, consent on non-TTY, milestone registry
# ---------------------------------------------------------------------------

def _sync_spy(monkeypatch):
    ran = {}

    def fake_sync(self, total_modules=20, is_retry=False):
        ran["ran"] = True
        return SyncResult(ok=True, accepted=True, synced_modules=1, sent_modules=1)

    monkeypatch.setattr(SubmissionHandler, "sync_progress", fake_sync)
    return ran


@pytest.fixture
def logged_in_user(monkeypatch, creds_dir):
    monkeypatch.delenv(submission.NO_SYNC_ENV, raising=False)
    monkeypatch.setattr(submission.runtime, "is_ci", lambda: False)
    monkeypatch.setattr(submission.auth, "is_logged_in", lambda: True)


def test_sync_respects_tito_no_sync(monkeypatch, logged_in_user):
    monkeypatch.setenv("TITO_NO_SYNC", "1")
    monkeypatch.setattr(submission.runtime, "is_interactive", lambda: False)
    submission.set_auto_sync_consent(True)
    ran = _sync_spy(monkeypatch)
    assert auto_sync_after_completion(CLIConfig.from_project_root(Path.cwd()), _quiet_console()) is None
    assert "ran" not in ran


def test_non_tty_without_consent_does_not_upload(monkeypatch, logged_in_user):
    monkeypatch.setattr(submission.runtime, "is_interactive", lambda: False)
    ran = _sync_spy(monkeypatch)
    assert submission.get_auto_sync_consent() is None
    assert auto_sync_after_completion(CLIConfig.from_project_root(Path.cwd()), _quiet_console()) is None
    assert "ran" not in ran

    submission.set_auto_sync_consent(False)
    assert auto_sync_after_completion(CLIConfig.from_project_root(Path.cwd()), _quiet_console()) is None
    assert "ran" not in ran


def test_non_tty_with_consent_uploads(monkeypatch, logged_in_user, creds_dir):
    monkeypatch.setattr(submission.runtime, "is_interactive", lambda: False)
    submission.set_auto_sync_consent(True)
    assert (creds_dir / "sync.json").exists()
    ran = _sync_spy(monkeypatch)
    result = auto_sync_after_completion(CLIConfig.from_project_root(Path.cwd()), _quiet_console())
    assert ran.get("ran") is True and result.ok


def test_interactive_prompt_does_not_write_consent(monkeypatch, logged_in_user, creds_dir):
    monkeypatch.setattr(submission.runtime, "is_interactive", lambda: True)
    monkeypatch.setattr(submission.Confirm, "ask", lambda *a, **k: True)
    ran = _sync_spy(monkeypatch)
    auto_sync_after_completion(CLIConfig.from_project_root(Path.cwd()), _quiet_console())
    assert ran.get("ran") is True
    assert not (creds_dir / "sync.json").exists()


def test_payload_milestones_follow_registry(tmp_path, monkeypatch):
    from tito.commands.milestone import MILESTONE_SCRIPTS
    tito_dir = tmp_path / ".tito"
    tito_dir.mkdir()
    (tito_dir / "milestones.json").write_text(
        '{"unlocked_milestones": ["07"], "completed_milestones": ["07"], "total_unlocked": 1}',
        encoding="utf-8",
    )
    monkeypatch.setattr(submission.auth, "get_user_email", lambda: "a@b.edu")
    handler = SubmissionHandler(CLIConfig.from_project_root(tmp_path), _quiet_console())
    payload = handler.assemble_payload(total_modules=20)
    mp = payload["milestone_progress"]
    assert mp["total_milestones"] == len(MILESTONE_SCRIPTS) == 7
    assert mp["unlocked_milestones"][0]["name"] == MILESTONE_SCRIPTS["07"]["name"]


# ---------------------------------------------------------------------------
# 5. `tito system health` exit code reflects reported issues
# ---------------------------------------------------------------------------

def test_health_returns_nonzero_when_issues(monkeypatch):
    from tito.commands.system.health import HealthCommand
    cmd = HealthCommand(CLIConfig.from_project_root(Path.cwd()))
    cmd.console = _quiet_console()
    monkeypatch.setattr(cmd, "_check_jupyter_kernel",
                        lambda: ("[red]❌ Missing[/red]", "no tinytorch kernel", None))
    monkeypatch.setattr(cmd, "_get_kernel_python", lambda kernels: None)
    assert cmd.run(SimpleNamespace()) == 1


def _health_output(tmp_path, monkeypatch, completed):
    import io
    import json
    from tito.commands.system.health import HealthCommand
    (tmp_path / ".tito").mkdir()
    (tmp_path / ".tito" / "progress.json").write_text(
        json.dumps({"started_modules": [], "completed_modules": completed}))
    cmd = HealthCommand(CLIConfig.from_project_root(tmp_path))
    buf = io.StringIO()
    cmd.console = Console(file=buf, force_terminal=False, width=200)
    monkeypatch.setattr(cmd, "_check_jupyter_kernel",
                        lambda: ("[green]✅ Registered[/green]", "ok", None))
    monkeypatch.setattr(cmd, "_get_kernel_python", lambda kernels: None)
    monkeypatch.setitem(sys.modules, "tinytorch.core.tensor", None)
    code = cmd.run(SimpleNamespace())
    return code, buf.getvalue()


def test_health_missing_tensor_before_module_01_is_not_corruption(tmp_path, monkeypatch):
    _, out = _health_output(tmp_path, monkeypatch, [])
    assert "corrupt" not in out
    assert "recorded complete" not in out
    assert "Not built yet" in out


def test_health_missing_tensor_after_module_01_is_reported(tmp_path, monkeypatch):
    # The subprocess version with a real fresh tree is
    # test_student_states.py::test_m13_recorded_complete_but_export_missing_says_rebuild.
    code, out = _health_output(tmp_path, monkeypatch, ["01"])
    assert code == 1
    assert "recorded complete" in out
    assert "tito module complete 01" in out
    assert "corrupt" not in out


# ---------------------------------------------------------------------------
# 6. Version falls back to installed metadata when pyproject.toml is absent
# ---------------------------------------------------------------------------

def test_tinytorch_version_falls_back_to_metadata(monkeypatch):
    import importlib.metadata
    import tinytorch
    monkeypatch.setattr(tinytorch, "_version_from_pyproject", lambda p: None)
    monkeypatch.setattr(importlib.metadata, "version", lambda name: "9.8.7")
    assert tinytorch._get_version() == "9.8.7"


def test_tito_version_falls_back_to_metadata(monkeypatch):
    import importlib.metadata
    from tito import main as tito_main
    from tito.core import version as tito_version
    monkeypatch.setattr(tito_version, "version_from_pyproject", lambda p: None)
    monkeypatch.setattr(importlib.metadata, "version", lambda name: "9.8.7")
    assert tito_main._get_version() == "9.8.7"


def test_pyproject_parser_ignores_other_projects(tmp_path):
    from tito.core.version import version_from_pyproject
    other = tmp_path / "pyproject.toml"
    other.write_text('[tool.x]\nversion = "1"\n[project]\nname = "other"\nversion = "2"\n', encoding="utf-8")
    assert version_from_pyproject(other) is None
    other.write_text('[tool.x]\nversion = "1"\n[project]\nname="tinytorch"\nversion = "0.3.0"\n', encoding="utf-8")
    assert version_from_pyproject(other) == "0.3.0"


def test_tito_and_package_versions_agree():
    import tinytorch
    from tito import main as tito_main
    assert tito_main._get_version() == tinytorch.__version__


# ---------------------------------------------------------------------------
# 7. `tito module status` with zero modules (installed wheel, no src/)
# ---------------------------------------------------------------------------

def test_module_status_with_zero_modules(monkeypatch, tmp_path):
    from tito.commands.module import workflow
    monkeypatch.setattr(workflow, "get_module_mapping", lambda: {})
    cmd = workflow.ModuleWorkflowCommand(CLIConfig.from_project_root(tmp_path))
    cmd.console = Console(record=True, file=open(os.devnull, "w"))
    assert cmd.show_status() == 1
    assert "No TinyTorch modules found" in cmd.console.export_text()


# ---------------------------------------------------------------------------
# 8. venv creation never goes through a shell
# ---------------------------------------------------------------------------

def test_setup_venv_uses_argv_under_rosetta(monkeypatch, tmp_path):
    from tito.commands import setup as setup_mod
    calls = []

    def fake_run(cmd, *a, **k):
        calls.append((cmd, k))
        if cmd[:2] == ["sysctl", "-n"]:
            return SimpleNamespace(returncode=0, stdout="Apple M2", stderr="")
        return SimpleNamespace(returncode=0, stdout="arm64", stderr="")

    monkeypatch.setattr(setup_mod.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(setup_mod.platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(setup_mod.subprocess, "run", fake_run)

    root = tmp_path / "dir with space; echo pwned"
    root.mkdir()
    cmd = setup_mod.SetupCommand(CLIConfig.from_project_root(root))
    cmd.console = _quiet_console()
    assert cmd.create_virtual_environment() is True
    venv_calls = [c for c, k in calls if isinstance(c, list) and "venv" in c]
    assert venv_calls, calls
    assert venv_calls[0][:2] == ["arch", "-arm64"]
    assert venv_calls[0][-1] == str(root / ".venv")
    assert all(not k.get("shell") for _, k in calls)


def test_generated_file_list_matches_every_default_exp_in_src():
    """SOURCE_MAPPINGS is what reset deletes; a module added to src/ must be added there."""
    from tito.commands.export_utils import SOURCE_MAPPINGS, discover_modules, get_export_target

    root = Path(__file__).parent.parent.parent
    src = root / "src"
    targets = {get_export_target(src / name) for name in discover_modules(src)} - {"unknown"}
    assert targets == {".".join(parts) for parts in SOURCE_MAPPINGS}
    for parts, source in SOURCE_MAPPINGS.items():  # each entry names the file that exports it
        assert (root / source).is_file(), source
        assert get_export_target((root / source).parent) == ".".join(parts), source


def test_same_interpreter_tells_a_venv_from_its_base_python(tmp_path):
    """A venv's python is a symlink to the base one; that must not count as a match."""
    from tito.core.virtual_env_manager import same_interpreter

    base_bin, venv_bin = tmp_path / "base" / "bin", tmp_path / "venv" / "bin"
    base_bin.mkdir(parents=True)
    venv_bin.mkdir(parents=True)
    (base_bin / "python3").write_text("", encoding="utf-8")
    try:
        (venv_bin / "python3").symlink_to(base_bin / "python3")
    except OSError:
        pytest.skip("symlinks unavailable")
    (venv_bin / "python").write_text("", encoding="utf-8")
    assert not same_interpreter(str(venv_bin / "python3"), str(base_bin / "python3"))
    assert same_interpreter(str(venv_bin / "python3"), str(venv_bin / "python"))
    # A kernel pointing at an interpreter that no longer exists can't start.
    assert not same_interpreter(str(venv_bin / "python3.99"), str(venv_bin / "python"))


@pytest.mark.parametrize("listing", ["[]", '{"kernelspecs": []}', '{"kernelspecs": null}'])
def test_list_kernelspecs_rejects_listings_that_are_not_a_kernel_table(monkeypatch, listing):
    """health shows a warning (it catches ValueError), never a green row, for these."""
    import subprocess
    from tito.core.virtual_env_manager import list_kernelspecs

    monkeypatch.setattr(subprocess, "run", lambda *a, **k: subprocess.CompletedProcess(a, 0, listing, ""))
    with pytest.raises(ValueError):
        list_kernelspecs()


# ---------------------------------------------------------------------------
# The notebook runner (tito/core/notebook_runner.py), run directly
# ---------------------------------------------------------------------------

def _run_notebook(tmp_path, code, required_tests=(), env=None, cells=None):
    """Run code (or notebook cells, transformed as tito does) through the runner."""
    import json
    import subprocess
    from tito.core import notebook_runner

    if cells is not None:
        code = notebook_runner.notebook_code(
            {"cells": [{"cell_type": "code", "source": cell} for cell in cells]})
    verdict_file = tmp_path / "verdict.json"
    verdict_file.unlink(missing_ok=True)  # never read an earlier run's verdict
    result = subprocess.run(
        [sys.executable, notebook_runner.__file__, str(tmp_path / "m.ipynb"),
         json.dumps(list(required_tests)), str(verdict_file)],
        input=code, capture_output=True, text=True, encoding="utf-8", timeout=60, env=env,
    )
    result.verdict = json.loads(verdict_file.read_text()) if verdict_file.exists() else None
    return result


def test_notebook_runner_names_the_failing_test_and_line(tmp_path):
    result = _run_notebook(tmp_path, "def test_unit_x():\n    assert 1 == 2, 'nope'\ntest_unit_x()\n",
                           ["test_unit_x"])
    assert result.returncode != 0
    assert "❌ test_unit_x: AssertionError: nope at `assert 1 == 2, 'nope'`" in result.stdout


def test_notebook_runner_verdict_ignores_what_the_notebook_prints(tmp_path):
    result = _run_notebook(tmp_path, "print('❌ test_unit_x: just text')\n")
    assert result.returncode == 0 and result.verdict == {"ok": True}, result

    result = _run_notebook(tmp_path, "print('✅ all good')\nassert False, 'real failure'\n")
    assert result.returncode == 1 and result.verdict["ok"] is False, result
    assert "real failure" in result.verdict["error"]


def test_notebook_runner_writes_no_verdict_when_killed(tmp_path):
    result = _run_notebook(tmp_path, "import os\nos._exit(0)\n")
    assert result.returncode == 0 and result.verdict is None


def test_notebook_runner_fails_when_a_required_test_never_ran(tmp_path):
    result = _run_notebook(tmp_path, "def test_unit_x():\n    pass\n", ["test_unit_x"])
    assert result.returncode != 0
    assert "Required inline tests did not run: test_unit_x" in result.stdout


def test_notebook_runner_keeps_titos_modules_out_of_the_students_imports(tmp_path):
    # tito/core/progress.py sits next to the runner; a student's `import progress` must not find it.
    result = _run_notebook(tmp_path, "import progress\n")
    assert result.returncode != 0 and "ModuleNotFoundError" in result.stdout


RAN = "the Python in this cell ran"


@pytest.mark.parametrize("cell, error", [
    (f"%timeit pass\nassert False, '{RAN}'", "AssertionError"),          # Python beside a magic
    (f"%%time\nassert False, '{RAN}'", "AssertionError"),                # magics that run their code
    (f"%%capture\nassert False, '{RAN}'", "AssertionError"),
    (f"%time assert False, '{RAN}'", "AssertionError"),
    (f"%timeit assert False, '{RAN}'", "AssertionError"),
    (f"%timeit -n 1 -r 1 assert False, '{RAN}'", "AssertionError"),       # timing options
    (f"%timeit -n1 -r1 -v result assert False, '{RAN}'", "AssertionError"),  # an option with a value
    (f"%%timeit -n 1 -r 1 assert False, '{RAN}'\npass", "AssertionError"),  # %%timeit's setup line
    (f"%%timeit -n 1 -r 1 x = 1\nassert x == 2, '{RAN}'", "AssertionError"),  # %%timeit's body
    (f"%%capture\n%time x = 1\nassert False, '{RAN}'", "AssertionError"),  # a magic inside a magic
    (f"%time raise SyntaxError('{RAN}')", "SyntaxError"),                 # the student's own SyntaxError
    (f"%%capture\nif True print('{RAN}')", "SyntaxError"),               # a syntax error inside a magic
])
def test_notebook_runner_runs_magic_code_as_jupyter_does(tmp_path, cell, error):
    result = _run_notebook(tmp_path, "", cells=["x = 0", cell])
    assert result.returncode == 1, result
    failure = [line for line in result.stdout.splitlines() if line.startswith("❌")]
    assert len(failure) == 1 and f"{error}: " in failure[0] and RAN in failure[0], result.stdout


@pytest.mark.parametrize("cell", ["import sys\nsys.exit(0)", "import sys\nsys.exit()",
                                  "raise SystemExit", "raise KeyboardInterrupt"])
def test_notebook_runner_fails_when_student_code_exits(tmp_path, cell):
    result = _run_notebook(tmp_path, "", cells=['print("loading...", end="")', cell])
    assert result.returncode == 1, result
    assert any(line.startswith("❌ notebook code: ") for line in result.stdout.splitlines()), result.stdout


def test_notebook_runner_keeps_the_project_on_the_path_under_safe_path(tmp_path):
    """Under `python -P` the runner's folder isn't on sys.path, so it must not drop sys.path[0]."""
    env = dict(os.environ, PYTHONSAFEPATH="1", PYTHONPATH=str(tmp_path))
    (tmp_path / "student_helper.py").write_text("VALUE = 1\n")
    result = _run_notebook(tmp_path, "import student_helper\n", env=env)
    assert result.returncode == 0, result.stdout + result.stderr


def test_module_reset_backups_never_overwrite_each_other(tmp_path):
    import io
    from tito.core.modules import back_up_student_notebook

    notebook = tmp_path / "modules" / "01_tensor" / "tensor.ipynb"
    notebook.parent.mkdir(parents=True)
    console = Console(file=io.StringIO())
    for version in ("first", "second", "third"):  # all within one second
        notebook.write_text(version)
        assert back_up_student_notebook(tmp_path, "01_tensor", console)[0] is True
    backups = sorted(p.read_text() for p in notebook.parent.glob("tensor.ipynb.backup-*"))
    assert backups == ["first", "second", "third"]


def test_racing_backups_get_distinct_names(tmp_path, monkeypatch):
    """Another tito claims the backup name after this one looked: neither copy may be lost."""
    import datetime as real_datetime
    import io

    from tito.core import modules

    class FrozenClock(real_datetime.datetime):
        @classmethod
        def now(cls, tz=None):
            return cls(2026, 1, 1, 12, 0, 0)

    monkeypatch.setattr(modules, "datetime", FrozenClock)
    notebook = tmp_path / "modules" / "01_tensor" / "tensor.ipynb"
    notebook.parent.mkdir(parents=True)
    notebook.write_text("mine")
    rival = notebook.with_name("tensor.ipynb.backup-20260101-120000")
    rival.write_text("the other process's backup")
    # The race: a name looked free when checked, and was taken before the copy.
    real_exists = Path.exists
    monkeypatch.setattr(Path, "exists",
                        lambda self, *a, **k: ".backup-" not in self.name and real_exists(self, *a, **k))

    result = modules.back_up_student_notebook(tmp_path, "01_tensor", Console(file=io.StringIO()))
    assert rival.read_text() == "the other process's backup", "one backup overwrote the other"
    second = notebook.with_name(f"{rival.name}-2")
    assert second.read_text() == "mine"
    assert result == (True, second)


def test_kernel_listing_reports_a_missing_jupyter_as_not_installed(monkeypatch):
    import subprocess
    from tito.core import virtual_env_manager

    monkeypatch.setattr(subprocess, "run", lambda *a, **k: SimpleNamespace(
        returncode=1, stdout="", stderr="/venv/bin/python3: No module named jupyter"))
    with pytest.raises(FileNotFoundError):
        virtual_env_manager.list_kernelspecs()


@pytest.mark.parametrize("timing", ["%%timeit -n1 -r1 prediction = 42\nassert prediction == 42",
                                    "%timeit -n1 -r1 prediction = 42",
                                    "%%timeit -n1 -r1\n%time prediction = 42"])  # a magic inside it
def test_notebook_runner_keeps_timeit_assignments_out_of_the_notebook(tmp_path, timing):
    """IPython times code inside a function: its assignments never reach the notebook."""
    cells = ["prediction = -1", timing, "assert prediction == 42, 'BAD PREDICTION'"]
    result = _run_notebook(tmp_path, "", cells=cells)
    assert result.returncode == 1 and "BAD PREDICTION" in result.stdout, result.stdout


def test_health_warns_when_jupyter_cannot_list_kernels(monkeypatch):
    import subprocess
    from tito.commands.system import health

    def hangs():
        raise subprocess.TimeoutExpired("jupyter", 10)
    monkeypatch.setattr(health, "list_kernelspecs", hangs)
    status, detail, _ = health.HealthCommand(CLIConfig.from_project_root(Path.cwd()))._check_jupyter_kernel()
    assert "⚠️" in status and "TimeoutExpired" in detail  # ⚠️ is what makes it an issue (exit 1)


@pytest.mark.parametrize("returncode, verdict, certified", [
    (0, {"ok": True}, True),
    (1, {"ok": True}, False),   # the process failed after writing a success verdict
    (0, {"ok": 1}, False),      # only a JSON true counts
    (0, None, False),           # no verdict: the process ended early
    (0, [1], False),            # not a verdict the runner writes
    (0, {"ok": False, "test": "test_unit_x", "error": "AssertionError"}, False),
])
def test_completion_certifies_only_a_clean_exit_with_an_ok_verdict(returncode, verdict, certified):
    from tito.commands.module.workflow import ModuleWorkflowCommand

    result = SimpleNamespace(returncode=returncode, stdout="✅ test_unit_x\n❌ printed by the notebook\n", stderr="")
    tests = ModuleWorkflowCommand._inline_test_results(None, result, verdict)
    assert all(t["passed"] for t in tests) is certified, tests
