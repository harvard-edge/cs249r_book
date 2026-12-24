"""Run the code that the documentation prints but does not execute itself.

Quarto runs ``{python}`` cells when it builds the site. Plain ``python`` blocks and
``mlsysim`` commands are only shown, so nothing else notices when they stop working.
A page is run top to bottom in one namespace, the way a reader would try it.
"""

import re
import shlex
import warnings
from pathlib import Path

import pytest
from typer.testing import CliRunner

from mlsysim.cli.main import app

ROOT = Path(__file__).resolve().parents[2]
PAGES = [ROOT / "README.md", ROOT / "PYPI.md"] + sorted(
    p for p in (ROOT / "docs").rglob("*")
    if p.suffix in {".md", ".qmd"} and not {"_build", "api", ".quarto"} & set(p.relative_to(ROOT / "docs").parts)
)
FENCE = re.compile(r"^```(\{python\}|python|bash)[^\n]*\n(.*?)^```", re.MULTILINE | re.DOTALL)


def _blocks(page, kinds):
    return [(kind, code) for kind, code in FENCE.findall(page.read_text(encoding="utf-8")) if kind in kinds]


WITH_CODE = [p for p in PAGES if _blocks(p, {"python"})]
COMMANDS = [
    (page, line)
    for page in PAGES
    for _, code in _blocks(page, {"bash"})
    for line in code.replace("\\\n", " ").splitlines()
    if line.startswith("mlsysim ")
]


# Commands that the page shows in order to explain their failure.
EXPECTED_EXIT = {
    "mlsysim eval NoSuchModel H100": 1,
    "mlsysim serve Llama3_70B H100 --seq-len 4096 --batch-size 1": 2,
}


def _name(value):
    return str(value.relative_to(ROOT)) if isinstance(value, Path) else None


@pytest.mark.parametrize("page", WITH_CODE, ids=_name)
def test_printed_python_runs(page, tmp_path, monkeypatch):
    # Pages import helpers from docs/scripts, and may write files of their own.
    (tmp_path / "scripts").symlink_to(ROOT / "docs/scripts")
    monkeypatch.syspath_prepend(str(ROOT / "docs/scripts"))
    monkeypatch.chdir(tmp_path)
    space = {"__name__": "__main__"}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for kind, code in _blocks(page, {"python", "{python}"}):
            exec(compile(code, f"{page.name} ({kind} block)", "exec"), space)


@pytest.mark.parametrize("page,line", COMMANDS, ids=lambda v: _name(v) or v)
def test_printed_command_does_what_the_page_says(page, line, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    reference = (ROOT / "docs/cli-reference.qmd").read_text()
    for text in re.findall(r"^```yaml\n(.+?)\n```$", reference, re.MULTILINE | re.DOTALL):
        named = re.match(r"# (\S+\.yaml)\n", text)
        (tmp_path / (named[1] if named else "cluster.yaml")).write_text(text)
    command = shlex.split(line, comments=True)[1:]
    if ">" in command:  # the shell handles the redirect
        command = command[:command.index(">")]
    result = CliRunner().invoke(app, command)
    assert result.exit_code == EXPECTED_EXIT.get(line.strip(), 0), result.output
