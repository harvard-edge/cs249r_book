"""The render audit, with a stand-in for the script that builds the chapters."""

import json

import pytest

from binder.tools.audit.math_render.audit_math_rendering import visible_text_from_html
from binder.topics.math.render_audit import _REPORT, _SCRIPT, CHECK

LEAK = {"pattern": "backslash-cmd", "match": "\\times", "context": "2 \\times 3"}


def chapter(error=None, leaks=()):
    return {"qmd_path": "books/vol1/a.qmd", "error": error, "leaks": list(leaks)}


# fmt: off
CASES = {
    "clean": ([chapter()], []),
    "leaks": ([chapter(leaks=[LEAK, LEAK])], [
        ("render_audit_leaks", "readers see '\\\\times' as text (backslash-cmd, 2 times)")]),
    "not built": ([chapter(error="build\n timed out")], [
        ("render_audit_failed", "not checked: build timed out")]),
}
# fmt: on


def write_script(root, program):
    script = root / _SCRIPT
    script.parent.mkdir(parents=True, exist_ok=True)
    script.write_text(program, encoding="utf-8")


@pytest.mark.parametrize(("report", "expected"), CASES.values(), ids=CASES)
def test_render_audit(report, expected, tmp_path):
    program = f"""
import sys
from pathlib import Path
Path(sys.argv[2]).write_text({json.dumps(report)!r})
print("Reports written: x")
sys.exit(1)
"""
    write_script(tmp_path, program)
    found = list(CHECK.find_in_repo(tmp_path))
    assert [(f.code, f.message) for _, f in found] == expected
    assert {path for path, _ in found} <= {"books/vol1/a.qmd"}


def test_an_old_report_is_not_read_when_the_script_crashes(tmp_path):
    (tmp_path / _REPORT).write_text(json.dumps([chapter()]), encoding="utf-8")
    write_script(tmp_path, "raise SystemExit('no quarto')\n")
    [(path, found)] = CHECK.find_in_repo(tmp_path)
    assert (path, found.code, found.message) == (
        _SCRIPT,
        "render_audit_failed",
        "not checked: no quarto",
    )


# fmt: off
HIDDEN = [
    r'<div style="display: none;">$$ \newcommand{\X}{\mathbf{x}} $$</div>',
    r'<textarea class="pseudocode" hidden="">$a \gets b$</textarea>',
    r'<span class="math inline">\(<span>a</span> \times b\)</span>',
    r'<div hidden><div>inner</div> \frac</div>',
    r'<img style="display:none" src="x.png">',
    r'<pre>\text</pre>',
]
# fmt: on


@pytest.mark.parametrize("html", HIDDEN)
def test_only_text_that_readers_see_is_searched(html):
    assert visible_text_from_html(f"<p>before</p>{html}<p>after</p>").split() == ["before", "after"]
