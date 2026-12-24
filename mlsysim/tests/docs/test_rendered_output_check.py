"""The site build must notice warnings and raw objects in published output."""

import importlib.util
from pathlib import Path

import pytest

SCRIPT = Path(__file__).parents[2] / "docs" / "scripts" / "check_rendered_output.py"
SPEC = importlib.util.spec_from_file_location("check_rendered_output", SCRIPT)
CHECK = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(CHECK)


@pytest.mark.parametrize("line", [
    "x.py:3: UserWarning: Precision not found", "Traceback (most recent call last)",
    "ttft=Quantity(5, 'ms')", "Metadata(provenance=None)",
])
def test_unwanted_output_is_reported(tmp_path, line):
    (tmp_path / "page.html").write_text(f'<div class="cell-output cell-output-stdout"><pre><code>{line}</code></pre></div>')
    assert CHECK.check_pages(tmp_path)[1] == [f"page.html: {line}"]


def test_code_and_prose_may_mention_them(tmp_path):
    (tmp_path / "page.html").write_text(
        '<div class="cell-output"><br><p>5 ms</p></div><pre class="sourceCode">Quantity(5)</pre><p>A UserWarning: read it.</p>')
    assert CHECK.check_pages(tmp_path) == (1, [])
