"""The filter that lets long inline code break across lines."""

import shutil
from pathlib import Path

import pytest


@pytest.mark.skipif(not shutil.which("quarto"), reason="Quarto CLI is required")
def test_inline_code_wrap_preserves_escaping_and_html_literal_text():
    import html
    import re
    import subprocess

    filter_path = Path(__file__).resolve().parents[3] / "books/shared/filters/inline-code-wrap.lua"
    code = r'package_search(query="pool timeout") a.b x_{a}\b%#&'
    source = f"`{code}`\n"

    def render(format_name, filtered=True):
        command = ["quarto", "pandoc", "--from", "markdown", "--to", format_name]
        if filtered:
            command.extend(["--lua-filter", str(filter_path)])
        return subprocess.run(command, input=source, text=True, capture_output=True, check=True).stdout

    latex = render("latex")
    assert "a.\\allowbreak{}b" in latex
    assert '"pool timeout"' in latex
    assert latex.replace("\\allowbreak{}", "") == render("latex", False).replace("\\ ", " ")
    output_html = render("html")
    literal = re.search(r"<code>(.*?)</code>", output_html).group(1)
    assert html.unescape(literal) == code
    assert output_html == render("html", False)
    source = "`task.grant.permits`{#api.anchor .custom}\n"
    assert render("latex") == render("latex", False)
