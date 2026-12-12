"""Check local member links against the HTML page they actually reference."""

import importlib.util
from pathlib import Path

SCRIPT = Path(__file__).parents[2] / "docs" / "scripts" / "check_api_links.py"
SPEC = importlib.util.spec_from_file_location("check_api_links", SCRIPT)
CHECK = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(CHECK)


def test_rendered_members_resolve_on_the_destination_page(tmp_path):
    api = tmp_path / "api"
    api.mkdir()
    (api / "index.html").write_text('<a href="result.html#mlsysim.Result.itl">ITL</a>')
    result = api / "result.html"
    result.write_text('<span id="mlsysim.Result.itl"></span>')
    (tmp_path / "guide.html").write_text(
        '<span id="mlsysim.Result.itl"></span>'
        '<a href="api/result.html#mlsysim.Result.itl">result</a>'
        '<a href="https://elsewhere.example/#mlsysim.Other">external</a>'
    )
    site_url = "https://example.org/mlsysim/"
    assert CHECK.check_rendered(tmp_path, site_url) == (2, [])
    result.write_text('<span id="old-anchor"></span>')
    checked, failures = CHECK.check_rendered(tmp_path, site_url)
    assert checked == len(failures) == 2
    assert set(failures) == {
        "api/index.html: result.html#mlsysim.Result.itl",
        "guide.html: api/result.html#mlsysim.Result.itl",
    }
