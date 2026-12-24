"""Old addresses reach a page that exists. Needs node, as the rules are JavaScript."""

import json
import re
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
RULES = REPO / "site/assets/js/old-addresses.js"
V1_PDF = "/vol1/assets/downloads/Machine-Learning-Systems-Vol1.pdf"
V2_PDF = "/vol2/assets/downloads/Machine-Learning-Systems-Vol2.pdf"


def node(expr: str):
    out = subprocess.run(
        ["node", "-e", f"const r=require({json.dumps(str(RULES))});console.log(JSON.stringify({expr}))"],
        capture_output=True, text=True, check=True)
    return json.loads(out.stdout)


@pytest.mark.parametrize("old,new", [
    ("/assets/downloads/Machine-Learning-Systems.pdf", "/pdf/"),
    ("/Machine-Learning-Systems.pdf", "/pdf/"),
    ("/vol1/assets/do", "/pdf/"),
    ("/vol2/assets/do", "/pdf/"),
    ("/epub", "/pdf/"),
    ("/vol1/assets/downloads/Machine-Learning-Systems-Vol2.pdf", V2_PDF),
    ("/contents/core/introduction/introduction.html", "/vol1/01_introduction/01_introduction.html"),
    ("/contents/core/robust_ai/robust_ai.html", "/vol2/14_robust_ai/14_robust_ai.html"),
    ("/contents/core/some_old_page/some_old_page.html", "/vol1/"),
    ("/contents/core/references.html", "/vol1/backmatter/references.html"),
    ("/contents/labs/raspi/llm/llm.html", "/kits/"),
    ("/vol1/ml_systems/ml_systems.html", "/vol1/02_system_paradigms/02_system_paradigms.html"),
    ("/tinytorch/intro.html", "/tinytorch/preface.html"),
    ("/vol1/backmatter/appendix_dam.html", "/vol1/backmatter/appendix/dam.html"),
    ("/vol2/vol2/backmatter/appendix_c3.html", "/vol2/backmatter/appendix/c3.html"),
    ("/vol3/appendices/app_b_tool_design.html", "/vol3/backmatter/appendix/tool_design.html"),
    ("/vol4/backmatter/studysheets.html", "/vol4/studysheets.html"),
])
def test_old_address_moves(old, new):
    assert node(f"r.resolve({json.dumps(old)})") == new


@pytest.mark.parametrize("path", [
    "/", "/404.html", "/pdf/", "/vol1/", "/no-such-page", "/vol1/no_such_chapter/x.html",
    "/vol1/constructor", "/assets/js/missing.js", "/vol1/assets/images/missing.png",
])
def test_other_addresses_stay_put(path):
    assert node(f"r.resolve({json.dumps(path)})") is None


def test_missing_volume_file_goes_to_the_downloads_page():
    # Never back to itself, which would reload forever.
    assert node(f"r.resolve({json.dumps(V1_PDF)})") == "/pdf/"


def test_every_destination_exists_and_is_final():
    targets = node("[...Object.values(r.CHAPTERS), ...Object.values(r.PAGES),"
                   " '/vol1/frontmatter/about.html','/vol1/shared/frontmatter/socratiq/socratiq.html']")
    for t in sorted(set(targets)):
        assert node(f"r.resolve({json.dumps(t)})") is None, f"{t} would be sent on again"
        m = re.match(r"/(vol\d)/(.+)\.html$", t)
        if m:
            vol, page = m.groups()
            name = page.split("/")[-1]
            src = [REPO / "books" / vol / f"{page}.qmd", REPO / "books" / f"{page}.qmd"]
            tracked = any(p.is_file() for p in src)
            assert tracked, f"{t}: no source page {name}.qmd"


def test_downloads_page_links_every_volume():
    text = (REPO / "site/pdf/index.qmd").read_text()
    for v in range(1, 5):
        for ext in ("pdf", "epub"):
            assert f"https://mlsysbook.ai/vol{v}/assets/downloads/Machine-Learning-Systems-Vol{v}.{ext}" in text
