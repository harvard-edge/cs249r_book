"""The EPUB checks report what readers refuse, and the repair changes nothing else."""

import json
import os
import subprocess
import zipfile

import pytest

from binder.cli.commands._epub import check_built, check_sources
from binder.cli.core.epub import newest_epubs
from binder.topics.check import Page
from binder.topics.epub import epubcheck, reader_support, source
from binder.topics.epub.format import repaired

BAD_SVG = (
    '<svg aria-label="Loss\x03curve">\n<marker id="a"></marker>\n<marker id="a"></marker></svg>'
)
BAD_BIB = "@misc{k,\n  url = {https://example.org/a\\_b\\%20<1>},\n  doi = {10.1000/a\\_b}\n}\n"


def codes(name, text):
    return [(finding.line, finding.code) for finding in source.CHECK.find(Page(name, text))]


def test_mistakes_in_a_figure():
    assert codes("a.svg", BAD_SVG) == [(1, "svg-c0"), (3, "svg-dupe-marker")]


def test_mistakes_in_a_bibliography_but_not_in_a_bare_doi():
    assert codes("a.bib", BAD_BIB) == [
        (2, "bib-url-escape-underscore"),
        (2, "bib-url-escape-percent"),
        (2, "bib-url-raw-angle"),
    ]


def test_web_only_parts_of_a_chapter():
    """In 2026-12, four web-only blocks and one open tag made GitHub refuse all four EPUBs."""
    style = "```{=html}\n<style>\na { color: red; }\n</style>\n```\n"
    assert codes("a.qmd", style) == [(2, "qmd-web-only-tag")]
    assert codes("a.qmd", f'::: {{.content-visible when-format="html"}}\n{style}:::\n') == [
        (3, "qmd-web-only-tag")
    ]
    assert codes("a.qmd", f'::: {{.content-visible when-format="html:js"}}\n{style}:::\n') == []
    assert codes("a.qmd", '```{=html}\n<svg width="0">\n</svg>\n```\n') == [
        (2, "qmd-web-only-tag")
    ]
    assert codes("a.qmd", "```python\n<style>\n<wbr>\n```\n") == []


def test_open_breaks_in_a_chapter():
    text = 'a/<wbr>b\nc/<wbr/>d, `<wbr>`, and <br>\n<br aria-hidden="true"> <br class="a"/>\n'
    assert codes("a.qmd", text) == [(1, "qmd-open-break"), (3, "qmd-open-break")]


def test_repair_removes_only_the_mistakes():
    assert repaired("a.svg", BAD_SVG) == (
        '<svg aria-label="Losscurve">\n<marker id="a"></marker>\n</svg>'
    )
    assert repaired("a.bib", BAD_BIB) == BAD_BIB.replace(r"a\_b\%20<1>", "a_b%20%3C1%3E")
    good = '<svg aria-label="Loss">\n\n\n\n</svg>'
    assert repaired("a.svg", good) == good
    assert repaired("a.qmd", "a/<wbr>b") == "a/<wbr>b"


def test_sources_leave_out_generated_files(tmp_path):
    """In 2026-09, old copies in Quarto's cache stopped every local EPUB build."""
    books = tmp_path / "books"
    for name in (
        ".quarto/_freeze/vol1/ch/mediabag/a.svg",
        "_build/html-vol1/a.svg",
        "vol1/ch/ch_files/figure-html/a.svg",
        "vol1/ch/images/a.svg",
    ):
        (books / name).parent.mkdir(parents=True, exist_ok=True)
        (books / name).write_text(BAD_SVG)
    result = check_sources(tmp_path)
    assert result.files_checked == 1
    assert {issue.file for issue in result.issues} == {"books/vol1/ch/images/a.svg"}

    assert check_sources(tmp_path, fix=True).passed
    assert (books / "_build/html-vol1/a.svg").read_text() == BAD_SVG


def test_an_unreadable_source_fails(tmp_path):
    (tmp_path / "books").mkdir()
    (tmp_path / "books/a.svg").write_bytes(b"\xff\xfe")
    assert [i.code for i in check_sources(tmp_path, fix=True).issues] == ["checker_error"]


@pytest.fixture
def epub(tmp_path):
    path = tmp_path / "Book.epub"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("E/a.css", ":root {\n  --ink: #333;\n}\np { color: var(--ink); }")
        archive.writestr(
            "E/a.xhtml",
            '<link href="https://example.org/a.css"/>\n<a href="https://example.org">fine</a>\n'
            '<img src="//example.org/a.png"/><img src="../a.png"/>',
        )
    return path


def test_what_older_readers_do_not_support(epub, tmp_path):
    result = check_built(reader_support.CHECK, [epub], tmp_path)
    assert [(i.file, i.line, i.code) for i in result.issues] == [
        ("Book.epub!E/a.css", 2, "smoke-css-custom-property-decl"),
        ("Book.epub!E/a.css", 4, "smoke-css-custom-property-use"),
        ("Book.epub!E/a.xhtml", 3, "smoke-external-resource"),
        ("Book.epub!E/a.xhtml", 1, "smoke-external-resource"),
    ]


def test_a_file_that_is_not_a_zip(tmp_path):
    (tmp_path / "a.epub").write_text("no")
    result = check_built(reader_support.CHECK, [tmp_path / "a.epub"], tmp_path)
    assert [i.code for i in result.issues] == ["smoke-bad-zip"]


def run_with(monkeypatch, stdout, returncode=1):
    monkeypatch.setattr(epubcheck, "command", lambda: ["epubcheck"])
    done = subprocess.CompletedProcess([], returncode, stdout, "java failed")
    monkeypatch.setattr(epubcheck.subprocess, "run", lambda *args, **kwargs: done)


def test_epubcheck_report(epub, tmp_path, monkeypatch):
    messages = [
        {
            "severity": "FATAL",
            "ID": "RSC-016",
            "message": "bad XML",
            "locations": [{"path": "E/a.xhtml", "line": 4}, {"path": "E/b.xhtml", "line": -1}],
        },
        {"severity": "WARNING", "ID": "OPF-1", "message": "odd", "locations": []},
        {"severity": "USAGE", "ID": "ACC-1", "message": "advice"},
    ]
    run_with(monkeypatch, "epubcheck v5\n" + json.dumps({"messages": messages}))
    result = check_built(epubcheck.CHECK, [epub], tmp_path)
    assert [(i.file, i.line, i.code, i.severity) for i in result.issues] == [
        ("Book.epub!E/a.xhtml", 4, "RSC-016", "error"),
        ("Book.epub!E/b.xhtml", 0, "RSC-016", "error"),
        ("Book.epub", 0, "OPF-1", "warning"),
    ]


def test_epubcheck_that_does_not_work_fails(epub, tmp_path, monkeypatch):
    run_with(monkeypatch, "")
    (issue,) = check_built(epubcheck.CHECK, [epub], tmp_path).issues
    assert (issue.code, issue.context) == ("epubcheck-invocation-error", "java failed")
    run_with(monkeypatch, '{"messages": []}')
    (issue,) = check_built(epubcheck.CHECK, [epub], tmp_path).issues
    assert "reported no fault" in issue.message
    monkeypatch.setattr(epubcheck, "command", lambda: None)
    (issue,) = check_built(epubcheck.CHECK, [epub], tmp_path).issues
    assert issue.code == "epubcheck-missing"


def test_github_shows_findings_unless_the_output_is_json(epub, tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("GITHUB_ACTIONS", "true")
    check_built(reader_support.CHECK, [epub], tmp_path, quiet=True)
    assert capsys.readouterr().out == ""
    check_built(reader_support.CHECK, [epub], tmp_path)
    first = capsys.readouterr().out.splitlines()[0]
    assert first.startswith("::error file=Book.epub,line=2,title=smoke-css-custom-property-decl::")


def test_newest_epub_of_each_volume(tmp_path):
    for index, name in enumerate(("epub-vol1/new", "epub-vol1/old", "epub-vol2/only")):
        file = tmp_path / "_build" / f"{name}.epub"
        file.parent.mkdir(parents=True, exist_ok=True)
        file.touch()
        os.utime(file, (1000 - index, 1000 - index))
    assert [f.stem for f in newest_epubs(tmp_path)] == ["new", "only"]
    assert [f.stem for f in newest_epubs(tmp_path, ["vol2", "vol3"])] == ["only"]
