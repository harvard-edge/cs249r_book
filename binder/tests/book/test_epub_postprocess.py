from pathlib import Path
import sys

import pytest


SCRIPTS = Path(__file__).resolve().parents[3] / "books" / "shared" / "scripts"
sys.path.insert(0, str(SCRIPTS))

from epub_postprocess import (  # noqa: E402
    add_version,
    declare_nav_mathml_property,
    sanitize_xml_for_epubcheck,
)


def _write_epub_manifest(tmp_path, properties, nav_body):
    epub_dir = tmp_path / "EPUB"
    epub_dir.mkdir()
    (epub_dir / "nav.xhtml").write_text(nav_body, encoding="utf-8")
    (epub_dir / "content.opf").write_text(
        f'<package><manifest><item id="nav" href="nav.xhtml" '
        f'media-type="application/xhtml+xml" properties="{properties}"/>'
        f'</manifest></package>',
        encoding="utf-8",
    )


def _opf(tmp_path):
    return (tmp_path / "EPUB" / "content.opf").read_text(encoding="utf-8")


def test_declare_nav_mathml_property_adds_when_nav_contains_mathml(tmp_path):
    _write_epub_manifest(
        tmp_path,
        "nav",
        '<html xmlns="http://www.w3.org/1999/xhtml"><body><math></math></body></html>',
    )

    assert declare_nav_mathml_property(tmp_path) == 1
    assert 'properties="nav mathml"' in _opf(tmp_path)


def test_declare_nav_mathml_property_removes_stale_mathml(tmp_path):
    _write_epub_manifest(
        tmp_path,
        "nav mathml",
        '<html xmlns="http://www.w3.org/1999/xhtml"><body>No math here</body></html>',
    )

    assert declare_nav_mathml_property(tmp_path) == 1
    assert 'properties="nav"' in _opf(tmp_path)
    assert "mathml" not in _opf(tmp_path)


def test_declare_nav_mathml_property_keeps_correct_mathml(tmp_path):
    _write_epub_manifest(
        tmp_path,
        "nav mathml",
        '<html xmlns="http://www.w3.org/1999/xhtml"><body><math></math></body></html>',
    )

    assert declare_nav_mathml_property(tmp_path) == 0
    assert 'properties="nav mathml"' in _opf(tmp_path)


def test_sanitize_xml_removes_textless_nav_link_only(tmp_path):
    epub_dir = tmp_path / "EPUB"
    epub_dir.mkdir()
    nav_path = epub_dir / "nav.xhtml"
    nav_path.write_text(
        '<nav><ol><li id="empty"><a href="text/ch001.xhtml#section" /></li>'
        '<li id="named"><a href="text/ch002.xhtml#chapter">Chapter</a></li>'
        '</ol></nav>',
        encoding="utf-8",
    )

    counts = sanitize_xml_for_epubcheck(tmp_path)
    nav = nav_path.read_text(encoding="utf-8")

    assert counts["empty_nav_links"] == 1
    assert 'id="empty"' not in nav
    assert '<a href="text/ch002.xhtml#chapter">Chapter</a>' in nav


def test_sanitize_xml_transfers_quarto_float_alt_before_wrapper_cleanup(tmp_path):
    text_dir = tmp_path / "EPUB" / "text"
    text_dir.mkdir(parents=True)
    chapter = text_dir / "chapter.xhtml"
    chapter.write_text(
        '<html xmlns="http://www.w3.org/1999/xhtml"><body>'
        '<div class="quarto-float quarto-figure" alt="Robot diagram">'
        '<figure><div><img src="robot.svg" alt="" /></div></figure></div>'
        '<div class="other" alt="Other description">Text</div>'
        '</body></html>',
        encoding="utf-8",
    )

    counts = sanitize_xml_for_epubcheck(tmp_path)
    output = chapter.read_text(encoding="utf-8")

    assert counts["figure_alt_transferred"] == 1
    assert '<img src="robot.svg" alt="Robot diagram" />' in output
    assert '<div class="quarto-float quarto-figure">' in output
    assert 'aria-label="Other description"' in output
    assert ' alt="Robot diagram"' not in output.split('<img')[0]


def _write_title_page(tmp_path, date_line='<p class="date">December 24, 2026</p>'):
    text = tmp_path / "EPUB" / "text"
    text.mkdir(parents=True)
    (text / "title_page.xhtml").write_text(f"<section>{date_line}</section>", encoding="utf-8")
    (tmp_path / "EPUB" / "content.opf").write_text("<package><metadata></metadata></package>", encoding="utf-8")
    return text / "title_page.xhtml"


def test_release_epub_shows_its_version(tmp_path, monkeypatch):
    monkeypatch.setenv("BOOK_VERSION_VOL1", "vol1-v0.8.4")
    page = _write_title_page(tmp_path)
    assert add_version(tmp_path, "Machine-Learning-Systems-Vol1.epub") == "Version 0.8.4"
    text = page.read_text(encoding="utf-8")
    assert "Version 0.8.4" in text and "still being written" not in text and 'class="date"' not in text
    assert '<meta property="schema:version">Version 0.8.4</meta>' in _opf(tmp_path)


def test_draft_epub_says_it_is_a_draft(tmp_path, monkeypatch):
    monkeypatch.setenv("BOOK_VERSION_VOL4", "")
    monkeypatch.setattr("write_edition.latest_tag", lambda vol: "")
    monkeypatch.setattr("write_edition.draft_label", lambda _index: "Draft 0.1.0, not yet released")
    page = _write_title_page(tmp_path)
    add_version(tmp_path, "Machine-Learning-Systems-Vol4.epub")
    text = page.read_text(encoding="utf-8")
    assert "not yet released" in text and "still being written" in text


def test_open_preview_epub_shows_version(tmp_path, monkeypatch):
    monkeypatch.setenv("BOOK_VERSION_VOL4", "")
    monkeypatch.setattr("write_edition.latest_tag", lambda vol: "")
    page = _write_title_page(tmp_path)
    assert add_version(tmp_path, "Machine-Learning-Systems-Vol4.epub") == "Version 0.1.0 (Open Preview)"
    text = page.read_text(encoding="utf-8")
    assert "Version 0.1.0 (Open Preview)" in text and "still being written" not in text


def test_epub_without_a_place_for_the_version_fails(tmp_path):
    _write_title_page(tmp_path, date_line="")
    with pytest.raises(ValueError):
        add_version(tmp_path, "Machine-Learning-Systems-Vol1.epub")
