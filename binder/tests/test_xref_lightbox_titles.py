"""A Quarto lightbox repeats the visible caption in a plain-text title."""

from html import escape
from pathlib import Path
import sys

SCRIPTS = Path(__file__).resolve().parents[2] / "books" / "shared" / "scripts"
sys.path.insert(0, str(SCRIPTS))

import resolve_cross_references as rcr  # noqa: E402


def test_caption_link_and_plain_lightbox_title(monkeypatch, tmp_path):
    ref = "sec-actuation-authority"
    title = 'Actuation "authority" & timing'
    target = f"other.html#{ref}"
    monkeypatch.setattr(rcr, "get_mappings", lambda: ({ref: target}, {ref: title}))
    monkeypatch.setattr(rcr, "get_principle_numbers", dict)
    raw = (
        f'<a class="lightbox" href="circuit.svg" title="See ?@{ref}.">'
        f'<img src="circuit.svg" alt=\'See ?@{ref}.\'></a>\n'
        f'<figcaption>See <strong>?@{ref}</strong>.</figcaption>'
    )
    expected = (
        f'<a class="lightbox" href="circuit.svg" title="See {escape(title)}.">'
        f'<img src="circuit.svg" alt=\'See {escape(title)}.\'></a>\n'
        f'<figcaption>See <strong><a href="{target}">{escape(title, quote=False)}</a></strong>.</figcaption>'
    )
    page = tmp_path / "chapter.html"
    assert rcr.resolve_cross_references(raw, page, tmp_path) == (expected, 3, [])
    assert rcr.resolve_cross_references(expected, page, tmp_path) == (expected, 0, [])
