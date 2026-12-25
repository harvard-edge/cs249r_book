"""Tests for volume-scoped cross-reference resolution, math-in-title normalization,
and render-truth cross-volume / TeX-leak verification.
"""

from __future__ import annotations

from pathlib import Path
import sys

SCRIPTS = Path(__file__).resolve().parents[3] / "books" / "shared" / "scripts"
sys.path.insert(0, str(SCRIPTS))

import resolve_cross_references as rcr  # noqa: E402
import verify_rendered_xrefs as vrx  # noqa: E402


def _make_two_volume_project(tmp_path: Path) -> Path:
    books = tmp_path / "books"
    (books / "vol1" / "backmatter" / "appendix").mkdir(parents=True)
    (books / "vol1" / "16_conclusion").mkdir(parents=True)
    (books / "vol1" / "frontmatter").mkdir(parents=True)
    (books / "vol2" / "backmatter" / "appendix").mkdir(parents=True)
    (books / "vol2" / "17_conclusion").mkdir(parents=True)
    (books / "vol2" / "frontmatter").mkdir(parents=True)
    (books / "shared" / "frontmatter" / "socratiq").mkdir(parents=True)

    (books / "vol1" / "backmatter" / "appendix" / "dam.qmd").write_text(
        "# The D·A·M Taxonomy {#sec-appdx-dam-taxonomy}\n\n## Vol1 Only {#sec-vol1-only}\n",
        encoding="utf-8",
    )
    (books / "vol1" / "16_conclusion" / "16_conclusion.qmd").write_text(
        "# Conclusion {#sec-conclusion}\n", encoding="utf-8"
    )
    (books / "vol2" / "backmatter" / "appendix" / "dam.qmd").write_text(
        "# Single-Machine Foundations {#sec-appdx-dam-taxonomy}\n", encoding="utf-8"
    )
    (books / "vol2" / "17_conclusion" / "17_conclusion.qmd").write_text(
        "# Conclusion {#sec-conclusion}\n", encoding="utf-8"
    )
    (books / "vol2" / "frontmatter" / "_conventions.qmd").write_text(
        "## Book Conventions {#sec-vol2-conventions}\n", encoding="utf-8"
    )
    (books / "vol2" / "frontmatter" / "about.qmd").write_text(
        "# Preface {#sec-about}\n\n{{< include _conventions.qmd >}}\n", encoding="utf-8"
    )
    (books / "shared" / "frontmatter" / "socratiq" / "socratiq.qmd").write_text(
        "# AI Companion {#sec-socratiq}\n", encoding="utf-8"
    )
    return books


def test_volume_scoped_mapping_prevents_vol1_hijacking_vol2(monkeypatch, tmp_path):
    books = _make_two_volume_project(tmp_path)
    (books / "_quarto.yml").write_text(
        "project:\n"
        "  output-dir: _build/html-vol2\n"
        "  render:\n"
        "    - shared/frontmatter/socratiq/socratiq.qmd\n"
        "    - vol2/frontmatter/about.qmd\n"
        "    - vol2/backmatter/appendix/dam.qmd\n"
        "    - vol2/17_conclusion/17_conclusion.qmd\n",
        encoding="utf-8",
    )
    monkeypatch.chdir(books)
    monkeypatch.setattr(rcr, "_MAPPING_CACHE", {})
    monkeypatch.setattr(rcr, "_PRINCIPLE_CACHE", {})
    rcr.set_active_volume(None)

    try:
        # Auto-detected vol2 scope from _quarto.yml
        mapping, titles = rcr.get_mappings()
        assert mapping["sec-appdx-dam-taxonomy"] == "vol2/backmatter/appendix/dam.html#sec-appdx-dam-taxonomy"
        assert titles["sec-appdx-dam-taxonomy"] == "Single-Machine Foundations"
        assert mapping["sec-conclusion"] == "vol2/17_conclusion/17_conclusion.html#sec-conclusion"
        # Foreign vol1-only ID must NOT leak into vol2 build
        assert "sec-vol1-only" not in mapping
        # Shared page from project.render IS mapped
        assert mapping["sec-socratiq"] == "shared/frontmatter/socratiq/socratiq.html#sec-socratiq"
        # Included partial registers on the including page (about.html), not _conventions.html
        assert mapping["sec-vol2-conventions"] == "vol2/frontmatter/about.html#sec-vol2-conventions"

        # Switching to vol1 in the same process must not reuse stale vol2 cache
        rcr.set_active_volume("vol1")
        v1_map, v1_titles = rcr.get_mappings()
        assert v1_map["sec-appdx-dam-taxonomy"] == "vol1/backmatter/appendix/dam.html#sec-appdx-dam-taxonomy"
        assert v1_titles["sec-appdx-dam-taxonomy"] == "The D·A·M Taxonomy"
        assert v1_map["sec-conclusion"] == "vol1/16_conclusion/16_conclusion.html#sec-conclusion"
        assert "sec-vol1-only" in v1_map
    finally:
        rcr.set_active_volume(None)


def test_vol2_preface_resolves_local_appendix_and_conclusion(monkeypatch, tmp_path):
    books = _make_two_volume_project(tmp_path)
    monkeypatch.chdir(books)
    monkeypatch.setattr(rcr, "_MAPPING_CACHE", {})
    rcr.set_active_volume("vol2")
    try:
        build_dir = books / "_build" / "html-vol2"
        page = build_dir / "vol2" / "frontmatter" / "about.html"
        raw = (
            "<p>See <strong>?@sec-appdx-dam-taxonomy</strong> and "
            "<strong>?@sec-conclusion</strong>.</p>"
        )
        out, fixed, unmapped = rcr.resolve_cross_references(raw, page, build_dir)
        assert fixed == 2
        assert unmapped == []
        assert "../backmatter/appendix/dam.html#sec-appdx-dam-taxonomy" in out
        assert "Single-Machine Foundations" in out
        assert "../17_conclusion/17_conclusion.html#sec-conclusion" in out
        assert "vol1/" not in out
    finally:
        rcr.set_active_volume(None)


def test_math_and_notation_registry_title_normalization(capsys):
    assert (
        rcr._extract_heading_text("## The C$^3$ Taxonomy and Foundations of Scale {#sec-c3}")
        == "The C³ Taxonomy and Foundations of Scale"
    )
    assert (
        rcr._extract_heading_text("### C$^{3}$ Intersections {#sec-c3-int}")
        == "C³ Intersections"
    )
    assert (
        rcr._extract_heading_text(
            r"### Quintic splines and $\DifferentiabilityClass^2$ boundary matching {#sec-planning-quintic-splines}"
        )
        == "Quintic splines and C² boundary matching"
    )
    assert (
        rcr._extract_heading_text(
            "### The C$^2$ stopping suffix and jerk-limited braking {#sec-planning-c2-stopping-suffix}"
        )
        == "The C² stopping suffix and jerk-limited braking"
    )
    assert (
        rcr._extract_heading_text(
            r"### The $(\PrivacyBudget, \PrivacyAdditiveSlack)$-differential privacy formulation {#sec-dp}"
        )
        == "The (ε, δ)-differential privacy formulation"
    )
    # Escaped currency and existing glyphs remain intact
    assert rcr._to_visible_title_text(r"Cost at \$5 for $2 \times 4$ nodes") == "Cost at $5 for 2 × 4 nodes"
    # Unknown macro logs a warning on stderr instead of failing silently
    rcr._to_visible_title_text(r"Heading with $\TotallyFakeMacro$ here")
    assert r"\TotallyFakeMacro" in capsys.readouterr().err


def test_verify_rendered_xrefs_catches_cross_volume_hijack_and_tex_leaks(tmp_path):
    build = tmp_path / "html-vol2"
    (build / "vol2" / "frontmatter").mkdir(parents=True)
    (build / "vol2" / "backmatter" / "appendix").mkdir(parents=True)

    (build / "vol2" / "backmatter" / "appendix" / "dam.html").write_text(
        '<html><body><h1 id="sec-appdx-dam-taxonomy">Single-Machine Foundations</h1></body></html>',
        encoding="utf-8",
    )
    (build / "vol2" / "frontmatter" / "about.html").write_text(
        "<html><body>"
        # Valid local crossref
        '<p><a href="../backmatter/appendix/dam.html#sec-appdx-dam-taxonomy">Single-Machine Foundations</a></p>'
        # Valid cross-volume footer link (no crossref fragment)
        '<footer><a href="../vol1/">Volume I</a></footer>'
        # Hijacked cross-volume crossref (must fail)
        '<p><a href="../../vol1/backmatter/appendix/dam.html#sec-appdx-dam-taxonomy">The D·A·M Taxonomy</a></p>'
        # Raw TeX / caret leaks inside resolved anchor text (must fail)
        '<p><a href="../backmatter/appendix/dam.html#sec-c3">The C^3 Taxonomy</a></p>'
        '<p><a href="../backmatter/appendix/dam.html#sec-c2">The \\DifferentiabilityClass^2 stop</a></p>'
        "</body></html>",
        encoding="utf-8",
    )

    broken, leaked = vrx.scan_broken_xref_links(build)
    assert len(broken) == 1
    assert "vol1/backmatter/appendix/dam.html" in broken[0][2]
    assert len(leaked) == 2
    leaked_texts = {item[3] for item in leaked}
    assert "The C^3 Taxonomy" in leaked_texts
    assert r"The \DifferentiabilityClass^2 stop" in leaked_texts


def test_a_build_of_one_chapter_may_link_to_chapters_it_left_out(tmp_path, monkeypatch):
    source = tmp_path / "vol1" / "02_b" / "02_b.qmd"
    source.parent.mkdir(parents=True)
    source.write_text("# B\n", encoding="utf-8")
    monkeypatch.setattr(vrx, "BOOKS", tmp_path)
    links = (
        '<a href="../02_b/02_b.html#sec-b">B</a><a href="../03_c/03_c.html#sec-c">C</a>'
        '<a href="../../../vol2/02_b/02_b.html#sec-b">Other volume</a>'
    )

    def broken(build):
        page = build / "vol1" / "01_a" / "01_a.html"
        page.parent.mkdir(parents=True)
        page.write_text(links, encoding="utf-8")
        return [href for _, _, href, _ in vrx.scan_broken_xref_links(build)[0]]

    b, c = "../02_b/02_b.html#sec-b", "../03_c/03_c.html#sec-c"
    other = "../../../vol2/02_b/02_b.html#sec-b"
    assert broken(tmp_path / "_build" / "html-vol1" / "chapters" / "01_a") == [c, other]
    assert broken(tmp_path / "whole" / "html-vol1") == [b, c, other]


def test_title_survives_a_computed_value_in_the_caption(tmp_path):
    """Captions print values with `{python} ...`, whose brace must not end the attributes."""
    chapter = tmp_path / "vol1" / "01_intro" / "01_intro.qmd"
    chapter.parent.mkdir(parents=True)
    chapter.write_text('::: {#fig-power fig-cap="**The Power Path**: Draws `{python} Rack.power_str` at peak."}\n:::\n')
    _, titles = rcr.build_qmd_mapping([(tmp_path / "vol1", tmp_path)])
    assert titles["fig-power"] == "The Power Path"


def test_cross_part_principle_anchor_rewrites_href_and_global_number(monkeypatch, tmp_path):
    """Lua website-mode `#pri-X` links with stale local numbers must rewrite to target page + global number."""
    books = tmp_path / "books"
    (books / "vol1").mkdir(parents=True)
    parts = books / "vol2" / "parts"
    parts.mkdir(parents=True)
    (parts / "fleet_principles.qmd").write_text(
        "::: {#pri-p1 .callout-principle}\n:::\n"
        "::: {#pri-p2 .callout-principle}\n:::\n"
        "::: {#pri-p3 .callout-principle}\n:::\n"
        "::: {#pri-p4 .callout-principle}\n:::\n"
        "::: {#pri-alpha-beta-model .callout-principle}\n:::\n",
        encoding="utf-8",
    )
    (parts / "distributed_ml_principles.qmd").write_text(
        "::: {#pri-fleet-law .callout-principle}\n:::\n"
        "::: {#pri-allreduce .callout-principle}\n:::\n",
        encoding="utf-8",
    )
    monkeypatch.chdir(books)
    monkeypatch.setattr(rcr, "_MAPPING_CACHE", {})
    monkeypatch.setattr(rcr, "_PRINCIPLE_CACHE", {})
    rcr.set_active_volume("vol2")
    try:
        build_dir = books / "_build" / "html-vol2"
        page = build_dir / "vol2" / "parts" / "distributed_ml_principles.html"
        raw = (
            '<p>Cross-part: (principle <a href="#pri-alpha-beta-model">3</a>). '
            'Same-part stale num: (principle <a href="#pri-fleet-law">1</a>).</p>'
        )
        out, fixed, unmapped = rcr.resolve_cross_references(raw, page, build_dir)
        assert unmapped == []
        assert fixed == 2
        assert '<a href="fleet_principles.html#pri-alpha-beta-model">5</a>' in out
        assert '<a href="#pri-fleet-law">6</a>' in out
    finally:
        rcr.set_active_volume(None)
