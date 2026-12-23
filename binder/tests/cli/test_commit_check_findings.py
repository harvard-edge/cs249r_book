"""A commit that breaks a rule is stopped, also when the damage is in a page it did not touch."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

from commit_checks import by_name_of, run_precommit, validate_command


def test_finds_prose_contractions_and_abbreviations(
    tmp_path: Path, capsys
) -> None:
    books = tmp_path / "books"
    vol1_ch = books / "vol1" / "01_intro" / "01_intro.qmd"
    vol4_ch = books / "vol4" / "01_case" / "01_case.qmd"
    for p in (vol1_ch, vol4_ch):
        p.parent.mkdir(parents=True, exist_ok=True)

    # Contraction + bare ETL in vol1
    vol1_ch.write_text("# Introduction\n\nThis system can't skip ETL pipelines.\n", encoding="utf-8")
    ok, summary = run_precommit(tmp_path, capsys, "--group", "prose", str(vol1_ch))
    assert ok is False
    by_name = by_name_of(summary)
    assert by_name["contractions"]["files_checked"] == 1
    assert any(i["code"] == "contractions" for i in by_name["contractions"]["issues"])
    assert by_name["abbreviation-first-use"]["files_checked"] == 1
    assert any(
        i["code"] == "abbreviation-first-use"
        for i in by_name["abbreviation-first-use"]["issues"]
    )

    # The abbreviation check covers every volume
    vol4_ch.write_text("# Case Study\n\nBare ETL appears here.\n", encoding="utf-8")
    _, summary4 = run_precommit(tmp_path, capsys, "--group", "prose", str(vol4_ch))
    by_name4 = by_name_of(summary4)
    assert by_name4["abbreviation-first-use"]["files_checked"] == 1
    assert len(by_name4["abbreviation-first-use"]["issues"]) == 1


def test_finds_refs_math_code_figures(tmp_path: Path, capsys) -> None:
    books = tmp_path / "books"
    ch = books / "vol1" / "01_intro" / "01_intro.qmd"
    ch.parent.mkdir(parents=True)
    ch.write_text(
        "# Introduction\n\n"
        "See Section 99 and Chapter 99 for background.\n\n"
        "```{=latex}\n"
        "[@foo2024]\n"
        "```\n\n"
        "Broken math $x + 1 without closing dollar.\n\n"
        "![Missing image](images/missing_asset.png){#fig-miss}\n\n"
        "```{python}\n"
        "y = 1 / 0\n"
        "```\n",
        encoding="utf-8",
    )

    ok, summary = run_precommit(
        tmp_path,
        capsys,
        "--group", "refs",
        "--group", "math",
        "--group", "code",
        "--group", "figures",
        "--group", "images",
        str(ch),
    )
    assert ok is False
    by_name = by_name_of(summary)
    assert by_name["refs"]["passed"] is False
    assert by_name["unlinked-prose-refs"]["passed"] is False
    assert by_name["latex-balance"]["passed"] is False
    assert by_name["python-echo"]["passed"] is False
    assert by_name["exec"]["passed"] is False
    assert by_name["missing-image-files"]["passed"] is False


def test_finds_pdf_entry_numbering_unfiltered_raw_qmds(tmp_path: Path, capsys) -> None:
    books = tmp_path / "books"
    entry = books / "vol1" / "index.qmd"
    entry.parent.mkdir(parents=True)
    entry.write_text("---\ntitle: Volume I\nnumber-sections: false\n---\n\nLanding.\n", encoding="utf-8")

    ok, summary = run_precommit(tmp_path, capsys, "--group", "structure", str(entry))
    assert ok is False
    by_name = by_name_of(summary)
    res = by_name["pdf-entry-numbering"]
    assert res["files_checked"] == 1
    assert any(i["code"] == "pdf_entry_number_sections_off" for i in res["issues"])


def test_finds_corpus_global_labels_duplicates(tmp_path: Path, capsys) -> None:
    books = tmp_path / "books"
    ch1 = books / "vol1" / "01_intro" / "01_intro.qmd"
    ch2 = books / "vol2" / "01_scale" / "01_scale.qmd"
    for p in (ch1, ch2):
        p.parent.mkdir(parents=True, exist_ok=True)
    ch1.write_text("# Ch 1\n\n![Cap](a.png){#fig-dup-id}\n\nSee @fig-dup-id.\n", encoding="utf-8")
    ch2.write_text("# Ch 2\n\n![Cap](b.png){#fig-dup-id}\n\nSee @fig-dup-id.\n", encoding="utf-8")

    # Stage ONLY ch2; CORPUS_GLOBAL labels:duplicates must catch cross-volume collision
    ok, summary = run_precommit(tmp_path, capsys, "--group", "labels", str(ch2))
    assert ok is False
    by_name = by_name_of(summary)
    assert by_name["duplicate-labels"]["passed"] is False
    assert any(
        "fig-dup-id" in i["message"] or i["code"] == "duplicate_label"
        for i in by_name["duplicate-labels"]["issues"]
    )


def test_a_chapter_edit_checks_only_the_sources_of_that_chapter(tmp_path: Path, capsys) -> None:
    books = tmp_path / "books"
    edited = books / "vol1" / "01_intro" / "01_intro.qmd"
    other = books / "vol4" / "01_case" / "01_case.qmd"
    for page in (edited, other):
        page.parent.mkdir(parents=True, exist_ok=True)
        page.write_text("::: {.callout-war-story}\nIt fell.\n:::\n\nsource: x.\n", encoding="utf-8")
    (books / "references.bib").write_text("@misc{a2020,\n  title = {A},\n}\n", encoding="utf-8")

    ok, summary = run_precommit(tmp_path, capsys, "--group", "sources", str(edited))
    assert ok is False
    by_name = by_name_of(summary)
    for name, code in (("sources", "lowercase_sources"), ("case-studies", "no-citation")):
        assert by_name[name]["files_checked"] == 1
        assert [issue["code"] for issue in by_name[name]["issues"]] == [code]


def test_finds_volume_local_margin_pointers_and_index_checks(
    tmp_path: Path, capsys
) -> None:
    books = tmp_path / "books"
    ch1 = books / "vol1" / "01_intro" / "01_intro.qmd"
    ch2 = books / "vol1" / "02_arch" / "02_arch.qmd"
    for p in (ch1, ch2):
        p.parent.mkdir(parents=True, exist_ok=True)

    # ch1 deleted {#sec-home} and \index{Roofline}, and introduces plural \index{Kernels}
    ch1.write_text(
        "# Ch 1\n\n"
        "## Renamed {#sec-other}\n\n"
        "Text with \\index{Kernels} and \\index{Kernel}.\n",
        encoding="utf-8",
    )
    ch2.write_text(
        "# Ch 2\n\n"
        "::: {.column-margin .margin-pointer}\n"
        "↩ Concept is established in @sec-home.\n"
        ":::\n\n"
        "Cross-ref \\index{Bound|see{Roofline}}.\n",
        encoding="utf-8",
    )

    # Stage ONLY ch1: VOLUME_LOCAL checks must catch breakages in sibling ch2
    ok, summary = run_precommit(
        tmp_path, capsys, "--group", "refs", "--group", "index", str(ch1)
    )
    assert ok is False
    by_name = by_name_of(summary)
    assert any(i["code"] == "margin-pointer" for i in by_name["margin-pointers"]["issues"])
    assert any(i["code"] == "xref_unresolved" for i in by_name["index-xref-resolves"]["issues"])
    assert any(i["code"] == "plural_duplicates" for i in by_name["index-anti-patterns"]["issues"])


def test_finds_svg_xml_and_currency_on_svg_only(tmp_path: Path, capsys) -> None:
    books = tmp_path / "books"
    svg = books / "vol1" / "01_intro" / "images" / "bad.svg"
    svg.parent.mkdir(parents=True)
    svg.write_text("<svg><text>Cost is 100 USD</text><unclosed></svg>\n", encoding="utf-8")

    # Currency check inside pre-commit catches literal USD in SVGs
    ok, summary = run_precommit(tmp_path, capsys, str(svg))
    assert ok is False
    by_name = by_name_of(summary)
    assert any(i["code"] == "currency_usd_literal" for i in by_name["currency"]["issues"])

    # Specialized book-check-images hook catches malformed SVG XML
    cmd = validate_command(tmp_path)
    img_ok = cmd.run(["images", "--scope", "formats", "--scope", "svg-xml", "--json"])
    img_summary = json.loads(capsys.readouterr().out)
    assert img_ok is False
    img_by_name = by_name_of(img_summary)
    assert any(i["code"] == "svg_xml_error" for i in img_by_name["svg-xml"]["issues"])


def test_finds_stray_dataset_file_caught(tmp_path: Path, capsys) -> None:
    books = tmp_path / "books"
    stray = books / "vol1" / "01_intro" / "stray_metrics.csv"
    stray.parent.mkdir(parents=True)
    stray.write_text("x,y\n1,2\n", encoding="utf-8")

    ok, summary = run_precommit(tmp_path, capsys, "--group", "figures", str(stray))
    assert ok is False
    by_name = by_name_of(summary)
    assert any(
        i["code"] == "stray_chapter_dataset"
        for i in by_name["figure-data-provenance"]["issues"]
    )


def test_notation_page_edit_rechecks_every_chapter_in_the_volume(tmp_path: Path, capsys) -> None:
    books = tmp_path / "books"
    vol1_not = books / "vol1" / "frontmatter" / "notation.qmd"
    ch = books / "vol1" / "01_intro" / "01_intro.qmd"
    for p in (vol1_not, ch):
        p.parent.mkdir(parents=True, exist_ok=True)
    vol1_not.write_text("# Notation\n\n| Symbol | Meaning |\n|---|---|\n", encoding="utf-8")
    ch.write_text("# Intro\n\nCompute $X_{\\mathrm{bad}}$ here.\n", encoding="utf-8")

    ok, summary = run_precommit(
        tmp_path, capsys, "--group", "notation", "--scope", "forms", str(ch)
    )
    assert ok is False
    by_name = by_name_of(summary)
    assert by_name["notation-forms"]["files_checked"] == 1
    assert any(i["code"] == "notation-mathrm-subscript" for i in by_name["notation-forms"]["issues"])

    # Removing a row can leave any chapter of the volume with an undeclared symbol.
    ok, summary = run_precommit(
        tmp_path, capsys, "--group", "notation", "--scope", "strict", str(vol1_not)
    )
    assert ok is False
    strict = by_name_of(summary)["notation-strict"]
    assert {issue["file"] for issue in strict["issues"]} == {"vol1/01_intro/01_intro.qmd"}


def test_finds_registry_sources_absorbs_legacy_import_and_bad_path(
    tmp_path: Path, capsys
) -> None:
    books = tmp_path / "books"
    ch = books / "vol1" / "01_intro" / "01_intro.qmd"
    ch.parent.mkdir(parents=True)
    ch.write_text(
        "# Introduction\n\n"
        "```{python}\n"
        "#| echo: false\n"
        "from mlsysim.core.constants import H100_TDP, ETHERNET_400G_BW\n"
        "pue = 1.2\n"
        "x = Hardware.Cloud.NonExistentChip.tdp\n"
        "```\n",
        encoding="utf-8",
    )

    ok, summary = run_precommit(tmp_path, capsys, "--group", "registry", str(ch))
    assert ok is False
    by_name = by_name_of(summary)
    codes = {i["code"] for i in by_name["registry-sources"]["issues"]}
    assert "registry_source" in codes
    assert "legacy_constant_import" in codes
    assert "unresolved_registry_path" in codes


def test_iter_qmd_files_skips_build_dir_in_index_and_registry(tmp_path: Path) -> None:
    books = tmp_path / "books"
    good = books / "vol1" / "01_intro" / "01_intro.qmd"
    bad_build = books / "_build" / "vol1" / "01_intro" / "01_intro.qmd"
    for p in (good, bad_build):
        p.parent.mkdir(parents=True, exist_ok=True)
    good.write_text("# Clean\n\nNormal prose.\n", encoding="utf-8")
    bad_build.write_text(
        "# Built Copy \\index{Heading}\n\n"
        "```{python}\n"
        "from mlsysim.core.constants import H100_TDP\n"
        "```\n",
        encoding="utf-8",
    )

    [index_run] = validate_command(tmp_path)._run_group(
        "index", "tag-placement", books, SimpleNamespace()
    )
    assert (index_run.files_checked, index_run.issues) == (1, [])
    [registry_run] = validate_command(tmp_path)._run_group(
        "registry", "sources", books, SimpleNamespace()
    )
    assert (registry_run.files_checked, registry_run.issues) == (1, [])


def test_registry_sources_checks_non_chapter_qmds(tmp_path: Path, capsys) -> None:
    """registry:sources scans changed pages that are not chapters."""
    books = tmp_path / "books"
    vol_index = books / "vol1" / "index.qmd"
    shared_inc = books / "shared" / "_includes" / "snippet.qmd"
    for p in (vol_index, shared_inc):
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(
            "```{python}\n"
            "#| echo: false\n"
            "from mlsysim.core.constants import H100_TDP, ETHERNET_400G_BW\n"
            "```\n",
            encoding="utf-8",
        )

    ok, summary = run_precommit(
        tmp_path, capsys, "--group", "registry", str(vol_index), str(shared_inc)
    )
    assert ok is False
    by_name = by_name_of(summary)
    res = by_name["registry-sources"]
    assert res["files_checked"] == 2
    flagged_files = {i["file"] for i in res["issues"] if i["code"] == "legacy_constant_import"}
    assert "vol1/index.qmd" in flagged_files
    assert "shared/_includes/snippet.qmd" in flagged_files


def test_external_images_reads_only_the_changed_pages(tmp_path: Path, capsys) -> None:
    books = tmp_path / "books" / "vol1"
    for name in ("01_a", "02_b"):
        page = books / name / f"{name}.qmd"
        page.parent.mkdir(parents=True)
        page.write_text("![](https://example.com/a.png)\n", encoding="utf-8")

    _, summary = run_precommit(
        tmp_path, capsys, "--group", "images", "--scope", "external", str(books / "01_a/01_a.qmd")
    )
    [run] = by_name_of(summary).values()
    assert run["files_checked"] == 1


def test_cross_volume_epub_refs_catches_vol3_and_vol4_targets(
    tmp_path: Path, capsys
) -> None:
    books = tmp_path / "books"
    vol3_ch = books / "vol3" / "01_agents" / "01_agents.qmd"
    vol4_ch = books / "vol4" / "01_boundary" / "01_boundary.qmd"
    for p in (vol3_ch, vol4_ch):
        p.parent.mkdir(parents=True, exist_ok=True)

    vol3_ch.write_text(
        "# Agents\n\n## Overview {#sec-agent-overview}\n\nSee @sec-physical-loop.\n",
        encoding="utf-8",
    )
    vol4_ch.write_text(
        "# Boundary\n\n## Control Loop {#sec-physical-loop}\n\nClean prose.\n",
        encoding="utf-8",
    )

    ok, summary = run_precommit(
        tmp_path,
        capsys,
        "--group", "refs",
        "--scope", "cross-volume-epub-refs",
        str(vol3_ch),
    )
    assert ok is False
    by_name = by_name_of(summary)
    issues = by_name["cross-volume-epub-refs"]["issues"]
    assert len(issues) == 1
    assert issues[0]["code"] == "cross_volume_epub_ref"
    assert "Volume 3" in issues[0]["message"]
    assert "Volume 4" in issues[0]["message"]
