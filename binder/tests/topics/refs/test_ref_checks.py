"""Each reference and label check, on a page that breaks its rule and one that follows it."""

import pytest

from binder.topics import refs
from binder.topics.check import Page
from binder.topics.refs import cross_refs, duplicates, labels, orphans

CHECK_BY_NAME = {check.name: check for check in refs.CHECKS}


def pointer(text):
    return f"::: {{.column-margin .margin-pointer}}\n{text}\n:::\n"


def figure(label, *body):
    return "\n".join([f"::: {{#{label}}}", *body, "![](a.svg)", ":::", ""])


# name: (check, page text, the (line, code) pairs it must report)
# fmt: off
CASES = {
    "cite in tikz": (
        "cross-refs", "```{.tikz}\n[@k]\n```\n", [(2, "citation_in_code")]),
    "cite in raw latex": (
        "cross-refs", "a\n```{=latex}\nx\n[@k]\n```\n", [(4, "citation_in_raw")]),
    "cite in prose": ("cross-refs", "It holds [@k].\n```{.tikz}\n\\draw;\n```\n", []),

    "cite in purpose": (
        "scaffold-citations", "## Purpose\n\nAs [@k] says.\n\n## Body\n\nAs [@k] says.\n",
        [(3, "citation_in_scaffold")]),
    "cite in takeaways": (
        "scaffold-citations",
        "::: {.callout-takeaways}\n::: {.x}\na\n:::\nAs [@k].\n:::\nAs [@k].\n",
        [(5, "citation_in_scaffold")]),
    "cross-reference in purpose": ("scaffold-citations", "## Purpose\n\nSee @Sec-a.\n", []),

    "year after cite": ("duplicate-year", "[@k1964] (1964)\n", [(1, "duplicate_citation_year")]),
    "quantity after cite": ("duplicate-year", "[@k1964] (1964 ms)\n", []),
    "year after cite in code": ("duplicate-year", "`[@k1964] (1964)`\n", []),

    "same key in one cite": (
        "duplicate-key", "[@a; @b; @a]\n", [(1, "duplicate_citation_key_in_bracket")]),
    "same key side by side": (
        "duplicate-key", "[@a], [@a]\n", [(1, "duplicate_citation_key_stacked")]),
    "two keys": ("duplicate-key", "[@a; @ab] and later [@a]\n", []),

    "et al. and cite": (
        "manual-bracket", "Vaswani et al. (NeurIPS) [@k]\n", [(1, "manual_bracket_citation")]),
    "ampersand and cite": (
        "manual-bracket", "Smith & Jones (2019) [@k]\n", [(1, "manual_bracket_citation")]),
    "two names and cite": (
        "manual-bracket", "Smith and Jones [@k]\n", [(1, "manual_bracket_citation")]),
    "name and year and cite": (
        "manual-bracket", "(Smith, 2019) [@k]\n", [(1, "manual_bracket_citation")]),
    "footnote head with year": (
        "manual-bracket", "**Term (Smith, 2019)** [@k]\n", [(1, "manual_bracket_citation")]),
    "footnote head and cite": (
        "manual-bracket", "[^fn-a]: **Term** [@k] text\n", [(1, "manual_bracket_citation")]),
    "period before cite": ("manual-bracket", "ends.[@k]\n", [(1, "cite_placement")]),
    "no space before cite": ("manual-bracket", "word[@k]\n", [(1, "cite_placement")]),
    "comma between keys": ("manual-bracket", "a [@ab, @cd]\n", [(1, "cite_placement")]),
    "year repeated": (
        "manual-bracket", "@smith2019 showed in 2019\n", [(1, "narrative_citation_year")]),
    "et al. and year": (
        "manual-bracket", "Smith et al. (2019) showed\n", [(1, "bare_manual_attribution")]),
    "et al.": ("manual-bracket", "Smith et al. showed\n", [(1, "bare_etal_no_cite")]),
    "two names and year": (
        "manual-bracket", "Smith and Jones (2019)\n", [(1, "bare_two_author_attribution")]),
    "three names and year": (
        "manual-bracket", "Smith, Jones, and Brown (2019)\n",
        [(1, "bare_three_author_attribution")]),
    "names in parentheses": (
        "manual-bracket", "(Smith and Jones, 2019)\n", [(1, "bare_paren_author_attribution")]),
    "clean cites": ("manual-bracket", "@smith2019 showed it [@ab; @cd].\nSee x[@fig-a].\n", []),

    "principle without label": (
        "principles", '::: {.callout-principle title="T"}\n', [(1, "principle_missing_pri_id")]),
    "principle labeled as note": (
        "principles", "::: {.callout-principle #nte-a}\n",
        [(1, "principle_missing_pri_id"), (1, "principle_uses_note_id")]),
    "wrong principle references": (
        "principles", "Principle 3\nprinciple \\ref{nbk-a}\n@pri-a\n",
        [(1, "manual_principle_number"), (2, "principle_ref_non_pri"),
         (3, "principle_citation_syntax")]),
    "principle": (
        "principles", "::: {.callout-principle #pri-a}\n:::\nBy principle \\ref{pri-a}.\n", []),

    "cites itself and its parent": (
        "self-ref", "## A {#sec-a}\n@Sec-a @sec-a\n### B {#sec-b}\n@sec-a\n",
        [(2, "self_reference"), (4, "parent_reference")]),
    "cites a child": ("self-ref", "## A {#sec-a}\n@sec-b\n### B {#sec-b}\n", []),

    "capital inside a sentence": (
        "capitalized", "as Chapter 12 shows\n", [(1, "mitpress_capitalized_refs")]),
    "capital elsewhere": (
        "capitalized", "Chapter 12 shows. Table 3 too.\n## See Table 3\nas chapter 12\n", []),

    "wrong case": (
        "xref-case",
        "@algo-a runs.\nIt follows @Algo-b.\nIt is mechanical: @Fig-c shows it.\n"
        "- [x] **Setup**: @fig-d shows it.\n",
        [(1, "xref_sentence_start_case"), (2, "xref_midsentence_case"),
         (3, "xref_midsentence_case"), (4, "xref_sentence_start_case")]),
    "right case": (
        "xref-case",
        "@Algo-a runs. (@Fig-b too.)\nIt follows @alg-c (see @fig-d).\n"
        "It is mechanical: @fig-e shows it.\n**Scenario**: @Alg-f shows it.\n"
        "- [ ] **Setup**: @Fig-g shows it.\n", []),
    "algorithm in brackets": (
        "xref-case", "[Algorithm @alg-a] runs.\nIt follows [algorithm @alg-b].\n",
        [(1, "algorithm_ref_bracketed_prefix"), (2, "algorithm_ref_bracketed_prefix")]),
    "algorithm twice": (
        "xref-case", "Algorithm @alg-a runs.\nIt follows algorithm @alg-b.\n",
        [(1, "algorithm_ref_bare_prefix"), (2, "algorithm_ref_bare_prefix")]),

    "number without noun": (
        "callout-ref-noun", "as \\ref{nbk-a} shows\n", [(1, "callout-ref-noun")]),
    "wrong noun": ("callout-ref-noun", "as example \\ref{nbk-a}\n", [(1, "callout-ref-noun")]),
    "number after noun": (
        "callout-ref-noun",
        "napkin math\\index{X} \\ref{nbk-a}\nprinciples \\ref{pri-a} and \\ref{pri-b}\n"
        "(war story \\ref{ws-a})\n| a | \\ref{nbk-a} |\n```\n\\ref{nbk-a}\n```\n", []),

    "wrong nouns": (
        "callout-ref-case",
        "in Napkin Math \\ref{nbk-a}\n(War Story \\ref{ws-b})\nin notebook \\ref{nbk-a}\n"
        "in Napkin math \\ref{nbk-a}\n(Example \\ref{exmp-c})\n\nnapkin math \\ref{nbk-a} opens\n"
        "\nSystems Perspective \\ref{psp-e} adds\n",
        [(1, "callout_ref_title_case"), (2, "callout_ref_title_case"),
         (3, "callout_ref_retired_noun"), (4, "callout_ref_mid_sentence_capital"),
         (5, "callout_ref_mid_sentence_capital"), (7, "callout_ref_sentence_start_lowercase"),
         (9, "callout_ref_title_case")]),
    "right nouns": (
        "callout-ref-case",
        "The estimate in napkin math \\ref{nbk-a} holds (napkin math \\ref{nbk-a}).\n"
        "Napkin math \\ref{nbk-a} shows it, and case study \\ref{cs-c} agrees.\n"
        "- [ ] **Data efficiency**: Napkin math \\ref{nbk-a} reports it.\n"
        "## Napkin Math \\ref{nbk-a} in a heading\n[^fn-x]: Napkin math \\ref{nbk-a} is it.\n"
        "```{python}\n# Context: Notebook \\ref{nbk-a}\n```\n", []),

    "at sign": ("callout-ref-form", "as @nbk-a shows\n", [(1, "callout_at_ref")]),
    "noun twice": (
        "callout-ref-form", "example (example \\ref{exmp-a})\n", [(1, "duplicate_callout_noun")]),
    "backslash ref": ("callout-ref-form", "the example (\\ref{exmp-a}) and @fig-a\n", []),

    "noun before reference": (
        "redundant-xref-prefix", "Figure @fig-a\n", [(1, "redundant_xref_prefix")]),
    "reference alone": ("redundant-xref-prefix", "@Fig-a and figure [-@fig-a]\n", []),

    "typed number": (
        "unlinked-prose-refs", "In Appendix B and Section 3.1.\n",
        [(1, "unlinked_prose_ref"), (1, "unlinked_prose_ref")]),
    "linked section": ("unlinked-prose-refs", "In @sec-a, `Section 3.1`.\n", []),

    "defined twice": (
        "duplicates", "{#fig-a}\n{#fig-a}\n", [(1, "duplicate_label"), (2, "duplicate_label")]),
    "defined once": ("duplicates", "{#fig-a}\n```\n{#fig-a}\n```\n{#sec-a}\n{#sec-a}\n", []),

    "not cited, not defined": (
        "orphans", "{#fig-a}\nSee @fig-b.\n",
        [(1, "unreferenced_label"), (2, "unresolved_reference")]),
    "cited": ("orphans", "{#fig-a}\n{#sec-a}\n@Fig-a\n", []),
    "algorithm label in code": (
        "orphans", "```pseudocode\n#| label: algo-a\n```\n@Algo-a\n", []),
    "comment that ends a code block": (
        "orphans", "<!-- ```{.tikz}\n@fig-x\n``` -->\n{#fig-a} @fig-a @fig-b\n",
        [(4, "unresolved_reference")]),

    "underscore": ("fig-labels", "{#fig-a_b} @fig-a-b\n", [(1, "fig_label_underscore")]),
    "hyphen": ("fig-labels", "{#fig-a-b} @tbl-a_b\n", []),

    "comment before image": (
        "fig-div-comment", figure("fig-a", "<!-- two", "lines -->"),
        [(2, "fig_div_comment_before_image")]),
    "comment above figure": ("fig-div-comment", "<!-- a -->\n" + figure("fig-a"), []),
}
# fmt: on


def _codes(check, text):
    page = Page("vol1/02_b/02_b.qmd", text)
    found = check.find(page) if check.find else [f for _, f in check.find_across([page])]
    return [(finding.line, finding.code) for finding in found]


@pytest.mark.parametrize("name, text, expected", CASES.values(), ids=CASES)
def test_check(name, text, expected):
    assert _codes(CHECK_BY_NAME[name], text) == expected


def test_every_check_has_a_failing_and_a_passing_case():
    # These need more than one page; they are tested below.
    several = {
        "citations", "cross-chapter-callout-ref", "cross-volume-epub-refs", "margin-pointers"}
    for name in CHECK_BY_NAME.keys() - several:
        outcomes = {bool(expected) for case, _, expected in CASES.values() if case == name}
        assert outcomes == {True, False}, name


def test_flags_choose_the_block_that_cross_refs_reads():
    text = "```{.tikz}\n[@k]\n```\n```{=html}\n[@k]\n```\n"
    assert _codes(cross_refs.IN_CODE, text) == [(2, "citation_in_code")]
    assert _codes(cross_refs.IN_RAW, text) == [(5, "citation_in_raw")]


def test_flags_choose_the_labels_that_are_read():
    text = "{#sec-a}\n{#sec-a}\n{#fig-a}\n{#fig-a}\n@tbl-a\n"
    sections = labels.limited_to(duplicates.CHECK, ["Section"])
    assert _codes(sections, text) == [(1, "duplicate_label"), (2, "duplicate_label")]
    figures = labels.limited_to(orphans.CHECK, ["Figure"])
    assert _codes(figures, text) == [(3, "unreferenced_label")]


def _citations(book, text, path="vol4/01_a/01_a.qmd"):
    page = Page(path, text, book / path)
    return [(p.path, f.line, f.code, f.context) for p, f in refs.citations.find_across([page])]


def test_citations_are_looked_up_in_the_shared_bibliography(tmp_path):
    (tmp_path / "references.bib").write_text("@book{known2020,\n  title={T},\n}\n")
    text = "Pass $a@k$ and `@code` to a@b.com.\n\nAs [@known2020; @unknown2021] and @fig-a.\n"
    path = "vol4/01_a/01_a.qmd"
    assert _citations(tmp_path, text) == [
        (path, 3, "missing_citation", "@unknown2021"),
    ]
    assert not _citations(tmp_path, "As [@unknown2021].\n", "shared/notes.qmd")


def test_a_missing_bibliography_is_reported(tmp_path):
    found = _citations(tmp_path, "As [@known2020].\n")
    assert found == [("references.bib", 0, "bibliography_missing", "")]


def test_a_callout_is_only_referenced_from_its_own_chapter():
    text = "\\ref{nbk-a}\n\\ref{dfn-a}\n\\ref{nbk-unknown}\n"
    pages = [
        Page("vol2/a.qmd", "{#nbk-a}\n{#dfn-a}\n\\ref{nbk-a}\n"),
        Page("vol2/b.qmd", text),
        Page("vol1/c.qmd", text),
        Page("notes/d.qmd", text),
    ]
    found = CHECK_BY_NAME["cross-chapter-callout-ref"].find_across(pages)
    assert [(page.path, finding.line) for page, finding in found] == [
        ("vol2/b.qmd", 1), ("vol2/b.qmd", 2), ("vol1/c.qmd", 1)]


def test_a_reference_into_another_volume_is_reported():
    pages = [
        Page("vol1/a.qmd", "{#sec-one} {#sec-both}\n"),
        Page("vol2/a.qmd", "{#sec-both}\n@Sec-one and @sec-both and @sec-none\n"),
    ]
    [(page, found)] = CHECK_BY_NAME["cross-volume-epub-refs"].find_across(pages)
    assert (page.path, found.line, found.code) == ("vol2/a.qmd", 2, "cross_volume_epub_ref")
    assert "'@Sec-one' in Volume 2 points to a Volume 1 target" in found.message
    assert not list(CHECK_BY_NAME["cross-volume-epub-refs"].find_across(pages[1:]))


# text of the pointer in chapter 2: part of the message, or "" for a good pointer
POINTERS = {
    "↩ It is established in @sec-one.": "",
    "↩ The bound established in @sec-one.": "",
    "↪ It is developed in @sec-three.": "",
    "↪ It is collected for reference in @sec-units.": "",
    "↪ **Protocol:** @sec-units.": "",
    "⇄ **Contrast:** @sec-one.": "",
    "See @sec-one.": "must start with",
    "↪ It is developed in @sec-one and @sec-three.": "cites 2 @sec- labels",
    "↩ It is established in @sec-nowhere.": "not defined in vol1",
    "↩ It is established in @sec-two.": "targets its own chapter",
    "↩ It is established in @sec-three.": "must point to an earlier chapter",
    "↪ It is developed in @sec-one.": "must point to a later chapter",
    "↩ It is developed in @sec-one.": 'uses "established in"',
    "↪ It is established in @sec-three.": "pointer wording uses",
    "↪ It is collected for reference in @sec-three.": "pointer wording uses",
    "⇄ See @sec-one.": "must open with **Contrast:**",
    "↩ **Protocol:** It is established in @sec-one.": "go only on ↪ pointers",
    "↪ **Protocol:** It is developed in @sec-three.": "must target an appendix",
}
VOLUME = [
    Page("vol1/01_a/01_a.qmd", "# A {#sec-one}\n"),
    Page("vol1/03_c/03_c.qmd", "# C {#sec-three}\n"),
    Page("vol1/backmatter/appendix_units.qmd", "# U {#sec-units}\n"),
]


def _pointer_problems(text):
    page = Page("vol1/02_b/02_b.qmd", "# B {#sec-two}\n\n" + text)
    check = CHECK_BY_NAME["margin-pointers"]
    return [(f.line, f.message) for _, f in check.find_in_volume([page], [*VOLUME, page])]


@pytest.mark.parametrize("text, problem", POINTERS.items(), ids=POINTERS)
def test_margin_pointer(text, problem):
    found = _pointer_problems(pointer(text))
    assert [line for line, _ in found] == ([4] if problem else [])
    assert all(problem in message for _, message in found)


def test_a_margin_pointer_stands_alone_and_is_not_repeated():
    good = pointer("↩ It is established in @sec-one.")
    [(line, message)] = _pointer_problems(good + "\n" + good)
    assert (line, "second pointer to @sec-one" in message) == (8, True)
    [(_, message)] = _pointer_problems(f":::: {{.callout-note}}\n{good}::::\n")
    assert "sits inside a callout" in message
