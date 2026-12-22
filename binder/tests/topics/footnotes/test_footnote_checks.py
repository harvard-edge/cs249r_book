"""Each footnote check, on a page that breaks its rule and one that follows it."""

import pytest

from binder.topics import footnotes
from binder.topics.check import Page
from binder.topics.footnotes import cross_chapter

M = "[^fn-one-two-three]"
DEFINITION = f"{M}: **Term**: Text.\n"
CHECK_BY_NAME = {check.name: check for check in footnotes.CHECKS}

# name: (check, page text, the (line, code) pairs it must report)
CASES = {
    "after punctuation": ("placement", f'Cost.{M}\n"Quoted."{M}\n\n{DEFINITION}', []),
    "before punctuation": ("placement", f"Cost{M}.\n", [(1, "footnote_inside_punctuation")]),
    "before a quote": ("placement", f'"Cost{M}"\n', [(1, "footnote_inside_quote")]),
    "after a space": ("placement", f"Cost. {M}\n", [(1, "footnote_spaced_from_punctuation")]),
    "stacked": ("placement", f"Cost{M}{M}\n", [(1, "footnote_stacked_markers")]),
    "after a citation": ("placement", f"Cost [@key]{M}\n", [(1, "footnote_after_citation")]),
    "inline": ("placement", "Cost^[a note]\n", [(1, "inline_footnote")]),
    "regex in code": ("placement", "Match `^[0-9]+` here\n", []),
    "colon first": ("placement", f":{M} Text\n", [(1, "footnote_def_colon_prefix")]),
    "table": ("placement", f"| a{M} | b |\n", [(1, "footnote_in_table")]),
    "figure caption": ("placement", f"fig-cap: a{M}\n", [(1, "footnote_in_figure_caption")]),
    "table caption": ("placement", f"tbl-cap: a{M}\n", [(1, "footnote_in_table_caption")]),
    "markdown caption": (
        "placement", f": **Cap**: a{M}\n", [(1, "footnote_in_markdown_caption")]),
    "callout title": (
        "placement",
        f'::: {{.callout-note title="a{M} b"}}\n:::\n',
        [(1, "footnote_in_callout_title")],
    ),
    "box": ("placement", f"::: {{.callout-note}}\na{M}\n:::\nb{M}\n", [(2, "footnote_in_div")]),
    "spacing div": ("placement", f"::: {{.fallacy-pitfall}}\na{M}\n:::\n", []),
    "spacing div in a box": (
        "placement",
        f":::: {{.x}}\n::: {{.fallacy-pitfall}}\na{M}\n:::\n::::\n",
        [(3, "footnote_in_div")],
    ),
    "between list items": (
        "placement", f"- a\n\n{DEFINITION}\n- b\n", [(3, "footnote_def_interrupts_list")]),
    "after a list": ("placement", f"- a\n- b\n\n{DEFINITION}\nText\n", []),
    "matched": ("integrity", f"Cost.{M}\n\n{DEFINITION}", []),
    "undefined": ("integrity", f"Cost.{M}\n", [(1, "undefined_footnote_ref")]),
    "unused": ("integrity", DEFINITION, [(1, "unused_footnote_def")]),
    "defined twice": (
        "integrity",
        f"Cost.{M}\n\n{DEFINITION}\n{DEFINITION}",
        [(3, "duplicate_footnote_def")],
    ),
    "no blank line": (
        "integrity", f"Cost.{M}\n{DEFINITION}", [(2, "footnote_missing_blank_line")]),
    "lowercase": (
        "capitalization", f"{M}: **term**: Text.\n", [(1, "footnote_lowercase_first_letter")]),
    "uppercase": ("capitalization", DEFINITION, []),
    "math first": ("capitalization", f"{M}: **$k$-Anonymity**: Text.\n", []),
    "code first": ("capitalization", f"{M}: **`torch` Guard**: Text.\n", []),
    "bold term": ("definition-shape", DEFINITION, []),
    "indexed term": (
        "definition-shape", f"{M}: [offset=5mm] **T**\\index{{T|see{{U}}}}: Text.\n", []),
    "glossed term": ("definition-shape", f"{M}: **T** (gloss): Text.\n", []),
    "no term": ("definition-shape", f"{M}: Text.\n", [(1, "footnote_definition_shape")]),
    "three words": ("slug-taxonomy", M, []),
    "two words": ("slug-taxonomy", "[^fn-one-two]", [(1, "footnote_slug_taxonomy")]),
    "basic unit": (
        "silence-rule",
        f"{M}: **Joule**: The SI unit of energy.\n",
        [(1, "footnote_silence_rule_violation")],
    ),
    "useful unit note": ("silence-rule", f"{M}: **Joule**: One bit costs 10 pJ.\n", []),
    "petajoules": ("physical-units", "5 PJ/bit\n", [(1, "physical_unit_capitalization_error")]),
    "picojoules": ("physical-units", "5 pJ/bit\n", []),
    "four sentences": (
        "sentence-count", f"{M}: Red. Green. Yellow. Brown.\n",
        [(1, "footnote_sentence_count_exceeded")]),
    "dots that end nothing": (
        "sentence-count", f"{M}: See Fig. A and Eq. B vs. C. Use 1.5 $a. B$. End.\n", []),
    "lowercase lead-in": (
        "lead-in-capitalization", "- **Term**: the text\n",
        [(1, "bold_leadin_colon_capitalization")]),
    "capital lead-in": ("lead-in-capitalization", "- **Term**: The text\n", []),
}


@pytest.mark.parametrize("name, text, expected", CASES.values(), ids=CASES)
def test_check(name, text, expected):
    findings = CHECK_BY_NAME[name].find(Page("vol1/chapter.qmd", text))
    assert [(found.line, found.code) for found in findings] == expected


def test_every_page_check_has_a_failing_and_a_passing_case():
    for name, check in CHECK_BY_NAME.items():
        if check.find:
            outcomes = {bool(expected) for case, _, expected in CASES.values() if case == name}
            assert outcomes == {True, False}, name


def test_an_id_defined_on_two_pages_is_reported_on_both():
    # The colon after a marker in a sentence does not make it a definition.
    first = Page("a.qmd", f"A term{M}: more text.\n\n{DEFINITION}")
    second = Page("b.qmd", DEFINITION)
    assert not list(cross_chapter.find_across([first]))
    found = [(page.path, f.line, f.code) for page, f in cross_chapter.find_across([first, second])]
    assert found == [("a.qmd", 3, "cross_chapter_footnote"), ("b.qmd", 1, "cross_chapter_footnote")]


@pytest.mark.parametrize("name", ["capitalization", "slug-taxonomy"])
def test_allowlisted_ids_are_exempt(name, monkeypatch):
    check = CHECK_BY_NAME[name]
    page = Page("a.qmd", "[^fn-grpc]: **gRPC service**: Text.\n")
    assert list(check.find(page))
    module = __import__(check.find.__module__, fromlist=["allowed_ids"])
    monkeypatch.setattr(module, "allowed_ids", lambda: {"fn-grpc"})
    assert not list(check.find(page))
