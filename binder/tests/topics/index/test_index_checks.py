"""Each index check, on a page that breaks its rule and one that follows it."""

import pytest

from binder.topics import index
from binder.topics.check import Page
from binder.topics.index import anti_patterns

CHECK_BY_NAME = {check.name: check for check in index.CHECKS}
GOOD = "The **memory wall**\\index{Memory wall!definition} limits speed.\n"

# name: (check, page text, the (line, code) pairs it must report)
CASES = {
    "on a heading": ("placement", "# T\n## A\\index{A}\n", [(2, "index_on_heading")]),
    "before a fence": ("placement", "\\index{A}::: {.x}\n", [(1, "index_before_div")]),
    "after a fence": ("placement", "::: {.x} \\index{A}\n", [(1, "index_after_div")]),
    "before a footnote": (
        "placement", "\\index{A}[^fn-a]: Note.\n", [(1, "index_before_footnote")]),
    "in a paragraph": ("placement", GOOD, []),
    "heading in code": ("placement", "```\n# A\\index{A}\n```\n", []),
    "opens bold": (
        "tag-placement", "**\\index{A}a**\n", [(1, "V1_inside_opening_bold")]),
    "after bold": ("tag-placement", "**b** and **a**\\index{A}\n", []),
    "in inline code": ("tag-placement", "`a \\index{A}`\n", [(1, "V3_inside_code")]),
    "heading line": ("tag-placement", "# A \\index{A}\n", [(1, "V4_heading")]),
    "in python": (
        "forbidden-contexts", "```{python}\n# \\index{A}\n```\n", [(2, "index-placement")]),
    "in tikz": ("forbidden-contexts", "```{.tikz}\n\\index{A}\n```\n", []),
    "after a stray fence": (
        "forbidden-contexts", '```\n![](a){fig-alt="\\index{A}"}\n', [(2, "index-placement")]),
    "in a caption": (
        "forbidden-contexts", '![](a){fig-cap="a\\index{A}"}\n', [(1, "index-placement")]),
    "in block math": (
        "forbidden-contexts", "$$\nx \\index{A}\n$$\n", [(1, "index-placement")]),
    "in inline math": ("forbidden-contexts", "$x \\index{A}$\n", [(1, "index-placement")]),
    "beside math": ("forbidden-contexts", "$x$ \\index{A} $y$\n", []),
    "page number and see": (
        "encap-conflicts", "\\index{A}\n\\index{A|see{B}}\n", [(2, "makeindex_encap_conflict")]),
    "see only": ("encap-conflicts", "\\index{B}\n\\index{A|see{B}}\n", []),
    "see nothing": ("xref-resolves", "\\index{A|see{B}}\n", [(1, "xref_unresolved")]),
    "see also a sort key": ("xref-resolves", "\\index{b@B!c}\\index{A|seealso{B}}\n", []),
    "definition without bold": (
        "bold-definitions", "The wall\\index{Wall!definition}.\n", [(1, "def_missing_bold")]),
    "bold without definition": (
        "bold-definitions", "Use **Arrow**\\index{Arrow!format}.\n", [(1, "bold_index_not_def")]),
    "defined twice": ("bold-definitions", GOOD * 2, [(2, "dup_definition")]),
    "definition": ("bold-definitions", GOOD, []),
    "labels": (
        "bold-definitions",
        "**Role**:\\index{Role!callout} Text.\n"
        "1.  **Rule**\\index{Rule!list}: Text.\n"
        "[^fn1]: **Term**\\index{Term!footnote}: Note.\n"
        ": **Title**\\index{Title!table}: Caption.\n",
        [],
    ),
    "clean keys": ("anti-patterns", "\\index{Cache!misses}\\index{vLLM}\\index{Class}\n", []),
    **{
        f"key {key}": ("anti-patterns", f"Text.\n\\index{{{key}}}\n", [(2, code)])
        for key, code in {
            "A!B!C": "sub_subentries",
            "Cache!Smith 2020": "author_year",
            "Cache!Smith et al.": "et_al",
            "Algorithm": "generic_bare",
            "Run`{python} x`": "inline_python",
            "Batch_size": "underscore_in_key",
            "Research & development": "ampersand_unescaped",
            "The Wall": "article_leading",
            "Graphics (GPU)": "parenthetical_acronym_heads",
            "cache": "lowercase_off_allowlist",
        }.items()
    },
    "singular and plural": (
        "anti-patterns", "\\index{Kernel}\n\\index{Kernels}\n", [(2, "plural_duplicates")]),
}


def _run(check, *pages):
    if check.find:
        return [(page, found) for page in pages for found in check.find(page)]
    if check.find_across:
        return list(check.find_across(pages))
    return list(check.find_in_volume(pages, pages))


@pytest.mark.parametrize("name, text, expected", CASES.values(), ids=CASES)
def test_check(name, text, expected):
    findings = _run(CHECK_BY_NAME[name], Page("vol1/chapter.qmd", text))
    assert [(found.line, found.code) for _, found in findings] == expected


def test_every_check_has_a_failing_and_a_passing_case():
    for name in CHECK_BY_NAME:
        outcomes = {bool(expected) for case, _, expected in CASES.values() if case == name}
        assert outcomes == {True, False}, name


def test_a_key_problem_is_reported_once_with_the_place_of_each_example():
    pages = [Page(f"{name}.qmd", f"\\index{{The {name}}}\n") for name in "dcba"]
    [(page, found)] = _run(CHECK_BY_NAME["anti-patterns"], *pages)
    assert page.path == "a.qmd"
    assert "4 hit(s)" in found.message and "The c (c.qmd:1) (+1 more)" in found.message


def test_the_rest_of_the_volume_resolves_a_page():
    page = Page("a.qmd", "\\index{A|see{B}}\n")
    other = Page("b.qmd", "\\index{B}\n")
    assert not list(CHECK_BY_NAME["xref-resolves"].find_in_volume([page], [page, other]))


def test_the_allowlist_is_read_from_the_book(tmp_path, monkeypatch):
    assert "vLLM" in anti_patterns.allowed("index_lowercase_ok")
    monkeypatch.setattr(anti_patterns, "resolve_rule_path", lambda root, name: tmp_path / name)
    anti_patterns.allowed.cache_clear()
    assert anti_patterns.allowed("index_lowercase_ok") == frozenset()
    anti_patterns.allowed.cache_clear()
