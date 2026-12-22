r"""Each notation check, on pages that break its rule and pages that follow it.

The pages use the book's own registry: ``\Bandwidth`` and the rest of the iron law.
"""

import pytest

from binder.topics import notation
from binder.topics.check import Page
from binder.topics.notation import conventions, coverage, strict
from binder.topics.notation.symbols import IRON_LAW, registry

CHECK_BY_NAME = {check.name: check for check in notation.CHECKS}
CHAPTER = "vol1/01_a/a.qmd"
PAGE_1, PAGE_2 = "vol1/frontmatter/notation.qmd", "vol2/frontmatter/notation.qmd"


def table(*rows, leave_out=()):
    """A notation page with the iron law on lines 3 to 8 and more rows after it."""
    law = [f"| $\\{name}$ | {name} |" for name in IRON_LAW if name not in leave_out]
    return "\n".join(["| Symbol | Definition |", "|---|---|", *law, *rows, ""])


def local(names, text):
    """A chapter with a ``notation-local`` list on line 2 and its text on line 4."""
    return f"---\nnotation-local: [{names}]\n---\n{text}\n"


LAW = table()

# name: (check, {path: text}, the (path, line, code) triples it must report)
CASES = {
    "B for bandwidth": (
        "consistency", {CHAPTER: "The link carries $\\frac{D_{\\text{vol}}}{B}$ bytes.\n"},
        [(CHAPTER, 1, "notation-consistency")]),
    "B for batch size": (
        "consistency", {CHAPTER: "A link serves a batch of $\\frac{B}{2}$.\n"},
        []),
    "D for bytes moved": (
        "consistency", {CHAPTER: "Moving bytes takes $D/\\text{BW}$.\n"},
        [(CHAPTER, 1, "notation-consistency")]),
    "D for a dataset": (
        "consistency", {CHAPTER: "The memory holds $D$ rows.\n"},
        []),
    "P for peak rate": (
        "consistency", {CHAPTER: "Peak throughput is $P$.\n"},
        [(CHAPTER, 1, "notation-consistency")]),
    "P for parameters": (
        "consistency", {CHAPTER: "Peak memory is $P$ parameters.\n"},
        []),
    "L for latency": (
        "consistency", {CHAPTER: "The latency is $L$.\n"},
        [(CHAPTER, 1, "notation-consistency")]),
    "L for loss": (
        "consistency", {CHAPTER: "After ten seconds $\\mathcal{L}$ is low.\n"},
        []),
    "sets": (
        "consistency", {CHAPTER: "Seconds of $L \\cap M$.\n"},
        []),
    "raw letter": (
        "strict", {PAGE_1: LAW, CHAPTER: "Use $N$ and $N$.\n"},
        [(CHAPTER, 1, "notation-strict-new-raw-symbol")]),
    "raw letter in a self-check question": (
        "strict", {PAGE_1: LAW, CHAPTER: '::: {.quiz type="short"}\nFind $p$.\n:::\n'},
        [(CHAPTER, 2, "notation-strict-new-raw-symbol")]),
    "undeclared": (
        "strict", {PAGE_1: LAW, CHAPTER: "$\\Time$\n"},
        [(CHAPTER, 1, "notation-strict-new-raw-symbol")]),
    "declared": (
        "strict", {PAGE_1: LAW, CHAPTER: local("\\Time", "$\\Time \\Bandwidth$")}, []),
    "no row": (
        "coverage", {PAGE_1: LAW, CHAPTER: "$\\Time$\n"},
        [(PAGE_1, 1, "notation-coverage-missing")]),
    "row not used": (
        "coverage", {PAGE_1: table("| $\\Time$ | Time |"), CHAPTER: "Text\n"},
        [(PAGE_1, 9, "notation-coverage-unused")]),
    "notes do not count as use": (
        "coverage",
        {PAGE_1: table("| $\\Time$ | Time |") + "\nSee $\\Time$.\n", CHAPTER: "Text\n"},
        [(PAGE_1, 9, "notation-coverage-unused")]),
    "row used": (
        "coverage", {PAGE_1: table("| $\\Time$ | Time |"), CHAPTER: "$\\Time$\n"}, []),
    "local list": (
        "coverage",
        {PAGE_1: LAW, CHAPTER: local("\\Zork, \\Bandwidth, \\Time", "$\\Bandwidth$")},
        [(CHAPTER, 2, "notation-local-redundant"), (CHAPTER, 2, "notation-local-unknown"),
         (CHAPTER, 2, "notation-local-unused")]),
    "local symbol used": (
        "coverage", {PAGE_1: LAW, CHAPTER: local("\\Time", "$\\Time$")}, []),
    "two meanings": (
        "registry", {PAGE_1: table("| $x$ | One |", "| $x$ | Two |")},
        [(PAGE_1, 10, "notation-registry-duplicate")]),
    "same row twice": (
        "registry", {PAGE_1: table("| $x$ | One |", "| $x$ | One |")},
        [(PAGE_1, 10, "notation-registry-repeated-row")]),
    "core symbol redefined": (
        "registry", {PAGE_1: table("| $x$ | One |"), PAGE_2: table("| $x$ | Two |")},
        [(PAGE_2, 9, "notation-registry-core-redefined")]),
    "row that mentions the core": (
        "registry",
        {PAGE_1: table("| $x$ | One |"), PAGE_2: table("| $x$ | One, as in the core |")}, []),
    "iron law incomplete": (
        "registry", {PAGE_1: table(leave_out=["Latency"])},
        [(PAGE_1, 1, "notation-registry-core-missing")]),
    "forms": (
        "forms",
        {CHAPTER: "$x_{\\mathrm{a}}$\n$P(A)$\n$O(n)$\n$4,096$\n$\\mathbf{W}^\\top$\n"},
        [(CHAPTER, 1, "notation-mathrm-subscript"), (CHAPTER, 2, "notation-capital-P-probability"),
         (CHAPTER, 3, "notation-bare-big-O"), (CHAPTER, 4, "notation-math-thousands-comma"),
         (CHAPTER, 5, "notation-transpose-top")]),
    "good forms": (
        "forms",
        {CHAPTER: "$x_{\\text{a}}$ $\\Pr(A)$ $\\mathcal{O}(n)$ $4{,}096$ $\\mathbf{W}^T$\n"
                  "```\n$P(A)$\n```\n"},
        []),
    "Volume IV transposes": (
        "forms", {"vol4/01_a/a.qmd": "$\\mathbf{W}^\\top$\n$\\mathbf{W}^T$\n"},
        [("vol4/01_a/a.qmd", 2, "notation-transpose-T")]),
}  # fmt: skip


def results(name, pages):
    """Run a check on ``{path: text}``; return ``(path, line, code)`` for each finding."""
    check = CHECK_BY_NAME[name]
    pages = [Page(path, text) for path, text in pages.items()]
    if check.find:
        found = [(page, finding) for page in pages for finding in check.find(page)]
    elif check.find_across:
        found = check.find_across(pages)
    else:
        found = check.find_in_volume(pages, pages)
    return sorted((page.path, finding.line, finding.code) for page, finding in found)


@pytest.mark.parametrize("name, pages, expected", CASES.values(), ids=CASES)
def test_check(name, pages, expected):
    assert results(name, pages) == expected


def pair_that_looks_alike():
    """Return two macros that print the same and may not share a section."""
    known, seen = registry(), {}
    for name in known.symbols:
        other = seen.setdefault(known.appearance(name), name)
        if other != name and frozenset((name, other)) not in known.may_look_alike:
            return other, name
    raise AssertionError("every symbol looks different")


def test_symbols_that_look_alike_collide_only_within_a_section():
    one, two = pair_that_looks_alike()
    together = f"## A\n\n$\\{one}$\n\n$\\{two}$\n"
    assert results("collisions", {CHAPTER: together}) == [
        (CHAPTER, 3, "notation-glyph-collision")
    ]
    assert results("collisions", {CHAPTER: f"## A\n\n$\\{one}$\n\n## B\n\n$\\{two}$\n"}) == []
    derivations = f"## A\n\n### D\n\n$\\{one}$\n\n### E\n\n$\\{two}$\n"
    assert len(results("collisions", {CHAPTER: derivations})) == 1
    assert results("collisions", {"vol1/backmatter/appendix_a.qmd": derivations}) == []


def test_pairs_in_the_vocabulary_may_look_alike():
    for pair in registry().may_look_alike:
        text = " ".join(f"$\\{name}$" for name in pair)
        assert results("collisions", {CHAPTER: text}) == []


def test_unused_symbols_are_reported_only_with_the_whole_book():
    known = registry()
    names = [*known.symbols, *known.aliases, "Glyph"]
    compiled = "".join(f"\\newcommand{{\\{name}}}{{x}}\n" for name in names)
    everything = {CHAPTER: " ".join(f"$\\{name}$" for name in known.symbols)}
    whole = f"books/{conventions.COMPILED}"
    assert results("conventions", {CHAPTER: "Text\n"}) == []
    assert results("conventions", {**everything, whole: compiled}) == []
    assert results("conventions", {**everything, whole: ""}) == [
        (whole, 1, "notation-macros-unsynced")
    ]
    unused = results("conventions", {CHAPTER: "Text\n", whole: compiled})
    assert {code for _, _, code in unused} == {"notation-registry-unused"}
    assert len(unused) == len(known.symbols.keys() - IRON_LAW.keys())


def test_coverage_of_one_chapter_reports_only_that_chapter():
    volume = [Page(PAGE_1, LAW), Page(CHAPTER, "$\\Time$\n"), Page("vol1/02_b/b.qmd", "Text\n")]
    assert len(list(coverage.find_in_volume(volume[1:2], volume))) == 1
    assert list(coverage.find_in_volume(volume[2:], volume)) == []


def test_bare_letters_are_read_in_volumes_i_and_ii():
    applies = CHECK_BY_NAME["consistency"].applies_to
    assert applies(CHAPTER) and applies("vol2/01_a/a.qmd")
    assert not applies("vol3/01_a/a.qmd") and not applies(PAGE_1)


def test_strict_suggests_macros():
    [(_, finding)] = strict.find_in_volume([Page(CHAPTER, "$N/\\PeakRate$\n")], [])
    assert finding.suggestion.startswith("candidates: \\")
    [(_, finding)] = strict.find_in_volume([Page(CHAPTER, "$\\zork$\n")], [])
    assert "notation report" in finding.suggestion


def test_every_check_has_a_failing_and_a_passing_case():
    own_tests = {"collisions", "conventions"}
    failing = {name for name, _, expected in CASES.values() if expected}
    passing = {name for name, _, expected in CASES.values() if not expected}
    assert failing == passing == CHECK_BY_NAME.keys() - own_tests
