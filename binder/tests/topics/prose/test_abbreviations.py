"""The abbreviation check: explained at first use, and only once."""

import pytest

from binder.topics.check import Page
from binder.topics.prose.abbreviation_first_use import CHECK

EARLY = "abbreviation-first-use"
AGAIN = "abbreviation-over-expansion"

# name: (page text, the (code, abbreviation) pairs it must report)
CASES = {
    "bare DAG with no introduction": (
        "The DAG is rebuilt on every optimizer step.\n",
        {(EARLY, "DAG")},
    ),
    "bare DAG with introduction only on a later line": (
        "The DAG is rebuilt on every step.\n"
        "A directed acyclic graph (DAG) represents the computation.\n",
        {(EARLY, "DAG")},
    ),
    "bare KWS never introduced": (
        "This chapter discusses KWS wake-word pipelines.\n"
        "KWS inference is dominated by always-on power budget.\n",
        {(EARLY, "KWS")},
    ),
    "plural bare use without introduction": (
        "Modern DAGs encode operator dependencies explicitly.\n",
        {(EARLY, "DAG")},
    ),
    "DAG introduced on first appearance": (
        "A directed acyclic graph (DAG) is the workhorse representation.\n"
        "The DAG is then scheduled onto devices.\n",
        set(),
    ),
    "introduction on the same line as first bare use": (
        "The directed acyclic graph (DAG) discussion begins here.\n"
        "Subsequent DAG details follow.\n",
        set(),
    ),
    "plural introduction covers plural bare use": (
        "Directed acyclic graphs (DAGs) dominate graph compilers.\n"
        "The DAGs are then fused.\n",
        set(),
    ),
    "square-bracket introduction avoids nested parentheses": (
        "The extractor suite (Histogram of Oriented Gradients [HOG]) feeds a classifier.\n"
        "The HOG features are then normalized.\n",
        set(),
    ),
    "introduction inside a heading counts": (
        "## Directed acyclic graph (DAG) scheduling\n"
        "\n"
        "The DAG below has three stages.\n",
        set(),
    ),
    "expansion with an interposed \\index tag still counts": (
        "The compiler builds a directed acyclic graph\\index{Directed Acyclic Graph} (DAG) for the model.\n"
        "The DAG is then optimized.\n",
        set(),
    ),
    "expansion with bold and an interposed \\index tag still counts": (
        "The **keyword spotting**\\index{Keyword Spotting!definition} (KWS) pipeline runs always-on.\n"
        "Later KWS mentions follow.\n",
        set(),
    ),
    "NAS as neural architecture search": (
        "We apply neural architecture search (NAS) under a latency budget.\n"
        "The NAS run costs thousands of GPU-hours.\n",
        set(),
    ),
    "NAS as network-attached storage": (
        "A network-attached storage (NAS) appliance fronts the dataset.\n"
        "The NAS becomes the bottleneck at scale.\n",
        set(),
    ),
    "bare NAS with neither expansion is still flagged": (
        "The NAS budget dominates the experiment.\n",
        {(EARLY, "NAS")},
    ),
    "bare DAG inside inline code": (
        "The config sets `DAG=True` to enable graph mode.\n"
        "A directed acyclic graph (DAG) is then constructed.\n",
        set(),
    ),
    "bare abbrev inside an index entry": (
        "\\index{DAG!scheduling}A directed acyclic graph (DAG) is used.\n",
        set(),
    ),
    "bare DAG in heading with later introduction": (
        "### The DAG scheduler\n"
        "\n"
        "A directed acyclic graph (DAG) is the workhorse.\n",
        set(),
    ),
    "two abbrevs, both missing introduction": (
        "The DAG and the ETL job disagree on ordering.\n",
        {(EARLY, "DAG"), (EARLY, "ETL")},
    ),
    "two abbrevs, one introduced, one not": (
        "A directed acyclic graph (DAG) is paired with an ETL job.\n",
        {(EARLY, "ETL")},
    ),
    "reverse form ABBREV (expansion) introduces the abbreviation": (
        "Access follows RBAC (role-based access control) semantics.\n"
        "Modern RBAC policies are declarative.\n",
        set(),
    ),
    "reverse form in footnote-definition style": (
        "[^fn-ptx]: **PTX (Parallel Thread Execution)**: A virtual ISA.\n"
        "The PTX layer insulates code from silicon revisions.\n",
        set(),
    ),
    "parenthetical that is NOT the canonical expansion must not count": (
        "The XLA (Overhead Bound) path struggles on small batches.\n",
        {(EARLY, "XLA")},
    ),
    "repeating the full expansion in body prose is over-expansion": (
        "A directed acyclic graph (DAG) represents the computation.\n"
        "Later, the directed acyclic graph (DAG) is scheduled.\n",
        {(AGAIN, "DAG")},
    ),
    "single expansion is not over-expansion": (
        "A directed acyclic graph (DAG) represents the computation.\n"
        "Later, the DAG is scheduled.\n",
        set(),
    ),
    "expansion in a heading plus one in body prose is not over-expansion": (
        "## Directed acyclic graph (DAG) scheduling\n"
        "\n"
        "A directed acyclic graph (DAG) represents the computation.\n",
        set(),
    ),
    "expansion duplicated inside its own \\index key is not over-expansion": (
        "[^fn-nas]: **Neural Architecture Search (NAS) Carbon Cost**\\index{Neural Architecture Search (NAS) Carbon Cost!definition}: The reported figure is contested.\n",
        set(),
    ),
    "footnote definition head repeating the expansion is exempt": (
        "A directed acyclic graph (DAG) represents the computation.\n"
        "\n"
        "[^fn-dag]: **Directed Acyclic Graph (DAG)**: The scheduling structure.\n",
        set(),
    ),
    "formal bold definition repeating the expansion is exempt": (
        "Neural architecture search (NAS) explores candidate models.\n"
        "**Neural Architecture Search (NAS)**\\index{NAS!definition} automates architecture design.\n",
        set(),
    ),
    "bold emphasis without a definition index is still over-expansion": (
        "Neural architecture search (NAS) explores candidate models.\n"
        "Later, **neural architecture search (NAS)** narrows the space.\n",
        {(AGAIN, "NAS")},
    ),
    "three body expansions flag the second and third": (
        "A directed acyclic graph (DAG) is built.\n"
        "The directed acyclic graph (DAG) is optimized.\n"
        "The directed acyclic graph (DAG) is scheduled.\n",
        {(AGAIN, "DAG")},
    ),
    "a term beside its abbreviation, after a hyphen": (
        "Using -RBAC (role-based access control) defines the term.\n"
        "Subsequent RBAC checks pass.\n",
        set(),
    ),
    "DP inside DP-SGD is another term": (
        "Hyphenated DP-SGD uses clipped gradients.\n",
        set(),
    ),
    "an abbreviation that ends in a period": (
        "Samples are independent and identically distributed (i.i.d.) here.\n"
        "Using i.i.d. batches preserves the estimator.\n",
        set(),
    ),
}


@pytest.mark.parametrize("text, expected", CASES.values(), ids=CASES)
def test_abbreviations(text, expected):
    found = CHECK.find(Page("vol1/a.qmd", text))
    assert {(finding.code, finding.message.split("'")[1]) for finding in found} == expected


def test_pages_that_list_terms_or_name_people_are_exempt():
    for path in (
        "vol1/backmatter/glossary/glossary.qmd",
        "vol1/parts/foundations_principles.qmd",
        "vol4/frontmatter/acknowledgements.qmd",
    ):
        assert not CHECK.applies_to(path)
    assert CHECK.applies_to("vol4/01_boundary/01_boundary.qmd")
