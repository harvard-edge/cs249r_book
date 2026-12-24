"""Each prose and punctuation check, on lines that break its rule and lines that follow it."""

import time

import pytest

from binder.topics import prose
from binder.topics.check import Page

CHECK_BY_NAME = {f"{check.group}:{check.name}": check for check in prose.CHECKS}
SECTION = "# Title {#sec-title}\n## Part {#sec-part}\n"

# check: (code, lines it must report, lines it must accept)
LINES = {
    "prose:sentence-start": (
        "sentence_starts_lowercase",
        ["It ends. this starts.", "It ends.** next bold.", "Uses $E$. this section explains."],
        [
            "It ends. This starts.",
            "Done. bfloat16 reduces memory.",
            "See Fig. three, Smith et al. found, i.i.d. data, wait... then on.",
            '"How fast?" is the question.',
            "- It ends. this is a list.",
            "| It ends. this is a table |",
            "Runs `a. b` and $a. b$.",
        ],
    ),
    "prose:manual-et-al": (
        "manual_et_al",
        ["Smith et al. measured this."],
        ["@smith2020 measured this.", "Smith et al. [-@smith2020] measured this."],
    ),
    "prose:underscore-italics": (
        "underscore_italics",
        ["A _statistical_ claim."],
        ["A *statistical* claim.", "_Why does memory bind first?_", "The name snake_case_name."],
    ),
    "prose:standalone-prose": (
        "standalone_prose",
        ["This volume builds on it.", "## The companion volume", "See Volume II.", "- Vol. 3 is"],
        ["This book builds on it.", "The data volume grew.", "Run `this volume`.", "See @sec-volume."],
    ),
    "prose:contractions": (
        "contractions",
        ["The model can't fit.", "It's slow."],
        ["The model cannot fit.", 'They said "it\'s slow."', "| can't |", "Run `don't`."],
    ),
    "prose:spelling-dict": (
        "mitpress_spelling",
        ["The training data set is versioned.", "Runs on pytorch.", "A tradeoff."],
        [
            "HIPAA permits a limited data set with an agreement.",
            "Runs on PyTorch.",
            "Run `tradeoff` with $tradeoff$ [text](tradeoff.png) @sec-tradeoff [^fn-tradeoff].",
        ],
    ),
    "prose:duplicate-words": (
        "duplicate_word",
        ["Loading the the weights.", "The the start."],
        ["Loading the weights.", "It had had time.", "The log log bound.", "::: the the"],
    ),
    "prose:coined-nouns": (
        "coined_noun",
        ["Keep a ledger.", "| Ledgers |", "## The ledger"],
        ["Keep a list.", "Run `ledger`.", "<!-- the ledger -->"],
    ),
    "prose:above-below": (
        "mitpress_above_below",
        ["As shown above, it binds.", "See below."],
        ["As @fig-a shows, it binds.", "The line above the axis.", "## See below"],
    ),
    "prose:ascii": ("non_ascii", ["A naïve plan."], ["A naive plan.", "<!-- naïve -->"]),
    "prose:acknowledgements": (
        "mitpress_acknowledgements", ["# Acknowledgements"], ["# Acknowledgments"]),
    "prose:compound-prefix": (
        "compound-prefix-closeup",
        ["A pre-trained model.", "Non-zero weights."],
        [
            "A pretrained model.",
            "A multi-layer network.",
            "Generative Pre-trained Transformer",
            "**Pre-training** is defined.",
            "| pre-trained |",
            "Run `pre-training`.",
        ],
    ),
    "prose:concept-caps": (
        "concept-term-capitalization",
        [
            "The Iron Law decomposes performance into three terms.",
            "We face a Memory Wall at the edge of the roofline.",
            "The Bitter Lesson of seventy years of AI research.",
            "Engineers hit a Compute Wall as batch sizes grow.",
            "A Power Wall limits datacenter density.",
            "The Verification Gap is the gap between testing and guaranteeing.",
            "The Degradation Equation describes silent reliability decay.",
            "The Scaling Laws predict model quality as a function of compute.",
            "A Data Wall constrains the training corpus.",
            "Each ML Node runs a dedicated scheduler.",
            "A quick Napkin Math tells you the order of magnitude.",
            "The Latency Cliff appears when batch size exceeds the budget.",
            "A Starving Accelerator is bottlenecked on data delivery.",
            "The Four Pillars Framework organizes our analysis.",
            "With Data Gravity, computation pulls toward large corpora.",
            "Periodic **Defragmentation** consolidates free accelerators.",
            "A third strategy, **Over-Subscription**, admits excess demand.",
            '::: {.callout-definition title="Memory Wall"}',
            '::: {.callout-perspective title="Limits"} The Iron Law and the Iron Law.',
        ],
        [
            "Iron Law decomposes performance into three terms.",
            "Memory Wall is the binding constraint at this scale.",
            "The Data Gravity Invariant determines where the model runs.",
            "Principle: the Data as Code Invariant governs reproducibility.",
            "## The Iron Law of ML Systems",
            "# Memory Wall and Power Wall",
            "### The Bitter Lesson",
            "Earlier discussion \\index{Iron Law!definition} established the framework.",
            '::: {.callout-principle title="The Iron Law of ML Systems"}',
            '::: {.callout-perspective title="Lifecycle stages and the Iron Law"}',
            "| **Iron Law** | **Memory Wall** | **Power Wall** |",
            "This comes from the Iron Law of Processor Performance [@patterson2021hardware].",
            'Sutton\'s essay "The Bitter Lesson" argues that scale wins.',
            "Richard Sutton's Bitter Lesson is one of the most-cited arguments.",
            "The iron law decomposes performance into three terms.",
            "Engineers hit a memory wall when bandwidth saturates.",
            "The bitter lesson is that scale beats cleverness.",
        ],
    ),
    "prose:latin-abbrevs": (
        "latin-running-text",
        [
            "Models are trained on large datasets, e.g., ImageNet for vision tasks.",
            "The optimizer has several variants, i.e., Adam, SGD, and RMSProp.",
            "Common operations include matrix multiply, etc., across GPUs.",
            "The range $[0, 1)$ is open, e.g., at one.",
        ],
        [
            "Models are trained on large datasets (e.g., ImageNet).",
            "A family of optimizers (including Adam (2014), SGD, etc.) is available.",
            "Set `flags.etc.` in the YAML config file.",
            "The dataset is well known [@deng2009imagenet].",
            "### Common optimizers, e.g., Adam and SGD",
            "Later discussion \\index{example, e.g.} expands on this.",
            "| **Optimizer** | **Use Case** | **Notes, e.g., memory** |",
        ],
    ),
    "punctuation:emdash": (
        "mitpress_spaced_emdash",
        ["One machine — or many."],
        ["One machine—or many.", "| a | — |", '![](a){fig-cap="a — b"}'],
    ),
    "punctuation:slash": (
        "mitpress_spaced_slash",
        ["For training / inference."],
        ["For training/inference.", "<!-- training / inference -->"],
    ),
    "punctuation:vs-period": (
        "mitpress_vs_period",
        ["Compare training vs inference."],
        ["Compare training vs. inference.", "See @fig-a for training vs inference."],
    ),
    "punctuation:eg-ie-comma": (
        "mitpress_eg_ie_comma",
        ["For vision (e.g. ImageNet).", "The last (i.e. third) one."],
        ["For vision (e.g., ImageNet)."],
    ),
    "punctuation:hyphen-range": (
        "mitpress_hyphen_range",
        ["It draws 100-200 watts."],
        ["It draws 100–200 watts.", "It fixes CVE-2024-3094.", "Call 555-100.", "Is $100-200$."],
    ),
    "punctuation:quotes": (
        "quote_punctuation_placement",
        ['It hits the "memory wall".', "It hits the “wall”, then stops."],
        ['It hits the "memory wall."', 'Inline code `"key",` and math $x".$ are ignored.'],
    ),
}  # fmt: skip

# name: (check, page text, the (line, code) pairs it must report)
PAGES = {
    "split paragraph": (
        "prose:unblended-prose", "One.\n Two.\n", [(2, "unblended_prose")]),
    "whole paragraph": (
        "prose:unblended-prose", "One. Two.\nThree\n Four.\n\n```\na.\n B\n```\n", []),
    "section names itself": (
        "prose:self-referential-xref",
        SECTION + "See @sec-part and @sec-title.\n",
        [(3, "mitpress_self_referential_xref")] * 2,
    ),
    "section names another": (
        "prose:self-referential-xref",
        SECTION
        + "See @sec-other, or @sec-part through @sec-end.\n| @sec-part |\n"
        + "## Next {#sec-next}\nAfter @sec-part.\n",
        [],
    ),
    "front matter and code": (
        "prose:sentence-start", "---\na: One. two.\n---\n```\nOne. two.\n```\n$$\nOne. two.\n$$\n", []),
    "comment over several lines": (
        "prose:standalone-prose", "<!-- one\nthis volume\n-->\nText.\n", []),
}  # fmt: skip


@pytest.mark.parametrize(
    "name, line, bad",
    [(name, line, True) for name, (_, bad, _) in LINES.items() for line in bad]
    + [(name, line, False) for name, (_, _, good) in LINES.items() for line in good],
)
def test_line(name, line, bad):
    codes = {found.code for found in CHECK_BY_NAME[name].find(Page("vol1/a.qmd", line + "\n"))}
    assert codes == ({LINES[name][0]} if bad else set())


@pytest.mark.parametrize("name, text, expected", PAGES.values(), ids=PAGES)
def test_page(name, text, expected):
    found = CHECK_BY_NAME[name].find(Page("vol1/a.qmd", text))
    assert [(finding.line, finding.code) for finding in found] == expected


def test_every_check_has_a_failing_and_a_passing_case():
    outcomes = {name: {bool(bad), not good} for name, (_, bad, good) in LINES.items()}
    for name, _, expected in PAGES.values():
        outcomes.setdefault(name, set()).add(bool(expected))
    tested_elsewhere = {
        "figures:alt-text-style",
        "prose:abbreviation-first-use",
        "spelling:prose",
        "spelling:tikz",
    }
    assert set(outcomes) == set(CHECK_BY_NAME) - tested_elsewhere
    assert all(outcome == {True, False} for outcome in outcomes.values())


def test_the_suggestion_is_the_corrected_line():
    find = CHECK_BY_NAME["prose:compound-prefix"].find
    found = list(find(Page("a.qmd", "The PRE-TRAINED and Pre-training of non-zero.\n")))
    assert [f.message.split(" -> ")[1] for f in found] == ["PRETRAINED", "Pretraining", "nonzero"]
    assert {f.suggestion for f in found} == {"The PRETRAINED and Pretraining of nonzero."}


def test_glossaries_keep_their_own_spelling():
    check = CHECK_BY_NAME["prose:spelling-dict"]
    assert not check.applies_to("vol1/backmatter/glossary/glossary.qmd")
    assert check.applies_to("vol1/01_introduction/01_introduction.qmd")


def test_a_long_run_of_asterisks_is_read_in_linear_time():
    page = Page("a.qmd", "." + "*" * 44 + "!")
    start = time.perf_counter()
    assert not list(CHECK_BY_NAME["prose:sentence-start"].find(page))
    assert time.perf_counter() - start < 1
