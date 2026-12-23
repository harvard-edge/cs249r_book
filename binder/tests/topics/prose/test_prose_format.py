"""``format mitpress-terms`` makes the changes that ``spelling-dict`` reports."""

import pytest

from binder.topics.check import Page
from binder.topics.prose import spelling_dict
from binder.topics.prose.format import fix_terms

BEFORE = "---\ntitle: tradeoff\n---\nTradeoffs? A tradeoff of data sets in pytorch and `tradeoff`."


@pytest.mark.parametrize("ending", ["", "\n", "\nWifi, wifi.\n\n"])
def test_fix_terms(ending):
    after = fix_terms(BEFORE + ending)
    assert "A trade-off of datasets in PyTorch and `tradeoff`." in after
    assert after.startswith("---\ntitle: tradeoff\n---\n")
    assert after.count("\n") == (BEFORE + ending).count("\n")
    assert fix_terms(after) == after
    assert not list(spelling_dict.find(Page("a.qmd", after)))


def test_exempt_phrases_are_left_alone():
    text = "A limited data set is defined by law.\n"
    assert fix_terms(text) == text
