"""The audit scan reports what the topic checks find."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))

from audit.topic_checks import TOPIC_CATEGORIES  # noqa: E402


def test_findings_become_audit_issues():
    check = TOPIC_CATEGORIES["compound-prefix-closeup"]
    issues, number = check.check(Path("vol1/a.qmd"), "A pre-trained model.\n", "vol1", 3)
    assert number == 4
    assert [(i.category, i.line, i.auto_fixable) for i in issues] == [
        ("compound-prefix-closeup", 1, True)]
    assert issues[0].suggested_after == "A pretrained model."


def test_exempt_pages_are_skipped():
    check = TOPIC_CATEGORIES["abbreviation-first-use"]
    page = Path("vol1/parts/a_principles.qmd")
    assert check.check(page, "The DAG runs.\n", "vol1", 0) == ([], 0)
