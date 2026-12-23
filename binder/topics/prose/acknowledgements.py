"""The book uses American spelling for "Acknowledgments".

Bad: ``# Acknowledgements``. Good: ``# Acknowledgments``.
"""

from __future__ import annotations

from typing import Iterator

from binder.topics.check import Check, Finding, Page


def find(page: Page) -> Iterator[Finding]:
    """Report each line with the British spelling."""
    for number, line in enumerate(page.lines, 1):
        if "Acknowledgements" in line:
            yield Finding(
                number,
                "mitpress_acknowledgements",
                'Use American spelling "Acknowledgments" not "Acknowledgements"',
                context=line.strip()[:80],
                severity="warning",
            )


CHECK = Check(
    group="prose",
    name="acknowledgements",
    report_name="mitpress-acknowledgements",
    description='American spelling: "Acknowledgments" not "Acknowledgements"',
    find=find,
    note="American spelling: Acknowledgments",
)
