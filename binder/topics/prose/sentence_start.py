"""A sentence starts with a capital letter.

Bad: ``It saves energy. this section explains why.``

Good: ``It saves energy. This section explains why.``

Terms whose canonical form starts with a lowercase letter (such as ``bfloat16``,
``cuDNN``, ``gRPC``, ``vLLM``, ``eBPF``) come automatically from ``rules/terms.yaml``
and ``prose_lowercase_ok`` in ``rules/index_allowlist.yaml`` and must match their
exact canonical casing.
"""

from __future__ import annotations

import re
from typing import Iterator

from binder.cli.core.rule_files import lowercase_initial_terms, rule_data
from binder.topics.check import Check, Finding, Page
from binder.topics.prose.markdown import paragraph_lines

ALLOWLIST_FILE = "index_allowlist.yaml"
TECH_TERMS_FILE = "terms.yaml"

_BREAK = re.compile(r"[.!?][*_]* {1,2}([a-z][\w-]*(?:[./][\w-]+)*)")
_NOT_AN_END = (
    re.compile(
        r"(?:^|[\s(\[])(?:e\.g|i\.e|cf|vs|etc|al|approx|[Ff]ig|[Ee]q|[Ss]ec|[Cc]h|[Nn]o|Dr|Prof"
        r"|Mr|Ms|Mrs|St|Inc|Ltd|Co|Jr|Sr|[Vv]ol|pp|p|ed|Eds)\.$"
    ),
    re.compile(r"(?:\b[A-Za-z]\.){2,}$"),  # i.i.d.
    re.compile(r"(?:\.|\u2026)\.$"),  # an ellipsis
)


def _allowed_sentence_starts() -> frozenset[str]:
    explicit = frozenset(str(x) for x in (rule_data(ALLOWLIST_FILE).get("prose_lowercase_ok") or []))
    return explicit | lowercase_initial_terms()


def find(page: Page) -> Iterator[Finding]:
    """Report each lowercase word that follows the end of a sentence."""
    allowed = _allowed_sentence_starts()
    for number, prose, line in paragraph_lines(page):
        for match in _BREAK.finditer(prose):
            before = prose[: match.start() + 1]
            word = match[1]
            base = word.split("-", 1)[0]
            if word in allowed or base in allowed or any(p.search(before) for p in _NOT_AN_END):
                continue
            yield Finding(
                number,
                "sentence_starts_lowercase",
                f"Sentence starts with the lowercase word '{word}'. Capitalize it, or "
                "rewrite so the clause joins the previous sentence.",
                context=line.strip()[:140],
            )


CHECK = Check(
    group="prose",
    name="sentence-start",
    report_name="sentence-start",
    description="Sentences start with a capital letter",
    find=find,
    note="a sentence must not start with a lowercase word",
    rule_file=(ALLOWLIST_FILE, TECH_TERMS_FILE),
)
