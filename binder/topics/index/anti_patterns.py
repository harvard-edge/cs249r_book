"""Index keys follow the house style across the whole book.

Bad: ``\\index{The Memory Wall}``, ``\\index{Cache!L1!misses}``, ``\\index{A & B}``,
or both ``\\index{Kernel}`` and ``\\index{Kernels}``.

Each kind of problem is reported once, at its first place in the book, with up
to three examples. The exceptions are in ``rules/index_allowlist.yaml``.
"""

from __future__ import annotations

import re
from functools import lru_cache
from typing import Callable, Iterable, Iterator, Sequence

import yaml

from binder.cli.core.project_config import default_repo_root, resolve_rule_path
from binder.topics.check import Check, Finding, Page
from binder.topics.index.markdown import UNINDEXED_PAGES, headword, tags

ALLOWLIST_FILE = "index_allowlist.yaml"
_PLURAL = re.compile(r"(?<![sui])s$")  # not "class", "corpus", or "analysis"
_ACRONYM_AT_END = re.compile(r".+\([A-Z][A-Z0-9]*\)$")

# Problems with one key: (code, label, test).
_KEY_RULES: tuple[tuple[str, str, Callable[[str], object]], ...] = (
    ("sub_subentries", "sub-subentries (A!B!C)", lambda key: key.count("!") >= 2),
    ("author_year", "author-year subentries",
     re.compile(r"![A-Z][a-zA-Z]+ [12][0-9]{3}\}?$").search),
    ("et_al", "et al. subentries", re.compile(r"et al", re.I).search),
    ("generic_bare", "generic-bare entries", lambda key: key in allowed("index_generic_bare")),
    ("inline_python", "inline-Python in keys", lambda key: "`{python}" in key),
    ("underscore_in_key", "underscore in keys", lambda key: "_" in key and "$" not in key),
    ("ampersand_unescaped", "unescaped &", re.compile(r"(?<!\\)&").search),
    ("article_leading", "article-leading mains", re.compile(r"^(The|A|An) ").match),
)


@lru_cache(maxsize=None)
def allowed(section: str) -> frozenset[str]:
    """Return one list from the allowlist file, or nothing when there is no file."""
    path = resolve_rule_path(default_repo_root(), ALLOWLIST_FILE)
    if not path.is_file():
        return frozenset()
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return frozenset(str(term) for term in data.get(section) or [])


def find_across(pages: Sequence[Page]) -> Iterator[tuple[Page, Finding]]:
    """Report each kind of problem once, at its first place."""
    keys: dict[str, tuple[Page, int]] = {}
    for page in pages:
        for number, key in tags(page):
            if "|" not in key:
                keys.setdefault(key, (page, number))
    heads: dict[str, tuple[Page, int]] = {}
    for key, place in keys.items():
        heads.setdefault(headword(key), place)

    for code, label, breaks_rule in _KEY_RULES:
        yield from _report(code, label, ((key, keys[key]) for key in keys if breaks_rule(key)))
    yield from _report(
        "plural_duplicates",
        "plural-vs-singular duplicates",
        (
            (f"{head[:-1]} / {head}", heads[head])
            for head in heads
            if len(head) > 3 and _PLURAL.search(head) and head[:-1] in heads
        ),
    )
    yield from _report(
        "parenthetical_acronym_heads",
        "parenthetical-acronym headwords",
        (
            (head, heads[head])
            for head in heads
            if _ACRONYM_AT_END.match(head) and head not in allowed("index_parenthetical_ok")
        ),
    )
    yield from _report(
        "lowercase_off_allowlist",
        "lowercase mains off allowlist",
        (
            (head, heads[head])
            for head in heads
            if head[:1].islower() and head not in allowed("index_lowercase_ok")
        ),
    )


def _report(
    code: str, label: str, hits: Iterable[tuple[str, tuple[Page, int]]]
) -> Iterator[tuple[Page, Finding]]:
    """Yield one finding that shows up to three of the hits, or nothing."""
    found = sorted(hits, key=lambda hit: hit[0])
    if not found:
        return
    examples = "; ".join(f"{text} ({page.path}:{line})" for text, (page, line) in found[:3])
    more = f" (+{len(found) - 3} more)" if len(found) > 3 else ""
    page, line = found[0][1]
    yield page, Finding(line, code, f"{label}: {len(found)} hit(s) — e.g. {examples}{more}")


CHECK = Check(
    group="index",
    name="anti-patterns",
    report_name="index-anti-patterns",
    description="\\index{} anti-patterns (corpus-level)",
    find_across=find_across,
    note="anti-patterns from the project index rules §9",
    skip=UNINDEXED_PAGES,
    rule_file=ALLOWLIST_FILE,
)
