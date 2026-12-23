"""Each bibliography and source check, on a page that breaks its rule and one that follows it."""

import json
import urllib.error

import pytest

from binder.cli.core.bib_parser import compute_entry_hash
from binder.cli.core.citations import citations
from binder.topics import bib
from binder.topics.bib import case_studies, integrity, links, orphans, verify, web
from binder.topics.bib.key_content import surnames
from binder.topics.bib.markdown import stories
from binder.topics.check import Page

CHECK_BY_NAME = {check.name: check for check in bib.CHECKS}


def article(key="smith2020", **changes):
    """Return a correct entry, with some fields changed or (None) left out."""
    fields = {
        "author": "Smith, Jane",
        "title": "Systems design for machine learning",
        "journal": "Nature",
        "volume": "1",
        "year": "2020",
        **changes,
    }
    body = "".join(f"  {name} = {{{text}}},\n" for name, text in fields.items() if text)
    return f"@article{{{key},\n{body}}}\n"


def paper(**changes):
    fields = {
        "author": "Smith, Jane",
        "title": "Systems design",
        "booktitle": "Proceedings of Machine Learning and Systems",
        "publisher": "ACM",
        "year": "2020",
        **changes,
    }
    body = "".join(f"  {name} = {{{text}}},\n" for name, text in fields.items())
    return f"@inproceedings{{smith2020,\n{body}}}\n"


def story(body):
    return f'::: {{.callout-war-story title="Crash"}}\n{body}\n:::\n'


def styles(*rules):
    return [(1, f"bib_style_{rule}") for rule in rules]


# name: (check, page text, the (line, code) pairs it must report)
# fmt: off
CASES = {
    "complete entry": ("hygiene", article(), []),
    "date instead of year": ("hygiene", article(year=None, date="2020-05-01"), []),
    "no journal": ("hygiene", article(journal=None), [(1, "missing-required-field")]),
    "et al.": ("hygiene", article(author="Smith, Jane and others et al."), [(1, "author-et-al")]),
    "dash for an author": ("hygiene", article(author="---"), [(1, "author-em-dash")]),
    "empty author": (
        "hygiene", article(author="Smith, Jane and {} and Doe, Al"),
        [(1, "author-empty-name-segment")]),
    "and inside braces": ("hygiene", article(author="{Research and Markets}"), []),
    "emoji": ("hygiene", article(title="Fast \U0001f680"), [(1, "unsupported-field-glyph")]),
    "accent": ("hygiene", article(author="Müller, Anna"), []),
    "unclosed entry": ("hygiene", "@article{a,\n title = {x\n", [(0, "parse-error")]),

    "house style": ("style", article(), []),
    "initials": ("style", article(author="Smith, J."), styles("author-initials-only")),
    "no volume": ("style", article(volume=None), styles("article-missing-volume")),
    "preprint without volume": ("style", article(volume=None, journal="arXiv preprint"), []),
    "short journal": ("style", article(journal="Proc. IEEE"), styles("journal-abbreviated")),
    "one hyphen": ("style", article(pages="1-9"), styles("pages-single-hyphen")),
    "pp.": ("style", article(pages="pp. 1--9"), styles("pages-has-prefix")),
    "doi link": ("style", article(doi="https://doi.org/10.1/x"), styles("doi-with-prefix")),
    "title period": ("style", article(title="A title."), styles("title-trailing-period")),
    "title capitals": (
        "style", article(title="SYSTEMS DESIGN FOR LEARNING"), styles("title-appears-all-caps")),
    "title And": (
        "style", article(title="Systems And design"),
        styles("title-suspect-titlecase-function")),
    "unknown publisher": (
        "style", paper(publisher="Nobody Press"), styles("publisher-not-canonical")),
    "venue acronym": (
        "style", paper(booktitle="NeurIPS"), styles("booktitle-suspect-acronym-only")),
    "venue capitals": (
        "style", paper(booktitle="PROCEEDINGS OF THE CONFERENCE ON SYSTEMS"),
        styles("booktitle-appears-all-caps")),

    "same key twice": (
        "duplicate-keys", article() + article(), [(8, "bib_duplicate_key")]),
    "two keys": ("duplicate-keys", article() + article("doe2020"), []),

    "wrong year": ("key-year", article(year="2015"), [(1, "bib_key_year_mismatch")]),
    "year after the preprint": ("key-year", article(year="2021"), []),
    "standard number": ("key-year", article("iso26262road"), []),

    "wrong author": ("key-content", article("jones2020"), [(1, "bib_key_surname_mismatch")]),
    "wrong author and year": (
        "key-content", article("jones2010"),
        [(1, "bib_key_surname_mismatch"), (1, "bib_key_year_mismatch")]),
    "second author": ("key-content", article("jones2020", author="Smith, A and Jones, B"), []),
    "short surname": ("key-content", article("hebert2020", author="H{\\'e}bert-Johnson, U"), []),
    "organization": ("key-content", article("gemini2020", author="{Google Research}"), []),

    "good source note": ("citations", ": Caption. Source: [@k]. {#tbl-a}\n", []),
    "source in a sentence": ("citations", "They share a common source: heat\n", []),
    "source note in code": ("citations", "```\nsource: x\n```\n", []),
    "lowercase source": ("citations", "source: [@k].\n", [(1, "lowercase_sources")]),
    "no period": ("citations", "Source: [@k]\n", [(1, "missing_periods")]),
    "two periods": ("citations", "Source: [@k]..\n", [(1, "double_periods")]),
    "bare key": ("citations", "Source: @k.\n", [(1, "malformed_citations")]),
    "two brackets": ("citations", "Source: [[@k]].\n", [(1, "extra_brackets")]),
    "asterisks": (
        "citations", "See *Source: [@k].*\n",
        [(1, "asterisk_sources"), (1, "missing_periods")]),

    "no provenance": ("case-study-provenance", "a\n" + story("Text."), [(2, "no-provenance")]),
    "provenance": ("case-study-provenance", story("Text.\n\n**Provenance:** report."), []),
}
# fmt: on


@pytest.mark.parametrize(("name", "text", "expected"), CASES.values(), ids=CASES)
def test_check(name, text, expected):
    found = CHECK_BY_NAME[name].find(Page("vol1/a.qmd", text))
    assert [(finding.line, finding.code) for finding in found] == expected


@pytest.fixture
def book(tmp_path):
    """Return a function that writes a file in ``books/`` and gives its page."""

    def write(path, text):
        file = tmp_path / "books" / path
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(text, encoding="utf-8")
        return Page(path, text, file)

    return write


def codes(findings):
    return [(finding.line, finding.code) for finding in findings]


def test_integrity_reports_each_citation_without_an_entry(book):
    book("references.bib", article())
    page = book("vol1/a.qmd", "See [@smith2020] and\n[@doe2021].\n")
    shared = book("shared/about.qmd", "See [@doe2021].\n")
    found = list(integrity.find_across([shared, page]))
    assert [(where.path, finding.line) for where, finding in found] == [("vol1/a.qmd", 2)]


def test_orphans_reports_entries_that_no_volume_cites(book):
    book("vol1/a.qmd", "See [@smith2020].\n")
    book("vol3/b.qmd", "See [@doe2021].\n")
    entries = article() + article("doe2021") + article("lee2022")
    found = list(orphans.find(book("references.bib", entries)))
    assert [finding.context for finding in found] == ["@article{lee2022}"]


@pytest.mark.parametrize(
    ("body", "expected"),
    [
        ("It fell [@smith2020]. See @fig-a.", []),
        ("It fell [@doe2021].", ["unresolved-key"]),
        ("It fell.", ["no-citation"]),
        ("The incident archive says it fell.", ["no-citation", "unverifiable-body"]),
    ],
)
def test_war_stories_need_a_source(book, body, expected):
    book("references.bib", article())
    page = book("vol1/a.qmd", story(body) + "\nAfter the box [@smith2020].\n")
    assert [finding.code for _, finding in case_studies.find_across([page])] == expected


def test_war_stories_need_a_bibliography(book):
    page = book("vol1/a.qmd", story("It fell [@smith2020]."))
    found = [finding.code for _, finding in case_studies.find_across([page])]
    assert found == ["missing-bibliography"]


def test_every_war_story_in_the_book_is_found():
    """The boxes were renamed once, and the check went on passing without reading any."""
    from binder.cli.core.project_config import default_repo_root

    texts = [p.read_text("utf-8") for p in (default_repo_root() / "books").glob("vol?/**/*.qmd")]
    found = sum(len(list(stories(Page("a.qmd", text)))) for text in texts)
    assert found == sum(text.count(".callout-war-story") for text in texts) > 0


def test_a_story_ends_where_its_box_ends():
    text = story("::: {.inner}\nx\n:::\nIt fell [@a2020].") + "Later [@b2020].\n"
    assert [found.sources for found in stories(Page("a.qmd", text))] == [["a2020"]]


@pytest.mark.parametrize(
    ("text", "keys"),
    [
        ("The $\\text{pass@k}$ estimator [@chen2021codex].", ["chen2021codex"]),
        ("$$\n\\text{pass@k}\n$$ {#eq-a}\n[@jones2021]", ["jones2021"]),
        ("It costs \\$5 [@doe2022], not \\$10.", ["doe2022"]),
        ("<!-- [@a2020] -->\n`@b2020`\n```\n@c2020\n```\n@d2020.", ["d2020"]),
        ("---\nauthor: '@a2020'\n---\n<style>\n@media x\n</style>\n@Fig-a, a@b.org", []),
    ],
)
def test_citations_are_read_from_prose(text, keys):
    assert [key for _, key in citations(text)] == keys


def test_surnames_reads_latex_accents():
    names = r"Mu{\v{s}}icki, Darko and Jos\'e Garc\'{i}a and Bucilu{\u{a}}, C"
    assert surnames(names) == ["Musicki", "Garcia", "Bucilua"]


ENTRY = article()
GOOD = {"entry_hash": compute_entry_hash(ENTRY.strip()), "status": "verified",
        "file": "references.bib", "details": {"source": "crossref"}}  # fmt: skip


@pytest.mark.parametrize(
    ("change", "code"),
    [
        ({}, None),
        ({"status": "invalid"}, "bib_invalid_entry"),
        ({"entry_hash": None}, "bib_missing_sha"),
        ({"entry_hash": "0"}, "bib_verification_drift"),
        ({"entry_hash": "0", "file": "other/paper.bib"}, None),
        ({"status": "metadata_fix"}, "bib_unverified_status"),
        ({"details": {"source": "unverified"}}, "bib_unauthenticated_source"),
    ],
)
def test_verify_compares_an_entry_with_its_record(book, change, code):
    page = book("references.bib", ENTRY)
    book("../bibs/manifest.json", json.dumps({"smith2020": {**GOOD, **change}}))
    assert codes(verify.find_offline(page)) == ([(1, code)] if code else [])


@pytest.mark.parametrize(
    ("record", "code"),
    [(None, "bib_verify_missing_manifest"), ("{", "bib_verify_corrupted_manifest")],
)
def test_verify_needs_a_readable_record(book, record, code):
    page = book("references.bib", ENTRY)
    if record:
        book("../bibs/manifest.json", record)
    assert codes(verify.find_offline(page)) == [(0, code)]


def test_verify_asks_about_the_doi_of_a_new_entry(book, monkeypatch):
    page = book("references.bib", article(doi="10.1/a") + article("doe2020"))
    book("../bibs/manifest.json", "{}")
    without_doi = (8 + 1, "bib_unverified_entry")
    assert codes(verify.find_offline(page)) == [without_doi, (1, "bib_unverified_doi_offline")]
    monkeypatch.setattr(verify, "why_not_registered", lambda doi: "HTTP 404")
    assert codes(verify.find(page)) == [without_doi, (1, "bib_unverified_doi")]
    monkeypatch.setattr(verify, "why_not_registered", lambda doi: "")
    assert codes(verify.find(page)) == [without_doi]


@pytest.mark.parametrize(
    ("reply", "code"),
    [
        ((200, ""), None),
        ((404, ""), "bib_dead_locator"),
        ((403, ""), "bib_locator_forbidden"),
        ((503, ""), "bib_locator_unconfirmed"),
        ((None, "TimeoutError"), "bib_locator_unconfirmed"),
    ],
)
def test_links_judges_each_reply(monkeypatch, reply, code):
    asked = []
    monkeypatch.setattr(links, "status_of", lambda url: asked.append(url) or reply)
    found = codes(links.find(Page("references.bib", article(doi="10.1/a"))))
    assert asked == ["https://doi.org/10.1/a"]
    assert found == ([(1, code)] if code else [])


def test_a_site_that_refuses_head_is_asked_again(monkeypatch):
    def request(url, method, timeout):
        if method == "HEAD":
            raise urllib.error.HTTPError(url, 405, "", None, None)
        return 200

    monkeypatch.setattr(web, "_request", request)
    assert web.status_of("https://example.org") == (200, "")


def test_web_requests_name_no_person():
    assert "@" not in web.USER_AGENT


def test_every_check_has_a_failing_and_a_passing_case():
    failing = {name for name, _, expected in CASES.values() if expected}
    passing = {name for name, _, expected in CASES.values() if not expected}
    own_tests = {"integrity", "orphans", "links", "verify", "case-studies"}
    assert failing == passing == set(CHECK_BY_NAME) - own_tests
