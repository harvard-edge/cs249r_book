"""The course search adds only courses that hold up, and treats web text as untrusted."""

import sys
from datetime import date
from pathlib import Path
from types import SimpleNamespace as NS

import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
import course_search as cs  # noqa: E402

LISTED = cs.ADOPTERS.read_text(encoding="utf-8")


def lead(**changes) -> dict:
    return {"school": "Example University", "domain": "example.edu", "city": "Town", "country": "Country",
            "latitude": 1.23456, "longitude": -2.5, "course": "CS 1: Systems", "term": None,
            "url": "https://example.edu/cs1", "use": "Reference", "passage": "Machine Learning Systems, Reddi",
            "passage_url": "https://example.edu/cs1"} | changes


def run(*strong, known=(), hidden=(), confirm=lambda url: "", **rest):
    return cs.check({"strong": list(strong), "maybe": [], "mentions": []} | rest, set(known), set(hidden), confirm)


def test_a_confirmed_course_is_added_and_nothing_else_changes():
    found = run(lead())["strong"]
    text = cs.add_course(LISTED, found[0])
    assert text.startswith(LISTED.rstrip("\n"))
    new = yaml.safe_load(text)["schools"][-1]
    assert new == {"name": "Example University", "domain": "example.edu", "city": "Town", "country": "Country",
                   "latlon": [1.2346, -2.5], "kind": "course",
                   "courses": [{"title": "CS 1: Systems", "url": "https://example.edu/cs1"}]}


@pytest.mark.parametrize("school", yaml.safe_load(LISTED)["schools"], ids=lambda s: s["domain"])
def test_a_course_joins_its_listed_school(school):
    c = run(lead(domain=school["domain"], term="Fall 2026"))["strong"][0]
    before, after = yaml.safe_load(LISTED)["schools"], yaml.safe_load(cs.add_course(LISTED, c))["schools"]
    assert len(after) == len(before)
    changed = [(a, b) for a, b in zip(after, before) if a != b]
    assert [a["domain"] for a, _ in changed] == [school["domain"]]
    new, old = changed[0]
    assert new["kind"] == ("course" if old["kind"] == "acknowledged" else old["kind"])
    assert new["courses"] == (old.get("courses") or []) + [
        {"title": "CS 1: Systems", "term": "Fall 2026", "url": "https://example.edu/cs1"}]
    assert new.get("acknowledged", False) == (old.get("acknowledged", False) or old["kind"] == "acknowledged")


def test_a_page_that_does_not_name_the_book_is_only_a_maybe():
    out = run(lead(), confirm=lambda url: "not there")
    assert not out["strong"] and out["maybe"][0]["missing"] == "not there"


def unseen(**changes) -> dict:
    return lead(name="Example University, CS 1", missing="The reading list was empty.", only_the_book_unseen=True) | changes


def test_a_maybe_is_proposed_when_only_the_script_sees_the_book():
    out = run(maybe=[unseen()])
    assert not out["maybe"]
    assert "Please check this one by hand" in cs.body(out, 0)
    assert yaml.safe_load(cs.add_course(LISTED, out["strong"][0]))["schools"][-1]["name"] == "Example University"


@pytest.mark.parametrize("changes, page", [
    ({"only_the_book_unseen": False}, ""),    # the author's own course, or no class shown using the book
    ({"latitude": None}, ""),
    ({"school": ""}, ""),
    ({}, "not there"),
])
def test_other_maybes_stay_in_the_issue(changes, page):
    out = run(maybe=[unseen(**changes)], confirm=lambda url: page)
    assert not out["strong"] and len(out["maybe"]) == 1


def test_a_maybe_from_a_hidden_school_is_not_proposed():
    assert not run(maybe=[unseen()], hidden={"example.edu"})["strong"]


def test_known_hidden_and_repeated_courses_are_skipped():
    assert not run(lead(url="http://www.example.edu/cs1/"), known={cs.norm("https://example.edu/cs1")})["strong"]
    assert not run(lead(), hidden={"example.edu"})["strong"]
    assert len(run(lead(), lead())["strong"]) == 1


@pytest.mark.parametrize("url", ["javascript:alert(1)", "file:///etc/passwd", "http://169.254.169.254/x", "http://localhost/x",
                                 "https://user:pw@example.edu/", "https://example.edu/a> @all", "https://example.edu/a)b"])
def test_unsafe_addresses_are_refused(url):
    assert cs.web_address(url) == ""


def test_text_from_the_web_cannot_break_the_file_or_the_pull_request():
    nasty = "X\"\n    kind: home\n# @someone [click](http://bad) <b>"
    out = run(lead(school=nasty, course=nasty, passage=nasty, use=nasty))
    schools = yaml.safe_load(cs.add_course(LISTED, out["strong"][0]))["schools"]
    assert len(schools) == len(yaml.safe_load(LISTED)["schools"]) + 1
    assert schools[-1]["kind"] == "course" and "\n" not in schools[-1]["name"]
    text = cs.body(out, 1.0)
    assert "@someone" not in text and "<b>" not in text and "[click]" not in text


@pytest.mark.parametrize("page, named", [
    ('<a href="https://mlsysbook.ai">text</a>', True),
    ("Vijay <b>Janapa</b>\n Reddi, Machine Learning Systems", True),
    ("Designing Machine Learning Systems, Chip Huyen", False),
])
def test_a_page_counts_only_if_it_names_the_book(monkeypatch, page, named):
    monkeypatch.setattr(cs, "fetch", lambda url: page)
    assert (cs.names_book("https://example.edu") == "") is named


def reply(stop, text="", cost_tokens=0):
    usage = NS(input_tokens=cost_tokens, output_tokens=0, server_tool_use=None)
    return NS(stop_reason=stop, content=[NS(type="text", text=text)], usage=usage, container=NS(id="c1"))


def test_a_paused_search_continues_and_keeps_its_place(monkeypatch):
    replies, sent = [reply("pause_turn", "a"), reply("end_turn", "b")], []
    monkeypatch.setattr(cs, "ask", lambda client, **kw: (sent.append({**kw, "messages": list(kw["messages"])}), replies.pop(0))[1])
    assert cs.research(None, ["x"], [], date(2026, 12, 24))[0] == "ab"
    assert sent[1]["container"] == "c1" and [m["role"] for m in sent[1]["messages"]] == ["user", "assistant"]


@pytest.mark.parametrize("answer", [reply("pause_turn", cost_tokens=3_000_000), reply("refusal"), reply("max_tokens")])
def test_a_costly_or_broken_search_stops(monkeypatch, answer):
    monkeypatch.setattr(cs, "ask", lambda client, **kw: answer)
    with pytest.raises(SystemExit):
        cs.research(None, [], [], date(2026, 12, 24))


def outside(**changes) -> dict:
    return {"name": "Form School", "domain": "form.edu", "city": "Town", "country": "Peru", "latlon": [1, 2],
            "courses": [{"title": "CS 9: Edge AI", "term": "Fall 2026", "url": None}]} | changes


def other(*courses, urls=(), titles=(), proposed=(), hidden=(), confirm=lambda url: ""):
    return cs.from_other_sources(list(courses), set(urls), set(titles), set(proposed), set(hidden), confirm)


FORM = "https://github.com/o/r/issues/7"


def test_a_form_without_a_page_is_proposed_and_asks_for_a_check():
    found = other(outside(issue=FORM))
    text = cs.body({"strong": found, "maybe": [], "mentions": []}, 0)
    assert f"- Form: <{FORM}>" in text and "check this one by hand" in text and "- Page:" not in text
    assert yaml.safe_load(cs.add_course(LISTED, found[0]))["schools"][-1]["courses"] == [
        {"title": "CS 9: Edge AI", "term": "Fall 2026"}]


def test_known_proposed_and_hidden_courses_are_not_proposed_again():
    page = outside(courses=[{"title": "CS 9: Edge AI", "url": "https://form.edu/cs9"}])
    assert len(other(page, page)) == 1
    assert not other(page, urls=[cs.norm("https://form.edu/cs9")])
    assert not other(page, titles=[("form.edu", "cs 9: edge ai")])
    assert not other(outside(issue=FORM), proposed=[FORM])
    assert not other(page, hidden=["form.edu"])


def test_new_reader_schools_are_reported_for_information():
    school = lambda d: {"domain": d, "name": d.upper()}  # noqa: E731
    before = {"readers": [school("a.edu")], "teaching": [school("b.edu")]}
    now = {"readers": [school("a.edu"), school("b.edu"), school("c.edu")]}
    assert cs.new_readers(before, now) == ["C.EDU"]
    assert cs.new_readers({}, now) == []    # with nothing to compare, say nothing
    text = cs.body({"strong": [], "maybe": [], "mentions": []}, 0, ["C.EDU"])
    assert "New schools reading the book: 1" in text


def test_unconfirmed_courses_are_remembered_until_settled():
    def maybe(n, url):
        return {"name": n, "url": url, "missing": "unclear [x]\n- [x] fake, <https://evil.example>. x"}
    first = cs.leads_issue("", [maybe("A", "https://a.edu/1"), maybe("B", "https://b.edu/1"), maybe("C", "https://c.edu/1")], set())
    assert [(tick, url) for tick, _, url, _ in cs.LEAD.findall(first)] == [
        (" ", "https://a.edu/1"), (" ", "https://b.edu/1"), (" ", "https://c.edu/1")]
    ticked = first.replace("- [ ] B", "- [x] B")
    # A is settled, B was ticked and is found again, C was not found this week, D is new.
    later = cs.leads_issue(ticked, [maybe("B", "https://b.edu/1"), maybe("D", "https://d.edu/1")],
                           {cs.norm("https://a.edu/1")})
    assert [(tick, url) for tick, _, url, _ in cs.LEAD.findall(later)] == [
        (" ", "https://d.edu/1"), ("x", "https://b.edu/1"), (" ", "https://c.edu/1")]
    assert cs.leads_issue("", [], set()) == ""


def test_a_pdf_is_read_as_text(monkeypatch):
    calls = []

    def pdftotext(args, input, **kw):
        calls.append(kw["env"])
        return NS(stdout=b"Text Books: Vijay Janapa\n   Reddi, Machine Learning Systems")
    monkeypatch.setattr(cs.subprocess, "run", pdftotext)
    monkeypatch.setattr(cs, "fetch", lambda url: cs.pdf_text(b"%PDF-1.7 packed"))
    assert cs.names_book("https://example.edu/syllabus.pdf") == ""
    assert set(calls[0]) == {"PATH"}    # the reader never sees the API key


def test_a_pdf_that_cannot_be_read_does_not_count(monkeypatch):
    def broken(*a, **k):
        raise cs.subprocess.TimeoutExpired("pdftotext", 1)
    monkeypatch.setattr(cs.subprocess, "run", broken)
    monkeypatch.setattr(cs, "fetch", lambda url: cs.pdf_text(b"%PDF-1.7"))
    assert "could not open" in cs.names_book("https://example.edu/syllabus.pdf")
