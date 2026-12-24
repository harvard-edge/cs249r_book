"""One source failing must not stop the others, or bring back an old school list."""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import adopters_discover  # noqa: E402
import adopters_intake  # noqa: E402
import affiliations  # noqa: E402
import build_adopters as ba  # noqa: E402
import build_institutions  # noqa: E402

READER = {"domain": "example.edu", "name": "Example University", "country": "Chile", "latlon": [1, 2]}
HIPO = {"new.edu": {"name": "New University", "country": "Peru", "domains": ["new.edu"]},
        "example.edu": {"name": "Example University", "country": "Chile", "domains": ["example.edu"]}}
COURSE = {"name": "Course School", "domain": "course.example", "city": "", "country": "Peru", "latlon": [3, 4],
          "kind": "course", "source": "discovered",
          "courses": [{"title": "CS 1", "url": "https://course.example/cs1"}]}


@pytest.fixture
def gather(tmp_path, monkeypatch):
    """gather() with the network replaced; returns the cache it writes."""
    monkeypatch.setattr(ba, "CACHE", tmp_path / "cache.json")
    monkeypatch.setattr(ba, "GEO_CACHE", tmp_path / "geo.json")
    monkeypatch.setattr(ba, "PUBLISHED", (tmp_path / "live.json").as_uri())
    monkeypatch.setattr(build_institutions, "CACHE_DIR", tmp_path)
    monkeypatch.setattr(affiliations, "_token", lambda: "x")
    monkeypatch.setattr(build_institutions, "load_hipo", lambda: HIPO)
    monkeypatch.setattr(ba, "geocode", lambda query, geo: [5, 6])
    monkeypatch.setattr(build_institutions, "fetch_ga4_rows", list)
    monkeypatch.setattr(adopters_intake, "submissions", lambda *a, **k: ([], []))
    monkeypatch.setattr(adopters_discover, "discovered", lambda *a, **k: ([COURSE], []))
    ba.CACHE.write_text(json.dumps({"generated": "2020-01-01T00:00:00+00:00", "readers": []}))

    def run() -> dict:
        assert ba.gather() == 0
        return json.loads(ba.CACHE.read_text())
    return run


def live(tmp_path, *readers, updated="2026-12-20T00:00:00+00:00"):
    (tmp_path / "live.json").write_text(json.dumps(
        {"generated": "2026-12-24T00:00:00+00:00", "readers_updated": updated,
         "readers": [{**r, "logo": "x"} for r in readers]}))


def visits(monkeypatch, *hosts):
    rows = [{"host": h, "city": "", "country": "", "users": 1} for h in hosts]
    monkeypatch.setattr(build_institutions, "fetch_ga4_rows", lambda: rows)


@pytest.mark.parametrize("host", ["canvas.new.edu", "new.edu", "new.instructure.com"])
def test_one_reader_adds_a_school_and_the_others_stay(gather, tmp_path, monkeypatch, host):
    live(tmp_path, READER)
    visits(monkeypatch, host, "google.com", "example.edu")
    cache = gather()
    assert cache["readers"] == [READER, {"domain": "new.edu", "name": "New University", "country": "Peru",
                                         "latlon": [5, 6]}]
    assert cache["readers_updated"] == cache["generated"] > "2026"


def test_a_school_that_teaches_with_the_book_is_not_also_a_reader(gather, tmp_path, monkeypatch):
    taught = ba.teaching()[0]
    live(tmp_path, READER, {**READER, "domain": taught["domain"], "name": taught["name"]})
    assert gather()["readers"] == [READER]


def test_a_failed_ga_fetch_keeps_the_live_list_and_its_date(gather, tmp_path, monkeypatch, capfd):
    def down():
        raise RuntimeError("no access")
    monkeypatch.setattr(build_institutions, "fetch_ga4_rows", down)
    live(tmp_path, READER)
    cache = gather()
    assert cache["readers"] == [READER]
    assert cache["readers_updated"] == "2026-12-20T00:00:00+00:00"    # so the run turns red after a week
    assert "::warning::" in capfd.readouterr().err


def test_without_the_live_site_the_cached_list_is_kept(gather, monkeypatch):
    ba.CACHE.write_text(json.dumps({"generated": "2020-01-01T00:00:00+00:00", "readers": [READER]}))
    assert gather()["readers"] == [READER]


def test_large_icons_are_left_out(gather, tmp_path, monkeypatch):
    live(tmp_path)
    monkeypatch.setattr(ba, "ICON_CACHE", tmp_path / "icons.json")
    big = "data:image/png;base64," + "A" * (ba.MAX_ICON_BYTES * 2)
    ba.ICON_CACHE.write_text(json.dumps({"big.edu": big, "small.edu": "data:image/png;base64,AAAA"}))
    monkeypatch.setattr(ba, "payload", lambda: {"teaching": [], "readers": [
        {"domain": "big.edu", "logo": big}, {"domain": "small.edu", "logo": None}]})
    asked = []

    def refuse(req, **kw):
        asked.append(getattr(req, "full_url", req))
        raise OSError("offline")
    monkeypatch.setattr(ba.urllib.request, "urlopen", refuse)
    ba.refresh_icons()
    assert list(json.loads(ba.ICON_CACHE.read_text())) == ["small.edu"]
    assert any("big.edu" in url for url in asked) and not any("small.edu" in url for url in asked)


def test_one_failing_course_source_does_not_hide_the_other(gather, monkeypatch):
    def broken(*a, **k):
        raise OSError("down")
    monkeypatch.setattr(adopters_intake, "submissions", broken)
    out = ba.candidates()
    assert out["courses"] == [COURSE] and "could not be read" in out["notes"][0]


def test_only_courses_a_person_merged_are_published(gather):
    ba.CACHE.write_text(json.dumps({"extra": [COURSE], "readers": []}))
    assert COURSE["domain"] not in {s["domain"] for s in ba.payload()["teaching"]}


def test_a_collection_of_courses_is_not_a_course(monkeypatch):
    def found(desc):
        cand = {"slug": "someone/notes", "url": "https://github.com/someone/notes", "desc": desc,
                "via": ["links the book"], "signals": ["course code in name or description"]}
        monkeypatch.setattr(adopters_discover, "gather", lambda tok: ({}, []))
        monkeypatch.setattr(adopters_discover, "score", lambda *a: [cand])
        monkeypatch.setattr(adopters_discover, "resolve_school", lambda *a: "example.edu")
        return adopters_discover.discovered("", matcher=None, known={"example.edu": READER}, geo={}, geocode=None)[0]
    assert not found("CMU 11-768, Berkeley CS294, Stanford CS329A/CS224V, Columbia")
    assert len(found("Lecture notes for COE 379L")) == 1


def test_a_shared_course_host_names_no_school():
    slugs = {"s": ["s.eduhk.hk"], "new": ["new.edu"]}
    hipo = {**HIPO, "s.eduhk.hk": {"name": "Another", "country": "", "domains": []}}
    assert build_institutions.classify("s.brightspace.com", hipo, slugs) is None
    assert build_institutions.classify("new.brightspace.com", hipo, slugs)["domain"] == "new.edu"


def test_a_school_missing_from_the_university_list_can_be_named_by_hand(gather, monkeypatch):
    visits(monkeypatch, "tecdigital.tec.ac.cr", "unknown.ac.cr")
    assert [r["name"] for r in gather()["readers"]] == ["Costa Rica Institute of Technology"]


def test_the_live_list_is_asked_for_by_name(monkeypatch):
    asked = []

    def refuse(req, **kw):
        asked.append(req.get_header("User-agent"))
        raise OSError("offline")
    monkeypatch.setattr(ba.urllib.request, "urlopen", refuse)
    assert ba.published() == {} and asked == [ba.UA]
