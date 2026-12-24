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
    monkeypatch.setattr(build_institutions, "load_hipo", dict)
    monkeypatch.setattr(build_institutions, "fetch_ga4_rows", list)
    monkeypatch.setattr(adopters_intake, "submissions", lambda *a, **k: ([], []))
    monkeypatch.setattr(adopters_discover, "discovered", lambda *a, **k: ([COURSE], []))
    ba.CACHE.write_text(json.dumps({"generated": "2020-01-01T00:00:00+00:00", "readers": []}))

    def run() -> dict:
        assert ba.gather() == 0
        return json.loads(ba.CACHE.read_text())
    return run


def no_stargazers():
    raise RuntimeError("only 0 stargazers fetched")


def test_a_failed_stargazer_fetch_keeps_the_live_list(gather, tmp_path, monkeypatch, capfd):
    monkeypatch.setattr(affiliations, "fetch_companies", no_stargazers)
    (tmp_path / "live.json").write_text(json.dumps(
        {"generated": "2026-12-24T00:00:00+00:00", "readers_updated": "2026-12-20T00:00:00+00:00",
         "readers": [{**READER, "logo": "x"}]}))
    cache = gather()
    assert "extra" not in cache                                       # courses wait for the pull request
    assert cache["readers"] == [READER]                               # the live list, not the older cache
    assert cache["readers_updated"] == "2026-12-20T00:00:00+00:00"    # still shows its age
    assert cache["generated"] > cache["readers_updated"]
    out = capfd.readouterr()
    assert "::warning::" in out.out + out.err


def test_without_the_live_site_the_cached_list_is_kept(gather, monkeypatch):
    monkeypatch.setattr(affiliations, "fetch_companies", no_stargazers)
    assert gather()["readers_updated"] == "2020-01-01T00:00:00+00:00"


def test_a_good_run_dates_the_list_now(gather, monkeypatch):
    monkeypatch.setattr(affiliations, "fetch_companies", list)
    cache = gather()
    assert cache["readers_updated"] == cache["generated"] > "2026"


def test_a_short_fetch_says_why(monkeypatch):
    monkeypatch.setenv("DISCOVERY_TOKEN", "x")

    def api(token, url, body=None):
        if url.endswith(affiliations.REPO):
            return {"stargazers_count": 1000}
        affiliations.last_error[:] = ["HTTP Error 403: Forbidden"]
        return None
    monkeypatch.setattr(affiliations, "_api", api)
    with pytest.raises(RuntimeError, match="0 stargazers.*403"):
        affiliations.fetch_companies()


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
