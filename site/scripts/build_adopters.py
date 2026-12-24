#!/usr/bin/env python3
"""Where the book is taught and read, published as adopters.json.

Two sources, two lists:

  teaching  community/adopters.yml, curated. A school is listed when a public
            course page, syllabus or course repository assigns the book, or
            its instructor is named in the Vol. I acknowledgments.
  readers   inferred, refreshed on a schedule. A school is added once a reader
            arrives from its website, such as canvas.<school>.edu, as GA4
            records it (scripts/build_institutions.py), or through a link that
            ends in ?utm_source=<school>.edu. It then stays listed, unless it is
            under `hidden:` in community/adopters.yml. The first schools came
            from GitHub profiles, a source GitHub closed in July 2026.

Usage:
  build_adopters.py gather    refresh the reader list into config/adopters-cache.json
                              (network; run by the refresh workflow, not by renders)
  build_adopters.py courses OUT
                              write the courses found in forms and on GitHub, for the
                              weekly pull request (course_search.py)
  build_adopters.py json OUT  write the published JSON alone (the refresh workflow)
  build_adopters.py           post-render: write _build/adopters.json and embed the
                              same data in the landing ticker and community/index.html
                              (readers). The courses build imports this module for
                              the directory at /courses/

The pages render from that JSON in the browser: first from the copy embedded
at build time, then from /adopters.json fetched on load. Refreshing the one
file on gh-pages therefore updates every visitor without a rebuild, the same
arrangement stats.json uses.

The map's land is drawn here once, as a static SVG path in an Equal Earth
projection (world-atlas 110m, Natural Earth, public domain). The projection
constants ride along on the SVG so the browser can place pins with the same
formula.
"""

from __future__ import annotations

import json
import base64
from html.parser import HTMLParser
from concurrent.futures import ThreadPoolExecutor
import math
import os
import struct
import sys
import time
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import yaml

SITE_DIR = Path(__file__).resolve().parent.parent
DATA = SITE_DIR / "community" / "adopters.yml"
CACHE = SITE_DIR / "config" / "adopters-cache.json"
GEO_CACHE = SITE_DIR / "config" / "adopters-geo.json"
WORLD = SITE_DIR / "scripts" / "data" / "countries-110m.json"
LOGO_DIR = SITE_DIR / "community" / "assets" / "images" / "adopters"
ICON_CACHE = SITE_DIR / "config/adopters-icons.json"
BUILD = SITE_DIR / "_build"
PUBLISHED = "https://mlsysbook.ai/adopters.json"

MIN_LOGO_PX = 40   # smaller site icons read as blur at 44px; use a monogram
MIN_READERS = 1    # one reader from a school's website lists it
MAX_ICON_BYTES = 10_000   # icons show at 28px and travel inside adopters.json
MAP_W, MAP_H = 1000, 470
UA = "mlsysbook-adopters/1.0 (https://mlsysbook.ai)"


def log(msg: str) -> None:
    print(f"  {msg}", file=sys.stderr)


# --------------------------------------------------------------------------
# Teaching list (curated)
# --------------------------------------------------------------------------

def png_width(path: Path) -> int:
    with path.open("rb") as fh:
        head = fh.read(24)
    return struct.unpack(">I", head[16:20])[0] if head[:8] == b"\x89PNG\r\n\x1a\n" else 0


def monogram(name: str, short: str | None) -> str:
    if short:
        return short[:4]
    skip = {"of", "the", "and", "at", "de", "la", "di", "e", "in"}
    words = [w for w in name.replace(",", "").split() if w.lower() not in skip]
    return "".join(w[0] for w in words[:3]).upper()


def hidden() -> set[str]:
    """Domains and course links kept off the site (`hidden:` in adopters.yml)."""
    data = yaml.safe_load(DATA.read_text(encoding="utf-8")) or {}
    return {str(h).strip().lower() for h in data.get("hidden") or []}


def refresh_icons() -> int:
    """Cache school favicons in the shared payload, including future additions.

    Embedded icons travel with the scheduled JSON refresh, so new schools do
    not require a full site deployment or third-party requests from visitors.
    """
    data = payload()
    small = lambda icon: len(icon) <= MAX_ICON_BYTES * 4 / 3 + 40  # noqa: E731 - base64 adds a third
    icons = json.loads(ICON_CACHE.read_text()) if ICON_CACHE.exists() else {}
    # The committed cache is older than the site, so reuse what the site shows.
    icons |= {r["domain"]: r["logo"] for r in published().get("readers", []) if r.get("logo")}
    icons = {domain: icon for domain, icon in icons.items() if small(icon)}
    domains = {s["domain"] for s in data["teaching"] + data["readers"]}
    missing = {s["domain"] for s in data["teaching"] + data["readers"]
               if s["domain"] not in icons and not str(s.get("logo") or "").startswith("assets/")}

    def encode(raw):
        mime = ("image/png" if raw.startswith(b"\x89PNG\r\n\x1a\n") else
                "image/x-icon" if raw.startswith(b"\x00\x00\x01\x00") else
                "image/jpeg" if raw.startswith(b"\xff\xd8\xff") else
                "image/gif" if raw.startswith((b"GIF87a", b"GIF89a")) else
                "image/svg+xml" if b"<svg" in raw[:1024] else None)
        if not mime:
            raise ValueError("unrecognized favicon format")
        if len(raw) > MAX_ICON_BYTES:
            raise ValueError("favicon too large")
        return "data:" + mime + ";base64," + base64.b64encode(raw).decode("ascii")

    class IconLinks(HTMLParser):
        def __init__(self):
            super().__init__()
            self.links = []

        def handle_starttag(self, tag, attrs):
            attrs = dict(attrs)
            if tag == "link" and "icon" in attrs.get("rel", "").lower() and attrs.get("href"):
                self.links.append(attrs["href"])

    def fetch(domain):
        urls = ["https://www.google.com/s2/favicons?sz=64&domain=" + urllib.parse.quote(domain, safe=""),
                "https://www.google.com/s2/favicons?sz=64&domain=www." + urllib.parse.quote(domain, safe=""),
                "https://icons.duckduckgo.com/ip3/" + urllib.parse.quote(domain, safe="") + ".ico"]
        for url in urls:
            try:
                req = urllib.request.Request(url, headers={"User-Agent": UA})
                with urllib.request.urlopen(req, timeout=20) as response:
                    raw = response.read(1_000_000)
                return domain, encode(raw)
            except Exception:
                continue
        # Resolve the icon from the school's own homepage when index services
        # do not have it. Keep collection server-side and preserve old successes.
        for host in [domain, "www." + domain]:
            try:
                req = urllib.request.Request("https://" + host, headers={"User-Agent": UA})
                with urllib.request.urlopen(req, timeout=12) as response:
                    home = response.geturl()
                    parser = IconLinks()
                    parser.feed(response.read(2_000_000).decode("utf-8", errors="replace"))
                for href in parser.links + ["/favicon.ico"]:
                    icon_url = urllib.parse.urljoin(home, href)
                    if urllib.parse.urlsplit(icon_url).scheme not in {"http", "https"}:
                        continue
                    try:
                        req = urllib.request.Request(icon_url, headers={"User-Agent": UA})
                        with urllib.request.urlopen(req, timeout=12) as response:
                            raw = response.read(1_000_000)
                        return domain, encode(raw)
                    except Exception:
                        continue
            except Exception:
                continue
        log(f"! icon unavailable for {domain}")
        return domain, None

    with ThreadPoolExecutor(max_workers=8) as pool:
        for domain, icon in pool.map(fetch, sorted(missing)):
            if icon:
                icons[domain] = icon
    ICON_CACHE.write_text(json.dumps(icons, sort_keys=True, indent=1) + "\n", encoding="utf-8")
    unresolved = missing - icons.keys()
    log(f"School icons: {len(domains - unresolved)} available of {len(domains)} institutions")
    return 0


def teaching() -> list[dict]:
    """Schools that teach from the book, one entry per domain.

    Entries sharing a domain merge, courses dedupe by link, and anything under
    `hidden:` is dropped.
    """
    hide = hidden()
    curated = yaml.safe_load(DATA.read_text(encoding="utf-8"))["schools"]
    out: list[dict] = []
    by_domain: dict[str, dict] = {}
    for s in curated:
        if s["domain"].lower() in hide:
            continue
        courses = [{"title": c["title"], "term": str(c["term"]) if c.get("term") else None,
                    "url": c.get("url")} for c in s.get("courses", [])
                   if (c.get("url") or "").lower() not in hide]
        if s["domain"] in by_domain:
            prev = by_domain[s["domain"]]
            urls = {c.get("url") for c in prev["courses"]}
            prev["courses"] += [c for c in courses if c.get("url") not in urls]
            if prev["kind"] == "acknowledged" and s["kind"] != "acknowledged":
                prev["kind"] = s["kind"]
            continue
        logo = LOGO_DIR / f"{s['domain']}.png"
        out.append({
            "name": s["name"], "short": s.get("short"), "domain": s["domain"],
            "city": s.get("city", ""), "country": s["country"], "latlon": s["latlon"],
            "kind": s["kind"], "acknowledged": bool(s.get("acknowledged")) or s["kind"] == "acknowledged",
            "logo": (f"assets/images/adopters/{s['domain']}.png"
                     if logo.exists() and png_width(logo) >= MIN_LOGO_PX else None),
            "mono": monogram(s["name"], s.get("short")),
            "courses": courses,
        })
        by_domain[s["domain"]] = out[-1]
    return out


# --------------------------------------------------------------------------
# Reader list (inferred, gathered on a schedule)
# --------------------------------------------------------------------------

def geocode(query: str, cache: dict) -> list[float] | None:
    if query in cache:
        return cache[query]
    url = "https://nominatim.openstreetmap.org/search?" + urllib.parse.urlencode(
        {"q": query, "format": "json", "limit": 1})
    try:
        req = urllib.request.Request(url, headers={"User-Agent": UA})
        hits = json.loads(urllib.request.urlopen(req, timeout=30).read())
    except Exception as exc:  # noqa: BLE001 - a miss is retried on the next run
        log(f"! geocode failed for {query!r}: {exc}")
        return None
    time.sleep(1.1)  # Nominatim policy: one request per second
    cache[query] = [round(float(hits[0]["lat"]), 4), round(float(hits[0]["lon"]), 4)] if hits else None
    return cache[query]


def published() -> dict:
    """adopters.json as the site shows it now, or {}."""
    try:
        req = urllib.request.Request(PUBLISHED, headers={"User-Agent": UA})  # refused without one
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = json.loads(resp.read())
        return data if data.get("readers") else {}
    except (OSError, ValueError, AttributeError):
        return {}


def previous_readers() -> tuple[list[dict], str]:
    """The readers list so far, and when it was last refreshed: the live site's, else the cache's.

    A scheduled run starts from the cache committed in the repository, which can
    be months older than what the site shows.
    """
    data = published() or (json.loads(CACHE.read_text(encoding="utf-8")) if CACHE.exists() else {})
    readers = [{k: v for k, v in r.items() if k != "logo"} for r in data.get("readers", [])]
    return readers, data.get("readers_updated") or data.get("generated", "")


def candidates() -> dict:
    """Courses from the "Add your course" forms and from GitHub, for the weekly pull request.

    Nothing here is published: course_search.py proposes the new ones and a
    person merges them. A source that fails adds a note instead.
    """
    sys.path.insert(0, str(Path(__file__).parent))
    import adopters_discover as ad
    import adopters_intake as ai
    import affiliations
    import build_institutions as bi

    bi.CACHE_DIR.mkdir(parents=True, exist_ok=True)
    hipo = bi.load_hipo()
    matcher = affiliations.Matcher(list({id(u): u for u in hipo.values()}.values()))
    geo = json.loads(GEO_CACHE.read_text(encoding="utf-8")) if GEO_CACHE.exists() else {}
    ctx = dict(known={s["domain"]: s for s in teaching()}, matcher=matcher, geo=geo, geocode=geocode)
    courses, notes = [], []
    token = affiliations._token()
    try:
        found, lines = ai.submissions(lambda path: ad.api(token, path), affiliations.REPO, hipo=hipo, **ctx)
        courses += found
        notes += [f"Form {line}" for line in lines if not line.endswith((": ok", "skipped"))]
    except Exception as exc:  # noqa: BLE001 - the other sources still count
        notes.append(f"The course forms could not be read ({exc}).")
    try:
        found, lines = ad.discovered(os.environ.get("DISCOVERY_TOKEN") or token, **ctx)
        courses += found
        # Repositories with no identifiable school would fill every pull request.
        notes += [line for line in lines if not line.endswith("no identifiable school")]
    except Exception as exc:  # noqa: BLE001
        notes.append(f"GitHub could not be searched ({exc}).")
    return {"courses": courses, "notes": notes}


def gather() -> int:
    """Add the schools whose websites sent a reader, and keep the ones already listed."""
    sys.path.insert(0, str(Path(__file__).parent))
    import affiliations
    import build_institutions as bi

    bi.CACHE_DIR.mkdir(parents=True, exist_ok=True)
    hipo = bi.load_hipo()
    matcher = affiliations.Matcher(list({id(u): u for u in hipo.values()}.values()))
    readers, updated = previous_readers()
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")

    signal: dict[str, int] = {}
    try:
        rows = bi.fetch_ga4_rows()
        slugs: dict[str, list[str]] = {}
        for d in hipo:
            slugs.setdefault(d.split(".")[0], []).append(d)
        for row in rows:
            hit = bi.classify(row["host"], hipo, slugs)
            if hit and (hit["domain"] in hipo or hit["domain"] in affiliations.DISPLAY):
                signal[hit["domain"]] = signal.get(hit["domain"], 0) + row["users"]
        log(f"GA4 referrers: {len(rows):,} rows merged, {len(signal)} schools")
        updated = now
    except Exception as exc:  # noqa: BLE001 - the schools listed so far still publish
        print(f"::warning::School reader list not refreshed, keeping the one from {updated}: "
              f"{type(exc).__name__}: {exc}", file=sys.stderr)

    # The Hipo list can file a school under a different domain than
    # adopters.yml does (iisc.ernet.in vs iisc.ac.in), so match names too.
    taught = teaching()
    names = {affiliations.norm(s[k]) for s in taught for k in ("name", "short") if s.get(k)}
    domains = {s["domain"] for s in taught}
    readers = [r for r in readers if r["domain"] not in domains and affiliations.norm(r["name"]) not in names]
    names |= {affiliations.norm(r["name"]) for r in readers}
    domains |= {r["domain"] for r in readers}
    before = len(readers)
    geo = json.loads(GEO_CACHE.read_text(encoding="utf-8")) if GEO_CACHE.exists() else {}
    for dom in sorted(signal, key=lambda d: (-signal[d], d)):
        school = matcher.school(dom)
        if signal[dom] < MIN_READERS or dom in domains or affiliations.norm(school["name"]) in names:
            continue
        latlon = geocode(f"{school['name']}, {school['country']}", geo)
        if latlon:
            readers.append({**school, "latlon": latlon})
            names.add(affiliations.norm(school["name"]))
    GEO_CACHE.write_text(json.dumps(geo, indent=1, ensure_ascii=False, sort_keys=True) + "\n",
                         encoding="utf-8")
    CACHE.write_text(json.dumps({"generated": now, "readers_updated": updated, "readers": readers},
                                indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    log(f"adopters cache: {len(readers)} reader schools, {len(readers) - before} new")
    return 0


# --------------------------------------------------------------------------
# Publish (post-render)
# --------------------------------------------------------------------------

def payload() -> dict:
    cache = json.loads(CACHE.read_text(encoding="utf-8")) if CACHE.exists() else {}
    t = teaching()
    taught = {s["domain"] for s in t}
    hide = hidden()
    readers = [r for r in cache.get("readers", []) if r["domain"] not in taught and r["domain"].lower() not in hide]
    icons = json.loads(ICON_CACHE.read_text()) if ICON_CACHE.exists() else {}
    for school in t:
        school["logo"] = school["logo"] or icons.get(school["domain"])
    readers = [{**r, "logo": icons.get(r["domain"])} for r in readers]
    return {
        "generated": cache.get("generated", ""),
        "readers_updated": cache.get("readers_updated") or cache.get("generated", ""),
        "counts": {
            "teaching": len(t),
            "countries": len({s["country"] for s in t}),
            "courses": sum(len(s["courses"]) for s in t if s["kind"] != "acknowledged"),
            "readers": len(readers),
            "reader_countries": len({s["country"] for s in t + readers}),
        },
        "teaching": t,
        "readers": readers,
    }


def equal_earth(lon: float, lat: float) -> tuple[float, float]:
    a1, a2, a3, a4 = 1.340264, -0.081106, 0.000893, 0.003796
    m = math.sqrt(3) / 2
    t = math.asin(m * math.sin(math.radians(lat)))
    t2, t6 = t * t, t ** 6
    x = math.radians(lon) * math.cos(t) / (m * (a1 + 3 * a2 * t2 + t6 * (7 * a3 + 9 * a4 * t2)))
    return x, t * (a1 + a2 * t2 + t6 * (a3 + a4 * t2))


def land_svg() -> str:
    topo = json.loads(WORLD.read_text(encoding="utf-8"))
    (sx, sy), (tx, ty) = topo["transform"]["scale"], topo["transform"]["translate"]
    arcs = []
    for arc in topo["arcs"]:
        x = y = 0
        pts = []
        for dx, dy in arc:
            x, y = x + dx, y + dy
            pts.append((x * sx + tx, y * sy + ty))
        arcs.append(pts)
    rings = []
    for geom in topo["objects"]["countries"]["geometries"]:
        if geom.get("id") == "010":  # Antarctica: no schools, and it eats height
            continue
        for poly in (geom["arcs"] if geom["type"] == "MultiPolygon" else [geom["arcs"]]):
            for idx in poly:
                pts: list[tuple[float, float]] = []
                for i in idx:
                    seg = arcs[i] if i >= 0 else arcs[~i][::-1]
                    pts.extend(seg[1:] if pts else seg)
                rings.append(pts)

    xs, ys = zip(*(equal_earth(*p) for r in rings for p in r))
    pad = 12
    k = min((MAP_W - 2 * pad) / (max(xs) - min(xs)), (MAP_H - 2 * pad) / (max(ys) - min(ys)))
    ox = (MAP_W - (max(xs) - min(xs)) * k) / 2 - min(xs) * k
    oy = (MAP_H - (max(ys) - min(ys)) * k) / 2 + max(ys) * k

    d = []
    for r in rings:
        prev = None
        for lon, lat in r:
            x, y = equal_earth(lon, lat)
            px, py = ox + x * k, oy - y * k
            # Lift the pen where a ring wraps the antimeridian.
            d.append(("M" if prev is None or abs(px - prev) > MAP_W / 2 else "L") + f"{px:.1f},{py:.1f}")
            prev = px
        d.append("Z")
    return (f'<svg class="adp-map" viewBox="0 0 {MAP_W} {MAP_H}" role="img" '
            f'aria-label="World map of the schools whose courses are listed" '
            f'data-k="{k:.4f}" data-ox="{ox:.4f}" data-oy="{oy:.4f}">'
            f'<path class="adp-land" d="{"".join(d)}"/><g class="adp-pins"></g></svg>')


def inject(path: Path, marker: str, fragment: str) -> bool:
    if not path.exists():
        return False
    text = path.read_text(encoding="utf-8")
    if marker not in text:
        if 'id="adp-data"' not in text:
            log(f"! {marker} not found in {path.relative_to(SITE_DIR)}")
        return False
    path.write_text(text.replace(marker, fragment), encoding="utf-8")
    return True


def publish() -> int:
    data = payload()
    BUILD.mkdir(exist_ok=True)
    (BUILD / "adopters.json").write_text(json.dumps(data, ensure_ascii=False) + "\n", encoding="utf-8")
    # "</" cannot appear inside an inline script; escape it the JSON-safe way.
    embedded = ('<script type="application/json" id="adp-data">'
                + json.dumps(data, ensure_ascii=False).replace("</", "<\\/") + "</script>")
    pages = [(BUILD / "index.html", "<!-- adopters:strip -->", embedded),
             (BUILD / "community" / "index.html", "<!-- adopters:readers -->", embedded)]
    done = sum(inject(p, m, f) for p, m, f in pages)
    c = data["counts"]
    log(f"adopters: {c['teaching']} teaching in {c['countries']} countries, "
        f"{c['readers']} reader schools -> adopters.json + {done} page(s)")
    return 0


if __name__ == "__main__":
    if os.environ.get("TAXONOMY_ONLY") == "1":
        sys.exit(0)
    args = sys.argv[1:]
    if args == ["gather"]:
        sys.exit(gather())
    if args == ["icons"]:
        sys.exit(refresh_icons())
    if len(args) == 2 and args[0] == "courses":
        Path(args[1]).write_text(json.dumps(candidates(), ensure_ascii=False) + "\n", encoding="utf-8")
        sys.exit(0)
    if len(args) == 2 and args[0] == "json":
        Path(args[1]).write_text(json.dumps(payload(), ensure_ascii=False) + "\n", encoding="utf-8")
        sys.exit(0)
    sys.exit(publish())
