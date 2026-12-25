#!/usr/bin/env python3
"""Write static redirect pages for legacy book URLs listed in the redirect map.

Purpose:
    Emit meta-refresh + JS redirect HTML pages inside a built volume site for
    every ``/<vol>/...`` rule in ``cloudflare-redirects.json`` that does not
    already exist in the build, so legacy URLs work on GitHub Pages alone. Run
    after ``flatten-vol-urls.sh``.

Called by:
    - .github/workflows/book-preview-dev.yml
    - .github/workflows/book-publish-live.yml

Inputs / Env:
    - ``site_dir`` (positional CLI arg): built volume site directory
    - ``vol`` (positional CLI arg): volume key (e.g. ``vol1``)
    - ``--map PATH`` (optional): redirect map JSON (default
      ``shared/config/cloudflare-redirects.json``)

Outputs / Exit codes:
    - Writes non-clobbering redirect stub HTML files under ``<site_dir>/``
    - 0: Completed cleanly
    - 1: ``site_dir`` is not a directory

Details:
    ``shared/config/cloudflare-redirects.json`` lists retired URLs ("from")
    and the page that replaced each one ("to"). Some of those URLs have no
    other redirect: ``flatten-vol-urls.sh`` only covers the numbered-chapter
    rename and the old directory layouts, not older renames such as
    ``ml_systems`` -> ``system_paradigms``. It never overwrites a file the
    build produced: a path that already exists is left alone and reported.

Usage:
    write-redirect-stubs.py <site-dir> <vol> [--map PATH]
    write-redirect-stubs.py vol1-site vol1
"""
from __future__ import annotations

import argparse
import html
import json
import sys
from pathlib import Path

REDIRECT_TITLE = "<title>Redirecting...</title>"


def redirect_page(target: str, vol: str) -> str:
    escaped = html.escape(target, quote=True)
    script_target = target.replace("\\", "\\\\").replace('"', '\\"')
    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta http-equiv="refresh" content="0; url={escaped}">
  <link rel="canonical" href="{escaped}">
  <meta name="robots" content="noindex">
  {REDIRECT_TITLE}
  <script>
    const target = new URL("{script_target}", window.location.href);
    target.search = window.location.search;
    target.hash = window.location.hash;
    window.location.replace(target.href);
  </script>
</head>
<body>
  <p>Redirecting to <a href="{escaped}">the current {html.escape(vol)} page</a>.</p>
</body>
</html>
"""


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("site_dir", type=Path)
    ap.add_argument("vol")
    ap.add_argument("--map", type=Path, default=Path("shared/config/cloudflare-redirects.json"))
    args = ap.parse_args()

    site = args.site_dir.resolve()
    if not site.is_dir():
        print(f"error: {site} is not a directory", file=sys.stderr)
        return 1
    rules = [r for r in json.loads(args.map.read_text(encoding="utf-8")) if "from" in r and "to" in r]

    prefix = f"/{args.vol}/"
    written = kept = 0
    for rule in rules:
        src = rule["from"]
        if not src.startswith(prefix):
            continue
        rel = src[len(prefix):]
        if rel.endswith("/") or rel == "":
            rel += "index.html"
        if not rel.endswith(".html") or ".." in Path(rel).parts:
            continue
        dest = site / rel
        if dest.exists():
            kept += 1
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(redirect_page(rule["to"], args.vol), encoding="utf-8")
        written += 1
        print(f"  {src} -> {rule['to']}")

    print(f"{args.vol}: wrote {written} redirect page(s); "
          f"{kept} rule path(s) already exist in the build and were left untouched.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
