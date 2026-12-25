#!/usr/bin/env python3
"""Write the context bar's HTML into every site from shared/config/context-bar.yml.

The bar is the one line under the navbar. Its markup is the same shape on every
site, so it is generated: each target file keeps one line that starts with
`<span class="mls-ctx">`, and this script replaces that line. Everything else in
the target file (Quarto announcement options, comments, the TypeScript around
it) is left alone.

    python3 shared/scripts/build_context_bar.py           rewrite stale bars
    python3 shared/scripts/build_context_bar.py --check   exit 1 if any is stale
"""
from __future__ import annotations

import html
import re
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "shared/config/context-bar.yml"
# The bar's line inside a target file: optional indentation, an optional
# backtick (TypeScript template literal), the markup, and whatever closes it.
LINE = re.compile(r'^(?P<lead>[ \t]*`?)<span class="mls-ctx">.*?</span></span>(?P<tail>`?,?)[ \t]*$', re.M)


def esc(text: str) -> str:
    return html.escape(text, quote=False)


def link(item: dict, base: str, current: bool) -> str:
    text = esc(item["text"])
    href = f'{base}{item["path"]}'
    unreleased = item.get("unreleased", False)
    if current and unreleased:
        # An unreleased site names itself without linking to an address that
        # does not resolve on the live host, and is never hidden on its own page.
        return f'<span class="mls-ctx-link is-current no-external" aria-current="true">{text}</span>'
    if current:
        return f'<a class="mls-ctx-link is-current no-external" aria-current="true" href="{href}">{text}</a>'
    anchor = f'<a class="mls-ctx-link no-external" href="{href}">{text}</a>'
    return f'<span class="mls-unreleased">{anchor}</span>' if unreleased else anchor


def bar(site: dict, groups: dict, base: str) -> str:
    group = groups[site["group"]]
    current = site.get("current")
    keys = [item["key"] for item in group["links"]]
    if current is not None and current not in keys:
        raise SystemExit(f'{site["file"]}: current "{current}" is not in group "{site["group"]}" ({", ".join(keys)})')
    here = ""
    if site.get("word"):
        here += f'<span class="mls-ctx-group">{esc(site["word"])}</span> '
    here += f'<strong>{esc(site["name"])}</strong> <span class="mls-ctx-blurb">{esc(site["blurb"])}</span>'
    if site.get("status"):
        here += f' <span class="mls-ctx-status">{esc(site["status"])}</span>'
    links = "".join(link(item, base, item["key"] == current) for item in group["links"])
    return (
        f'<span class="mls-ctx"><span class="mls-ctx-here">{here}</span>'
        f'<span class="mls-ctx-next" role="navigation" aria-label="{esc(group["label"])}">{links}</span></span>'
    )


def main() -> int:
    check = "--check" in sys.argv[1:]
    config = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    stale = []
    for site in config["sites"]:
        path = ROOT / site["file"]
        text = path.read_text(encoding="utf-8")
        found = LINE.findall(text)
        if len(found) != 1:
            raise SystemExit(f'{site["file"]}: expected one line starting with <span class="mls-ctx">, found {len(found)}')
        markup = bar(site, config["groups"], config["base"])
        updated = LINE.sub(lambda m: f'{m.group("lead")}{markup}{m.group("tail")}', text)
        if updated != text:
            stale.append(site["file"])
            if not check:
                path.write_text(updated, encoding="utf-8")
    if check and stale:
        print("Context bar out of step with shared/config/context-bar.yml in:")
        for name in stale:
            print(f"  {name}")
        print("Run: python3 shared/scripts/build_context_bar.py")
        return 1
    print(f'{"Stale" if check else "Rewrote"}: {len(stale)} of {len(config["sites"])} context bars' if stale else f'All {len(config["sites"])} context bars up to date.')
    return 0


if __name__ == "__main__":
    sys.exit(main())
