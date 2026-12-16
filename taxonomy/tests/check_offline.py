"""Open the extracted taxonomy with no server, no network, and no book."""

import argparse
import json
import re
from pathlib import Path

from playwright.sync_api import expect, sync_playwright


def check(site: Path, browser: str) -> None:
    graph = json.loads((site / "framework-data.json").read_bytes())
    entry = (site / "index.html").resolve().as_uri()
    with sync_playwright() as playwright:
        engine = getattr(playwright, browser).launch()
        # WebKit's offline emulation blocks file: navigation as well. Intercept
        # network requests explicitly and fail the test if the site tries one.
        page = engine.new_page(offline=browser == "chromium", reduced_motion="reduce")
        page.route(re.compile(r"^https?://"), lambda route: route.abort())
        errors = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.on("requestfailed", lambda request: errors.append(request.url))
        page.goto(entry)
        archive = page.locator("#bok-archive")
        expect(archive).to_have_attribute("title", graph["release"]["archive"])
        assert archive.get_attribute("href") is None
        assert (site / graph["release"]["archive"]).is_file()
        expect(page.locator("#bok-release")).to_contain_text("releases/")
        assert json.loads(page.locator("#bok-data").text_content()) == graph
        assert "chapter_examples" not in graph
        for term, expected in (
            ("grader isolation", "Verifier isolation"),
            ("recovery demonstrations", "Imitation learning"),
            ("ML goodput", "ML productivity goodput"),
        ):
            page.locator("#bok-search").fill(term)
            expect(page.locator("#bok-results .bok-res-label").first).to_have_text(expected)
        page.locator("#bok-search").fill("mlsys.kv-cache")
        page.locator("#bok-results .bok-res-label").first.click()
        expect(page.locator("#bok-entry-body h2")).to_have_text("KV cache")
        expect(page.locator(".bok-examples, [data-jump='bok-book-title']")).to_have_count(0)
        page.locator("[data-jump='bok-reading-title']").click()
        expect(page.locator("#bok-reading-title")).to_be_focused()
        expect(page.locator("#bok-reading-title")).to_be_in_viewport()
        expect(page.locator('[data-copy="link"]')).to_have_attribute(
            "data-value", graph["url"] + "#concept=mlsys.kv-cache"
        )
        page.locator("#bok-tab-home").click()
        expect(page.locator("#bok-matrix .bok-cell").first).to_be_visible()
        assert not page.locator('#bok-overlay-select option[value^="vol:"]').count()
        for tab in ("guides", "glossary", "concept"):
            link = page.locator("#bok-tab-" + tab)
            link.click()
            expect(link).to_have_attribute("aria-current", "page")

        # File browsers do not resolve directory URLs to index.html.
        page.goto((site / "concept/mlsys.kv-cache/index.html").resolve().as_uri())
        expect(page).to_have_url(entry + "#concept=mlsys.kv-cache")
        expect(page.locator("#bok-entry-body h2")).to_have_text("KV cache")
        # A second fragment must win even during direct-entry navigation.
        page.goto(entry + "#bok-release")
        expect(page.locator("#bok-release-title")).to_be_in_viewport()
        assert not errors, errors
        engine.close()
    print(f"{browser} passed offline search, navigation and direct entry checks.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("site", type=Path)
    parser.add_argument("--browser", choices=("chromium", "webkit"), default="chromium")
    args = parser.parse_args()
    check(args.site, args.browser)
