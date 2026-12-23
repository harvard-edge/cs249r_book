"""Compare one rendered volume with the taxonomy chapter manifest using Playwright.

Pass the URL of the directory that directly contains the chapter directories.
Run "./taxonomy/taxonomy build --check" first to verify the manifest against the
book and field sources. This check exercises the Quarto filter and page layout.
"""

import argparse
import json
from pathlib import Path
from urllib.parse import urljoin, urlsplit

from playwright.sync_api import Page, expect, sync_playwright

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "books/_build/concepts/chapters.json"


def check_chapter(page: Page, url: str, example: dict) -> None:
    """A permalink opens the question below the header, with usable links."""
    page.goto(url + "#chapter-concepts", wait_until="load")
    box = page.locator("#chapter-concepts")
    question = box.locator(".field-question")
    question.wait_for(state="visible")
    assert question.text_content() == example["question"], "question differs"
    page.wait_for_function("""() => {
        const q = document.querySelector('#chapter-concepts .field-question');
        const rect = q.getBoundingClientRect();
        return document.elementFromPoint(rect.left + 4, rect.top + 4) === q;
    }""")
    assert box.evaluate("el => el.scrollWidth <= el.clientWidth + 1"), "overflow"
    subjects = box.locator(".field-homes a, .chapter-subjects a").evaluate_all(
        "links => links.map(a => a.hash)"
    )
    assert len(subjects) == len(set(subjects)), "repeated subject"
    definitions = box.locator(".field-glossary dt").evaluate_all(
        "terms => terms.map(t => [t.textContent, t.nextElementSibling.textContent])"
    )
    cases = box.locator(".field-case")
    assert cases.count() == len(example["links"]), "number of relationships"
    for i, link in enumerate(example["links"]):
        case = cases.nth(i)
        assert case.get_attribute("data-relationship") == link["relationship"]
        statement = case.locator(".field-statement")
        assert statement.locator("span").text_content() == link["predicate"]
        terms = statement.locator("a")
        assert terms.count() == 2
        for j, side in enumerate(("source", "target")):
            term = link[side]
            assert terms.nth(j).text_content() == term["label"]
            assert terms.nth(j).evaluate("a => a.hash") == "#concept=" + term["id"]
            assert "#subject=" + term["subject"]["id"] in subjects
            assert [term["label"], term["definition"]] in definitions
        case.locator("details summary").click()
        condition = case.locator("details p")
        assert condition.is_visible() and condition.text_content() == link["conditions"]
        destination = case.locator(".field-section")
        assert destination.get_attribute("target") != "_blank"
        assert destination.evaluate("a => a.hash") == "#" + link["section"]
        assert page.evaluate("id => !!document.getElementById(id)", link["section"])
    box.locator("iframe").scroll_into_view_if_needed()  # Lazy-loaded on phones.
    viewer = box.frame_locator("iframe")
    reader = viewer.locator(".volume-concept-reader")
    # The worked question locates an endpoint without replacing its connection.
    worked = viewer.locator(".chapter-question")
    worked.locator("summary").click()
    worked.locator(".locate-concept").first.click()
    expect(viewer.locator("#concept-map .edge.active")).to_have_count(1)
    expect(reader).to_be_hidden()

    # The chapter summary opens the same reader as a node or index selection.
    term = viewer.locator("#chapter-context > .locate-concept").first
    concept = term.get_attribute("data-concept")
    assert concept
    term.click()
    expect(reader.locator("h2")).to_have_text(term.inner_text())
    expect(reader.locator("#concept-detail > .read-link")).to_be_visible()
    expect(box.locator(".concept-map-expand")).to_have_js_property(
        "hash", "#concept=" + concept
    )


def check(volume: str, url: str) -> None:
    chapters = json.loads(MANIFEST.read_text())[volume]
    examples = {
        k: v["field_example"] for k, v in chapters.items() if "field_example" in v
    }
    if not examples:
        raise ValueError(f"No field examples in {volume}")
    host = urlsplit(url).netloc
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        for width in (1440, 390):
            page = browser.new_page(
                viewport={"width": width, "height": 960}, reduced_motion="reduce"
            )
            page.set_default_timeout(10000)
            page.route(
                "**/*",
                lambda r: (
                    r.continue_()
                    if urlsplit(r.request.url).netloc == host
                    else r.abort()
                ),
            )
            for slug, example in examples.items():
                chapter = urljoin(url.rstrip("/") + "/", f"{slug}/{slug}.html")
                try:
                    check_chapter(page, chapter, example)
                except Exception as error:
                    raise AssertionError(f"{chapter} at {width}px: {error}") from error
            page.close()
            print(f"{volume} at {width}px passed for {len(examples)} chapters.")
        browser.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("volume", choices=["vol1", "vol2", "vol3", "vol4"])
    parser.add_argument(
        "url", help="HTTP directory containing this volume's chapter folders"
    )
    args = parser.parse_args()
    check(args.volume, args.url)
