"""Exercise taxonomy navigation, search, clipboard, and diagram accessibility.

Build and serve site/_build first. Requires Playwright, Chromium and PyYAML.
For exhaustive drill-down checks, also run check_taxonomy_relationships.py --deep.
Usage: python3 site/scripts/check_taxonomy_ui.py http://localhost:8768/taxonomy/
"""

from hashlib import sha256
import json
import sys
from urllib.parse import parse_qs, urljoin, urlparse

from playwright.sync_api import expect, sync_playwright

from check_taxonomy_relationships import check_relationships, restrict_to_site


def check_compact_layout(browser, url: str) -> None:
    """Exercise the Quarto header and a grid cell with a touch-sized viewport."""
    page = browser.new_page(
        viewport={"width": 320, "height": 700}, has_touch=True, reduced_motion="reduce"
    )
    restrict_to_site(page, url)
    page.goto(url, wait_until="networkidle")
    expect(page.locator("#bok-search")).to_be_visible()
    # A second row for site search used to consume the top of narrow screens.
    menu = page.locator("#quarto-header .navbar-toggler").bounding_box()
    search = page.locator("#quarto-search").bounding_box()
    assert menu and search and menu["y"] <= search["y"] + search["height"] / 2 <= menu["y"] + menu["height"]
    book_links = page.locator("#quarto-announcement .mls-ann-line").first
    if book_links.count() and page.locator("#quarto-announcement").is_visible():
        toggle = page.locator(".bok-book-links summary")
        expect(book_links).to_be_hidden()
        toggle.tap()
        expect(book_links).to_be_visible()
        toggle.tap()
        expect(book_links).to_be_hidden()
    for width, height in ((320, 700), (844, 390), (768, 1024)):
        page.set_viewport_size({"width": width, "height": height})
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth"), width
        header = page.locator("#quarto-header").bounding_box()
        assert header and header["height"] < height / 2, (width, header)
        page.locator('[data-coupling-mode="dsm"]').tap()
        cell = page.locator('[data-grid-row="0"][data-grid-col="0"]')
        cell.tap()
        expect(cell).to_have_class("viz-dsm-cell is-selected")
        panel = page.locator("#bok-coupling-panel")
        area = panel.locator("button[data-dsm-area]")
        expect(area).to_be_visible()
        assert panel.evaluate("el => el.scrollWidth <= el.clientWidth"), width
        area.tap()
        expect(page.locator("#bok-explore-area")).to_have_value(cell.get_attribute("data-dsm-from"))
        expect(page.locator("#bok-explore-target")).to_have_value("")
    page.close()


def check(url: str) -> None:
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        check_compact_layout(browser, url)
        for width, dark in ((1440, False), (390, False), (1440, True)):
            page = browser.new_page(
                viewport={"width": width, "height": 1000}, reduced_motion="reduce"
            )
            restrict_to_site(page, url)
            errors = []
            page.on("pageerror", lambda error: errors.append(str(error)))
            page.context.grant_permissions(["clipboard-read", "clipboard-write"])
            for fragment in (
                "", "view=matrix", "area=serving", "subject=structured-generation",
                "concept=mlsys.kv-cache", "concept=mlsys.functional-insufficiency",
                "view=glossary", "view=guides",
            ):
                page.goto(f"{url}#{fragment}", wait_until="networkidle")
                if dark:
                    page.evaluate("""() => {
                        if (!document.body.classList.contains('quarto-dark'))
                            window.quartoToggleColorScheme();
                    }""")
                assert not page.evaluate(
                    "document.documentElement.scrollWidth > innerWidth"
                ), (width, dark, fragment, "horizontal overflow")
                if not fragment and width == 390:
                    assert page.locator("#bok-search").evaluate(
                        "e => e.getBoundingClientRect().bottom < document.querySelector('.bok-uses').getBoundingClientRect().top"
                    )
                if fragment == "area=serving":
                    expect(page.locator("#bok-entry-body h2")).to_contain_text("Deployment")
                if fragment.startswith("subject="):
                    assert page.locator(".bok-tree-box").evaluate("e => e.open") == (width > 900)

            # Volume overlays follow subject-level chapter pointers, persist on
            # reload and leave a shareable unfiltered matrix when cleared.
            page.goto(f"{url}#view=matrix")
            volume = page.locator("#bok-overlay-select")
            volume.select_option("vol:vol1")
            chip = page.locator('.bok-cell[href$="#subject=chip-power-thermal"]')
            cluster = page.locator('.bok-cell[href$="#subject=cluster-scheduling"]')
            expect(chip.locator(".bok-cell-vol")).to_have_text("V1")
            expect(cluster.locator(".bok-cell-vol")).to_have_count(0)
            volume.select_option("vol:vol2")
            page.reload()
            expect(volume).to_have_value("vol:vol2")
            expect(cluster.locator(".bok-cell-vol")).to_have_text("V2")
            page.locator("[data-clear-overlay]").click()
            expect(volume).to_have_value("")
            expect(page.locator(".bok-cell-vol, .bok-cell.is-overlay-dim")).to_have_count(0)
            assert urlparse(page.url).fragment == "view=matrix"

            # A research indexer can take a tag from the example to a local catalog.
            page.goto(url)
            page.locator('.bok-use[href$="#concept=mlsys.gradient-compression"]').click()
            expect(page.locator("#bok-entry-body h2")).to_have_text("Gradient compression")
            page.locator('[data-copy="tag"]').click()
            paper_tag = json.loads(page.evaluate("navigator.clipboard.readText()"))
            release = page.request.get(f"{url}downloads/mlsys-taxonomy.json").json()
            record = next(c for c in release["concepts"] if c["id"] == "mlsys.gradient-compression")
            assert paper_tag == dict(concept_id=record["id"], subject_id=record["home_id"],
                                     version=release["version"], content_revision=release["content_revision"])

            # A dashed link can warn of an increase. Stroke follows
            # the columns, while the arrow and the full statement give the effect.
            page.goto(f"{url}#view=guides&symptom=control-loop-miss")
            stage = page.locator("#bok-symptom-stage")
            expect(stage.locator("[aria-hidden] text")).to_have_text(
                ["check link", "change link", "same column"]
            )
            expect(page.locator("#bok-symptom-flow-fig figcaption")).to_contain_text(
                "Dashed lines link possible changes to other columns."
            )
            stage.locator('[data-diag-node="mlsys.action-chunking"]').press("Enter")
            increase = stage.locator("path.is-active").filter(has_text="Observation age").filter(
                has_text="Action chunking"
            )
            expect(increase).to_have_css("stroke-dasharray", "4px, 2.5px")
            detail = page.locator("#bok-symptom-detail li").filter(has_text="Observation age").filter(
                has_text="Action chunking"
            )
            expect(detail.locator(".bok-verb")).to_contain_text("increases")
            expect(detail.locator(".bok-cond")).to_contain_text("open loop")
            page.locator("#bok-symptom-select").select_option("checkpoint-stall")
            check_link = stage.locator(".viz-diag-edge").filter(has_text="Job preemption reduces Training goodput")
            expect(check_link).to_have_css("stroke-dasharray", "none")

            search = page.locator("#bok-search")
            # Punctuation distinguishes an any-pass metric from an all-pass metric.
            for query, label in (
                ("mlsys.kv-cache", "KV cache"),
                ("KV–cache", "KV cache"),
                ("kv/cache", "KV cache"),
                ("mlsys.llm-kernel-generation", "Kernel autotuning"),
                ("llm-inference", "LLM & generative inference"),
                ("P4.5", "LLM & generative inference"),
                ("pass@k", "pass@k"),
                ("pass^k", "Repeated-run consistency"),
                ("runtime goodput", "Training goodput"),
                ("MPG", "ML productivity goodput"),
                ("ML goodput", "ML productivity goodput"),
                ("grader isolation", "Verifier isolation"),
                ("recovery demonstrations", "Imitation learning"),
                ("backprop", "Automatic differentiation"),
                ("affine quantization", "Quantization"),
                ("belief expiry", "Belief validity horizon"),
            ):
                search.fill(query)
                expect(page.locator("#bok-results .bok-res-label").first).to_have_text(label)

            search.fill("ML goodput")
            labels = page.locator("#bok-results .bok-res-label").all_text_contents()
            assert {"ML productivity goodput", "Training goodput", "Statistical goodput"} <= set(labels)
            expect(page.locator("#bok-results")).to_contain_text("allocated time")

            search.fill("DP")
            labels = page.locator("#bok-results .bok-res-label").all_text_contents()
            assert {"Data parallelism", "Differential privacy"}.issubset(labels)

            search.fill("KV cache")
            search.press("ArrowDown")
            active = search.get_attribute("aria-activedescendant")
            assert active
            expect(page.locator(f"#{active} .bok-res-description")).not_to_be_empty()
            search.press("Enter")
            expect(page.locator("#bok-entry-body h2")).to_have_text("KV cache")
            for kind in ("id", "link"):
                page.locator(f'[data-copy="{kind}"]').click()
                copied = page.evaluate("navigator.clipboard.readText()")
                assert copied == "mlsys.kv-cache" if kind == "id" else copied.endswith("#concept=mlsys.kv-cache")
            feedback = page.locator(".bok-entry-actions a").get_attribute("href")
            target = parse_qs(urlparse(feedback).query)["target"][0]
            assert "mlsys.kv-cache" in target
            page.locator('[data-copy="tag"]').click()
            tag = json.loads(page.evaluate("navigator.clipboard.readText()"))
            assert tag["concept_id"] == "mlsys.kv-cache" and tag["subject_id"] == "llm-inference"
            assert tag["content_revision"].startswith("urn:sha256:") and tag["content_revision"] in target
            page.goto(f'{url}#subject={tag["subject_id"]}')
            expect(page.locator(".bok-facts code").first).to_have_text(tag["subject_id"])
            page.locator('[data-copy="tag"]').click()
            assert json.loads(page.evaluate("navigator.clipboard.readText()")) == {
                key: value for key, value in tag.items() if key != "concept_id"
            }
            page.goto(f"{url}#concept=mlsys.distribution-shift")
            page.locator(".bok-aliases summary").click()
            expect(page.locator(".bok-aliases")).to_contain_text("label shift (narrower)")
            page.goto(f"{url}#concept=mlsys.collective-schedule-synthesis")
            expect(page.locator("#bok-entry-body")).to_contain_text("Chapters on the broader subject")
            expect(page.locator(".bok-readings h3")).to_have_text("Further reading")
            expect(page.locator(".bok-readings a").first).to_contain_text("TACCL")
            assert page.locator(".bok-readings a").first.get_attribute("href").startswith("https://")
            page.goto(f"{url}#concept=mlsys.requirements")
            expect(page.locator("#bok-entry-body")).to_contain_text("Related book passages")
            expect(page.locator(".bok-readings h3")).to_have_text("Background reading")
            for heading in ("bok-book-title", "bok-reading-title"):
                page.locator(f"[data-jump='{heading}']").click()
                expect(page.locator(f"#{heading}")).to_be_focused()
                expect(page.locator(f"#{heading}")).to_be_in_viewport()

            # A question can involve several field edges. Follow it from
            # either endpoint, preserving the chapter's exact section.
            graph = page.request.get(f"{url}framework-data.json").json()
            examples = graph["chapter_examples"]
            assert examples, "The book edition lost its chapter links"
            example = next((e for e in examples if e["source"] == "mlsys.active-learning"), examples[0])
            for endpoint in (example["source"], example["target"]):
                page.goto(f"{url}#concept={endpoint}")
                card = page.locator(".bok-examples li").filter(has_text=example["question"])
                expect(card).to_have_count(1)
                expect(card.locator(f'a[href="{example["url"]}"]')).not_to_have_count(0)
            page.goto(url)
            page.locator("details.bok-about", has=page.locator("#bok-gaps")).locator("summary").click()
            for gap in graph["framework"]["gaps"]:
                expect(page.locator("#bok-gaps")).to_contain_text(gap["reason"])
            page.goto(f"{url}#group=stack")
            expect(page.locator("#band-stack")).to_be_in_viewport()
            page.goto(f"{url}#bok-release")
            expect(page.locator("#bok-release-title")).to_be_in_viewport()
            expect(page.locator("#bok-cite-text")).to_contain_text(tag["content_revision"])
            with page.expect_download() as download:
                page.locator("a#bok-archive").click()
            digest = sha256(download.value.path().read_bytes()).hexdigest()
            assert download.value.suggested_filename.endswith(f"-{digest}.zip")

            page.goto(url, wait_until="networkidle")
            if width == 1440 and not dark:
                check_relationships(page)
            # A subject selected on the wheel becomes its home area in the
            # grid. The wheel's horizontal centering must not hide row labels.
            page.locator('[data-wheel-subj="llm-inference"]').press("Enter")
            page.locator('[data-coupling-mode="dsm"]').click()
            expect(page.locator("#bok-explore-area")).to_have_value("serving")
            expect(page.locator("#bok-explore-target")).to_have_value("")
            expect(page.locator('#bok-coupling-panel a[href$="#area=serving"]')).to_be_visible()
            if width == 390:
                assert page.locator("#bok-coupling-stage").evaluate("el => el.scrollLeft") == 0
            page.locator('[data-coupling-mode="wheel"]').click()
            page.locator("[data-clear-coupling]").click()
            page.locator('#bok-explore-area').select_option('serving')
            expect(page.locator('#bok-coupling-panel')).to_contain_text('Deployment')
            page.locator('[data-coupling-mode="dsm"]').click()
            page.locator('#bok-explore-target').select_option('system-models')
            page.locator('[data-coupling-fam="eval"]').click()
            page.reload()
            expect(page.locator('[data-coupling-mode="dsm"]')).to_have_attribute("aria-pressed", "true")
            expect(page.locator('[data-coupling-fam="eval"]')).to_have_attribute("aria-pressed", "true")
            expect(page.locator("#bok-explore-area")).to_have_value("serving")
            expect(page.locator("#bok-explore-target")).to_have_value("system-models")
            expect(page.locator('#bok-coupling-panel')).to_contain_text('System models')
            page.locator('[data-grid-row="0"][data-grid-col="0"]').focus()
            page.keyboard.press("ArrowRight")
            page.keyboard.press("Enter")
            assert page.evaluate("document.activeElement.dataset.gridCol") == "1"
            expect(page.locator('[data-grid-row="0"][data-grid-col="1"]')).to_have_class("viz-dsm-cell is-selected")
            figure = page.locator("#bok-coupling-figure")
            page.locator('[data-viz-expand="bok-coupling-figure"]').click()
            expect(figure).to_have_attribute("aria-modal", "true")
            page.keyboard.press("Tab")
            assert page.evaluate('!!document.activeElement.closest("#bok-coupling-figure")')
            page.keyboard.press("Escape")
            expect(figure).not_to_have_attribute("aria-modal", "true")
            # The hosted viewer and the book embeds share the same question
            # and reader. Opening it should isolate just the stated connection.
            page.goto(urljoin(url, "volume-maps.html?map=vol1.field&chapter=vol1%2F13_model_serving"))
            question = page.locator(".chapter-question")
            question.locator("summary").click()
            expect(page.locator("#concept-map .edge.active")).to_have_count(1)
            terms = question.locator("[data-concept]").evaluate_all(
                "buttons => buttons.map(b => 'concept-' + b.dataset.concept)"
            )
            active = page.locator("#concept-map .node:not(.muted)").evaluate_all(
                "nodes => nodes.map(n => n.id)"
            )
            assert len(terms) == 2 and sorted(terms) == sorted(active)
            expect(question.locator(".connection-condition")).to_be_visible()
            question.locator("summary").click()
            expect(page.locator("#concept-map .edge.active")).to_have_count(0)
            page.locator('[id="concept-vol1.serving.latency"]').dispatch_event("click")
            expect(page.locator('.reader-taxonomy a[href$="#concept=mlsys.tail-latency"]')).to_be_visible()
            assert not page.evaluate("document.documentElement.scrollWidth > innerWidth")
            assert not errors, errors
            page.close()
        browser.close()
    print("Taxonomy UI checks passed: desktop, mobile, and dark mode.")


if __name__ == "__main__":
    check(sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8768/taxonomy/")
