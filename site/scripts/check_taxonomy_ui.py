"""Exercise taxonomy navigation, search, clipboard, and diagram accessibility.

Build and serve site/_build first. Requires Playwright and Chromium.
Usage: python3 site/scripts/check_taxonomy_ui.py http://localhost:8768/taxonomy/
"""

from hashlib import sha256
import json
import sys
from urllib.parse import parse_qs, urlparse

from playwright.sync_api import expect, sync_playwright


def check(url: str) -> None:
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        for width, dark in ((1440, False), (390, False), (1440, True)):
            page = browser.new_page(
                viewport={"width": width, "height": 1000}, reduced_motion="reduce"
            )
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
                ("backprop", "Automatic differentiation"),
                ("affine quantization", "Quantization"),
                ("belief expiry", "Belief validity horizon"),
            ):
                search.fill(query)
                expect(page.locator("#bok-results .bok-res-label").first).to_have_text(label)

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
            page.goto(url)
            page.locator("details.bok-about", has=page.locator("#bok-gaps")).locator("summary").click()
            for gap in page.request.get(f"{url}framework-data.json").json()["framework"]["gaps"]:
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
            page.locator('#bok-explore-area').select_option('serving')
            expect(page.locator('#bok-coupling-panel')).to_contain_text('Deployment')
            page.locator('[data-coupling-mode="dsm"]').click()
            page.locator('#bok-explore-target').select_option('system-models')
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
            assert not errors, errors
            page.close()
        browser.close()
    print("Taxonomy UI checks passed: desktop, mobile, and dark mode.")


if __name__ == "__main__":
    check(sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8768/taxonomy/")
