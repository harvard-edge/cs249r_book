"""On a phone, a V4 drawing either fits its frame or pans to the current endpoint."""
import json
from pathlib import Path

import pytest

playwright = pytest.importorskip('playwright.sync_api')
ROOT = Path(__file__).resolve().parents[4]
EXT = ROOT / 'books/_extensions/mlsysbook-ext/figure-explore'
MODULES = [
    '03-request-local-prefill-decode', '05-compounding-error-flywheel',
    '08-rolling-shutter-rows', '10-mug-lease-timeline', '13-loaded-tick',
    '15-hardware-fault-injection', '02-motor-torque-speed-envelope',
    '04-multirate-cadence-buffer', '13-thermal-hysteresis',
]
# These players read labels from their drawing, so they need the chapter's own file.
SOURCES = {'03-request-local-prefill-decode': '03_brain/images/svg/request_local_prefill_decode.svg'}
SCROLLER = """() => [...document.querySelectorAll('#root .mlsys-original-stage, #root .mlsys-original-stage *')]
    .find(n => n.scrollWidth > n.clientWidth + 2 && ['auto','scroll'].includes(getComputedStyle(n).overflowX))"""

FITS = """() => { const stage = document.querySelector('#root .mlsys-original-stage'), box = stage.getBoundingClientRect();
    return [...stage.querySelectorAll('svg')].filter(n => !n.ownerSVGElement && n.getBoundingClientRect().width)
        .every(n => { const r = n.getBoundingClientRect(); return r.left >= box.left - 1 && r.right <= box.right + 1; }); }"""


@pytest.mark.parametrize('module', MODULES)
def test_horizontal_follow_restores_position_and_leaves_manual_scroll(module):
    # This minimal drawing isolates the viewport contract. Actual source artwork
    # and chapter fidelity are checked separately in the chapter browser sweep.
    name = 'original-v4-' + module
    registry = json.loads((EXT / 'figure-registry.json').read_text())
    artwork = registry['vol4:fig-' + module]
    with playwright.sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page(viewport={'width': 390, 'height': 1000}, reduced_motion='reduce')
        errors = []
        page.on('pageerror', lambda error: errors.append(str(error)))
        page.set_content('<div id="outer" style="width:300px" data-mlsys-movement-ms="5000" data-mlsys-reading-pause-ms="10"><div id="root"></div></div>')
        page.add_style_tag(path=str(EXT / 'original-player.css'))
        page.add_style_tag(path=str(EXT / (name + '.css')))
        page.add_script_tag(path=str(EXT / 'original-player.js'))
        page.add_script_tag(path=str(EXT / (name + '.js')))
        source = (ROOT / 'books/vol4' / SOURCES[module]).read_text() if module in SOURCES else (
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {artwork["art_width"]} {artwork["art_height"]}"/>')
        page.evaluate("""async ([name, artwork, source]) => {
            const svg = new DOMParser().parseFromString(source, 'image/svg+xml').documentElement;
            svg.dataset.mlsysArtworkKind=artwork.art_kind;
            window.lesson = await MLSysFigureLessons[name](document.querySelector('#root'), {
                outer:document.querySelector('#outer'), verifiedArtwork:svg
            });
        }""", [name, artwork, source])
        menu = page.locator('.mlsys-original-sequence select')
        values = menu.locator('option').evaluate_all('(options)=>options.map(o=>o.value)')
        fitted = []
        for value in values:
            menu.select_option(value)
            page.wait_for_timeout(60)
            page.evaluate('window.scroller = (' + SCROLLER + ')()')
            if not page.evaluate('!!window.scroller'):
                fitted.append(value)
                assert page.evaluate(FITS), (module, value, 'neither fits nor pans')
                continue
            before = page.evaluate('scroller.scrollLeft')
            page.get_by_role('button', name='Expand', exact=True).click()
            page.wait_for_timeout(60)
            page.keyboard.press('Escape')
            page.wait_for_timeout(60)
            assert abs(page.evaluate('scroller.scrollLeft') - before) <= 1, (module, value)
        # A player may pan one panel and fit another, so the pan checks use only the steps that pan.
        panned = [value for value in values if value not in fitted]
        if not panned:
            page.evaluate('lesson.destroy()')
            assert page.locator('#root').text_content() == ''
            assert not errors, errors
            browser.close()
            return
        menu.select_option(panned[-1])
        page.wait_for_timeout(60)
        page.evaluate('window.scroller = (' + SCROLLER + ')()')
        before = page.evaluate('scroller.scrollLeft')
        # The endpoint may legitimately be at either edge. Pan away from it.
        manual = page.evaluate("""() => {
            const maximum = scroller.scrollWidth - scroller.clientWidth;
            scroller.scrollLeft = scroller.scrollLeft < maximum / 2 ? maximum : 0;
            return scroller.scrollLeft;
        }""")
        assert abs(manual - before) > 1
        page.wait_for_timeout(100)
        assert page.evaluate('scroller.scrollLeft') == manual, 'paused manual inspection must not recenter'
        page.evaluate("document.querySelector('#outer').style.width='340px'")
        page.wait_for_timeout(100)
        resized = page.evaluate('scroller.scrollLeft')
        menu.select_option(panned[0])
        menu.select_option(panned[-1])
        assert resized == pytest.approx(page.evaluate('scroller.scrollLeft'), abs=1)
        # Resize an interrupted movement without committing its pending endpoint.
        menu.select_option(panned[0])
        page.emulate_media(reduced_motion='no-preference')
        page.get_by_role('button', name='Next step', exact=True).click()
        page.wait_for_timeout(40)
        page.evaluate('lesson.pause()')
        evidence = page.evaluate("({step:document.querySelector('#root').dataset.step, progress:document.querySelector('#root').dataset.animationProgress, values:document.querySelector('#root').dataset.values})")
        page.get_by_role('button', name='Expand', exact=True).click()
        page.wait_for_timeout(60)
        page.keyboard.press('Escape')
        page.wait_for_timeout(60)
        assert page.evaluate("({step:document.querySelector('#root').dataset.step, progress:document.querySelector('#root').dataset.animationProgress, values:document.querySelector('#root').dataset.values})") == evidence
        page.evaluate('lesson.destroy()')
        page.evaluate("document.querySelector('#outer').style.width='280px'")
        page.wait_for_timeout(100)
        assert page.locator('#root').text_content() == ''
        assert not errors, errors
        browser.close()
