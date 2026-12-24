"""The production Diagram/Step through tabs scope the shared player's commands to one figure."""
import json
from pathlib import Path

import pytest

EXT = Path(__file__).resolve().parents[4] / 'books/_extensions/mlsysbook-ext/figure-explore'

# Check the glyphs as painted. An aria-label, tooltip, or visually hidden span
# could otherwise satisfy the name assertion while leaving a sighted reader guessing.
VISIBLE_TEXT = """(button, text) => {
    const walker = document.createTreeWalker(button, NodeFilter.SHOW_TEXT);
    for (let node; (node = walker.nextNode());) {
        if (node.textContent.trim() !== text || node.parentElement.closest('[role="tooltip"], .mlsys-original-tip')) continue;
        const range = new Range();
        range.selectNodeContents(node);
        const run = range.getBoundingClientRect();
        const bounds = button.getBoundingClientRect();
        if (!run.width || !run.height || run.left < bounds.left-1 || run.right > bounds.right+1) continue;
        if (run.top < bounds.top-1 || run.bottom > bounds.bottom+1) continue;
        let visible = true;
        for (let element = node.parentElement; element !== button; element = element.parentElement) {
            const css = getComputedStyle(element), rect = element.getBoundingClientRect();
            if (css.visibility !== 'visible' || css.opacity === '0' || css.clipPath !== 'none') visible = false;
            if (css.overflowX === 'hidden' && rect.width+1 < run.width) visible = false;
        }
        if (visible) return true;
    }
    return false;
}"""


def test_every_enrolled_figure_uses_the_shared_player():
    registry = json.loads((EXT / 'figure-registry.json').read_text())
    assert registry, 'Expected an enrolled figure catalog'
    exceptions = [key for key, lesson in registry.items() if lesson.get('shared_player') is not True]
    assert not exceptions, f'Enrolled figures outside the shared player: {exceptions}'


@pytest.mark.parametrize(('width', 'touch'), [(320, False), (320, True), (1440, False)])
def test_step_controls_from_explore_tab(width, touch):
    playwright = pytest.importorskip('playwright.sync_api')
    with playwright.sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page(viewport={'width': width, 'height': 1000}, reduced_motion='reduce', has_touch=touch)
        page.set_content('<style>figure{margin:0}</style>' + ''.join(f'<figure id="fig-{name}" data-mlsys-explore="test" '
                                'data-mlsys-movement-ms="10" data-mlsys-reading-pause-ms="5000">'
                                '<p>Static diagram</p><figcaption>Original caption</figcaption></figure>'
                                for name in ['first', 'other']))
        for asset in ['figure-views.css', 'original-player.css']:
            page.add_style_tag(path=str(EXT / asset))
        for asset in ['figure-views.js', 'original-player.js']:
            page.add_script_tag(path=str(EXT / asset))
        page.evaluate("""() => { window.MLSysFigureLessons = {test(root, {outer}) {
            return MLSysOriginalPlayer.create({root, outer, title: 'Read a value', scope: 'One source',
                steps: ['Ready', 'Read', 'Compute', 'Write'].map(label => ({label, description: label})),
                render(index, {stage}) {stage.textContent = 'Value at step ' + index;}
            });
        }}; }""")
        page.add_script_tag(path=str(EXT / 'figure-explore.js'))
        figure = page.locator('#fig-first')
        panel = figure.locator('.mlsys-original-player')
        other = page.locator('#fig-other .mlsys-original-player')
        tab = figure.get_by_role('tab', name='Step through', exact=True)
        diagram = figure.get_by_role('tab', name='Diagram', exact=True)
        diagram.focus()
        page.keyboard.press('ArrowRight')
        assert tab.evaluate('e => e === document.activeElement')
        assert panel.get_attribute('data-step') == '0' and panel.get_attribute('data-playing') == 'false'
        previous = panel.get_by_role('button', name='Previous', exact=True)
        next_step = panel.get_by_role('button', name='Next step', exact=True)
        options = panel.get_by_role('button', name='Options', exact=True)
        for button, label, key in [(previous, 'Previous', 'P'), (next_step, 'Next step', 'N'), (options, 'Options', None)]:
            assert button.is_visible() and button.evaluate(VISIBLE_TEXT, label), (width, label)
            if key:
                assert button.get_attribute('aria-keyshortcuts') == key
                if not touch:
                    assert button.evaluate(VISIBLE_TEXT, key), (width, key)
            if touch:
                target = button.bounding_box()
                assert target['width'] >= 44 and target['height'] >= 44, (label, target)
        assert panel.evaluate('e => e.scrollWidth <= e.clientWidth + 1'), 'controls overflow the panel'
        assert previous.is_disabled()
        assert panel.get_by_role('button', name='Play sequence', exact=True).count() == 0
        page.keyboard.press('n')
        assert panel.get_attribute('data-step') == '1'
        page.keyboard.press('p')
        assert panel.get_attribute('data-step') == '0'
        assert other.get_attribute('data-step') == '0'
        options.click()
        play = panel.get_by_role('button', name='Play sequence', exact=True)
        assert play.evaluate('e => e === document.activeElement')
        play.click()
        pause = panel.get_by_role('button', name='Pause', exact=True)
        assert panel.get_attribute('data-playing') == 'true'
        assert pause.is_visible() and pause.evaluate(VISIBLE_TEXT, 'Pause')
        pause.click()
        assert panel.get_attribute('data-playing') == 'false'
        assert other.get_attribute('data-playing') == 'false'
        committed = panel.get_attribute('data-step')
        diagram.click()
        diagram.focus()
        page.keyboard.press('n')
        assert panel.get_attribute('data-step') == committed
        assert page.evaluate('document.documentElement.scrollWidth <= innerWidth')
        browser.close()
