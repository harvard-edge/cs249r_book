"""Exercise the convolution checkpoint and scan through the published shared controls."""
import argparse
import json
import math
from pathlib import Path

from playwright.sync_api import expect, sync_playwright

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / 'books/_extensions/mlsysbook-ext/figure-explore/convolution-values.js'
EXAMPLE = json.loads(DATA.read_text().split(' = ', 1)[1].rstrip(';\n'))
POSITIONS = EXAMPLE['positions']
WRITES = [3 * (i + 1) for i in range(len(POSITIONS))]
CHECKPOINT = WRITES[1]


def open_figure(page, url, theme='light'):
    preference = 'alternate' if theme == 'dark' else 'default'
    page.add_init_script(f"localStorage.setItem('quarto-color-scheme', '{preference}')")
    page.goto(url, wait_until='commit')
    figure = page.locator('#fig-cnn')
    expect(figure).to_have_attribute('data-mlsys-explore-state', 'ready', timeout=90000)
    figure.get_by_role('tab', name='Step through', exact=True).click()
    player = figure.locator('.mlsys-original-player')
    expect(player).to_be_visible()
    assert player.get_attribute('data-layout') == 'compact'
    return figure, player


def command(panel, label):
    panel.get_by_role('button', name='Options', exact=True).click()
    panel.get_by_role('button', name=label, exact=True).click()


def output_values(panel):
    return panel.locator('[data-output-index]').all_text_contents()


def capture(page, element, path):
    # A locator screenshot can scroll a tall panel under Quarto's fixed header.
    # Leave clearance before clipping the full document at the panel's coordinates.
    original = page.viewport_size
    # Keep the reader's width and let tall panels fit in a single frame. Otherwise
    # a pinned dock in the screenshot can cover the checkpoint being inspected.
    height = element.evaluate("e => e.getBoundingClientRect().height + (document.querySelector('#quarto-header')?.offsetHeight || 0)")
    page.set_viewport_size({'width': original['width'], 'height': max(original['height'], math.ceil(height) + 160)})
    page.mouse.move(0, 0)
    element.evaluate("""e => {
        const header = document.querySelector('#quarto-header');
        const room = Math.max(0, header?.getBoundingClientRect().height || 0) + 24;
        window.scrollTo({top: scrollY + e.getBoundingClientRect().top - room, behavior: 'instant'});
    }""")
    page.clock.run_for(400)
    bounds = element.evaluate("""e => {
        const b = e.getBoundingClientRect();
        return {x: b.left + scrollX, y: b.top + scrollY, width: b.width, height: b.height};
    }""")
    clip = {k: math.floor(v) if k in ['x', 'y'] else math.ceil(v) for k, v in bounds.items()}
    page.screenshot(path=str(path), full_page=True, clip=clip)
    page.set_viewport_size(original)


def check_walkthrough(browser, args, width, theme):
    page = browser.new_page(viewport={'width': width, 'height': 1100},
                            color_scheme=theme, reduced_motion='reduce')
    errors = []
    page.on('pageerror', lambda error: errors.append(str(error)))
    fig, panel = open_figure(page, args.url, theme)
    assumptions = panel.locator('.mlsys-original-assumptions')
    assumptions.locator('summary').click()
    assert 'before activation' in assumptions.inner_text()
    assumptions.locator('summary').click()
    scan = panel.get_by_role('button', name='Complete the scan', include_hidden=True)
    assert scan.is_disabled() or not scan.is_visible()
    menu = panel.get_by_role('combobox', name='Sequence')
    assert menu.locator('option').count() == WRITES[-1] + 1
    page.clock.install()
    command(panel, 'Play sequence')
    reading_ms = int(fig.get_attribute('data-mlsys-reading-pause-ms'))
    # Each reading pause is bounded at twice the nominal duration. Give ordinary
    # playback enough virtual time to cross the checkpoint if it fails to stop.
    page.clock.run_for(reading_ms * 2 * (CHECKPOINT + 1))
    assert panel.get_attribute('data-step') == str(CHECKPOINT)
    assert panel.get_attribute('data-playing') == 'false'
    assert panel.get_attribute('data-outputs') == '2'
    assert panel.locator('.life-checkpoint').is_visible()
    expect(scan).to_be_enabled()
    capture(page, panel, args.screenshots / f'checkpoint-{width}-{theme}.png')
    scan.click()
    page.clock.run_for(1000)
    assert panel.get_attribute('data-step') == str(WRITES[-1])
    assert panel.get_attribute('data-playing') == 'false'
    assert panel.get_attribute('data-outputs') == str(len(POSITIONS))
    assert panel.locator('.life-takeaway').is_visible()
    assert output_values(panel) == [str(position['output']) for position in POSITIONS]
    capture(page, panel, args.screenshots / f'complete-{width}-{theme}.png')
    capture(page, panel.locator('.mlsys-original-stage svg'), args.screenshots / f'drawing-{width}-{theme}.png')

    # A scan ends at the same detailed state the reader can reach with Next.
    panel.get_by_role('button', name='Previous', exact=True).click()
    assert panel.get_attribute('data-step') == str(WRITES[-1] - 1)
    assert panel.get_attribute('data-outputs') == str(len(POSITIONS) - 1)
    assert not panel.locator('.life-takeaway').is_visible()
    details = panel.locator('details.mlsys-original-details')
    details.locator('summary').click()
    expect(panel.locator('.life-calculation')).to_be_visible()
    for index, (write, pos) in enumerate(zip(WRITES, POSITIONS), start=1):
        menu.select_option(str(write))
        assert panel.get_attribute('data-outputs') == str(index)
        assert output_values(panel)[-1] == str(pos['output'])
        for selector, matrix in [('.life-patch', pos['patch']), ('.life-filter', EXAMPLE['weights'])]:
            assert panel.locator(selector + ' td').all_text_contents() == [str(v) for row in matrix for v in row]
    for row, values in enumerate(POSITIONS[-1]['patch']):
        button = panel.get_by_role('button', name=f'Row {row + 1}', exact=True)
        button.click()
        expect(button).to_have_attribute('aria-pressed', 'true')
        assert panel.locator('.life-input-number').all_text_contents() == [str(v) for v in values]
        assert panel.locator('.life-calculation').get_attribute('data-row') == str(row)
    details.locator('summary').click()
    command(panel, 'Restart')
    assert panel.get_attribute('data-step') == '0' and panel.get_attribute('data-outputs') == '0'
    assert scan.is_disabled() or not scan.is_visible()
    assert page.evaluate('document.documentElement.scrollWidth <= innerWidth')
    assert not errors, errors
    print(json.dumps({'engine': args.engine, 'width': width, 'theme': theme, 'guided_scan': 'passed'}), flush=True)
    page.close()


def check_scan_motion(browser, args):
    page = browser.new_page(viewport={'width': 1440, 'height': 1100})
    _, panel = open_figure(page, args.url)
    menu = panel.get_by_role('combobox', name='Sequence')
    menu.select_option(str(CHECKPOINT))
    page.clock.install()
    panel.get_by_role('button', name='Complete the scan').click()
    page.clock.run_for(200)
    panel.get_by_role('button', name='Pause', exact=True).click()
    assert panel.get_attribute('data-step') == str(CHECKPOINT)
    assert panel.get_attribute('data-playback') == 'moving'
    assert panel.get_attribute('data-playing') == 'false'
    assert panel.get_attribute('data-outputs') == '2'
    artwork = panel.locator('.mlsys-original-stage svg')
    frozen = artwork.inner_html()
    page.clock.run_for(500)
    assert artwork.inner_html() == frozen
    capture(page, panel, args.screenshots / 'scan-paused.png')
    command(panel, 'Play sequence')
    movement_ms = int(page.locator('#fig-cnn').get_attribute('data-mlsys-movement-ms'))
    page.clock.run_for((movement_ms + 100) * len(POSITIONS))
    assert panel.get_attribute('data-step') == str(WRITES[-1])
    assert panel.get_attribute('data-playing') == 'false'
    assert output_values(panel) == [str(position['output']) for position in POSITIONS]
    print(json.dumps({'engine': args.engine, 'live_scan_pause_resume': 'passed'}), flush=True)
    page.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--url', required=True, help='Rendered architecture chapter URL')
    parser.add_argument('--engine', choices=['chromium', 'webkit'], default='chromium')
    parser.add_argument('--screenshots', type=Path, default=Path('/tmp/convolution-guided-review'))
    args = parser.parse_args()
    args.screenshots.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as p:
        browser = getattr(p, args.engine).launch()
        for width, theme in [(1440, 'light'), (320, 'light'), (1440, 'dark'), (320, 'dark')]:
            check_walkthrough(browser, args, width, theme)
        check_scan_motion(browser, args)
        browser.close()


if __name__ == '__main__':
    main()
