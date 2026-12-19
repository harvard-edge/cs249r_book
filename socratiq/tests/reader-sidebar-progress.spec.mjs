import {test, expect} from '@playwright/test';

const serving = '/vol1/13_model_serving/13_model_serving.html';
const operations = '/vol1/14_ml_ops/14_ml_ops.html';
const other = '/vol2/05_collective_communication/05_collective_communication.html';
const part = '/vol1/parts/deploy_principles.html';
const sidebar = page => page.locator('#quarto-sidebar');
const chapterLink = (page, name) => sidebar(page).getByRole('link', {name, exact: true});

// Mirror Quarto's chapter links, including the separate menu text span.
test.beforeEach(async ({context}) => {
  await context.route('**/vol1/**', async route => {
    const url = new URL(route.request().url());
    // The part divider shares the home page layout but has no progress bar.
    if (url.pathname === part) url.pathname = '/vol1/';
    const response = await route.fetch({url: url.href});
    const body = (await response.text()).replace('</body>', `
      <button aria-controls="quarto-sidebar" onclick="document.getElementById('quarto-sidebar').classList.toggle('show')">
        Toggle sidebar navigation
      </button>
      <nav id="quarto-sidebar" class="sidebar-navigation quarto-sidebar-collapse-item">
        <a class="sidebar-link" href="${part}">Part IV</a>
        <div class="sidebar-item-container">
          <a href="${serving}" class="sidebar-item-text sidebar-link" aria-description="Required">
            <span class="menu-text">Model Serving</span></a>
        </div>
        <a href="/preview${operations}" class="sidebar-item-text sidebar-link">
          <span class="menu-text">ML Operations</span></a>
        <a class="sidebar-link" href="${other}">Collective Communication</a>
        <a class="sidebar-link" href="https://example.org${serving}">External</a>
        <a class="sidebar-link" href="/vol1/extra.html">Extra material</a>
      </nav></body>`);
    await route.fulfill({response, body});
  });
});

test('chapter cues follow deliberate marks without rewriting the title or link', async ({page}) => {
  await page.goto(serving);
  const link = chapterLink(page, 'Model Serving');
  const mark = link.locator('[data-sq-ui][data-socratiq-ignore]');
  const section = page.locator('#sec-inversion');
  await expect(link).toHaveAccessibleDescription('Required');
  await expect(sidebar(page).locator('[data-sq-chapter]')).toHaveCount(0);
  await section.getByRole('button', {name: 'Mark as read'}).click();
  await expect(link).toHaveAccessibleDescription('Required · Chapter in progress');
  await expect(mark).toBeVisible();
  await section.getByRole('button', {name: 'Mark as unread'}).click();
  await expect(link).toHaveAccessibleDescription('Required');
  await expect(mark).toHaveCount(0);

  for (const id of ['inversion', 'queuing', 'summary']) {
    const root = page.locator('#sec-' + id);
    await root.getByRole('button', {name: 'Mark as read'}).click();
    await expect(root.getByRole('button', {name: 'Mark as unread'})).toBeVisible();
  }
  await expect(link).toHaveAccessibleDescription('Required · Chapter badge earned');
  await expect(link).toHaveAttribute('href', serving);
  await expect(link).toHaveText('Model Serving');
  await expect(mark).toHaveCount(1);
  await expect(mark).toHaveAttribute('aria-hidden', 'true');
  await expect(sidebar(page).locator('[data-sq-chapter]')).toHaveCount(1);
  // Returning to a section does not take back the badge.
  await section.getByRole('button', {name: 'Mark as unread'}).click();
  await expect(section.getByRole('button', {name: 'Mark as read'})).toBeVisible();
  await page.goto('/vol1/');
  await expect(link).toHaveAttribute('data-sq-chapter', 'earned');
  await link.press('Enter');
  await expect(page).toHaveURL(serving);
});

test('practice starts a chapter and cross-tab reset removes its cue', async ({page, context}) => {
  await page.goto(serving);
  const home = await context.newPage();
  await home.goto('/vol1/');
  const link = chapterLink(home, 'Model Serving');
  await expect(link).toHaveAccessibleDescription('Required');
  await page.locator('details.callout-quiz-question > summary').click();
  await page.getByRole('radio', {name: 'Headroom'}).check();
  await page.getByRole('button', {name: 'Check answer', exact: true}).click();
  await expect(link).toHaveAttribute('data-sq-chapter', 'started');
  await page.evaluate(() => localStorage.removeItem('socratiq_ledger_v1:vol1'));
  await expect(link).toHaveAccessibleDescription('Required');
  await expect(sidebar(home).locator('[data-sq-chapter]')).toHaveCount(0);
});

test('only cataloged chapters in this volume get cues, including across preview paths', async ({page}) => {
  await page.goto('/vol1/');
  // Construct a prior session with partial reads and no completion records.
  await page.evaluate(paths => {
    const rows = paths.map(path => ({key: path + '#sec-summary', read: true, firstRead: 20000, items: []}));
    localStorage.setItem('socratiq_ledger_v1:vol1', JSON.stringify(rows));
  }, [operations, part, '/vol1/extra.html', other]);
  await page.reload();
  const link = chapterLink(page, 'ML Operations');
  await expect(link).toHaveAccessibleDescription('Chapter in progress');
  await expect(link).toHaveText('ML Operations');
  await expect(sidebar(page).locator('[data-sq-chapter]')).toHaveCount(1);
});

test('part dividers show progress in the phone drawer without covering links', async ({page}) => {
  await page.setViewportSize({width: 320, height: 640});
  await page.goto(serving);
  await page.locator('#sec-summary').getByRole('button', {name: 'Mark as read'}).click();
  await expect(chapterLink(page, 'Model Serving')).toHaveAttribute('data-sq-chapter', 'started');
  await chapterLink(page, 'Part IV').click();
  await expect(page).toHaveURL(part);
  await expect(page.locator('.sq-overview')).toHaveCount(0);
  const ask = page.locator('#socratiq-reader .reader-launcher');
  const toggle = page.getByRole('button', {name: 'Toggle sidebar navigation'});
  await expect(ask).toBeVisible();
  await toggle.press('Enter');
  await expect(ask).toBeHidden();
  await expect(toggle).toBeFocused();
  await expect(chapterLink(page, 'Model Serving')).toHaveAttribute('data-sq-chapter', 'started');
  await toggle.press('Enter');
  await expect(ask).toBeVisible();
  await expect(toggle).toBeFocused();
  await ask.press('Enter');
  const panel = page.locator('#socratiq-reader .reader-panel');
  // The reader focuses Close on the next frame. Wait for that handoff
  // before moving focus again so Enter reaches the sidebar toggle.
  await expect(panel.locator('.reader-close')).toBeFocused();
  await toggle.press('Enter');
  await expect(sidebar(page)).toHaveClass(/\bshow\b/);
  await expect(panel).toBeVisible();
});
