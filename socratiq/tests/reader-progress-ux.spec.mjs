import {test, expect} from '@playwright/test';

const chapter = '/vol1/progress/';
const mark = page => page.locator('#sec-inversion').getByRole('button', {name: 'Mark as read', exact: true});
const progress = page => page.getByRole('button', {name: 'My progress', exact: true});

test('keyboard access to a nested badge preview returns focus to each opener', async ({page}) => {
  await page.goto(chapter);
  await mark(page).press('Space');
  await expect(page.getByRole('button', {name: 'Mark as unread'})).toBeFocused();
  await progress(page).press('Enter');
  const panel = page.getByRole('dialog', {name: 'My progress'});
  const share = panel.getByRole('button', {name: 'Share First page'});
  await share.press('Enter');
  await expect(page.getByRole('dialog', {name: 'Share badge'})).toBeVisible();
  await page.keyboard.press('Escape');
  await expect(share).toBeFocused();
  await page.keyboard.press('Escape');
  await expect(progress(page)).toBeFocused();
});

test('blocked browser storage allows practice but never promises persistence', async ({page}) => {
  await page.addInitScript(() => {
    Object.defineProperty(window, 'localStorage', {
      get() { throw new DOMException('Storage disabled', 'SecurityError'); },
    });
  });
  await page.goto(chapter);
  await mark(page).click();
  await expect(page.locator('.sq-note').first()).toHaveText(/unavailable|session only|this page only/i);
  await page.locator('details.callout-quiz-question > summary').click();
  await page.getByRole('radio', {name: /Headroom/}).check();
  await page.getByRole('button', {name: 'Check answer', exact: true}).click();
  await progress(page).click();
  await expect(page.getByRole('dialog', {name: 'My progress'})).toContainText('15 XP');
  await page.reload();
  await expect(mark(page)).toBeVisible();
});

test('a long technical section title fits a narrow phone on return', async ({page}) => {
  await page.setViewportSize({width: 320, height: 640});
  const title = 'RequestProcessingPipeline'.repeat(4);
  await page.route('**/vol1/progress/', async route => {
    const response = await route.fetch();
    const html = (await response.text()).replace('>Queuing Theory</h2>', '>' + title + '</h2>');
    await route.fulfill({response, body: html});
  });
  await page.goto(chapter);
  await mark(page).click();
  await expect(page.getByRole('button', {name: 'Mark as unread', exact: true})).toBeVisible();
  await page.goto('/vol1/');
  await expect(page.getByRole('link', {name: /^Resume /})).toContainText(title);
  await expect(page.locator('html')).toHaveJSProperty('scrollWidth', 320);
  await progress(page).click();
  const panel = page.getByRole('dialog', {name: 'My progress'});
  await expect(panel).toBeVisible();
  expect(await panel.evaluate(el => el.scrollWidth <= el.clientWidth)).toBe(true);
});

test('reading status and private URL parameters stay out of passage context and resume links', async ({page}) => {
  await page.goto(chapter + '?private=PRIVATE_QUERY');
  await mark(page).click();
  const source = await page.evaluate(async () => {
    const {captureParagraph} = await import('/context.js');
    const section = document.querySelector('#sec-inversion');
    section.querySelector('.sq-end').append('PRIVATE_PROGRESS');
    return captureParagraph(section.querySelector('p'));
  });
  expect(source.context).toContain('spare capacity');
  expect(JSON.stringify(source)).not.toMatch(/PRIVATE_|Mark as unread|Share badge/);
  expect(await page.evaluate(() => JSON.stringify(localStorage))).not.toContain('PRIVATE_QUERY');
  await page.goto('/vol1/');
  await expect(page.getByRole('link', {name: /^Resume /})).toHaveAttribute('href', /\/vol1\/progress\/#sec-queuing$/);
});

test('a keyboard learner can check progress and reopen it from a completed section', async ({page}) => {
  await page.setViewportSize({width: 320, height: 640});
  await page.goto(chapter);
  const meter = page.getByRole('progressbar', {name: 'Chapter sections read'});
  await expect(meter).toHaveAttribute('aria-valuenow', '0');
  await expect(meter).toHaveAttribute('aria-valuemax', '3');
  await page.getByText('Section checklist', {exact: true}).press('Enter');
  const first = page.getByRole('main').getByRole('link', {name: /The Serving Inversion.*Unread/i});
  await first.press('Enter');
  await expect(page).toHaveURL(/#sec-inversion$/);
  await mark(page).press('Space');
  await expect(meter).toHaveAttribute('aria-valuenow', '1');
  await expect(page.getByRole('main').getByRole('link', {name: /The Serving Inversion.*✓ Read/i})).toBeVisible();
  const view = page.locator('#sec-inversion').getByRole('button', {name: 'View progress'});
  await view.press('Enter');
  await expect(page.getByRole('dialog', {name: 'My progress'})).toBeVisible();
  await page.keyboard.press('Escape');
  await expect(view).toBeFocused();
});

test('on a narrow phone the tutor yields to the reading controls and returns after scrolling', async ({page}) => {
  await page.setViewportSize({width:320,height:640});
  await page.goto(chapter);
  const launcher = page.locator('.reader-launcher');
  const overview = page.locator('.sq-overview');
  await overview.evaluate(el => {
    document.body.style.paddingBottom = '100vh';
    el.style.marginTop = '100vh';
    el.scrollIntoView({block:'end'});
  });
  await expect(launcher).toHaveAttribute('data-over-player', '');
  await expect(launcher).toHaveCSS('pointer-events', 'none');
  const docked = overview.getByRole('button', {name: 'Ask SocratiQ', exact: true});
  await expect(docked).toBeInViewport({ratio:1});
  await docked.click();
  await expect(page.locator('.reader-panel')).toBeVisible();
  await page.keyboard.press('Escape');
  await page.evaluate(() => scrollTo(0, 0));
  await expect(docked).toHaveCount(0);
  await expect(launcher).not.toHaveAttribute('data-over-player', '');
});

test('Escape dismisses only the foreground dialog and keeps the open reader intact', async ({page}) => {
  await page.setViewportSize({width:1440, height:900});
  await page.goto(chapter);
  await mark(page).click();
  await page.getByRole('button', {name:'Ask SocratiQ', exact:true}).click();
  const reader = page.locator('.reader-panel');
  await expect(reader).toBeVisible();
  await progress(page).click();
  const panel = page.getByRole('dialog', {name:'My progress'});
  await panel.getByRole('button', {name:'Share First page'}).click();
  await page.keyboard.press('Escape');
  await expect(panel).toBeVisible();
  await expect(reader).toBeVisible();
  await page.keyboard.press('Escape');
  await expect(panel).toBeHidden();
  await expect(reader).toBeVisible();
  await page.keyboard.press('Escape');
  await expect(reader).toBeHidden();
});
