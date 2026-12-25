import {test, expect} from '@playwright/test';
import AxeBuilder from '@axe-core/playwright';
import {catalog, volumes} from '../src/reader/progress/catalog.mjs';
import {encodeCourse} from '../src/reader/progress/reports/course.mjs';

const serving = '/vol1/13_model_serving/13_model_serving.html';
const chapters = catalog('vol1');
const overview = page => page.locator('.sq-volume-overview');
const actions = page => overview(page).locator('.sq-book-actions');
const button = (root, name) => root.getByRole('button', {name, exact: true});
const open = page => button(page, 'My progress').click();

async function read(page, section) {
  const root = page.locator('#sec-' + section);
  await button(root, 'Mark as read').click();
  await expect(button(root, 'Mark as unread')).toBeVisible();
}

test('the phone dashboard has a visible volume meter and a private, keyboard-accessible chapter checklist', async ({page}) => {
  await page.setViewportSize({width: 320, height: 640});
  await page.goto(serving + '?private=secret');
  await read(page, 'inversion');
  await page.locator('details.callout-quiz-question > summary').click();
  await page.getByRole('radio', {name: 'Largest batch size'}).check();
  await button(page, 'Check answer').click();
  await expect(page.locator('.sq-check-progress')).toHaveText('1 to review');
  await page.goto('/vol1/');
  await expect(button(page, 'My progress')).toBeVisible();
  const before = await page.evaluate(() => ({...localStorage}));
  const requests = [];
  page.on('request', request => requests.push(request.url()));
  await open(page);
  const card = overview(page);
  await expect(card.getByRole('progressbar')).toBeVisible();
  await expect(card.getByRole('progressbar')).toHaveAttribute('max', String(chapters.length));
  await expect(card.getByRole('progressbar')).toHaveAttribute('value', '0');
  await expect(card).toContainText(volumes.get('vol1').title);
  await expect(card).not.toContainText(volumes.get('vol2').title);
  await expect(card.getByRole('list')).toHaveCount(0);
  await card.getByText('Chapter checklist').press('Enter');
  const list = card.getByRole('list');
  await expect(list.getByRole('listitem')).toHaveCount(chapters.length);
  expect(await list.getByRole('link').evaluateAll(links => links.map(a => a.pathname))).toEqual(chapters.map(c => c.path));
  await expect(list.locator('[data-state=started]')).toContainText('In progress · 1 section read · 1 practiced · 1 to review');
  expect(await page.locator('.sq-panel').evaluate(el => el.scrollWidth <= el.clientWidth)).toBe(true);
  expect(await page.evaluate(() => ({...localStorage}))).toEqual(before);
  expect(requests).toEqual([]);
  const audit = await new AxeBuilder({page}).include('.sq-volume-overview')
    .withTags(['wcag2a', 'wcag2aa', 'wcag21a', 'wcag21aa']).analyze();
  expect(audit.violations.map(rule => rule.id)).toEqual([]);
  const resume = actions(page).getByRole('link', {name: /^Resume/});
  await expect(resume).toHaveAttribute('href', serving + '#sec-queuing');
  await resume.press('Enter');
  await expect(page.locator('#sec-queuing h2')).toBeFocused();
});

test('a saved course prioritizes the earliest unfinished deadline and preserves an unrelated bookmark', async ({page}) => {
  await page.clock.setFixedTime(new Date(2026, 11, 1, 12));
  const [first, second, third] = chapters.map(c => c.path);
  const course = encodeCourse('vol1', [first, second, third], {
    title: 'Systems seminar', due: {[second]: '2026-12-03', [third]: '2026-12-01'},
  });
  await page.goto(serving);
  await read(page, 'inversion');
  await page.evaluate(raw => localStorage.setItem('socratiq_reading_plan_v2:vol1', raw), course);
  await open(page);
  const card = overview(page);
  await expect(card).toContainText('Systems seminar');
  await expect(card.getByRole('progressbar')).toHaveAttribute('max', '3');
  await expect(actions(page).getByRole('link', {name: /^Next assignment/})).toHaveAttribute('href', third);
  await expect(actions(page).getByRole('link', {name: /^Resume/})).toHaveAttribute('href', serving + '#sec-queuing');
  await expect(actions(page)).toContainText('Due today · Dec 1, 2026');
  await card.getByText('Chapter checklist').click();
  const outside = card.getByRole('listitem').filter({hasText: 'Model Serving'});
  await expect(outside).toContainText('Outside plan');
  await outside.getByRole('link').focus();
  await page.clock.setFixedTime(new Date(2026, 11, 2, 12));
  await page.evaluate(() => window.dispatchEvent(new Event('focus')));
  await expect(actions(page)).toContainText('Overdue · Dec 1, 2026');
  await expect(outside.getByRole('link')).toBeFocused();
});

test('an earned badge keeps its original completion date and an intentionally unread bookmark', async ({page}) => {
  await page.clock.setFixedTime(new Date(2026, 11, 1, 12));
  await page.goto(serving);
  for (const section of ['inversion', 'queuing', 'summary']) await read(page, section);
  await page.clock.setFixedTime(new Date(2026, 11, 2, 12));
  await button(page.locator('#sec-queuing'), 'Mark as unread').click();
  await expect(button(page.locator('#sec-queuing'), 'Mark as read')).toBeVisible();
  await open(page);
  const card = overview(page);
  await expect(card.getByRole('progressbar')).toHaveAttribute('value', '1');
  await expect(actions(page).getByRole('link', {name: /^Resume/})).toHaveAttribute('href', serving + '#sec-queuing');
  await card.getByText('Chapter checklist').click();
  await expect(card.locator('[data-state=complete]')).toContainText('Complete · Dec 1, 2026');
});

test('a mirror ignores unsafe bookmarks and private labels, and keeps legacy completions undated', async ({page}) => {
  const prefix = '/preview/course';
  await page.route('**/preview/course/vol1/**', async route => {
    const response = await route.fetch({url: new URL('/vol1/', route.request().url()).href});
    await route.fulfill({response});
  });
  await page.goto(prefix + '/vol1/?private=secret');
  await page.evaluate(path => {
    const row = {key: '/old' + path + '#sec-summary', firstRead: 20000, read: true, items: [],
      chapter: {practiced: false, revisited: false}};
    localStorage.setItem('socratiq_ledger_v1:vol1', JSON.stringify([row]));
    localStorage.setItem('socratiq_resume_v1:vol1', JSON.stringify({
      path: 'https://invalid.example' + path, id: 'sec-private', title: 'PRIVATE'}));
  }, chapters[0].path);
  await open(page);
  await expect(actions(page).getByRole('link')).toHaveAttribute('href', prefix + chapters[1].path);
  await overview(page).getByText('Chapter checklist').click();
  await expect(overview(page).locator('[data-state=complete]')).not.toContainText(/20\d\d/);
  expect(await overview(page).innerHTML()).not.toMatch(/PRIVATE|secret|invalid\.example|\/old\//);
});

test('blocked storage preserves only this page’s activity', async ({page}) => {
  await page.addInitScript(() => {
    Object.defineProperty(window, 'localStorage', {get() { throw new DOMException('Storage disabled', 'SecurityError'); }});
  });
  await page.goto(serving);
  await read(page, 'summary');
  await open(page);
  await expect(overview(page)).toContainText('This page only');
  await overview(page).getByText('Chapter checklist').click();
  await expect(overview(page).locator('[data-state=started]')).toContainText('1 section read');
});

test('the chapter bar is one thin row whose labels never break', async ({page}) => {
  await page.goto('/vol1/progress/');
  await page.locator('.sq-overview .sq-activity').evaluate(node => { node.textContent = '1240 XP'; });
  await page.locator('.sq-overview .sq-streak').evaluate(node => { node.textContent = '12-day streak'; });
  const bar = page.locator('.sq-overview');
  for (const [width, tallest] of [[1440, 70], [768, 90], [320, 170]]) {
    await page.setViewportSize({width, height: 800});
    expect((await bar.boundingBox()).height).toBeLessThanOrEqual(tallest);
    expect((await bar.locator('.sq-primary').boundingBox()).height).toBeLessThanOrEqual(44);
    expect(await bar.evaluate(node => node.scrollWidth - node.clientWidth)).toBeLessThanOrEqual(0);
  }
  await expect(bar.locator('.sq-note')).toBeHidden();
  await bar.locator('.sq-map > summary').click();
  await expect(bar.locator('.sq-note')).toBeVisible();
});
