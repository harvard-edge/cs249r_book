import {test, expect} from '@playwright/test';
import AxeBuilder from '@axe-core/playwright';
import {catalog, volumes} from '../src_reader/progress/catalog.mjs';

const serving = '/vol1/13_model_serving/13_model_serving.html';
const overview = page => page.locator('.sq-series-overview');
const book = (page, id) => overview(page).getByRole('group', {name: 'Volume ' + volumes.get(id).numeral, exact: true});
const button = (root, name) => root.getByRole('button', {name, exact: true});

async function open(page) {
  await button(page, 'My progress').click();
  await expect(overview(page).locator('.sq-book')).toHaveCount(0);
  await overview(page).locator('summary').press('Enter');
  await expect(overview(page).locator('.sq-book')).toHaveCount(volumes.size);
}

async function read(page, section) {
  const root = page.locator('#sec-' + section);
  await button(root, 'Mark as read').click();
  await expect(button(root, 'Mark as unread')).toBeVisible();
}

test('the phone overview keeps each volume separate, links to a missed check and leaves browser data alone', async ({page}) => {
  await page.setViewportSize({width: 320, height: 640});
  await page.goto(serving + '?private=secret');
  await read(page, 'inversion');
  await page.locator('details.callout-quiz-question > summary').click();
  await page.getByRole('radio', {name: 'Largest batch size'}).check();
  await button(page, 'Check answer').click();
  await expect(page.locator('.sq-check-progress')).toHaveText('1 to review');
  await page.goto('/vol2/');
  await expect(button(page, 'My progress')).toBeVisible();
  const before = await page.evaluate(() => ({...localStorage}));
  const requests = [];
  page.on('request', request => requests.push(request.url()));
  await open(page);
  const first = book(page, 'vol1');
  await expect(first).toContainText('1 section read · 1 question practiced · 1 to review');
  await expect(first.getByRole('link', {name: /^Resume/})).toHaveAttribute('href', serving + '#sec-queuing');
  await first.locator('summary').press('Enter');
  await expect(first.getByRole('listitem')).toContainText('In progress');
  for (const id of volumes.keys()) {
    await expect(book(page, id)).toContainText(volumes.get(id).title);
    await expect(book(page, id)).toContainText('0 of ' + catalog(id).length + ' chapter badges');
    if (id !== 'vol1') await expect(book(page, id).getByRole('link')).toHaveAttribute('href', catalog(id)[0].path);
  }
  expect(await page.locator('.sq-panel').evaluate(el => el.scrollWidth <= el.clientWidth)).toBe(true);
  expect(await page.evaluate(() => ({...localStorage}))).toEqual(before);
  expect(requests).toEqual([]);
  const audit = await new AxeBuilder({page}).include('.sq-series-overview')
    .withTags(['wcag2a', 'wcag2aa', 'wcag21a', 'wcag21aa']).analyze();
  expect(audit.violations.map(rule => rule.id)).toEqual([]);
  await first.getByRole('link', {name: /^Review/}).press('Enter');
  await expect(page).toHaveURL(url => url.pathname === serving && url.hash === '#quiz-question-sec-inversion');
  await expect(page.locator('.quiz-item').first()).toBeFocused();
});

test('an earned chapter keeps its unread bookmark and an expanded history survives a new practice day', async ({page}) => {
  await page.clock.setFixedTime(new Date(2026, 11, 1, 12));
  await page.goto(serving);
  for (const section of ['inversion', 'queuing', 'summary']) await read(page, section);
  await page.locator('details.callout-quiz-question > summary').click();
  await page.getByRole('radio', {name: 'Headroom'}).check();
  await button(page, 'Check answer').click();
  const reflection = page.locator('.quiz-item').last();
  await reflection.locator('.quiz-reveal summary').click();
  await button(reflection, 'I recalled it').click();
  await expect(reflection.locator('.sq-check')).toHaveAttribute('data-result', 'practice');
  await button(page.locator('#sec-queuing'), 'Mark as unread').click();
  await expect(button(page.locator('#sec-queuing'), 'Mark as read')).toBeVisible();
  await page.goto('/vol2/');
  await open(page);
  const first = book(page, 'vol1');
  await expect(first.getByRole('link', {name: /^Resume/})).toHaveAttribute('href', serving + '#sec-queuing');
  await first.locator('summary').press('Enter');
  const chapter = first.getByRole('listitem').getByRole('link');
  await expect(chapter).toContainText('Read · Practiced');
  await chapter.focus();
  const practice = first.getByRole('link', {name: /^Practice again/});
  await expect(practice).toHaveCount(0);
  await page.clock.setFixedTime(new Date(2026, 11, 2, 12));
  await page.evaluate(() => window.dispatchEvent(new Event('focus')));
  await expect(chapter).toBeFocused();
  await expect(practice).toHaveAttribute('href', serving + '#sq-practice-sec-inversion');
  await practice.click();
  await expect(page.locator('.quiz-item').first()).toBeFocused();
  await page.getByRole('radio', {name: 'Headroom'}).check();
  await button(page, 'Check answer').click();
  await expect(page.locator('.sq-unlocked')).toContainText('Revisited');
  await open(page);
  await first.locator('summary').click();
  await expect(chapter).toContainText('Read · Practiced · Revisited');
});

test('a mirror uses catalog links for unfinished chapters, ignores unsafe bookmarks and omits private labels', async ({page}) => {
  const prefix = '/preview/course';
  await page.route('**/preview/course/vol2/**', async route => {
    const response = await route.fetch({url: new URL('/vol2/', route.request().url()).href});
    await route.fulfill({response});
  });
  await page.goto(prefix + '/vol2/?private=secret');
  // Construct a partial volume, a completed volume and a saved recall exercise.
  await page.evaluate(({intro, completed, pending}) => {
    const stamp = path => ({key: path + '#sec-summary', firstRead: 20000, read: true, items: [],
      chapter: {practiced: false, revisited: false}});
    localStorage.setItem('socratiq_ledger_v1:vol1', JSON.stringify([stamp('/old' + intro)]));
    localStorage.setItem('socratiq_resume_v1:vol1', JSON.stringify({
      path: 'https://invalid.example' + intro, id: 'sec-private', title: 'PRIVATE'}));
    localStorage.setItem('socratiq_ledger_v1:vol3', JSON.stringify(completed.map(stamp)));
    localStorage.setItem('socratiq_resume_v1:vol3', JSON.stringify({path: completed[0], id: 'sec-summary', title: 'PRIVATE'}));
    localStorage.setItem('socratiq_ledger_v1:vol4', JSON.stringify([{key: '/old' + pending + '#sec-return',
      title: 'PRIVATE', read: false, firstRead: null, items: [{key: 'recall', result: 'missed', firstAttempt: 20000}]}]));
  }, {intro: catalog('vol1')[0].path, completed: catalog('vol3').map(c => c.path), pending: catalog('vol4')[3].path});
  await open(page);
  await expect(book(page, 'vol1').getByRole('link')).toHaveAttribute('href', prefix + catalog('vol1')[1].path);
  await expect(book(page, 'vol3').getByRole('link')).toHaveAttribute('href', prefix + '/vol3/');
  const last = book(page, 'vol4');
  const target = prefix + catalog('vol4')[3].path;
  await expect(last.getByRole('link', {name: /^Resume/})).toHaveAttribute('href', target);
  await expect(last.getByRole('link', {name: /^Review/})).toHaveAttribute('href', target + '#sq-recall-sec-return');
  expect(await overview(page).innerHTML()).not.toMatch(/PRIVATE|secret|invalid\.example|\/old\//);
});

test('blocked storage preserves activity on this page and leaves other volumes unknown', async ({page}) => {
  await page.addInitScript(() => {
    Object.defineProperty(window, 'localStorage', {get() { throw new DOMException('Storage disabled', 'SecurityError'); }});
  });
  await page.goto(serving);
  await read(page, 'summary');
  await open(page);
  await expect(book(page, 'vol1')).toContainText('1 section read · Session only');
  await expect(book(page, 'vol2')).toContainText('Saved progress unavailable');
  await expect(book(page, 'vol2')).not.toContainText('chapter badges');
});
