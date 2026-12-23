import {test, expect} from '@playwright/test';
import {readFile} from 'node:fs/promises';
import {catalog} from '../src_reader/progress/catalog.mjs';

const serving = '/vol1/13_model_serving/13_model_serving.html';
const collective = '/vol2/05_collective_communication/05_collective_communication.html';
const button = (root, name) => root.getByRole('button', {name, exact: true});
const openQuiz = page => page.locator('details.callout-quiz-question > summary').click();
const dashboard = page => button(page, 'My progress').click();
const backup = page => page.getByText('Back up or restore progress', {exact: true}).click();

async function answer(page, choice) {
  await page.getByRole('radio', {name: choice}).check();
  await button(page, 'Check answer').click();
}

async function read(page, section) {
  const root = page.locator('#sec-' + section);
  await button(root, 'Mark as read').click();
  await expect(button(root, 'Mark as unread')).toBeVisible();
}

async function openShelf(page) {
  await dashboard(page);
  const shelf = page.locator('details.sq-chapters');
  if (!await shelf.evaluate(el => el.open)) await shelf.locator('summary').first().click();
  return shelf.locator('.sq-award').filter({hasText: 'Request Router'});
}

test('a phone reader earns the chapter only on the last mark and shares its public link', async ({page}) => {
  await page.setViewportSize({width: 320, height: 640});
  await page.goto(serving + '?private=secret#sec-summary');
  await read(page, 'summary');
  await read(page, 'inversion');
  const badge = await openShelf(page);
  await expect(badge).toHaveAttribute('data-earned', 'false');
  await expect(button(badge, 'Share Request Router')).toHaveCount(0);
  await page.keyboard.press('Escape');
  await read(page, 'queuing');
  await button(page, 'Share badge · Request Router').click();
  const card = page.getByRole('dialog', {name: 'Share badge'});
  const caption = await card.getByLabel('Caption').inputValue();
  expect(caption).toContain('Request Router');
  expect(caption).toContain('Model Serving');
  expect(caption).toContain('https://mlsysbook.ai' + serving);
  expect(caption).not.toMatch(/private|secret|localhost|127\.0\.0\.1|sec-summary/);
  expect(await card.evaluate(el => el.scrollWidth <= el.clientWidth)).toBe(true);
  await page.keyboard.press('Escape');
  await page.reload();
  await expect(page.locator('.sq-unlocked')).toHaveCount(0);
  await openShelf(page);
  await expect(button(badge, 'Share Request Router')).toBeVisible();
  await expect(badge).not.toContainText(/Practiced|Revisited/);
  expect(await page.locator('.sq-panel').evaluate(el => el.scrollWidth <= el.clientWidth)).toBe(true);
});

test('practice, a later correction and a backup restore preserve one upgraded chapter badge', async ({page}) => {
  await page.clock.setFixedTime(new Date(2026, 11, 1, 12));
  await page.goto(serving);
  for (const section of ['inversion', 'queuing', 'summary']) await read(page, section);
  await openQuiz(page);
  await answer(page, 'Largest batch size');
  await expect(page.locator('.sq-check-progress')).toHaveText('1 to review');
  const reflection = page.locator('.quiz-item').last();
  await reflection.locator('.quiz-reveal summary').click();
  await expect(reflection.locator('.sq-check')).toHaveAttribute('data-result', 'reviewed');
  const badge = await openShelf(page);
  await expect(badge).not.toContainText(/Practiced|Revisited/);
  await page.keyboard.press('Escape');
  await button(reflection, 'I recalled it').click();
  await expect(reflection.locator('.sq-check')).toHaveAttribute('data-result', 'practice');
  await openShelf(page);
  await expect(badge).toContainText('Practiced');
  await expect(page.locator('.sq-dash-next')).toContainText('2 of 2 self-checks tried');
  await expect(page.locator('.sq-dash-next')).toContainText('0 of 2 recall prompts tried');
  await expect(badge).not.toContainText('Revisited');
  await page.keyboard.press('Escape');

  await page.clock.setFixedTime(new Date(2026, 11, 8, 12));
  await page.reload();
  await page.getByRole('link', {name: 'Review The Serving Inversion'}).click();
  await answer(page, 'Headroom');
  const celebration = page.locator('#sec-inversion .sq-unlocked');
  await expect(celebration).toHaveCount(1);
  await expect(page.locator('.quiz-item').first().locator('.sq-unlocked')).toBeVisible();
  const habits = ['Second look', 'Debugged it', 'Welcome back'];
  for (const name of [...habits, 'Request Router']) await expect(celebration).toContainText(name);

  await dashboard(page);
  await backup(page);
  const file = page.waitForEvent('download');
  await button(page, 'Download backup').click();
  const path = await (await file).path();
  await page.evaluate(() => localStorage.clear());
  // Restore from the volume home without visiting the chapter to recompute the award.
  await page.goto('/vol1/');
  await openShelf(page);
  await expect(badge).toHaveAttribute('data-earned', 'false');
  await backup(page);
  await page.getByLabel('Choose backup').setInputFiles({name: 'progress.json',
    mimeType: 'application/json', buffer: await readFile(path)});
  page.once('dialog', dialog => dialog.accept());
  await Promise.all([page.waitForEvent('load'), button(page, 'Restore selected volumes').click()]);
  await openShelf(page);
  await expect(badge).toHaveCount(1);
  await expect(badge).toContainText('Practiced');
  await expect(badge).toContainText('Revisited');
  await expect(button(badge, 'Share Request Router')).toBeVisible();
  for (const name of habits) await expect(button(page, 'Share ' + name)).toBeVisible();
});

test('cross-volume practice earns a habit without transferring chapter credit', async ({page}) => {
  await page.goto(serving);
  await openQuiz(page);
  await answer(page, 'Headroom');
  await expect(page.getByText('Correct.', {exact: true})).toBeVisible();
  await page.goto(collective);
  await read(page, 'summary');
  await dashboard(page);
  await expect(button(page, 'Share Beyond the chapter')).toHaveCount(0);
  await page.keyboard.press('Escape');
  await openQuiz(page);
  await answer(page, 'Headroom');
  await expect(page.locator('#sec-inversion .sq-unlocked')).toContainText('Beyond the chapter');
  await read(page, 'queuing');
  await read(page, 'inversion');
  await expect(button(page, 'Share badge · Ring Relay')).toBeVisible();
  await page.goto('/vol1/');
  const badge = await openShelf(page);
  await expect(badge).toHaveAttribute('data-earned', 'false');
  await expect(button(page, 'Share Beyond the chapter')).toBeVisible();
});

test('one last chapter completes a part, volume and series together', async ({page}) => {
  // Construct a returning reader one chapter from finishing. The final award
  // must come from the actual reading controls, not a synthetic badge event.
  await page.goto('/vol1/');
  const books = ['vol1', 'vol2', 'vol3', 'vol4'].map(volume => ({
    volume, paths: catalog(volume).map(entry => entry.path).filter(path => path !== serving),
  }));
  await page.evaluate(books => {
    for (const {volume, paths} of books) {
      const sections = paths.map(path => ({
        key: path + '#sec-summary', read: true, firstRead: 20000, items: [],
        chapter: {practiced: false, revisited: false},
      }));
      localStorage.setItem('socratiq_ledger_v1:' + volume, JSON.stringify(sections));
    }
  }, books);
  await page.goto(serving);
  await read(page, 'inversion');
  await read(page, 'queuing');
  const milestones = page.locator('details.sq-milestones');
  const names = ['Production Pilot', 'Volume I complete', 'Systems Scholar'];
  await dashboard(page);
  await milestones.locator('summary').first().click();
  // Cross-book awards appear only after they are earned.
  await expect(milestones.getByText('Systems Scholar')).toHaveCount(0);
  for (const name of names.slice(0, 2)) {
    const row = milestones.locator('.sq-award').filter({hasText: name});
    await expect(row).toHaveAttribute('data-earned', 'false');
  }
  await page.keyboard.press('Escape');
  await read(page, 'summary');
  const celebration = page.locator('#sec-summary .sq-unlocked');
  await expect(celebration).toHaveCount(1);
  for (const name of ['Request Router', ...names]) await expect(celebration).toContainText(name);
  await page.reload();
  await dashboard(page);
  await milestones.locator('summary').first().click();
  for (const name of names) await expect(button(milestones, 'Share ' + name)).toBeVisible();
});

test('a chapter without quizzes can be practiced through recall without earning a graded correction', async ({page}) => {
  await page.route(serving, async route => {
    const response = await route.fetch();
    const body = (await response.text()).replace(/<div id="quiz-question-sec-inversion"[\s\S]*?<\/section>/, '</section>');
    await route.fulfill({response, body});
  });
  await page.clock.setFixedTime(new Date(2026, 11, 8, 12));
  await page.goto(serving);
  await expect(page.locator('.sq-recall')).toHaveCount(3);
  for (const section of ['inversion', 'queuing', 'summary']) {
    await read(page, section);
    const card = page.locator('#sec-' + section + ' .sq-recall');
    await card.locator('summary').click();
    const deferred = section === 'queuing';
    await button(card, deferred ? 'Review later' : 'I recalled it').click();
    await expect(card).toContainText(deferred ? 'Saved for review.' : 'Self-assessed as recalled.');
  }
  const badge = await openShelf(page);
  await expect(badge).not.toContainText(/Practiced|Revisited/);
  await page.clock.setFixedTime(new Date(2026, 11, 9, 12));
  await page.reload();
  await page.getByRole('link', {name: 'Review Queuing Theory'}).click();
  await button(page.locator('#sec-queuing'), 'I recalled it').click();
  await expect(page.locator('#sec-queuing .sq-unlocked')).toContainText('Practiced');
  await expect(page.locator('#sec-queuing .sq-unlocked')).not.toContainText('Revisited');
  await page.clock.setFixedTime(new Date(2026, 11, 10, 12));
  await button(page.locator('#sec-queuing'), 'I recalled it').click();
  await expect(page.locator('#sec-queuing .sq-unlocked')).toContainText('Revisited');
  await openShelf(page);
  await expect(badge).toContainText('Revisited');
  await expect(button(page, 'Share Debugged it')).toHaveCount(0);
});

test('queued marks do not toggle credit twice and the badge stays beside the quiz', async ({page}) => {
  await page.goto(serving);
  const section = page.locator('#sec-inversion');
  await button(section, 'Mark as read').evaluate(el => { el.click(); el.click(); });
  await expect(button(section, 'Mark as unread')).toBeVisible();
  await openQuiz(page);
  await answer(page, 'Headroom');
  const award = page.locator('.quiz-item').first().locator('.sq-unlocked');
  await expect(award).toContainText('Curious');
  await page.locator('.quiz-item').last().locator('.quiz-reveal summary').click();
  await expect(award).toBeVisible();
});
