import {test, expect} from '@playwright/test';
import {readFile} from 'node:fs/promises';

const chapter = '/vol1/13_model_serving/13_model_serving.html';
const button = (root, name) => root.getByRole('button', {name, exact: true});
const dashboard = page => button(page, 'My progress').click();
const backup = page => page.getByText('Back up or restore progress', {exact: true}).click();

test('deferring a free response keeps it reachable without awarding a first or later attempt', async ({page}) => {
  await page.setViewportSize({width: 360, height: 720});
  await page.clock.setFixedTime(new Date(2026, 11, 1, 12));
  await page.goto(chapter);
  const section = page.locator('#sec-inversion');
  const prompt = section.locator('.quiz-item').last();
  await section.locator('details.callout-quiz-question > summary').click();
  await prompt.locator('.quiz-reveal summary').click();
  await button(prompt, 'Review later').click();
  await expect(prompt.getByRole('status')).toHaveText('Saved for review.');
  await expect(section.locator('.sq-check-progress')).toHaveText('1 to review');
  await expect(section.locator('.sq-end .sq-count')).toContainText('0/2 practiced');
  await expect(page.locator('.sq-unlocked')).toHaveCount(0);
  await dashboard(page);
  await expect(page.locator('.sq-hero')).toContainText('0 XP');
  await expect(page.locator('.sq-dash-next')).toContainText('0 of 2 self-checks tried');
  await expect(button(page, 'Share Curious')).toHaveCount(0);

  await page.clock.setFixedTime(new Date(2026, 11, 2, 12));
  await page.goto('/vol1/');
  await page.getByRole('link', {name: 'Review The Serving Inversion'}).click();
  await expect(prompt).toBeFocused();
  await prompt.locator('.quiz-reveal summary').click();
  await button(prompt, 'I recalled it').click();
  await expect(section.locator('.sq-check-progress')).toHaveText('1/2 practiced');
  await expect(section.locator('.sq-unlocked')).toContainText('Curious');
  await expect(section.locator('.sq-unlocked')).not.toContainText(/Second look|Debugged it/);
  await expect(page.locator('.sq-activity')).toHaveText('5 XP');
  await expect(page.getByRole('link', {name: 'Review The Serving Inversion'})).toHaveCount(0);
  await button(prompt, 'Share badge · Curious').click();
  const dialog = page.getByRole('dialog', {name: 'Share badge'});
  await expect(dialog.getByLabel('Caption')).toHaveValue(/I tried my first practice prompt/);
  await expect(dialog.locator('canvas')).toHaveAttribute('aria-label', /Tried my first practice prompt/);
});

test('a deferred recall survives a backup with no participation credit and retains any earlier practice', async ({page}) => {
  await page.goto(chapter);
  const card = page.locator('#sec-queuing .sq-recall');
  await card.locator('summary').click();
  await button(card, 'Review later').click();
  await expect(card.getByRole('status')).toHaveText('Saved for review.');
  await expect(page.locator('#sec-queuing .sq-end .sq-count')).toContainText('0/1 practiced');
  await dashboard(page);
  await expect(page.locator('.sq-hero')).toContainText('0 XP');
  await expect(page.locator('.sq-dash-next')).toContainText('0 of 2 recall prompts tried');
  await backup(page);
  const pending = page.waitForEvent('download');
  await button(page, 'Download backup').click();
  const raw = await readFile(await (await pending).path(), 'utf8');
  const data = JSON.parse(raw);
  const item = data.volumes[0].sections[0].items[0];
  expect(item).toMatchObject({key: 'recall', result: 'deferred', firstAttempt: null, recovery: null, lastMiss: null});
  await page.evaluate(() => localStorage.removeItem('socratiq_ledger_v1:vol1'));
  await page.reload();
  await dashboard(page);
  await backup(page);
  const choose = json => page.getByLabel('Choose backup').setInputFiles({
    name: 'progress.json', mimeType: 'application/json', buffer: Buffer.from(json),
  });
  item.recovery = 1;
  await choose(JSON.stringify(data));
  await expect(page.locator('.sq-backup [role=status]')).toContainText('Cannot read');
  await choose(raw);
  await expect(page.locator('.sq-restore')).toContainText('0 read · 0 practiced');
  page.once('dialog', dialog => dialog.accept());
  await Promise.all([page.waitForEvent('load'), button(page, 'Restore selected volumes').click()]);
  const review = page.getByRole('link', {name: 'Review Queuing Theory'});
  await review.click();
  await expect(card.getByRole('status')).toHaveText('Saved for review.');
  await expect(page.locator('.sq-activity')).toBeEmpty();
  await button(card, 'I recalled it').click();
  await expect(page.locator('.sq-activity')).toHaveText('5 XP');
  await expect(review).toHaveCount(0);
  await button(card, 'Review later').click();
  await expect(review).toBeVisible();
  await page.reload();
  await expect(page.locator('.sq-activity')).toHaveText('5 XP');
  await expect(page.locator('#sec-queuing .sq-end .sq-count')).toContainText('1/1 practiced');
  await dashboard(page);
  await expect(page.locator('.sq-dash-next')).toContainText('1 of 2 recall prompts tried');
  await expect(button(page, 'Share Curious')).toBeVisible();
});

test('a reminder for a section that left the book goes away once its chapter is opened', async ({page}) => {
  await page.goto(chapter);
  const card = page.locator('#sec-queuing .sq-recall');
  await card.locator('summary').click();
  await button(card, 'Review later').click();
  await expect(card.getByRole('status')).toHaveText('Saved for review.');
  const review = page.getByRole('link', {name: 'Review Queuing Theory'});
  await page.goto('/vol1/');
  await expect(review).toHaveCount(1);

  // The next edition drops the section. Its old link still opens the chapter.
  await page.route('**' + chapter, async route => {
    const response = await route.fetch();
    await route.fulfill({response, body: (await response.text()).replaceAll('sec-queuing', 'sec-renamed')});
  });
  await review.click();
  const saved = () => page.evaluate(() => localStorage.getItem('socratiq_ledger_v1:vol1'));
  await expect.poll(saved).toContain('"inactive":true');
  await page.goto('/vol1/');
  await expect(page.locator('.sq-overview')).toBeVisible();
  await expect(review).toHaveCount(0);

  // A backup made now restores the same record.
  const before = await saved();
  await dashboard(page);
  await backup(page);
  const pending = page.waitForEvent('download');
  await button(page, 'Download backup').click();
  const raw = await readFile(await (await pending).path(), 'utf8');
  expect(JSON.parse(raw).volumes[0].sections[0].items[0]).toMatchObject({key: 'recall', inactive: true});
  await page.evaluate(() => localStorage.removeItem('socratiq_ledger_v1:vol1'));
  await page.getByLabel('Choose backup').setInputFiles({
    name: 'progress.json', mimeType: 'application/json', buffer: Buffer.from(raw),
  });
  await expect(page.locator('.sq-restore')).toContainText('0 read · 0 practiced');
  page.once('dialog', dialog => dialog.accept());
  await Promise.all([page.waitForEvent('load'), button(page, 'Restore selected volumes').click()]);
  expect(JSON.parse(await saved())).toEqual(JSON.parse(before));
  await expect(page.locator('.sq-overview')).toBeVisible();
  await expect(review).toHaveCount(0);

  // Going back to a chapter that the browser kept open checks it again.
  await page.goto(chapter);
  await expect(page.locator('#sec-renamed .sq-end')).toBeVisible();
  await page.evaluate(record => {
    localStorage.setItem('socratiq_ledger_v1:vol1', record.replaceAll('"inactive":true,', '').replaceAll(',"inactive":true', ''));
    window.dispatchEvent(new PageTransitionEvent('pageshow', {persisted: true}));
  }, before);
  await expect.poll(saved).toContain('"inactive":true');

  // An older tab drops the reminder. The volume can still be backed up.
  await page.goto('/vol1/');
  await page.evaluate(record => localStorage.setItem('socratiq_ledger_v1:vol1',
    record.replace(',"reviewLater":true', '')), before);
  await dashboard(page);
  await backup(page);
  const older = page.waitForEvent('download');
  await button(page, 'Download backup').click();
  expect(JSON.parse(await readFile(await (await older).path(), 'utf8')).volumes).toHaveLength(1);
  await page.evaluate(record => localStorage.setItem('socratiq_ledger_v1:vol1', record), before);

  // The section returns, and so does the reminder.
  await page.unroute('**' + chapter);
  await page.goto(chapter);
  await expect.poll(saved).not.toContain('"inactive"');
  await page.goto('/vol1/');
  await review.click();
  await expect(card.getByRole('status')).toHaveText('Saved for review.');
});
