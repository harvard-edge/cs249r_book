import {test, expect} from '@playwright/test';
import {readFile} from 'node:fs/promises';

const chapter = '/vol1/13_model_serving/13_model_serving.html';
const button = (root, name) => root.getByRole('button', {name, exact: true});
async function awards(page) {
  return page.evaluate(async () => (await import('/ledger.mjs')).createLedger('vol1').chapterAwards());
}
async function restore(page, data) {
  await page.getByLabel('Choose backup').setInputFiles({
    name: 'progress.json', mimeType: 'application/json', buffer: Buffer.from(JSON.stringify(data)),
  });
}

test.use({timezoneId: 'America/Los_Angeles'});
test('a deliberate last mark saves the local calendar date across backup, restore and reset', async ({page}) => {
  await page.clock.setFixedTime(new Date('2026-03-08T07:55:00Z'));
  await page.goto(chapter);
  for (const id of ['queuing', 'summary', 'inversion']) {
    const section = page.locator('#sec-' + id);
    await button(section, 'Mark as read').click();
    await expect(button(section, 'Mark as unread')).toBeVisible();
  }
  expect((await awards(page))[0].completedOn).toBe('2026-03-07');
  await page.clock.setFixedTime(new Date('2026-03-10T12:00:00Z'));
  await page.reload();
  await button(page, 'My progress').click();
  const [download] = await Promise.all([page.waitForEvent('download'), button(page, 'Download backup').click()]);
  const data = JSON.parse(await readFile(await download.path(), 'utf8'));
  const stamp = data.volumes[0].sections.find(row => row.chapter);
  expect(stamp.completedOn).toBe('2026-03-07');
  await page.evaluate(() => localStorage.clear());
  await page.goto('/vol1/');
  await button(page, 'My progress').click();
  await page.locator('.sq-backup summary').click();
  for (const completedOn of [null, true, '2026-02-29', '2026-03-06', '2999-04-01', '2026-03-07T12:00Z']) {
    const bad = structuredClone(data);
    bad.volumes[0].sections.find(row => row.chapter).completedOn = completedOn;
    await restore(page, bad);
    await expect(page.locator('.sq-backup [role=status]')).toContainText('Cannot read');
    expect(await awards(page)).toEqual([]);
  }
  await restore(page, data);
  page.once('dialog', dialog => dialog.accept());
  await Promise.all([page.waitForEvent('load'), button(page, 'Restore selected volumes').click()]);
  expect((await awards(page))[0].completedOn).toBe('2026-03-07');
  await button(page, 'My progress').click();
  page.once('dialog', dialog => dialog.accept());
  await Promise.all([page.waitForEvent('load'), button(page, 'Reset volume progress').click()]);
  expect(await awards(page)).toEqual([]);
  expect(await page.evaluate(() => localStorage.getItem('socratiq_completions_v1:vol1'))).toBeNull();
});

test('opening a chapter of imported legacy marks leaves the completion date unknown', async ({page}) => {
  await page.goto('/vol1/');
  await button(page, 'My progress').click();
  await page.locator('.sq-backup summary').click();
  const sections = ['inversion', 'queuing', 'summary'].map(id =>
    ({key: chapter + '#sec-' + id, firstRead: 1, read: true, items: []}));
  await restore(page, {format: 'socratiq-progress', version: 1, savedAt: new Date().toISOString(),
    volumes: [{key: 'vol1', resume: null, sections}]});
  page.once('dialog', dialog => dialog.accept());
  await Promise.all([page.waitForEvent('load'), button(page, 'Restore selected volumes').click()]);
  await page.goto(chapter);
  await expect.poll(() => awards(page)).toEqual([{path: chapter, practiced: false, revisited: false}]);
});
