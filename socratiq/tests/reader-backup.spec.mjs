import {expect, test} from '@playwright/test';
import {readFile} from 'node:fs/promises';

const chapter = '/vol1/progress/';
const choose = (page, data) => page.getByLabel('Choose backup').setInputFiles({
  name: 'progress.json', mimeType: 'application/json', buffer: Buffer.from(JSON.stringify(data)),
});
const restore = page => page.getByRole('button', {name: 'Restore selected volumes'});
const snapshot = page => page.evaluate(() => ({...localStorage}));

async function openBackup(page) {
  await page.getByRole('button', {name: 'My progress', exact: true}).click();
  await page.getByText('Back up or restore progress', {exact: true}).click();
}

async function save(page) {
  const pending = page.waitForEvent('download');
  await page.getByRole('button', {name: 'Download backup'}).click();
  return JSON.parse(await readFile(await (await pending).path(), 'utf8'));
}

async function read(page, path = chapter) {
  await page.goto(path);
  await page.getByRole('button', {name: 'Mark as read'}).first().click();
}

test('download, erase site data and selectively restore marks, practice, badges and resume', async ({page}) => {
  await page.setViewportSize({width: 340, height: 680});
  await read(page, '/vol2/progress/');
  await read(page, chapter + '?private=secret');
  await page.locator('details.callout-quiz-question > summary').click();
  await page.getByRole('radio', {name: 'Largest batch size'}).check();
  await page.getByRole('button', {name: 'Check answer', exact: true}).click();
  await page.evaluate(() => {
    localStorage.setItem('userSettings', 'private credentials');
    localStorage.setItem('socratiq_league_v1:vol1', 'private alias');
  });
  await openBackup(page);
  const data = await save(page);
  expect(data.volumes.map(v => v.key)).toEqual(['vol1', 'vol2']);
  expect(JSON.stringify(data)).not.toMatch(/private|secret|credentials|alias|Largest batch size/);
  const before = await snapshot(page);
  await page.evaluate(() => {
    localStorage.clear();
    localStorage.setItem('socratiq_ledger_v1:vol2', '[]');
    localStorage.setItem('userSettings', 'untouched');
  });
  // An export made on a preview site restores under the current site's prefix.
  const first = data.volumes[0];
  first.resume.path = '/preview' + first.resume.path;
  first.sections[0].key = '/preview' + first.sections[0].key;
  await page.reload();
  await openBackup(page);
  await choose(page, data);
  await page.getByRole('checkbox', {name: /Volume 2/}).uncheck();
  const modal = page.locator('.sq-panel');
  expect(await modal.evaluate(el => el.scrollWidth <= el.clientWidth)).toBeTruthy();
  page.once('dialog', d => d.dismiss());
  await restore(page).click();
  expect((await snapshot(page))['socratiq_ledger_v1:vol1']).toBeUndefined();
  page.once('dialog', d => d.accept());
  await Promise.all([page.waitForEvent('load'), restore(page).click()]);
  const after = await snapshot(page);
  for (const key of ['socratiq_ledger_v1:vol1', 'socratiq_resume_v1:vol1']) {
    expect(after[key]).toEqual(before[key]);
  }
  expect(after['socratiq_ledger_v1:vol2']).toEqual('[]');
  expect(after.userSettings).toEqual('untouched');
  await expect(page.getByRole('link', {name: /Review The Serving Inversion/})).toBeVisible();
  await page.getByRole('button', {name: 'My progress', exact: true}).click();
  await expect(modal).toContainText('15 XP');
  await expect(modal.getByRole('button', {name: 'Share First page'})).toBeVisible();
});

test('reject unrecognized formats, extra fields, wrong volumes and unsafe bookmarks before writing', async ({page}) => {
  await read(page);
  await openBackup(page);
  const data = await save(page);
  const before = await snapshot(page);
  for (const mutate of [
    d => d.version++,
    d => d.volumes.push(d.volumes[0]),
    d => d.volumes[0].sections.push({...d.volumes[0].sections[0], key: '/preview' + d.volumes[0].sections[0].key}),
    d => d.volumes[0].key = 'vol2',
    d => d.volumes[0].resume.path = '/vol1/../elsewhere',
    d => d.volumes[0].resume.path = 'https://example.com/vol1/',
    d => d.volumes[0].sections[0].xp = 999,
    d => d.volumes[0].sections[0].firstRead = null,
  ]) {
    const bad = structuredClone(data);
    mutate(bad);
    await choose(page, bad);
    await expect(page.locator('.sq-backup [role=status]')).toContainText('Cannot read');
    await expect(restore(page)).toHaveCount(0);
  }
  expect(await snapshot(page)).toEqual(before);
});

test('interrupted restore rolls back prior writes, stale preview refuses to overwrite', async ({page}) => {
  await read(page);
  await openBackup(page);
  const data = await save(page);
  await page.evaluate(() => {
    localStorage.removeItem('socratiq_resume_v1:vol1');
    localStorage.removeItem('socratiq_ledger_v1:vol1');
    const set = Storage.prototype.setItem;
    let writes = 0;
    Storage.prototype.setItem = function(key, value) {
      if (++writes === 2) throw new DOMException('Full', 'QuotaExceededError');
      return set.call(this, key, value);
    };
  });
  const before = await snapshot(page);
  await choose(page, data);
  page.on('dialog', d => d.accept());
  await restore(page).click();
  const result = page.locator('.sq-backup [role=status]');
  await expect(result).toContainText('No progress was replaced');
  expect(await snapshot(page)).toEqual(before);
  await page.evaluate(() => localStorage.setItem('socratiq_ledger_v1:vol1', '[]'));
  await restore(page).click();
  await expect(result).toContainText('Progress changed');
  expect((await snapshot(page))['socratiq_ledger_v1:vol1']).toEqual('[]');
});

test('legacy long bookmarks export with a bounded title and current counts appear in the preview', async ({page}) => {
  await read(page);
  await page.evaluate(() => {
    const key = 'socratiq_resume_v1:vol1';
    const old = JSON.parse(localStorage.getItem(key));
    localStorage.setItem(key, JSON.stringify({...old, title: 'A'.repeat(2048)}));
  });
  await openBackup(page);
  const data = await save(page);
  expect(data.volumes[0].resume.title).toHaveLength(160);
  await choose(page, data);
  await expect(page.locator('.sq-restore')).toContainText('Current · 1 read · 0 practiced');
});
