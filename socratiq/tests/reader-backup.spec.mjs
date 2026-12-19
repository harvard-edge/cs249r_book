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
  await expect(page.getByRole('button', {name: 'Mark as unread', exact: true}).first()).toBeVisible();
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
    // A stale companion is removed first, then restored if the next write fails.
    localStorage.setItem('socratiq_awards_v1:vol1', '[]');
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
  await page.evaluate(() => localStorage.removeItem('socratiq_awards_v1:vol1'));
  await restore(page).click();
  await expect(result).toContainText('Progress changed');
  await page.evaluate(() => {
    localStorage.setItem('socratiq_awards_v1:vol1', '[]');
    localStorage.setItem('socratiq_ledger_v1:vol1', '[]');
  });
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

test('a full browser still exports previously saved records and identifies unsaved changes', async ({page}) => {
  await read(page, '/vol2/progress/');
  await page.goto(chapter);
  await page.evaluate(() => {
    Storage.prototype.setItem = () => { throw new DOMException('Full', 'QuotaExceededError'); };
  });
  await page.getByRole('button', {name: 'Mark as read'}).first().click();
  await openBackup(page);
  await expect(page.getByRole('button', {name: 'Download backup'})).toBeEnabled();
  const data = await save(page);
  expect(data.volumes.map(book => book.key)).toEqual(['vol2']);
  await expect(page.locator('.sq-backup [role=status]')).toContainText('Unsaved changes');
});

test('partial downloads need consent and list damaged volumes without changing them', async ({page}) => {
  await read(page);
  await page.evaluate(() => localStorage.setItem('socratiq_ledger_v1:vol2', '{'));
  await openBackup(page);
  const button = page.getByRole('button', {name: 'Download backup'});
  const messages = [];
  page.once('dialog', d => { messages.push(d.message()); return d.dismiss(); });
  await button.click();
  expect(messages[0]).toContain('vol2');
  await expect(page.locator('.sq-backup [role=status]')).toContainText('canceled');
  page.once('dialog', d => d.accept());
  const data = await save(page);
  expect(data.volumes.map(book => book.key)).toEqual(['vol1']);
  await expect(page.locator('.sq-backup [role=status]')).toContainText('vol2');
  expect((await snapshot(page))['socratiq_ledger_v1:vol2']).toBe('{');
});

test('a fresh browser profile at another origin restores the file independently', async ({page, browser}) => {
  await read(page);
  await openBackup(page);
  const data = await save(page);
  const source = new URL(page.url());
  const other = await browser.newPage();
  try {
    // A distinct secure origin with the same book fixture. No DNS or network.
    await other.route('https://reader.example/**', async route => {
      const path = new URL(route.request().url()).pathname;
      const response = await page.request.get(new URL(path, source).href);
      await route.fulfill({response});
    });
    await other.goto('https://reader.example' + chapter);
    await openBackup(other);
    await choose(other, data);
    other.once('dialog', d => d.accept());
    await Promise.all([other.waitForEvent('load'), restore(other).click()]);
    await expect(other.getByRole('button', {name: 'Mark as unread'})).toHaveCount(1);
    await other.getByRole('button', {name: 'My progress', exact: true}).click();
    other.once('dialog', d => d.accept());
    await Promise.all([other.waitForEvent('load'), other.getByRole('button', {name: 'Reset volume progress'}).click()]);
    expect((await snapshot(other))['socratiq_ledger_v1:vol1']).toBeUndefined();
    expect((await snapshot(page))['socratiq_ledger_v1:vol1']).toBeTruthy();
  } finally { await other.close(); }
});

test('blocked reads disable both backup actions and explain why', async ({page}) => {
  await page.addInitScript(() => {
    Object.defineProperty(window, 'localStorage', {
      get() { throw new DOMException('Storage disabled', 'SecurityError'); },
    });
  });
  await read(page);
  await openBackup(page);
  await expect(page.getByRole('button', {name: 'Download backup'})).toBeDisabled();
  await expect(page.getByLabel('Choose backup')).toBeDisabled();
  await expect(page.locator('.sq-backup [role=status]')).toContainText('storage is unavailable');
});

test('simultaneous writes and a reset share the same progress lock across tabs', async ({page, context}) => {
  const other = await context.newPage();
  const tabs = [page, other];
  await Promise.all(tabs.map(async tab => {
    await tab.goto('/vol1/');
    await tab.evaluate(async () => {
      const {createLedger} = await import('/ledger.mjs');
      window.ledger = createLedger('vol1');
    });
  }));
  // Hold the lock until both tabs have queued their edits. A stale read before
  // the lock would cause one to replace the other's section on release.
  await page.evaluate(() => new Promise(ready => {
    navigator.locks.request('socratiq-progress-v1', () => new Promise(release => {
      window.release = release;
      ready();
    }));
  }));
  await Promise.all(tabs.map((tab, i) => tab.evaluate(n => {
    window.pending = window.ledger.mark('/vol1/progress/#sec-' + n, true);
  }, i)));
  await expect.poll(() => page.evaluate(async () => (await navigator.locks.query()).pending
    .filter(lock => lock.name === 'socratiq-progress-v1').length)).toBe(2);
  await page.evaluate(() => window.release());
  await Promise.all(tabs.map(tab => tab.evaluate(() => window.pending)));
  await expect.poll(() => page.evaluate(() => window.ledger.stats().read)).toBe(2);
  await other.evaluate(() => window.ledger.reset());
  await expect.poll(() => page.evaluate(() => window.ledger.stats().read)).toBe(0);
});

test('a root and its legacy mirror share section credit and export one recoverable record', async ({page}) => {
  await page.goto('/vol1/');
  await page.evaluate(() => {
    const key = '/vol1/progress/#sec-inversion';
    const read = {key, read: true, firstRead: 1000, items: []};
    const missed = {key: 'q-a', result: 'missed', firstAttempt: 1002, lastMiss: 1002};
    localStorage.setItem('socratiq_ledger_v1:vol1', JSON.stringify([
      {...read, items: [{key: 'q-a', result: 'correct', firstAttempt: 1001}]},
      {...read, key: '/preview' + key, firstRead: 1002, items: [missed]},
    ]));
  });
  await page.reload();
  await expect(page.locator('.sq-activity')).toHaveText('15 XP');
  await openBackup(page);
  const data = await save(page);
  expect(data.volumes[0].sections).toMatchObject([{
    key: '/vol1/progress/#sec-inversion', firstRead: 1000, read: true,
    items: [{key: 'q-a', result: 'missed', firstAttempt: 1001, lastMiss: 1002}],
  }]);
  await choose(page, data);
  await expect(restore(page)).toBeVisible();
});

test('chapter milestones and later corrections survive a cross-volume backup while malformed stamps fail', async ({page}) => {
  await page.goto('/vol2/progress/');
  const path = '/vol1/13_model_serving/13_model_serving.html';
  await page.evaluate(async path => {
    const {createLedger} = await import('/ledger.mjs');
    let date = new Date();
    date.setDate(date.getDate() - 8);
    const ledger = createLedger('vol1', {now: () => date});
    const key = path + '#sec-start';
    await ledger.mark(key, true);
    const other = path + '#sec-other';
    await ledger.mark(other, true);
    await ledger.answer(other, 'q-a', 'missed');
    date = new Date();
    await ledger.answer(other, 'q-a', 'correct');
    await ledger.recordChapter([{key, items: []}, {key: other, items: ['q-a']}]);
    // Losing a later attempt and retiring the question preserve historical credit.
    await ledger.answer(other, 'q-a', 'missed');
    await ledger.reconcileQuestions(other, ['q-new']);
    // An older tab rewrites the ledger without the new optional fields.
    const rows = JSON.parse(localStorage.getItem('socratiq_ledger_v1:vol1'));
    delete rows[0].chapter;
    delete rows[1].items[0].corrected;
    localStorage.setItem('socratiq_ledger_v1:vol1', JSON.stringify(rows));
  }, path);
  await openBackup(page);
  const data = await save(page);
  const [entry, evidence] = data.volumes.find(v => v.key === 'vol1').sections;
  const item = evidence.items[0];
  expect(entry.chapter).toEqual({practiced: true, revisited: true});
  expect(item).toMatchObject({corrected: true, result: 'missed', inactive: true});
  await page.evaluate(() => {
    localStorage.removeItem('socratiq_ledger_v1:vol1');
    localStorage.removeItem('socratiq_awards_v1:vol1');
  });
  for (const malformed of [
    {chapter: {...entry.chapter, extra: 'private'}},
    {chapter: {...entry.chapter, practiced: 1}},
    {items: [{...item, corrected: 'yes'}]},
    {items: [{...item, recovery: null}]},
    {items: [{...item, result: 'practice', lastMiss: null}]},
    {items: []},
    {items: [{...item, recovery: null, corrected: undefined}]},
    {key: '/vol1/other.html#sec-other'},
  ]) {
    const invalid = structuredClone(data);
    Object.assign(invalid.volumes.find(v => v.key === 'vol1').sections[malformed.chapter ? 0 : 1], malformed);
    await choose(page, invalid);
    await expect(page.locator('.sq-backup [role=status]')).toContainText('Cannot read');
    await expect(restore(page)).toHaveCount(0);
    expect((await snapshot(page))['socratiq_ledger_v1:vol1']).toBeUndefined();
  }
  await choose(page, data);
  page.once('dialog', d => d.accept());
  await Promise.all([page.waitForEvent('load'), restore(page).click()]);
  expect((await snapshot(page))['socratiq_awards_v1:vol1']).toBeTruthy();
  const result = await page.evaluate(async () => {
    const {createLedger} = await import('/ledger.mjs');
    const ledger = createLedger('vol1');
    return {badges: ledger.chapterAwards(), habits: ledger.habits()};
  });
  expect(result).toEqual({badges: [{path, practiced: true, revisited: true}],
    habits: {welcome: true, debugged: true}});
});
