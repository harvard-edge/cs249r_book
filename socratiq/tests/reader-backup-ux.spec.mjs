import {expect, test} from '@playwright/test';
import {readFile} from 'node:fs/promises';

const chapter = '/vol1/13_model_serving/13_model_serving.html';
const button = (page, name) => page.getByRole('button', {name, exact: true});
const dashboard = page => button(page, 'My progress').click();
const tools = page => page.locator('.sq-backup');
const notice = page => page.locator('.sq-auto-notice');
const history = page => page.locator('.sq-backup-host').getByText(/Last requested/);

async function mark(page, section) {
  const root = page.locator('#sec-' + section);
  await button(root, 'Mark as read').click();
  await expect(button(root, 'Mark as unread')).toBeVisible();
}

test('the dashboard offers a direct download and empty-browser restore without claiming completion', async ({page}) => {
  await page.setViewportSize({width: 320, height: 640});
  await page.goto(chapter);
  await mark(page, 'inversion');
  await dashboard(page);
  await expect(tools(page)).not.toHaveAttribute('open', '');
  await expect(history(page)).toHaveCount(0);
  await page.evaluate(() => document.addEventListener('click', event => {
    if (event.target.matches('a[download]')) event.preventDefault();
  }));
  await button(page, 'Download backup').click();
  await expect(page.locator('.sq-backup-host')).toContainText('Download blocked');
  await expect(history(page)).toHaveCount(0);
  await page.reload();
  await dashboard(page);
  const [download] = await Promise.all([page.waitForEvent('download'), button(page, 'Download backup').click()]);
  const buffer = await readFile(await download.path());
  await expect(page.locator('.sq-backup-host')).toContainText('Check your downloads');
  const label = await history(page).innerText();
  await page.reload();
  await dashboard(page);
  await expect(history(page)).toHaveText(label);
  await page.evaluate(() => localStorage.clear());
  await page.goto('/vol1/');
  await dashboard(page);
  await expect(history(page)).toHaveCount(0);
  await expect(tools(page)).not.toHaveAttribute('open', '');
  const [picker] = await Promise.all([page.waitForEvent('filechooser'), button(page, 'Restore backup').click()]);
  await picker.setFiles({name: 'progress.json', mimeType: 'application/json', buffer});
  await expect(button(page, 'Restore selected volumes')).toBeVisible();
  expect(await page.locator('.sq-panel').evaluate(el => el.scrollWidth <= el.clientWidth)).toBe(true);
});

test('the chapter reminder can be dismissed or used to back up immediately', async ({page}) => {
  await page.goto(chapter);
  for (const section of ['inversion', 'queuing']) await mark(page, section);
  await expect(button(page, 'Back up now')).toHaveCount(0);
  await mark(page, 'summary');
  await button(page, 'Not now').click();
  await expect(page.locator('.sq-backup-reminder')).toHaveCount(0);
  await page.goto('/vol2/05_collective_communication/05_collective_communication.html');
  for (const section of ['inversion', 'queuing', 'summary']) await mark(page, section);
  await expect(button(page, 'Back up now')).toHaveCount(0);
  await page.evaluate(() => { localStorage.clear(); sessionStorage.clear(); });
  await page.goto(chapter);
  for (const section of ['inversion', 'queuing', 'summary']) await mark(page, section);
  const [download] = await Promise.all([page.waitForEvent('download'), button(page, 'Back up now').click()]);
  const data = JSON.parse(await readFile(await download.path(), 'utf8'));
  expect(data.volumes[0].sections.some(entry => entry.chapter)).toBe(true);
  await expect(page.locator('.sq-backup-reminder')).toContainText('Check your downloads');
});

test('canceling folder selection leaves manual downloads available', async ({page}) => {
  await page.goto(chapter);
  await mark(page, 'inversion');
  await page.evaluate(() => {
    window.showDirectoryPicker = async () => { throw new DOMException('Canceled', 'AbortError'); };
  });
  await dashboard(page);
  await tools(page).locator('summary').click();
  await button(page, 'Choose private folder').click();
  await expect(notice(page)).toContainText('canceled');
  await expect(button(page, 'Stop automatic backup')).toBeHidden();
  await expect(button(page, 'Download backup')).toBeEnabled();
});

// Simulate only the folder chooser. Use the browser's origin-private file
// system to exercise staged writes, reads, cancellation and external edits.
async function prepareFolder(page) {
  await page.goto(chapter + '?private=secret');
  await mark(page, 'inversion');
  await page.evaluate(async () => {
    localStorage.setItem('userSettings', 'private credentials');
    const directory = await navigator.storage.getDirectory();
    window.showDirectoryPicker = async options => {
      if (options.mode !== 'readwrite') throw new Error('Unexpected picker mode');
      return directory;
    };
    window.files = async () => {
      const handles = [];
      for await (const file of directory.values()) handles.push(file);
      return handles;
    };
    window.readFile = async () => (await (await files())[0].getFile()).text();
  });
  await dashboard(page);
  await tools(page).locator('summary').click();
  expect(await page.evaluate(async () => (await files()).length)).toBe(0);
  await button(page, 'Choose private folder').click();
  await expect(notice(page)).toContainText('Automatic backup saved');
}

test('automatic backup creates one private file, skips reveals and stops on request', async ({page, browserName}) => {
  test.skip(browserName !== 'chromium', 'The folder chooser is optional.');
  await prepareFolder(page);
  const original = await page.evaluate(() => readFile());
  expect(original).not.toMatch(/private|secret|credentials/);
  expect(JSON.parse(original).volumes[0].sections).toHaveLength(1);
  await page.keyboard.press('Escape');
  await page.locator('details.callout-quiz-question > summary').click();
  await page.locator('.quiz-reveal summary').first().click();
  await expect(page.locator('.sq-check').first()).toHaveAttribute('data-result', 'reviewed');
  await expect(page.locator('.sq-auto-inline')).toHaveCount(0);
  await mark(page, 'queuing');
  await mark(page, 'summary');
  await expect(page.locator('.sq-auto-inline')).toContainText('Automatic backup saved');
  await expect(button(page, 'Back up now')).toHaveCount(0);
  expect(await page.evaluate(async () => (await files()).length)).toBe(1);
  const updated = await page.evaluate(() => readFile());
  expect(JSON.parse(updated).volumes[0].sections.filter(section => section.read)).toHaveLength(3);
  await dashboard(page);
  await button(page, 'Stop automatic backup').click();
  await expect(notice(page)).toContainText('stopped');
  await page.keyboard.press('Escape');
  await button(page, 'Mark as unread').first().click();
  await expect(page.locator('.sq-auto-inline')).not.toContainText('pending');
  await page.reload();
  await dashboard(page);
  await expect(button(page, 'Stop automatic backup')).toHaveCount(0);
  expect(await page.evaluate(async () => {
    const directory = await navigator.storage.getDirectory();
    for await (const file of directory.values()) return (await file.getFile()).text();
  })).toEqual(updated);
});

test('an external edit stops automatic backup and leaves the changed file intact', async ({page, browserName}) => {
  test.skip(browserName !== 'chromium', 'The folder chooser is optional.');
  await prepareFolder(page);
  const external = await page.evaluate(async () => {
    const original = await readFile();
    const stream = await (await files())[0].createWritable();
    const replacement = original.replace('socratiq', 'EXTERNAL');
    await stream.write(replacement);
    await stream.close();
    return replacement;
  });
  await page.keyboard.press('Escape');
  await mark(page, 'queuing');
  await expect(page.locator('.sq-auto-inline')).toContainText('Automatic backup stopped');
  expect(await page.evaluate(() => readFile())).toEqual(external);
  await dashboard(page);
  await expect(button(page, 'Download backup')).toBeEnabled();
});

test('a volume reset cancels a pending update before it can replace the multi-volume file', async ({page, browserName}) => {
  test.skip(browserName !== 'chromium', 'The folder chooser is optional.');
  await page.goto('/vol2/progress/');
  await mark(page, 'summary');
  await prepareFolder(page);
  const original = await page.evaluate(() => readFile());
  expect(JSON.parse(original).volumes.map(v => v.key)).toEqual(['vol1', 'vol2']);
  await page.keyboard.press('Escape');
  // Hold the board lock so clearing the ledger cannot immediately reload
  // the page. A leftover save timer could otherwise omit the reset volume.
  await page.evaluate(() => new Promise(ready => {
    navigator.locks.request('socratiq_league_v1:vol1', () => new Promise(release => {
      window.releaseBoard = release;
      ready();
    }));
  }));
  await page.clock.install();
  await page.clock.pauseAt(new Date(Date.now() + 2000));
  await mark(page, 'queuing');
  await page.clock.runFor(50);
  await dashboard(page);
  await expect(notice(page)).toContainText('pending');
  page.once('dialog', dialog => dialog.accept());
  await button(page, 'Reset volume progress').click();
  await expect(notice(page)).toContainText('stopped');
  await page.clock.runFor(2000);
  expect(await page.evaluate(() => localStorage.getItem('socratiq_ledger_v1:vol1'))).toBeNull();
  expect(await page.evaluate(() => readFile())).toEqual(original);
  await page.clock.resume();
  await Promise.all([page.waitForEvent('load'), page.evaluate(() => releaseBoard())]);
});

test('automatic backup refuses incomplete records and file collisions without opening a writer', async ({page}) => {
  await page.goto(chapter);
  await mark(page, 'inversion');
  await page.evaluate(() => {
    localStorage.setItem('socratiq_ledger_v1:vol2', '{');
    window.calls = [];
    window.showDirectoryPicker = async () => ({
      async getFileHandle(name, options) {
        calls.push(options?.create ? 'create' : 'lookup');
        return {createWritable: () => calls.push('write')};
      },
    });
  });
  await dashboard(page);
  await tools(page).locator('summary').click();
  await button(page, 'Choose private folder').click();
  await expect(notice(page)).toContainText('Automatic backup stopped');
  expect(await page.evaluate(() => calls)).toEqual([]);
  await page.evaluate(() => localStorage.removeItem('socratiq_ledger_v1:vol2'));
  await button(page, 'Choose private folder').click();
  await expect(notice(page)).toContainText('Check the file');
  expect(await page.evaluate(() => calls)).toEqual(['lookup']);
  await expect(button(page, 'Download backup')).toBeEnabled();
});
