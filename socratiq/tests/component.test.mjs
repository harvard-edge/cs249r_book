import {test} from 'node:test';
import assert from 'node:assert/strict';
import {mkdtemp, readFile, readdir, rm, symlink, unlink, writeFile} from 'node:fs/promises';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import {chromium, expect} from '@playwright/test';
import {packageComponent, verifyComponent} from '../scripts/package-component.mjs';

async function workspace(t) {
  const folder = await mkdtemp(join(tmpdir(), 'socratiq-component-'));
  t.after(() => rm(folder, {recursive: true, force: true}));
  return folder;
}

test('component packaging is deterministic and detects incomplete or mixed releases', async t => {
  const source = await workspace(t);
  const output = await workspace(t);
  const {version} = JSON.parse(await readFile(new URL('../package.json', import.meta.url), 'utf8'));
  const fixture = '/*! SocratiQ ' + version + ' */\n// Test bundle';
  await writeFile(join(source, 'reader.js'), fixture);
  await assert.rejects(packageComponent({source, output}), /study.js/);
  await writeFile(join(source, 'study.js'), '/*! SocratiQ 0.0.0 */\n// Previous version');
  await assert.rejects(packageComponent({source, output}), /Rebuild study.js/);
  assert.deepEqual(await readdir(output), []);
  await writeFile(join(source, 'study.js'), fixture);
  const first = await packageComponent({source, output});
  assert.equal(first.version, version);
  assert.deepEqual(await packageComponent({source, output}), first);
  assert.deepEqual((await readdir(output)).sort(), ['reader.js', 'release.json', 'study.js']);
  await writeFile(join(output, 'reader.js'), fixture.replace('Test', 'Edit'));
  await assert.rejects(verifyComponent(output), /mismatch/);
  await packageComponent({source, output});
  await writeFile(join(output, 'other.js'), 'unexpected');
  await assert.rejects(packageComponent({source, output}), /Unexpected/);
  await unlink(join(output, 'other.js'));
  await unlink(join(output, 'study.js'));
  await symlink(join(source, 'study.js'), join(output, 'study.js'));
  await assert.rejects(verifyComponent(output), /Unexpected/);
});

test('the documented example preserves marks and loads packaged Study tools on demand', {timeout: 60000}, async t => {
  const output = await workspace(t);
  const release = await packageComponent({output});
  const docs = await readFile(new URL('../docs/embedding.md', import.meta.url), 'utf8');
  const html = docs.match(/```html\n([\s\S]+?)\n```/)[1];
  const browser = await chromium.launch();
  t.after(() => browser.close());
  const page = await browser.newPage();
  const requests = [];
  const origin = 'https://offline.example';
  await page.route('**/*', async route => {
    const url = new URL(route.request().url());
    requests.push(url.href);
    if (url.origin !== origin) return route.abort();
    if (url.pathname === '/site/vol1/example/') return route.fulfill({contentType: 'text/html', body: html});
    if (['/site/component/reader.js', '/site/component/study.js'].includes(url.pathname)) {
      return route.fulfill({contentType: 'text/javascript', path: join(output, url.pathname.split('/').pop())});
    }
    return route.abort();
  });
  await page.addInitScript(() => localStorage.setItem('socratiq_reader_tour_v1', 'true'));
  await page.goto(origin + '/site/vol1/example/');
  await expect(page.locator('#socratiq-reader')).toHaveAttribute('data-version', release.version);
  await page.getByRole('button', {name: 'Mark as read'}).first().click();
  // Cross-tab writes queue behind a Web Lock. Reload once the reader
  // confirms the change, then check persistence in the new document.
  await expect(page.getByRole('button', {name: 'Mark as unread'})).toBeVisible();
  await page.reload();
  await expect(page.getByRole('button', {name: 'Mark as unread'})).toBeVisible();
  await page.getByRole('button', {name: 'Ask SocratiQ', exact: true}).click();
  const studyUrl = origin + '/site/component/study.js';
  assert.ok(!requests.includes(studyUrl));
  await page.getByRole('button', {name: 'Study tools', exact: true}).click();
  await expect(page.getByRole('button', {name: 'Close study tools', exact: true})).toBeVisible({timeout: 20000});
  assert.equal(requests.filter(url => url === studyUrl).length, 1);
  assert.deepEqual(requests.filter(url => new URL(url).origin !== origin), []);
});
