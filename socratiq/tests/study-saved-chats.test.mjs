// Constructed chats in a local browser. No model is called.
import test from 'node:test';
import assert from 'node:assert/strict';
import {fileURLToPath} from 'node:url';
import {createServer} from 'vite';
import {expect} from '@playwright/test';
import {testBrowser} from './study-test-browser.mjs';

let server, browser, origin;
test.before(async () => {
  server = await createServer({
    configFile: fileURLToPath(new URL('../vite.config.dev.mjs', import.meta.url)),
    server: {host: '127.0.0.1', port: 0, open: false}, logLevel: 'error',
  });
  await server.listen();
  origin = `http://127.0.0.1:${server.httpServer.address().port}`;
  browser = await testBrowser.launch();
});
test.after(async () => { await browser?.close(); await server?.close(); });

// Opens tabs that share one database, each with the saved-chat dialog.
async function withTabs(count, run) {
  const context = await browser.newContext();
  try {
    await context.route('**/chat-fixture', route => route.fulfill({contentType: 'text/html', body: '<!doctype html><title>Constructed chats</title><div id="host"></div>'}));
    const tabs = [];
    for (let i = 0; i < count; i++) {
      const tab = await context.newPage();
      tab.setDefaultTimeout(10000);
      await tab.goto(`${origin}/chat-fixture`);
      await tab.evaluate(async () => {
        const root = window.root = document.querySelector('#host').attachShadow({mode: 'open'});
        const {styles} = await import('/cssStyles.js');
        root.innerHTML = `<style>${styles}</style>` + '<div id="message-container"></div><div id="load_chats"></div><button id="new-chat-btn">Chats</button>';
        const dialog = await import('/js/components/settings/previous_conversations.js');
        dialog.injectLoad_chats(root);
        dialog.setupModal_loadchats(root);
        window.storage = await import('/js/libs/utils/save_chats.js');
        window.db = await (await import('/js/libs/utils/indexDb.js')).getDBInstance();
        window.container = root.querySelector('#message-container');
      });
      tabs.push(tab);
    }
    await run(...tabs);
  } finally { await context.close(); }
}
const put = (tab, ...rows) => tab.evaluate(rows => Promise.all(rows.map(row => db.put('tinyMLDB_chats', row))), rows);
const chats = tab => tab.evaluate(() => db.getAll('tinyMLDB_chats'));
const titles = tab => tab.locator('#list-container > li').allInnerTexts().then(all => all.map(text => text.trim()));

test('two tabs with the same chat keep the messages of both', {timeout: 60000}, () => withTabs(2, async (one, two) => {
  await put(one, {id: 1, title: 'Constructed chat', html_content: '<p>Start.</p>'});
  for (const tab of [one, two]) assert.equal(await tab.evaluate(() => storage.loadChat(root, 1)), true);
  for (const [tab, text] of [[one, 'First tab.'], [two, 'Second tab.']]) {
    await tab.evaluate(async text => { container.insertAdjacentHTML('beforeend', `<p>${text}</p>`); await storage.saveOpenChat(root); }, text);
  }
  // Each tab goes on saving to its own chat.
  await one.evaluate(async () => { container.insertAdjacentHTML('beforeend', '<p>More.</p>'); await storage.saveOpenChat(root); });
  assert.deepEqual((await chats(one)).map(row => row.html_content),
    ['<p>Start.</p><p>First tab.</p><p>More.</p>', '<p>Start.</p><p>Second tab.</p>']);
}));

test('a chat that cannot be saved stays open, and the reader is told', {timeout: 60000}, () => withTabs(1, async tab => {
  await put(tab, {id: 1, title: 'Constructed other', html_content: '<p>Other.</p>'});
  await tab.evaluate(() => {
    window.realAdd = IDBObjectStore.prototype.add;
    IDBObjectStore.prototype.add = () => { throw new DOMException('Constructed full disk', 'QuotaExceededError'); };
    container.innerHTML = '<p>Constructed unsaved answer.</p>';
    return storage.saveOpenChat(root).catch(() => {});
  });
  assert.equal(await tab.evaluate(() => storage.loadChat(root, 1)), false);
  assert.equal(await tab.evaluate(() => container.textContent), 'Constructed unsaved answer.');
  await expect(tab.getByText('could not be saved')).toBeVisible();
  // Once there is room again, leaving the chat saves it.
  await tab.evaluate(() => { IDBObjectStore.prototype.add = realAdd; });
  assert.equal(await tab.evaluate(() => storage.loadChat(root, 1)), true);
  assert.ok((await chats(tab)).some(row => row.html_content.includes('Constructed unsaved answer.')));
}));

test('the list shows readable titles and is up to date each time it opens', {timeout: 60000}, () => withTabs(1, async tab => {
  await tab.evaluate(async () => {
    container.innerHTML = '<p>Memory bandwidth limits the training throughput of accelerators.</p>';
    await storage.saveOpenChat(root);
  });
  const [saved] = await chats(tab);
  assert.equal(typeof saved.title, 'string');
  assert.ok(saved.title && saved.title.length <= 80, saved.title);
  await put(tab, {id: 7, title: ['cache', 'latency'], html_content: '<p>Old.</p>'}, {id: 8, title: [], html_content: '<p>Empty.</p>'});
  await tab.locator('#new-chat-btn').click();
  await expect.poll(() => titles(tab)).toEqual([saved.title, 'cache, latency', 'Untitled conversation']);
  await tab.locator('#close-btn2').click();
  await put(tab, {id: 7, title: 'Renamed elsewhere', html_content: '<p>Old.</p>'});
  await tab.locator('#new-chat-btn').click();
  await expect.poll(() => titles(tab)).toEqual([saved.title, 'Renamed elsewhere', 'Untitled conversation']);
}));

test('searching for text that no chat has shows no chats', {timeout: 60000}, () => withTabs(1, async tab => {
  await put(tab, {id: 1, title: 'Cache lines', html_content: '<p>One.</p>'}, {id: 2, title: 'Queues', html_content: '<p>Two.</p>'});
  await tab.locator('#new-chat-btn').click();
  await expect.poll(() => titles(tab)).toEqual(['Cache lines', 'Queues']);
  for (const [text, expected] of [['zzz', ['No conversations match your search']], ['cache', ['Cache lines']], ['', ['Cache lines', 'Queues']]]) {
    await tab.locator('#chat-search').fill(text);
    await expect.poll(() => titles(tab), text).toEqual(expected);
  }
}));
