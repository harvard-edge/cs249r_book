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
  await put(tab, {id: 7, title: ['cache', 'latency'], html_content: '<p>Old.</p>'}, {id: 8, title: [], html_content: '<p>Empty.</p>'},
    {id: 9, title: 42, html_content: '<p>Number.</p>'}, {id: 10, title: {word: 'cache'}, html_content: '<p>Object.</p>'});
  await tab.locator('#new-chat-btn').click();
  await expect.poll(() => titles(tab)).toEqual([saved.title, 'cache, latency', 'Untitled conversation', '42', 'Untitled conversation']);
  await tab.locator('#close-btn2').click();
  await put(tab, {id: 7, title: 'Renamed elsewhere', html_content: '<p>Old.</p>'});
  await tab.locator('#new-chat-btn').click();
  await expect.poll(() => titles(tab)).toEqual([saved.title, 'Renamed elsewhere', 'Untitled conversation', '42', 'Untitled conversation']);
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

test('a new chat with the number of a deleted one is not overwritten', {timeout: 60000}, () => withTabs(2, async (one, two) => {
  const write = (tab, html) => tab.evaluate(async html => { container.innerHTML = html; await storage.saveOpenChat(root); }, html);
  await write(one, '<p>Deleted.</p>');
  assert.equal(await two.evaluate(() => storage.loadChat(root, 1)), true);
  await one.evaluate(async () => storage.deleteChat(1, root, (await db.getByKey('tinyMLDB_chats', 1)).date));
  await write(one, '<p>Newer.</p>');
  await write(two, '<p>Deleted.</p><p>Second tab.</p>');
  assert.deepEqual((await chats(one)).map(row => row.html_content), ['<p>Newer.</p>', '<p>Deleted.</p><p>Second tab.</p>']);
}));

test('New Chat keeps the open chat on screen if it cannot be saved', {timeout: 60000}, () => withTabs(1, async tab => {
  await tab.evaluate(() => {
    window.realAdd = IDBObjectStore.prototype.add;
    IDBObjectStore.prototype.add = () => { throw new DOMException('Constructed full disk', 'QuotaExceededError'); };
    container.innerHTML = '<p>Constructed unsaved answer.</p>';
    return storage.saveOpenChat(root).catch(() => {});
  });
  await tab.locator('#new-chat-btn').click();
  await tab.locator('#new-chat').click();
  await expect(tab.getByText('could not be saved')).toBeVisible();
  assert.equal(await tab.evaluate(() => container.textContent), 'Constructed unsaved answer.');
  await tab.evaluate(() => { IDBObjectStore.prototype.add = realAdd; });
  await tab.evaluate(() => storage.clearMessageContainer(root));
  assert.equal(await tab.evaluate(() => container.textContent), '');
  assert.deepEqual((await chats(tab)).map(row => row.html_content), ['<p>Constructed unsaved answer.</p>']);
}));

// Opens a chat whose record takes a while to read. Meanwhile, runs an action.
const openSlowly = (tab, id, meanwhile) => tab.evaluate(async ({id, meanwhile}) => {
  const read = db.getByKey;
  let release, reading;
  const started = new Promise(resolve => { reading = resolve; });
  db.getByKey = async function(...args) {
    db.getByKey = read;
    const row = await read.apply(db, args);
    reading();
    await new Promise(resolve => { release = resolve; });
    return row;
  };
  const opened = storage.loadChat(root, id);
  await started;
  await new Function(`return (async () => { ${meanwhile} })()`)();
  release();
  return opened;
}, {id, meanwhile});

test('an answer that arrives while another chat is being opened is saved first', {timeout: 60000}, () => withTabs(1, async tab => {
  await put(tab, {id: 1, title: 'One', html_content: '<p>One.</p>'}, {id: 2, title: 'Two', html_content: '<p>Two.</p>'});
  await tab.evaluate(() => storage.loadChat(root, 1));
  const late = `container.insertAdjacentHTML('beforeend', '<p>Late.</p>'); storage.saveOpenChat(root).catch(() => {});`;
  assert.equal(await openSlowly(tab, 2, `const put = IDBObjectStore.prototype.put; window.restore = () => { IDBObjectStore.prototype.put = put; };
    IDBObjectStore.prototype.put = () => { throw new Error('Constructed write failure'); }; ${late}`), false);
  assert.equal(await tab.evaluate(() => container.textContent), 'One.Late.');
  await tab.evaluate(() => restore());
  assert.equal(await openSlowly(tab, 2, late), true);
  assert.equal(await tab.evaluate(() => container.textContent), 'Two.');
  assert.deepEqual((await chats(tab)).map(row => row.html_content), ['<p>One.</p><p>Late.</p><p>Late.</p>', '<p>Two.</p>']);
}));

test('opening the same chat right after an answer does not copy it', {timeout: 60000}, () => withTabs(1, async tab => {
  await put(tab, {id: 1, title: 'One', html_content: '<p>One.</p>'});
  await tab.evaluate(async () => {
    await storage.loadChat(root, 1);
    container.insertAdjacentHTML('beforeend', '<p>Answer.</p>');
    const saving = storage.saveOpenChat(root);
    await storage.loadChat(root, 1);
    await saving;
    container.insertAdjacentHTML('beforeend', '<p>More.</p>');
    await storage.saveOpenChat(root);
  });
  assert.deepEqual((await chats(tab)).map(row => row.html_content), ['<p>One.</p><p>Answer.</p><p>More.</p>']);
}));

test('an out-of-date list does not delete the chat that took a number', {timeout: 60000}, () => withTabs(2, async (one, two) => {
  await put(one, {id: 1, title: 'Constructed old chat', html_content: '<p>Old.</p>', date: '2026-01-01T00:00:00.000Z'});
  await two.locator('#new-chat-btn').click();
  await one.evaluate(async () => {
    await storage.deleteChat(1, root, '2026-01-01T00:00:00.000Z');
    container.innerHTML = '<p>Newer.</p>';
    await storage.saveOpenChat(root);
  });
  await two.locator('#delete-chat-1').click({force: true});
  await expect(two.locator('#list-container')).toContainText('newer', {ignoreCase: true});
  assert.deepEqual((await chats(one)).map(row => row.html_content), ['<p>Newer.</p>']);
}));

test('leaving a chat keeps the part of an answer that has arrived', {timeout: 60000}, () => withTabs(1, async tab => {
  await put(tab, {id: 1, title: 'One', html_content: '<p>One.</p>'}, {id: 2, title: 'Two', html_content: '<p>Two.</p>'});
  await tab.evaluate(async () => {
    await storage.loadChat(root, 1);
    for (const kind of ['answering', 'preparing']) {
      container.insertAdjacentHTML('beforeend', `<div class="ai-message-chat"><p>Constructed ${kind} part</p><div id="progress">Steps</div><div class="skeleton-loader"></div></div>`);
      container.lastElementChild[kind] = {};
    }
    await storage.loadChat(root, 2);
  });
  assert.equal(await tab.evaluate(() => container.textContent), 'Two.');
  const [{html_content: html}] = await chats(tab);
  assert.match(html, /Constructed answering part.*not finished.*Constructed preparing part.*not finished/s);
  assert.doesNotMatch(html, /progress|skeleton/);
}));

test('leaving waits for a save that starts during another one', {timeout: 60000}, () => withTabs(1, async tab => {
  await put(tab, {id: 1, title: 'One', html_content: '<p>One.</p>'});
  await tab.evaluate(async () => {
    await storage.loadChat(root, 1);
    container.insertAdjacentHTML('beforeend', '<p>Answer.</p>');
    const saving = storage.saveOpenChat(root);
    // Hold the first write until the pause of the save above has ended.
    const real = db.db.transaction;
    let held = false;
    Object.defineProperty(db.db, 'transaction', {configurable: true, value(...args) {
      const transaction = real.apply(db.db, args);
      if (args[1] === 'readwrite' && !held) {
        held = true;
        const end = Date.now() + 2600;
        const store = transaction.objectStore('tinyMLDB_chats');
        const spin = () => { if (Date.now() < end) store.count().onsuccess = spin; };
        spin();
      }
      return transaction;
    }});
    await storage.loadChat(root, 1);
    await saving;
    delete db.db.transaction;
    container.insertAdjacentHTML('beforeend', '<p>More.</p>');
    await storage.saveOpenChat(root);
  });
  assert.deepEqual((await chats(tab)).map(row => row.html_content), ['<p>One.</p><p>Answer.</p><p>More.</p>']);
}));

test('pressing New Chat twice leaves the dialog closed', {timeout: 60000}, () => withTabs(1, async tab => {
  await tab.evaluate(() => { container.innerHTML = '<p>Constructed answer.</p>'; void storage.saveOpenChat(root); });
  await tab.locator('#new-chat-btn').click();
  await tab.evaluate(() => { for (let i = 0; i < 2; i++) root.querySelector('#new-chat').click(); });
  await expect.poll(() => tab.evaluate(() => container.textContent)).toBe('');
  await tab.waitForTimeout(300);
  await expect(tab.locator('#popover-container')).toBeHidden();
}));

test('the chat chosen last is the one that opens', {timeout: 60000}, () => withTabs(1, async tab => {
  await put(tab, {id: 1, title: 'One', html_content: '<p>One.</p>'}, {id: 2, title: 'Two', html_content: '<p>Two.</p>'});
  assert.equal(await openSlowly(tab, 1, 'await storage.loadChat(root, 2);'), null);
  assert.equal(await tab.evaluate(() => container.textContent), 'Two.');
  await openSlowly(tab, 1, 'await storage.clearMessageContainer(root);');
  assert.equal(await tab.evaluate(() => container.textContent), '');
}));

test('a restored chat loads nothing from another site', {timeout: 60000}, () => withTabs(1, async tab => {
  const requests = [];
  tab.on('request', request => { if (request.url().includes('constructed.example')) requests.push(request.url()); });
  const remote = 'https://constructed.example/beacon';
  await put(tab, {id: 1, title: 'One', html_content: `<p id="kept" style="color: red">Text.</p>
    <p style="background: url(${remote})">1</p><p style="background: u\\72l('${remote}')">2</p><p style='background: image-set("${remote}" 1x)'>3</p>
    <input type="image" src="${remote}"><svg width="9" height="9"><image href="${remote}" width="9" height="9"/><rect id="local" width="9" height="9" fill="url(#paint)" /><rect width="9" height="9" filter="url(${remote}#f)"/></svg>`});
  assert.equal(await tab.evaluate(() => storage.loadChat(root, 1)), true);
  await tab.waitForTimeout(300);
  assert.deepEqual(requests, []);
  assert.doesNotMatch(await tab.evaluate(() => container.innerHTML), /constructed\.example/);
  assert.equal(await tab.locator('#kept').getAttribute('style'), 'color: red');
  assert.equal(await tab.locator('#local').getAttribute('fill'), 'url(#paint)');
}));

test('an answer that starts while another chat is being opened is kept', {timeout: 60000}, () => withTabs(1, async tab => {
  await put(tab, {id: 1, title: 'One', html_content: '<p>One.</p>'}, {id: 2, title: 'Two', html_content: '<p>Two.</p>'});
  await tab.evaluate(async () => {
    await storage.loadChat(root, 1);
    const read = db.getByKey;
    db.getByKey = async function(...args) {
      db.getByKey = read;
      container.insertAdjacentHTML('beforeend', '<div class="ai-message-chat"><p>Constructed early part</p></div>');
      container.lastElementChild.answering = {};
      return read.apply(db, args);
    };
    await storage.loadChat(root, 2);
  });
  assert.equal(await tab.evaluate(() => container.textContent), 'Two.');
  assert.match((await chats(tab))[0].html_content, /Constructed early part.*not finished/s);
}));

test('text that arrives while another chat is being opened is kept', {timeout: 60000}, () => withTabs(1, async tab => {
  await put(tab, {id: 1, title: 'One', html_content: '<p>One.</p>'}, {id: 2, title: 'Two', html_content: '<p>Two.</p>'});
  const grow = endless => tab.evaluate(async endless => {
    await storage.loadChat(root, 1);
    container.innerHTML = '<div class="ai-message-chat"><p>Constructed start</p></div>';
    container.lastElementChild.answering = {};
    const read = db.getByKey;
    let reads = 0;
    db.getByKey = function(...args) {
      if (endless || !reads) container.querySelector('p').append(` part${reads}`);
      reads++;
      return read.apply(db, args);
    };
    try { await storage.loadChat(root, 2); } finally { db.getByKey = read; }
    return container.textContent;
  }, endless);
  assert.equal(await grow(false), 'Two.');
  assert.match((await chats(tab))[0].html_content, /Constructed start part0/);
  // An answer that grows all the time does not keep the reader from leaving.
  assert.equal(await grow(true), 'Two.');
}));
