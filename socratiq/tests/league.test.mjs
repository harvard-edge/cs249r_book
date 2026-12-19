import test from 'node:test';
import assert from 'node:assert/strict';
import {readFile} from 'node:fs/promises';
import {testBrowser} from './legacy-test-browser.mjs';

test('local league requires opt-in, validates snapshots, ranks ties, and isolates weeks and volumes', async t => {
  const browser = await testBrowser.launch();
  t.after(() => browser.close());
  const page = await browser.newPage({viewport: {width: 320, height: 800}});
  const requests = [];
  await page.route('**/*', route => {
    requests.push(route.request().url());
    return route.fulfill({contentType: 'text/html', body:
      '<style>body{font:16px system-ui} dialog{max-width:480px;width:calc(100% - 56px)}</style><dialog><main></main></dialog>'});
  });
  await page.goto('https://example.org/');
  const src = await readFile(new URL('../src_reader/progress/league.js', import.meta.url), 'utf8');
  await page.addScriptTag({type: 'module', content: src + '\nwindow.mountLeague = mountLeague;'});
  await page.evaluate(() => document.querySelector('dialog').showModal());
  const mount = (volume = 'vol1', week = '2026-12-14') => page.evaluate(([volume, week]) =>
    window.mountLeague(document.querySelector('main'), volume, {week, weeklyXP: 35}), [volume, week]);
  const alias = page.getByLabel('Choose an alias');
  const paste = page.getByLabel('Paste a friend’s code');
  const submit = async code => {
    await paste.fill(code);
    await paste.press('Enter');
  };
  const scores = () => page.locator('tbody td').allTextContents();
  await mount();
  assert.equal(await page.evaluate(() => localStorage.length), 0);
  await alias.fill('<img>');
  await alias.press('Enter');
  assert.equal(await page.evaluate(() => localStorage.length), 0);
  await page.evaluate(() => {
    window.shares = [];
    Object.defineProperty(navigator, 'share', {configurable:true, value: async data => {
      window.shares.push(data);
      throw new DOMException('Simulated denial', 'NotAllowedError');
    }});
  });
  await alias.fill('Robin');
  await alias.press('Enter');
  const code = await page.getByLabel('Your weekly code').inputValue();
  assert.equal(code, 'SQ1/vol1/2026-12-14/Robin/35');
  assert.deepEqual(await page.evaluate(() => window.shares), []);
  await page.getByRole('button', {name:'Share code'}).click();
  assert.deepEqual(await page.evaluate(() => window.shares), [{text:code}]);
  assert.match(await page.getByRole('status').textContent(), /Use Copy code/);
  for (const bad of [code, code.replace('Robin','robin'), code.replace('Robin','<img>'),
    'SQ1/vol1/2026-12-14/Max/-1', 'SQ1/vol1/2026-12-14/Max/Infinity',
    'SQ1/vol1/2026-12-07/Max/15', 'SQ1/vol2/2026-12-14/Max/15']) {
    await submit(bad);
    assert.deepEqual(await scores(), ['1', 'Robin (you)', '35']);
  }
  await submit(code.replace('Robin','Ada'));
  await submit('SQ1/vol1/2026-12-14/Max/15');
  assert.deepEqual(await scores(), ['1', 'Ada', '35', '1', 'Robin (you)', '35', '3', 'Max', '15']);
  assert.ok(await page.evaluate(() => document.querySelector('dialog').scrollWidth <= document.querySelector('dialog').clientWidth));
  if (process.env.SQ_LEAGUE_SCREEN) {
    await page.screenshot({path: process.env.SQ_LEAGUE_SCREEN});
    await page.setViewportSize({width:1024, height:880});
    await page.screenshot({path:process.env.SQ_LEAGUE_SCREEN.replace(/\.png$/, '-desktop.png')});
  }
  await submit('SQ1/vol1/2026-12-14/Max/40');
  await submit('SQ1/vol1/2026-12-14/max/20');
  await mount('vol2');
  assert.ok(await alias.isVisible());
  await mount();
  assert.deepEqual(await scores(), ['1', 'Max', '40', '2', 'Ada', '35', '2', 'Robin (you)', '35']);
  await page.setViewportSize({width:320, height:800});
  await submit('SQ1/vol1/2026-12-14/Max/9007199254740991');
  assert.ok(await page.evaluate(() => document.querySelector('dialog').scrollWidth <= document.querySelector('dialog').clientWidth));
  await mount('vol1', '2026-12-21');
  assert.deepEqual(await scores(), ['1', 'Robin (you)', '35']);
  await page.getByText('Leave leaderboard').click();
  await page.getByText('Clear leaderboard').click();
  assert.equal(await page.evaluate(() => localStorage.length), 0);
  assert.deepEqual(requests, ['https://example.org/']);
});
