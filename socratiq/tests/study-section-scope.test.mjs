import test from 'node:test';
import assert from 'node:assert/strict';
import {createServer} from 'vite';
import {fileURLToPath} from 'node:url';
import {expect} from '@playwright/test';
import {testBrowser} from './legacy-test-browser.mjs';

test('Section Quiz uses the visible section once and preserves technical notation', {timeout:60000}, async t => {
  const server = await createServer({
    configFile:fileURLToPath(new URL('../vite.config.dev.mjs', import.meta.url)),
    server:{host:'127.0.0.1', port:0, strictPort:true, open:false}, logLevel:'error',
  });
  t.after(() => server.close());
  await server.listen();
  const origin = 'http://127.0.0.1:' + server.httpServer.address().port;
  const browser = await testBrowser.launch();
  t.after(() => browser.close());
  const page = await browser.newPage();
  const requests = [];
  const passage = 'An image classifier returns a score of 0.95. Compare the serving costs at https://example.org/models?v=2.5 with batched requests.';
  await page.route('**/*', route => {
    const request = route.request();
    const url = new URL(request.url());
    if (url.origin !== origin) {
      if (request.method() === 'POST') requests.push(request.postDataJSON());
      return route.abort();
    }
    if (url.pathname !== '/vol1/serving/') return route.continue();
    return route.fulfill({contentType:'text/html', body:`<!doctype html><title>Serving</title>
      <div id="quarto-content"><main id="quarto-document-content">
      <section class="level2"><h2>Purpose</h2><p>${'PRIVATE_EARLY '.repeat(1200)}</p></section>
      <section class="level2" id="active" style="min-height:180vh"><h2>LLM Serving</h2>
      <div><p id="visible">${passage}<span hidden>PRIVATE_HIDDEN</span></p></div>
      <details open class="quiz-reveal"><summary>Answer</summary><p>PRIVATE_ANSWER</p></details>
      <div data-socratiq-ignore><p>PRIVATE_CONTROL</p></div>
      <p style="margin-top:120vh">PRIVATE_BELOW</p></section></main></div>
      <script type="module">window.__SOCRATIQ_EMBEDDED__=true;import('/js/index.js').then(()=>window.SocratiqStudy.open());</script>`});
  });
  await page.goto(origin + '/vol1/serving/?PRIVATE_QUERY#PRIVATE_FRAGMENT');
  const study = page.locator('#widget-chat-container');
  await expect(study.locator('#quiz-button')).toBeVisible({timeout:20000});
  await page.setViewportSize({width:390, height:760});
  await page.locator('#visible').evaluate(p => p.scrollIntoView({block:'center', behavior:'instant'}));
  await study.locator('#quiz-button').click();
  await study.locator('#section-quiz-btn').click();
  await expect.poll(() => requests.length).toBeGreaterThan(0);
  const prompt = requests[0].messages.map(m => m.content).join(' ');
  assert.match(prompt, /LLM Serving/);
  assert.equal(prompt.split(passage).length, 2);
  assert.doesNotMatch(prompt, /PRIVATE_/);

  const result = await page.evaluate(async passage => {
    const {translateLegacyQuizFormat} = await import('/js/libs/agents/cloudflareAgent.js');
    const {ViewportContextCapture: capture} = await import('/js/utils/viewportContextCapture.js');
    const p = document.querySelector('#visible');
    p.textContent = passage.repeat(200);
    const content = capture.getVisibleContent();
    p.hidden = true;
    const empty = capture.validateContext(capture.captureCurrentContext());
    const legacy = translateLegacyQuizFormat({prompt:'Quiz', quote:passage.repeat(200)});
    return {length:content.text.length, empty, legacy:legacy.messages.map(m => m.content).join(' ')};
  }, passage);
  assert.ok(result.length <= 9000 && result.length > 0);
  assert.equal(result.empty.isValid, false);
  assert.ok(result.legacy.includes(passage));
});
