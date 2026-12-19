import test from 'node:test';
import assert from 'node:assert/strict';
import {createServer} from 'vite';
import {fileURLToPath} from 'node:url';
import {testBrowser} from './legacy-test-browser.mjs';

test('graph quiz prompts use filtered headings and excerpts, even after a cache upgrade', {timeout: 60000}, async t => {
  const server = await createServer({
    configFile: fileURLToPath(new URL('../vite.config.dev.mjs', import.meta.url)),
    server: {host: '127.0.0.1', port: 0, strictPort: true, open: false}, logLevel: 'error',
  });
  t.after(() => server.close());
  await server.listen();
  const origin = 'http://127.0.0.1:' + server.httpServer.address().port;
  const browser = await testBrowser.launch();
  t.after(() => browser.close());
  const page = await browser.newPage();
  await page.route('**/*', route => {
    const url = new URL(route.request().url());
    if (url.origin !== origin) return route.abort();
    if (url.pathname !== '/vol1/serving/') return route.continue();
    return route.fulfill({contentType:'text/html', body:`<!doctype html><title>Serving</title>
      <main id="quarto-document-content"><header id="title-block-header"><h1>Serving</h1></header>
      <section><h2>Capacity planning<span data-sq-ui>PRIVATE_PROGRESS</span></h2>
      <div class="chapter-slides"><p>PRIVATE_SLIDE links</p></div>
      <div data-socratiq-ignore><h3>PRIVATE_HEADING</h3>PRIVATE_BOARD</div>
      <div><span hidden>PRIVATE_HIDE</span><details class="quiz-reveal" open><summary>Answer</summary>PRIVATE_KEY</details>
      <p>Reserve headroom to absorb bursts.</p></div>
      <p>Queues grow during saturation.</p></section></main><div id="graph"></div>`});
  });
  const url = origin + '/vol1/serving/';
  await page.goto(url + '?PRIVATE_QUERY#PRIVATE_FRAGMENT');
  const result = await page.evaluate(async url => {
    const toc = await import('/js/libs/utils/tocExtractor.js');
    const {getDBInstance} = await import('/js/libs/utils/indexDb.js');
    const {KnowledgeGraph} = await import('/js/components/visualizations/KnowledgeGraph.js');
    const db = await getDBInstance();
    await db.put('chapterMap', {url, originalUrl: location.href, title:'Serving',
      lastUpdated: new Date().toISOString(), tocData: [{text:'PRIVATE_OLD',content:'PRIVATE_CONTENT'}]});
    await db.put('quizHighScores', {quizTitle: 'PRIVATE_OLD', percentageScore: 90});
    const {getChapterProgressFromChapterMap} = await import('/js/components/quiz/chapterMapService.js');
    const previousScore = (await getChapterProgressFromChapterMap()).get(url);
    const stale = await toc.shouldExtractTOC(url);
    const before = await toc.getAllChapterMapEntries();
    await toc.extractTOCWithDebug();
    const entry = await db.get('chapterMap', url);
    const graph = new KnowledgeGraph();
    const root = await graph.buildHierarchicalTreeData(true, true);
    const section = root.children[0].children[0].children[0];
    const container = document.querySelector('#graph');
    graph.createVisualization(container);
    graph.selectNodeForQuiz(section);
    let prompt;
    container.addEventListener('aiActionCompleted', event => { prompt = event.detail; });
    container.querySelector('#generate-summative-btn').click();
    return {before, previousScore, stale, entry, prompt, fresh:!await toc.shouldExtractTOC(location.href)};
  }, url);
  assert.equal(result.previousScore.passedQuizzes, 1);
  assert.ok(result.stale && result.fresh);
  assert.equal(result.entry.originalUrl, url);
  assert.equal(result.entry.url, url);
  assert.deepEqual(result.entry.tocData.map(row => row.text), ['Serving','Capacity planning']);
  assert.equal(result.prompt.type, 'summative');
  assert.match(result.prompt.text, /Reserve headroom to absorb bursts/);
  assert.match(result.prompt.text, /Queues grow during saturation/);
  assert.doesNotMatch(JSON.stringify(result), /PRIVATE_/);
});
