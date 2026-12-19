// Author-constructed browser fixture. No model calls or measured learning claims.
import {createServer} from 'node:http';
import {readFile} from 'node:fs/promises';

const bundle = new URL('../../books/shared/assets/scripts/socratiq/reader.js', import.meta.url);
// Source modules that specs import directly (context.js imports macros.js and volume.mjs).
const scripts = new Map([
  ['/reader.js', bundle],
  ...['storage-keys.mjs', 'auto-backup.js', 'enamel.js', 'catalog.mjs', 'motifs1.js', 'motifs2.js', 'motifs3.js', 'motifs4.js']
    .map(file => ['/' + file, new URL('../src_reader/progress/' + file, import.meta.url)]),
  ['/badge.js', new URL('../src_reader/progress/badge.js', import.meta.url)],
  ['/ledger.mjs', new URL('../src_reader/progress/ledger.mjs', import.meta.url)],
  ['/achievements.mjs', new URL('../src_reader/progress/achievements.mjs', import.meta.url)],
  ['/backup.js', new URL('../src_reader/progress/backup.js', import.meta.url)],
  ['/checkpoints.js', new URL('../src_reader/progress/checkpoints.js', import.meta.url)],
  ['/study.js', new URL('../../books/shared/assets/scripts/socratiq/study.js', import.meta.url)],
  ['/src_shared/calendar.mjs', new URL('../src_shared/calendar.mjs', import.meta.url)],
  ['/src_shared/figure-parameters.mjs', new URL('../src_shared/figure-parameters.mjs', import.meta.url)],
  ['/src_shared/volume.mjs', new URL('../src_shared/volume.mjs', import.meta.url)],
  ['/context.js', new URL('../src_reader/context.js', import.meta.url)],
  ['/macros.js', new URL('../src_reader/macros.js', import.meta.url)],
]);
createServer(async (request, response) => {
  const pathname = new URL(request.url, 'http://localhost').pathname;
  if (scripts.has(pathname)) {
    try { response.setHeader('Content-Type', 'text/javascript'); response.end(await readFile(scripts.get(pathname))); }
    catch { response.writeHead(404); response.end('Build the reader first.'); }
    return;
  }
  const awardChapter = ['/vol1/13_model_serving/13_model_serving.html',
    '/vol2/05_collective_communication/05_collective_communication.html'].includes(pathname);
  if (awardChapter || /^\/vol[1-4]\/(progress\/)?$/.test(pathname)) {
    const volume = pathname.split('/')[1];
    const chapter = awardChapter || pathname.endsWith('/progress/');
    // Mirrors the HTML produced by inject_quizzes.lua and the Quarto callout filter.
    response.setHeader('Content-Type', 'text/html');
    response.end(`<!doctype html><html lang="en"><head><meta charset="utf-8">
      <meta name="viewport" content="width=device-width,initial-scale=1"><title>Model Serving</title>
      <style>
        body{font:18px/1.6 Georgia,serif;color:#252525;margin:0 auto;max-width:1040px;padding:1rem}
        main{max-width:700px}nav a{display:block;color:#85364a}summary{cursor:pointer}
        .callout{border:1px solid #bbc9cf;padding:1rem;border-radius:6px}
        @media(min-width:1000px){nav{float:right;width:220px;position:sticky;top:1rem}}
      </style>
      <script src="/reader.js" data-volume="${volume}" defer></script></head><body>
      ${chapter ? `<nav id="TOC" role="doc-toc">
      <a href="#sec-inversion">The Serving Inversion</a>
      <a href="#sec-queuing">Queuing Theory</a><a href="#sec-summary">Summary</a></nav>
      <main id="quarto-document-content">
      <header id="title-block-header"><h1 class="title"><span class="chapter-number">13</span> <span class="chapter-title">Model Serving</span></h1></header>
      <section class="level2" id="sec-inversion"><h2 class="anchored">The Serving Inversion</h2>
      <p>Online serving keeps spare capacity to absorb unexpected bursts of requests.</p>
      <div id="quiz-question-sec-inversion" class="callout callout-quiz-question">
      <details class="callout-quiz-question fbx-simplebox"><summary><strong>Self-Check: Question</strong></summary><div>
      <ol type="1"><li><div class="quiz-item" data-key="2"><p>What operating target replaces maximum utilization?</p>
      <ol type="a"><li>Largest batch size</li><li>Headroom</li><li>Peak arithmetic rate</li><li>Smallest memory footprint</li></ol>
      <details class="quiz-reveal"><summary>Answer</summary><div class="quiz-reveal-body">
      <p>The correct answer is B. Spare capacity absorbs traffic spikes.</p></div></details></div></li>
      <li><div class="quiz-item"><p>Why does spare capacity matter for online serving?</p>
      <details class="quiz-reveal"><summary>Answer</summary><div class="quiz-reveal-body">
      <p>As utilization approaches saturation, queues grow rapidly.</p></div></details></div></li></ol>
      </div></details></div></section>
      <section class="level2" id="sec-queuing"><h2 class="anchored">Queuing Theory</h2>
      <p>When requests arrive faster than workers can serve them, the queue grows.</p></section>
      <section class="level2" id="sec-summary"><h2 class="anchored">Summary</h2>
      <p>Serving systems balance throughput against latency.</p></section>
      </main>` : `<main id="quarto-document-content"><h1>Machine Learning Systems</h1>
      <a href="./progress/">Model Serving</a></main>`}
      </body></html>`);
    return;
  }
  if (pathname === '/vol1/macros/') {
    // Mirrors tools/build_notation.py: hidden \newcommand definitions in every page.
    response.setHeader('Content-Type', 'text/html');
    response.end(`<!doctype html><html lang="en"><head><meta charset="utf-8"><title>Macro fixture</title>
  <script src="/reader.js" data-volume="vol1" defer></script></head><body>
  <div style="display: none;">$$
\\newcommand{\\CheckpointWriteTime}{T_{\\text{write}}}
\\newcommand{\\CheckpointBytes}{S_{\\text{ckpt}}}
\\newcommand{\\StorageBandwidth}{B_{\\text{store}}}
$$</div>
  <main id="quarto-document-content"><h1>Checkpointing</h1><section id="interval"><h2>Checkpoint interval</h2>
  <p id="macro-math">Writing a checkpoint takes <span class="katex"><span>visual math</span><math><semantics><annotation encoding="application/x-tex">\\CheckpointWriteTime = \\CheckpointBytes / \\StorageBandwidth</annotation></semantics></math></span> seconds, so larger checkpoints need faster storage.</p>
  </section></main></body></html>`);
    return;
  }
  if (!/^\/vol[1-4]\/chapter\/$/.test(pathname)) {response.writeHead(404); response.end(); return;}
  const volume = pathname.split('/')[1];
  response.setHeader('Content-Type', 'text/html');
  response.end(`<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Reader test chapter</title>
  <style>body{font:18px/1.7 Georgia,serif;color:#252525;background:#fff;margin:0}main{max-width:720px;margin:64px auto;padding:24px}nav{padding:12px;background:#eee}h1{font-size:min(2em,10vw);line-height:1.2;overflow-wrap:anywhere}p{margin:24px 0} @media(prefers-color-scheme:dark){body{color:#eee;background:#1b1b1b}nav{background:#333}}</style>
  <script src="/reader.js" data-volume="${volume}" defer></script></head><body><nav>Navigation must not be sent to the model. <a href="#bandwidth">Section link</a></nav>
  <div id="quarto-content"><main id="quarto-document-content"><h1>Understanding memory bandwidth</h1><section id="bandwidth"><h2>Bandwidth and latency</h2>
  <p id="passage">Memory bandwidth measures how much data can move per unit time. Latency measures how long an individual request takes.</p>
  <p>A system can have high bandwidth and still have high latency. A wider road carries more cars without shortening the journey.</p>
  <p id="math">Transfer time is <span class="katex"><span>duplicated visual math</span><math><semantics><annotation encoding="application/x-tex">t = D / B</annotation></semantics></math></span>, where D is data volume and B is bandwidth.</p>
  </section><section id="other"><h2>Another section</h2><p>Unrelated content should not be included in the first section's context.</p></section></main></div></body></html>`);
}).listen(4176, '127.0.0.1');
