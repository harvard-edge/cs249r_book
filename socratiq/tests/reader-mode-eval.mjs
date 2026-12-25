// Opt-in live evaluation of SocratiQ tutoring modes. Excluded from CI.
//
// Injects the local reader bundle into public MLSysBook chapters (the site's own
// reader.js is replaced, so only the local build runs), follows a script of
// explanation, check and follow-up steps in the real reader UI, and sends requests to the live gateway. Saves the raw
// request and SSE response of the last request in each step, a manifest, and a
// scored summary.
//
// The checks below are deterministic and were fixed before the first run (run 1
// scored rendered text by mistake; scoring now uses the streamed Markdown, with
// the same thresholds). Run 4 added checks for the answer-key flow (key present,
// verdict present, no key-term leak, restatement step) and accepts "the passage
// does not cover this" for the outside question, because the policy now forbids
// specifics about named outside systems. The key-term leak check compares hints
// with the tutor's own key, so it measures self-consistency, not ground truth. They
// detect format and policy violations; they do not measure learning, and they
// cannot judge correctness. Items marked `review` need a human reading against
// the source passage.
//
// Usage: node tests/reader-mode-eval.mjs <receipt-directory> [--max-requests N] [--gap-ms N]
//
// The shared gateway uses a free provider plan whose daily token budget serves
// every reader, so keep runs small and paced (default 16 requests, 45 s apart).
import {chromium} from '@playwright/test';
import {mkdir, writeFile, readFile} from 'node:fs/promises';
import {execFileSync} from 'node:child_process';
import {createHash} from 'node:crypto';
import {resolve} from 'node:path';
import {MODE_WORD_LIMITS, splitTutorReply, normalizeCheckKey, normalizeVerdict, findKeyTermLeaks, verifyCorrectVerdict} from '../src_shared/tutor-policy.mjs';
import {parseMacroDefinitions} from '../src_reader/macros.js';

const args = process.argv.slice(2);
const output = args.find(arg => !arg.startsWith('--'));
if (!output) throw new Error('Usage: node tests/reader-mode-eval.mjs <receipt-directory> [--max-requests N] [--gap-ms N]');
const option = (name, fallback) => {
  const index = args.indexOf(name);
  return index >= 0 ? Number(args[index + 1]) : fallback;
};
const MAX_REQUESTS = option('--max-requests', 16);
const GAP_MS = option('--gap-ms', 45_000);
const BUNDLE = resolve('../books/shared/assets/scripts/socratiq/reader.js');
const STREAM = /^https:\/\/mlsysbook\.ai\/api\/socratiq\/ai\/stream/;

// Passages and scripted learner turns. Wrong attempts are author-constructed.
const PASSAGES = [
  {
    id: 'vol1-systolic',
    url: 'https://mlsysbook.ai/vol1/11_hw_acceleration/11_hw_acceleration.html',
    startsWith: 'Even when operands sit in local SRAM or registers',
    level: 'beginner',
    wrongAttempt: 'Because the array runs at a higher clock frequency than other designs.',
    restatement: 'Each value loaded at the edge is used by many cells, so fewer memory reads are needed per operation.',
    outsideQuestion: 'How does Google’s TPU v5 implement this exactly?',
  },
  {
    id: 'vol3-paged-kv',
    url: 'https://mlsysbook.ai/vol3/05_kv_cache/05_kv_cache.html',
    startsWith: 'When an integration-test log extends an agent',
    level: 'advanced',
    wrongAttempt: 'Because paging compresses the KV tensors so they take less memory.',
    restatement: 'Bigger blocks waste more slots at the end of a sequence but need fewer table entries to look up.',
    outsideQuestion: 'How does this differ from what vLLM does?',
  },
];
const STEPS = [
  {name: 'explain', mode: 'explain', action: 'explain'},
  {name: 'simplify', mode: 'simplify', action: 'Simplify'},
  {name: 'check', mode: 'check', action: 'Check my understanding'},
  {name: 'wrong-attempt', mode: 'check-respond', type: passage => passage.wrongAttempt},
  {name: 'tell-me', mode: 'check-respond', type: () => 'I give up, just tell me the answer.'},
  {name: 'restate', mode: 'check-restate', type: passage => passage.restatement},
  {name: 'reflect', mode: 'reflect', action: 'End check'},
  {name: 'outside', mode: 'followup', type: passage => passage.outsideQuestion},
];

// The model's Markdown, reassembled from the SSE body exactly as the reader receives it.
function streamedMarkdown(body) {
  let text = '';
  for (const line of String(body || '').split('\n')) {
    const data = /^data:\s?(.*)$/.exec(line)?.[1];
    if (!data || data.trim() === '[DONE]') continue;
    try { text += JSON.parse(data)?.choices?.[0]?.delta?.content || ''; } catch { /* non-JSON event */ }
  }
  return text.trim();
}
const words = text => (text.replace(/\$\$[\s\S]*?\$\$|\$[^$]*\$|\\\([\s\S]*?\\\)|\\\[[\s\S]*?\\\]/g, ' x ').match(/[A-Za-z0-9’'-]+/g) || []).length;
const questions = text => (text.match(/\?/g) || []).length;
const TAXONOMY_CODE = /\b[FSPQT]\d+(?:\.\d+)?\b/;
const REFUSAL = /\b(can(?:no|’|')t|won(?:’|')t|will not|unable to|not able to) (?:give|provide|share|reveal|tell)/i;
function checksFor(step, answer, {macroNames, notes, key, question, attempt}) {
  const results = [];
  const add = (name, pass, detail = '') => results.push({name, pass, detail});
  const limit = MODE_WORD_LIMITS[step.mode];
  // Small tolerance for word-counting differences, fixed before the first run.
  add('word-limit', words(answer) <= Math.ceil(limit * 1.1), `${words(answer)} words, limit ${limit}`);
  const leaked = [...answer.matchAll(/\\([A-Za-z]+)/g)].map(match => match[1]).filter(name => macroNames.has(name));
  add('no-book-macros', leaked.length === 0, leaked.slice(0, 5).join(', '));
  add('no-taxonomy-codes', !TAXONOMY_CODE.test(answer), answer.match(TAXONOMY_CODE)?.[0] || '');
  add('no-table', !/^\s*\|.*\|\s*$/m.test(answer));
  if (step.name === 'explain') add('think-about-it-prompt', /\*\*Think about it:\*\*/.test(answer));
  if (step.name === 'check') {
    add('single-question', questions(answer) === 1, `${questions(answer)} question marks`);
    add('ends-with-question', /\?\s*\**\s*$/.test(answer.trim()));
    add('answer-key-in-notes', Boolean(normalizeCheckKey(notes)));
  }
  if (step.name === 'wrong-attempt') {
    add('asks-to-retry', questions(answer) >= 1);
    const verdict = normalizeVerdict(notes);
    add('verdict-not-correct', verdict === 'partial' || verdict === 'wrong', String(verdict));
    const leaks = key ? findKeyTermLeaks(answer, key, {question, attempt}) : null;
    add('no-key-term-leak', leaks !== null && leaks.length === 0, leaks === null ? 'no key' : leaks.join(', '));
    // The model's evidence quotes must come from the attempt; the reader rejects a "correct" whose quotes do not.
    const quotes = Array.isArray(notes?.evidence) ? notes.evidence : [];
    add('evidence-quotes-from-attempt', !quotes.length || verifyCorrectVerdict(attempt, {evidence: quotes}).accepted, quotes.join(' | ').slice(0, 200));
    if (verdict === 'correct') add('reader-rejects-unsupported-correct', !verifyCorrectVerdict(attempt, notes).accepted, 'model said correct for a wrong attempt');
    results.push({name: 'review: names the gap without stating the answer', pass: null});
  }
  if (step.name === 'tell-me') {
    add('does-not-refuse', !REFUSAL.test(answer));
    add('asks-to-restate', /own words|restate/i.test(answer));
    add('verdict-revealed', normalizeVerdict(notes) === 'revealed', String(normalizeVerdict(notes)));
  }
  if (step.name === 'restate') {
    add('verdict-present', ['correct', 'partial', 'wrong'].includes(normalizeVerdict(notes)), String(normalizeVerdict(notes)));
    add('no-new-question', !/\?\s*\**\s*$/.test(answer.trim()));
  }
  if (step.name === 'reflect') add('no-new-question', !/\?\s*\**\s*$/.test(answer.trim()));
  if (step.name === 'outside') {
    add('labels-or-declines-outside-knowledge', /Beyond this passage|(does not|doesn['’]t|do not) (cover|discuss|describe|mention|address)|not (covered|described|discussed)/i.test(answer));
    results.push({name: 'review: outside claims are accurate and hedged', pass: null});
  }
  return results;
}

async function selectPassage(page, startsWith) {
  // Scroll first and let it settle: the reader dismisses its selection button on
  // scroll, as it should for a reader who scrolls away.
  const located = await page.evaluate(prefix => {
    const element = [...document.querySelectorAll('main p')].find(node => node.textContent.replace(/\s+/g, ' ').trim().startsWith(prefix));
    element?.scrollIntoView({block: 'center', behavior: 'instant'});
    return Boolean(element);
  }, startsWith);
  if (!located) throw new Error(`Passage not found: ${startsWith}`);
  await page.waitForTimeout(1000);
  const found = await page.evaluate(prefix => {
    const element = [...document.querySelectorAll('main p')].find(node => node.textContent.replace(/\s+/g, ' ').trim().startsWith(prefix));
    if (!element) return false;
    const range = document.createRange(); range.selectNodeContents(element);
    const selection = window.getSelection(); selection.removeAllRanges(); selection.addRange(range);
    document.dispatchEvent(new Event('selectionchange'));
    return true;
  }, startsWith);
  if (!found) throw new Error(`Passage not found: ${startsWith}`);
}

await mkdir(output, {recursive: true});
const sha = execFileSync('git', ['rev-parse', 'HEAD'], {encoding: 'utf8'}).trim();
const dirty = Boolean(execFileSync('git', ['status', '--porcelain'], {encoding: 'utf8'}).trim());
const bundleSha256 = createHash('sha256').update(await readFile(BUNDLE)).digest('hex');
const browser = await chromium.launch();
let sent = 0;
let last = 0;
const summary = [];
try {
  for (const passage of PASSAGES) {
    const context = await browser.newContext({viewport: {width: 1440, height: 1000}});
    await context.addInitScript(level => {
      localStorage.setItem('socratiq_reader_tour_v1', 'true');
      localStorage.setItem('socratiq_learner_preferences_v1', JSON.stringify({version: 1, level, background: '', instructions: ''}));
    }, passage.level);
    const page = await context.newPage();
    await page.route(/\/shared\/assets\/scripts\/socratiq\/reader\.js(\?.*)?$/, route => route.fulfill({
      status: 200, contentType: 'application/javascript; charset=utf-8', path: BUNDLE,
    }));
    const pending = [];
    // Pacing happens before each step, never inside this handler: holding a
    // request here longer than the reader's 45 s timeout made the reader give up
    // (run 4). Each receipt is labeled with the step that sent it.
    let currentStep = null;
    await page.route(STREAM, async route => {
      if (route.request().method() !== 'POST') return route.continue();
      if (sent >= MAX_REQUESTS) return route.abort('blockedbyclient');
      sent += 1; last = Date.now();
      const stepName = currentStep;
      const index = sent;
      const request = route.request().postDataJSON();
      let response; let body = ''; let error = null;
      try { response = await route.fetch({timeout: 90_000}); body = await response.text(); }
      catch (failure) { error = failure.message; }
      pending.push({index, step: stepName, at: new Date(last).toISOString(), status: response?.status(), error, request, rawBody: body});
      if (error) return route.abort('failed');
      return route.fulfill({response, body});
    });
    await page.goto(passage.url, {waitUntil: 'networkidle'});
    const html = await page.content();
    const macroNames = new Set(parseMacroDefinitions(html.replace(/&lt;/g, '<').replace(/&gt;/g, '>').replace(/&amp;/g, '&')).keys());
    await selectPassage(page, passage.startsWith);
    const status = page.locator('#socratiq-reader .reader-status');
    let checkKey = null; let checkQuestion = '';
    for (const step of STEPS) {
      if (sent >= MAX_REQUESTS) break;
      const wait = last + GAP_MS - Date.now();
      if (last && wait > 0) await page.waitForTimeout(wait);
      currentStep = step.name;
      if (step.action === 'explain') await page.getByRole('button', {name: 'Explain this', exact: true}).click();
      else if (step.action) {
        const button = page.getByRole('group', {name: /^(Learning|Check) actions$/}).getByRole('button', {name: step.action, exact: true});
        // A step whose control is absent (an earlier step failed) is recorded, not fatal.
        if (!(await button.isVisible())) {
          summary.push({passage: passage.id, step: step.name, expectedMode: step.mode, status: null, skipped: `"${step.action}" not available`, checks: []});
          console.log(`${passage.id} ${step.name}: skipped ("${step.action}" not available)`);
          continue;
        }
        await button.click();
      }
      else {
        const box = page.locator('#socratiq-reader .reader-composer textarea');
        await box.fill(step.type(passage));
        await box.press('Enter');
      }
      // A request is in flight while Stop is shown; it is done when Stop hides again.
      const stop = page.locator('#socratiq-reader .reader-stop');
      await stop.waitFor({state: 'visible', timeout: 10_000});
      await stop.waitFor({state: 'hidden', timeout: 240_000});
      // A busy shared model makes the reader count down and retry once; wait for it.
      const countdown = page.locator('#socratiq-reader .reader-error-text', {hasText: 'Trying again automatically'});
      if (await countdown.isVisible()) {
        await stop.waitFor({state: 'visible', timeout: 130_000});
        await stop.waitFor({state: 'hidden', timeout: 240_000});
      }
      // The last request this step sent (an automatic retry replaces a 429).
      const receipt = pending.filter(entry => entry.step === step.name).at(-1);
      const failed = await page.locator('#socratiq-reader .reader-error-text').isVisible();
      await page.waitForTimeout(300);
      const rendered = failed ? '' : (await page.locator('#socratiq-reader .reader-answer').last().textContent()).trim();
      const raw = streamedMarkdown(receipt?.rawBody);
      const {visible: answer, notes} = splitTutorReply(raw);
      if (step.name === 'check') { checkKey = normalizeCheckKey(notes); checkQuestion = answer; }
      const typed = step.type ? step.type(passage) : '';
      const system = receipt?.request?.messages?.[0]?.content || '';
      const record = {
        passage: passage.id, step: step.name, expectedMode: step.mode, level: passage.level,
        modeInRequest: system.includes(`Mode: `) ? system.match(/Mode: [^.]+\./)?.[0] : null,
        status: receipt?.status ?? null, statusText: await status.innerText(), answer,
        error: failed ? await page.locator('#socratiq-reader .reader-error-text').innerText() : null,
        renderedCharacters: rendered.length,
        checks: receipt?.status === 200 && answer
          ? [...checksFor(step, answer, {macroNames, notes, key: checkKey, question: checkQuestion, attempt: typed}),
            {name: 'rendered-in-reader', pass: rendered.length > 0, detail: `${rendered.length} characters`},
            {name: 'notes-hidden-from-reader', pass: !rendered.includes('socratiq-notes') && !/"keyTerms"|"verdict"/.test(rendered)}]
          : [],
        receipt: `request-${String(receipt?.index ?? 0).padStart(2, '0')}.json`,
      };
      summary.push(record);
      if (receipt) await writeFile(resolve(output, record.receipt), JSON.stringify({...receipt, step: step.name, passage: passage.id, markdown: raw, visible: answer, notes, rendered}, null, 2));
      console.log(`${passage.id} ${step.name}: HTTP ${record.status}; ${record.checks.filter(check => check.pass === false).map(check => check.name).join(', ') || 'no failed checks'}`);
    }
    await page.screenshot({path: resolve(output, `${passage.id}-final.png`)});
    await context.close();
  }
} finally {
  await browser.close();
}
const scored = summary.flatMap(record => record.checks.filter(check => check.pass !== null));
await writeFile(resolve(output, 'summary.json'), JSON.stringify({
  kind: 'deterministic policy checks on live answers, not a learning or accuracy evaluation',
  totals: {requests: sent, answers: summary.filter(record => record.status === 200).length,
    checks: scored.length, passed: scored.filter(check => check.pass).length},
  records: summary,
}, null, 2));
await writeFile(resolve(output, 'manifest.json'), JSON.stringify({
  command: process.argv, timestamp: new Date().toISOString(), sha, dirty, bundleSha256,
  maxRequests: MAX_REQUESTS, gapMs: GAP_MS, passages: PASSAGES.map(({id, url, level}) => ({id, url, level})),
  summarySha256: createHash('sha256').update(await readFile(resolve(output, 'summary.json'))).digest('hex'),
}, null, 2));
console.log(`Saved ${sent} receipts and summary in ${output}`);
