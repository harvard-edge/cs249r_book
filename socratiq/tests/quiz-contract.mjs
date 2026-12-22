// Every authored self-check must work in the reader. This takes the questions
// from the chapters, renders them through the book's own HTML filters and
// answers them in a browser. Run with `npm run test:quizzes`; needs Quarto.
// Set SOCRATIQ_READER to another reader.js, such as the live one, to check that
// it can grade the current book.
import assert from 'node:assert/strict';
import {execFileSync} from 'node:child_process';
import {mkdirSync, mkdtempSync, readFileSync, rmSync, symlinkSync, writeFileSync} from 'node:fs';
import {tmpdir} from 'node:os';
import {dirname, join} from 'node:path';
import {after, before, test} from 'node:test';
import {fileURLToPath} from 'node:url';
import {chromium} from '@playwright/test';
import {parse, stringify} from 'yaml';
import {catalog, volumes} from '../src_reader/progress/catalog.mjs';

const books = fileURLToPath(new URL('../../books/', import.meta.url));
const site = 'https://quiz-contract.test';
const reader = readFileSync(process.env.SOCRATIQ_READER || join(books, 'shared/assets/scripts/socratiq/reader.js'), 'utf8');

/** Keep each `##` heading with its questions, and a stub for its prose. */
function selfChecks(source, file) {
  const sections = [];
  let section, question, code, fence = 0;
  for (const line of source.split('\n')) {
    if (!fence && /^```/.test(line)) code = !code;
    if (code) continue;
    if (!fence && /^# /.test(line)) section = null;
    if (!fence && /^## /.test(line)) {
      sections.push(section = {id: /\{#([\w-]+)/.exec(line)?.[1], lines: [line, '', 'Section text.', ''], questions: []});
    }
    const quiz = !fence && /^::: \{\.quiz type="(\w+)"(?: answer="([A-Z])")?\}$/.exec(line);
    if (quiz) {
      // The reader only tracks these sections.
      assert.match(section?.id ?? '', /^sec-/, `${file}: a question is outside a "sec-" section: ${line}`);
      section.questions.push(question = {type: quiz[1], answer: quiz[2], choices: 0});
    }
    // Fail on a form this parser does not know instead of skipping it.
    else assert.ok(!/^\s*:{3,}.*\bquiz\b/.test(line), `${file}: write a question as ::: {.quiz type="..."}, not ${line}`);
    if (quiz || fence) section.lines.push(line);
    if (fence === 1 && question.type === 'mcq' && /^[a-z]\. /.test(line)) question.choices++;
    if (quiz || (fence && /^:::+ *\{/.test(line))) fence++;
    else if (fence && /^:::+ *$/.test(line)) {
      fence--;
      section.lines.push('');
    }
  }
  assert.equal(fence, 0, `${file}: a question is not closed`);
  return sections;
}

// Chapter cells compute these values. The reader needs text, not the number,
// and the name keeps choices that differ only in their value distinct.
const fillValues = text => text.replace(/`\{python\} ([\w.]+)`/g, (_, name) => name.replace(/\W|_/g, ' '));

const chapters = [...volumes.keys()].flatMap(volume => catalog(volume).map(({path}) => {
  const file = path.slice(1).replace(/\.html$/, '.qmd');
  return {volume, path, file, sections: selfChecks(readFileSync(join(books, file), 'utf8'), file)};
})).filter(({sections}) => sections.some(({questions}) => questions.length));

let project, browser;
before(async () => {
  project = mkdtempSync(join(tmpdir(), 'socratiq-quizzes-'));
  for (const name of ['_extensions', 'config', 'shared']) symlinkSync(join(books, name), join(project, name));
  // Only these filters shape a question. The rest need figures and slides.
  const {filters} = parse(readFileSync(join(books, 'config/shared/html/filters.yml'), 'utf8'));
  const shaping = filters.filter(name => /quiz|custom-numbered-blocks/.test(name));
  assert.equal(shaping.length, 2, 'Which filters now build self-checks?');
  writeFileSync(join(project, '_quarto.yml'), stringify({
    project: {type: 'default', 'output-dir': '_site', render: chapters.map(({file}) => file)},
    'metadata-files': ['config/shared/base/custom-numbered-blocks.yml'],
    filters: shaping,
    execute: {enabled: false},
    format: {html: {theme: 'default'}},
  }));
  for (const {file, sections} of chapters) {
    mkdirSync(dirname(join(project, file)), {recursive: true});
    // A chapter always has a section after its last question.
    const text = ['# Chapter', '', ...sections.flatMap(s => s.lines), '## Summary', '', 'The end.', ''].join('\n');
    writeFileSync(join(project, file), fillValues(text));
  }
  // On failure the error includes Quarto's messages.
  execFileSync('quarto', ['render'], {cwd: project, encoding: 'utf8', stdio: 'pipe'});
  browser = await chromium.launch();
});
after(async () => {
  await browser?.close();
  if (project) rmSync(project, {recursive: true, force: true});
});

/** In the page: answer every question and report what the reader recorded. */
async function answerAll() {
  const settled = async (controls, done) => {
    for (let i = 0; i < 2000; i++) {
      if (done(controls.dataset.result)) return controls.dataset.result;
      await new Promise(r => setTimeout(r, 5));
    }
    throw new Error('No response to an answer: ' + controls.parentElement.textContent.slice(0, 80));
  };
  const press = (controls, name) =>
    [...controls.querySelectorAll('button')].find(b => b.textContent === name && !b.hidden).click();
  const report = {};
  for (const section of document.querySelectorAll('section[id^="sec-"]')) {
    const items = [...section.querySelectorAll('.quiz-item')];
    if (!items.length) continue;
    report[section.id] = [];
    for (const item of items) {
      const controls = item.querySelector('.sq-check');
      if (!controls) { report[section.id].push('no controls'); continue; }
      // Questions start in a closed callout that counts the attempts.
      const callout = item.closest('details.callout-quiz-question');
      if (!callout?.querySelector('summary .sq-check-progress')) { report[section.id].push('no callout'); continue; }
      if (item === items[0] && callout.open) { report[section.id].push('callout starts open'); continue; }
      if (!callout.open) callout.querySelector('summary').click();
      const parts = [item, controls, ...item.querySelectorAll('input[type=radio], details.quiz-reveal > summary')];
      if (!parts.every(part => part.checkVisibility() && part.getBoundingClientRect().height)) {
        report[section.id].push('not visible');
        continue;
      }
      const outcome = [];
      const choices = item.querySelectorAll('input[type=radio]').length;
      for (let i = 0; i < choices; i++) {
        item.querySelectorAll('input[type=radio]')[i].click();
        press(controls, 'Check answer');
        outcome.push(await settled(controls, Boolean));
        press(controls, 'Try again');
        await settled(controls, result => !result);
      }
      if (!choices) {
        item.querySelector('details.quiz-reveal > summary').click();
        await settled(controls, Boolean);
        press(controls, 'I recalled it');
        outcome.push(await settled(controls, result => result === 'practice'));
      }
      report[section.id].push(outcome);
    }
  }
  return report;
}

test('the volumes contain self-checks', () => {
  assert.ok(chapters.length, 'No chapter has a question; has the markup changed?');
});

for (const {volume, path, file, sections} of chapters) {
  test(`${file}: ${sections.flatMap(s => s.questions).length} questions`, async t => {
    const html = readFileSync(join(project, '_site', file.replace(/\.qmd$/, '.html')), 'utf8')
      .replace('</head>', `<script src="/reader.js" data-volume="${volume}" defer></script></head>`);
    const page = await browser.newPage();
    t.after(() => page.close());
    page.setDefaultTimeout(10_000);
    const errors = [];
    // Quarto's own scripts are not served here and may fail.
    page.on('pageerror', error => { if (error.stack?.includes('/reader.js')) errors.push(error.stack); });
    await page.route('**/*', route => {
      const {origin, pathname} = new URL(route.request().url());
      if (origin === site && pathname === path) return route.fulfill({contentType: 'text/html', body: html});
      if (origin === site && pathname === '/reader.js') return route.fulfill({contentType: 'text/javascript', body: reader});
      return route.abort();
    });
    await page.goto(site + path);
    await page.waitForSelector('.sq-overview');
    const report = await page.evaluate(answerAll);
    for (const {id, questions} of sections.filter(section => section.questions.length)) {
      // Only the authored letter may be graded as correct.
      const expected = questions.map(({type, answer, choices}) => type === 'mcq'
        ? Array.from({length: choices}, (_, choice) => 'ABCD'[choice] === answer ? 'correct' : 'missed')
        : ['practice']);
      assert.deepEqual(report[id], expected, `${file}#${id}`);
      assert.ok(questions.every(({type}, index) => type !== 'mcq' || expected[index].includes('correct')),
        `${file}#${id}: an answer letter has no choice`);
    }
    assert.deepEqual(errors, []);
  });
}
