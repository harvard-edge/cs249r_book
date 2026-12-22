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

/** Keep each `##` section that has questions, with a stub for its prose. */
function selfChecks(source) {
  const sections = [];
  let section, fence = 0;
  for (const line of source.split('\n')) {
    const heading = !fence && /^## .*\{#(sec-[\w-]+)/.exec(line);
    if (heading) sections.push(section = {id: heading[1], lines: [line, '', 'Section text.', ''], questions: []});
    const quiz = !fence && /^::: \{\.quiz (.*)\}$/.exec(line);
    if (quiz) {
      assert.ok(section, `A question has no section: ${line}`);
      section.questions.push(/answer="(\w)"/.exec(quiz[1])?.[1] ?? null);
    }
    if (quiz || fence) section.lines.push(line);
    if (quiz || (fence && /^:::+ *\{/.test(line))) fence++;
    else if (fence && /^:::+ *$/.test(line)) {
      fence--;
      section.lines.push('');
    }
  }
  return sections.filter(({questions}) => questions.length);
}

// Chapter cells compute these values. The reader needs text, not the number,
// and the name keeps choices that differ only in their value distinct.
const fillValues = text => text.replace(/`\{python\} ([\w.]+)`/g, (_, name) => name.replace(/\W|_/g, ' '));

const chapters = [...volumes.keys()].flatMap(volume => catalog(volume).map(({path}) => {
  const file = path.slice(1).replace(/\.html$/, '.qmd');
  return {volume, path, file, sections: selfChecks(readFileSync(join(books, file), 'utf8'))};
})).filter(({sections}) => sections.length);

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
  execFileSync('quarto', ['render'], {cwd: project, stdio: 'pipe'});
  browser = await chromium.launch();
});
after(async () => {
  await browser?.close();
  if (project) rmSync(project, {recursive: true, force: true});
});

/** In the page: answer every question and report what the reader recorded. */
async function answerAll() {
  const settled = async (controls, done) => {
    for (let i = 0; i < 200 && !done(controls.dataset.result); i++) await new Promise(r => setTimeout(r, 5));
    return controls.dataset.result;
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
  test(`${file}: ${sections.flatMap(s => s.questions).length} questions`, async () => {
    const html = readFileSync(join(project, '_site', file.replace(/\.qmd$/, '.html')), 'utf8')
      .replace('</head>', `<script src="/reader.js" data-volume="${volume}" defer></script></head>`);
    const page = await browser.newPage();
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
    await page.close();
    for (const {id, questions} of sections) {
      const expected = questions.map((answer, index) => answer
        // Only the authored letter may be graded as correct.
        ? report[id]?.[index]?.map?.((_, choice) => 'ABCD'[choice] === answer ? 'correct' : 'missed')
        : ['practice']);
      assert.deepEqual(report[id], expected, `${file}#${id}`);
      questions.forEach((answer, index) => {
        if (answer) assert.ok(report[id][index].includes('correct'), `${file}#${id} question ${index + 1}`);
      });
    }
    assert.deepEqual(errors, []);
  });
}
