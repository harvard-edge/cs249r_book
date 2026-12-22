// Every authored self-check must work in the reader. This takes the questions
// from the chapters, renders them through the book's own HTML filters and
// answers them in a browser. Run with `npm run test:quizzes`; needs Quarto.
// Set SOCRATIQ_READER to another reader.js, such as the live one, to check that
// it can grade the current book.
import assert from 'node:assert/strict';
import {spawnSync} from 'node:child_process';
import {existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, symlinkSync, writeFileSync} from 'node:fs';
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

// Pandoc reads the chapters, so any form it accepts as a question counts. This
// filter runs first. It records what each question should do, then drops the
// other content, whose figures and computed values are not available here.
const extract = `
local text = pandoc.utils.stringify
local sections, current = pandoc.List(), nil
local function choices(quiz)
  local list
  for _, block in ipairs(quiz.content) do if block.t == "OrderedList" then list = block end end
  return pandoc.List(list and list.content or {}):map(function(choice) return text(choice) end)
end
function Pandoc(doc)
  -- The name stands in for a computed value and keeps choices distinct.
  doc = doc:walk({Code = function(code)
    local name = code.text:match("^{python} (.+)")
    if name then return pandoc.Str((name:gsub("[^%w]", ""))) end
  end})
  local kept = pandoc.Blocks{}
  for _, block in ipairs(doc.blocks) do
    if block.t == "Header" and block.level <= 2 then
      current = {id = block.identifier, level = block.level, questions = pandoc.List()}
      sections:insert(current)
      kept:extend({block, pandoc.Para("Section text.")})
    else
      local found = false
      pandoc.Blocks({block}):walk({Div = function(div)
        if not div.classes:includes("quiz") then return end
        found = true
        assert(current, "a question comes before the first section")
        current.questions:insert({type = div.attributes.type, answer = div.attributes.answer, choices = choices(div)})
      end})
      if found then kept:insert(block) end
    end
  end
  local out = assert(io.open(quarto.doc.input_file .. ".json", "w"))
  out:write(quarto.json.encode(sections))
  out:close()
  return pandoc.Pandoc(kept, doc.meta)
end
`;

const chapters = [...volumes.keys()].flatMap(volume => catalog(volume).map(({path}) => {
  const file = path.slice(1).replace(/\.html$/, '.qmd');
  const source = readFileSync(join(books, file), 'utf8');
  return {volume, path, file, source, mentions: source.match(/\.quiz(?![\w-])/g)?.length ?? 0};
})).filter(({mentions}) => mentions);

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
    filters: ['extract.lua', ...shaping],
    execute: {enabled: false},
    format: {html: {theme: 'default'}},
  }));
  writeFileSync(join(project, 'extract.lua'), extract);
  for (const {file, source} of chapters) {
    mkdirSync(dirname(join(project, file)), {recursive: true});
    // The code cells must not run.
    writeFileSync(join(project, file), '---\nengine: markdown\n---\n' + source.replace(/^---\n[\s\S]*?\n---\n/, ''));
  }
  const {status, stdout, stderr} = spawnSync('quarto', ['render'], {cwd: project, encoding: 'utf8'});
  // Quarto can report a malformed question and still exit with 0.
  const problems = (stdout + stderr).split('\n').filter(line => /\bERROR\b|\[Quiz\]/.test(line));
  assert.deepEqual(problems, [], 'Quarto rejected a question');
  assert.equal(status, 0, stderr);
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
  for (const section of document.querySelectorAll('section.level2[id^="sec-"]')) {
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
      const summary = callout.querySelector('summary');
      if (!summary.checkVisibility({visibilityProperty: true, opacityProperty: true})) { report[section.id].push('callout cannot be opened'); continue; }
      if (!callout.open) summary.click();
      const parts = [item, controls, ...item.querySelectorAll('input[type=radio], details.quiz-reveal > summary')];
      if (!parts.every(part => part.checkVisibility({visibilityProperty: true, opacityProperty: true}) && part.getBoundingClientRect().height)) {
        report[section.id].push('not visible');
        continue;
      }
      if (item.querySelector('details.quiz-reveal').open) { report[section.id].push('answer starts open'); continue; }
      const outcome = [];
      const choices = item.querySelectorAll('input[type=radio]').length;
      for (let i = 0; i < choices; i++) {
        item.querySelectorAll('input[type=radio]')[i].click();
        press(controls, 'Check answer');
        const label = item.querySelectorAll('input[type=radio]')[i].closest('li, label').textContent;
        outcome.push([label, await settled(controls, Boolean)]);
        press(controls, 'Try again');
        await settled(controls, result => !result);
      }
      if (!choices) {
        item.querySelector('details.quiz-reveal > summary').click();
        await settled(controls, Boolean);
        press(controls, 'I recalled it');
        outcome.push(['', await settled(controls, result => result === 'practice')]);
      }
      report[section.id].push(outcome);
    }
  }
  return report;
}

test('the volumes contain self-checks', () => {
  assert.ok(chapters.length, 'No chapter has a question; has the markup changed?');
});

// Smart quotes and math delimiters differ between the source and the page.
const letters = text => text.replace(/[^\p{L}\p{N}]/gu, '');

for (const {volume, path, file, mentions} of chapters) {
  test(`${file}: ${mentions} questions`, async t => {
    const sections = JSON.parse(readFileSync(join(project, file + '.json'), 'utf8'))
      .filter(({questions}) => questions.length);
    assert.equal(sections.flatMap(({questions}) => questions).length, mentions, 'Pandoc read another number of questions');
    // The reader only tracks these sections.
    for (const {id, level} of sections) assert.ok(level === 2 && id.startsWith('sec-'), `Questions in untracked section "${id}"`);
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
      // Load the page's own styles, which can hide a question.
      const asset = join(project, '_site', decodeURIComponent(pathname));
      if (origin === site && existsSync(asset)) return route.fulfill({path: asset});
      return route.abort();
    });
    await page.goto(site + path);
    await page.waitForSelector('.sq-overview');
    const report = await page.evaluate(answerAll);
    for (const {id, questions} of sections) {
      // Only the authored letter may be graded as correct.
      const expected = questions.map(({type, answer, choices}) => type === 'mcq'
        ? choices.map((choice, i) => [letters(choice), 'ABCD'[i] === answer ? 'correct' : 'missed'])
        : [['', 'practice']]);
      const actual = report[id]?.map(found => Array.isArray(found) ? found.map(([text, result]) => [letters(text), result]) : found);
      assert.deepEqual(actual, expected, `${file}#${id}`);
      assert.ok(expected.every(outcomes => outcomes.some(([, result]) => result !== 'missed')), `${file}#${id}: no correct choice`);
    }
    assert.deepEqual(errors, []);
  });
}
