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
local sections, current, answers = pandoc.List(), nil, 0
local function record(quiz)
  local list, answer
  local prompt = pandoc.Blocks{}
  for _, block in ipairs(quiz.content) do
    if block.t == "Div" and block.classes:includes("answer") then answer = block.content
    else prompt:insert(block) end
    if block.t == "OrderedList" then list = block end
  end
  return {type = quiz.attributes.type, answer = quiz.attributes.answer, prompt = text(prompt),
    explanation = text(answer or {}),
    choices = pandoc.List(list and list.content or {}):map(function(choice) return text(choice) end)}
end
function Pandoc(doc)
  -- The name stands in for a computed value and keeps choices distinct.
  doc = doc:walk({Code = function(code)
    local name = code.text:match("^{python} (.+)")
    if name then return pandoc.Str((name:gsub("[^%w]", string.byte))) end
  end})
  local kept = pandoc.Blocks{}
  for _, block in ipairs(doc.blocks) do
    if block.t == "Header" and block.level <= 2 then
      current = {id = block.identifier, level = block.level, questions = pandoc.List()}
      sections:insert(current)
      kept:extend({block, pandoc.Para("Section text.")})
    elseif block.t == "Header" then
      kept:insert(block)
    else
      local found = false
      pandoc.Blocks({block}):walk({Div = function(div)
        if div.classes:includes("answer") then answers = answers + 1 end
        if not div.classes:includes("quiz") then return end
        found = true
        assert(current, "a question comes before the first section")
        current.questions:insert(record(div))
      end})
      if found then kept:insert(block) end
    end
  end
  -- A mistyped question class would print its answer in the chapter.
  local questions = 0
  for _, section in ipairs(sections) do questions = questions + #section.questions end
  assert(answers == questions, "an .answer block is outside a .quiz block")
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
})).filter(({source}) => /\.(quiz|answer)(?![\w-])/.test(source));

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
  const {error, status, stdout, stderr} = spawnSync('quarto', ['render'],
    {cwd: project, encoding: 'utf8', maxBuffer: 64 * 1024 * 1024});
  assert.ifError(error);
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
  const visible = part => part.checkVisibility({visibilityProperty: true, opacityProperty: true}) &&
    part.getBoundingClientRect().height > 0;
  const press = (controls, name) => {
    const button = [...controls.querySelectorAll('button')].find(b => b.textContent === name && visible(b));
    if (!button) throw new Error(`No visible "${name}" button: ` + controls.parentElement.textContent.slice(0, 80));
    button.click();
  };
  const report = {};
  let opened;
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
      if (callout !== opened && callout.open) { report[section.id].push('callout starts open'); continue; }
      opened = callout;
      const summary = callout.querySelector('summary');
      if (!visible(summary)) { report[section.id].push('callout cannot be opened'); continue; }
      if (!callout.open) summary.click();
      const parts = [item, controls, ...item.querySelectorAll('input[type=radio], details.quiz-reveal > summary')];
      if (!parts.every(visible)) {
        report[section.id].push('not visible');
        continue;
      }
      const reveal = item.querySelector('details.quiz-reveal');
      if (reveal.open) { report[section.id].push('answer starts open'); continue; }
      const shown = item.cloneNode(true);
      shown.querySelectorAll('details.quiz-reveal, .sq-check').forEach(part => part.remove());
      const solution = reveal.cloneNode(true);
      solution.querySelector('summary').remove();
      const question = {prompt: shown.textContent, summary: reveal.querySelector('summary').textContent, explanation: solution.textContent};
      const outcome = [];
      const choices = item.querySelectorAll('input[type=radio]').length;
      for (let i = 0; i < choices; i++) {
        item.querySelectorAll('input[type=radio]')[i].click();
        press(controls, 'Check answer');
        const choice = item.querySelectorAll('input[type=radio]')[i].closest('li');
        // The answer names a letter, so the choices must show letters from A.
        const list = choice.parentElement;
        if (list.type.toLowerCase() !== 'a' || list.start !== 1 || list.reversed || list.querySelector('li[value]')) throw new Error('Choices without letters: ' + choice.textContent);
        outcome.push([choice.textContent, await settled(controls, Boolean)]);
        press(controls, 'Try again');
        await settled(controls, result => !result);
      }
      if (!choices) {
        item.querySelector('details.quiz-reveal > summary').click();
        await settled(controls, Boolean);
        press(controls, 'I recalled it');
        outcome.push(['', await settled(controls, result => result === 'practice')]);
      }
      if (!reveal.open) reveal.querySelector('summary').click();
      if (!visible(reveal.querySelector('.quiz-reveal-body'))) { report[section.id].push('answer cannot be read'); continue; }
      report[section.id].push({...question, outcome});
    }
  }
  return report;
}

test('the volumes contain self-checks', () => {
  assert.ok(chapters.length, 'No chapter has a question; has the markup changed?');
});

// Spacing and math delimiters differ between the source and the page.
const letters = text => text.replace(/\\[()[\]]|\s/g, '');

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
    assert.deepEqual(Object.keys(report), sections.map(({id}) => id), 'The page has questions in other sections');
    for (const {id, questions} of sections) {
      // Only the authored letter may be graded as correct.
      const expected = questions.map(({type, answer, choices}) => type === 'mcq'
        ? choices.map((choice, i) => [letters(choice), 'ABCD'[i] === answer ? 'correct' : 'missed'])
        : [['', 'practice']]);
      const actual = report[id]?.map(found => found.outcome?.map(([text, result]) => [letters(text), result]) ?? found);
      assert.deepEqual(actual, expected, `${file}#${id}`);
      questions.forEach(({type, answer, prompt, explanation}, i) => {
        const found = report[id][i];
        const opening = type === 'mcq' ? `The correct answer is ${answer}.` : '';
        assert.equal(found.summary.trim(), 'Answer', `${file}#${id}: question ${i + 1}`);
        assert.equal(letters(found.prompt), letters(prompt), `${file}#${id}: question ${i + 1}`);
        assert.equal(letters(found.explanation), letters(opening + explanation), `${file}#${id}: answer ${i + 1}`);
      });
      assert.ok(expected.every(outcomes => outcomes.some(([, result]) => result !== 'missed')), `${file}#${id}: no correct choice`);
    }
    assert.deepEqual(errors, []);
  });
}
