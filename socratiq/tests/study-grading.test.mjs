import test from 'node:test';
import assert from 'node:assert/strict';
import {createServer} from 'vite';
import {fileURLToPath} from 'node:url';
import {testBrowser} from './legacy-test-browser.mjs';

test('Study rejects ungradable attempts and uses the submitted selection and matching passage', {timeout: 60000}, async t => {
  const server = await createServer({
    configFile: fileURLToPath(new URL('../vite.config.dev.mjs', import.meta.url)),
    server: {host: '127.0.0.1', port: 0, open: false}, logLevel: 'error'
  });
  t.after(() => server.close());
  await server.listen();
  const browser = await testBrowser.launch();
  t.after(() => browser.close());
  const page = await browser.newPage();
  await page.route('**/test.html', route => route.fulfill({contentType: 'text/html', body: '<!doctype html><body></body>'}));
  await page.route('**/js/index.js', route => route.fulfill({contentType: 'text/javascript', body: 'export async function saveChatHistory() {}'}));
  await page.goto('http://127.0.0.1:' + server.httpServer.address().port + '/vol1/test.html');
  const result = await page.evaluate(async () => {
    const {getDBInstance} = await import('/js/libs/utils/indexDb.js');
    const db = await getDBInstance();
    const {ini_quiz} = await import('/js/components/quiz/load_quiz.js');
    const {getQuizHistory, enhanceQuizSubmit} = await import('/js/components/quiz/quiz-storage.js');
    const title = 'Cumulative Quiz';
    const host = document.createElement('div');
    document.body.append(host);
    const root = host.attachShadow({mode: 'open'});
    const item = {
      question: 'Which comes first?',
      answers: [{text: 'A', correct: true}, {text: 'B', correct: false}],
      sourceReference: 'A precedes B.'
    };
    async function render(questions, sources = []) {
      root.innerHTML = '<div class="ai-message-chat"><div id="quiz"><form id="quiz-form"></form><button id="submit-quiz-btn">Submit</button><p id="result"></p></div></div>';
      await ini_quiz(root, questions, title, '', '', sources);
    }
    const invalid = [
      [], [{}, item], [{...item, answers: []}],
      [{...item, answers: [{text: 'one answer', correct: true}, {text: ' one  answer ', correct: false}]}],
      ...[['true', 'false'], [true, true], [false, false]].map(keys => [
        {...item, answers: item.answers.map((a, i) => ({...a, correct: keys[i]}))}
      ])
    ];
    for (const questions of invalid) {
      await render(questions);
      if (root.querySelector('button, input') || !root.querySelector('[role=status]')) throw Error('Invalid quiz enabled');
    }
    const source = {label: 'Alphabet', content: 'A precedes B.', pageUrl: location.origin + '/vol1/alphabet.html'};
    await render([item], [source, source]);
    const ambiguous = root.querySelector('.reference-number').dataset.sourceUrl;
    await render([item], [{...source, label: 'Numbers', content: 'One precedes two.'}, source]);
    const matched = root.querySelector('.reference-number').dataset.sourceLabel;
    const form = root.querySelector('form');
    const submit = enhanceQuizSubmit(() => { throw Error('Unexpected success'); }, form, title);
    const unanswered = await submit(new Event('submit'));
    const inputs = form.querySelectorAll('input');
    inputs[1].click();
    const saved = form.dataset.quiz;
    form.dataset.quiz = JSON.stringify([{}, item]);
    const damaged = await submit(new Event('submit'));
    form.dataset.quiz = saved;
    for (const selector of ['h4', 'label', '.explanation']) {
      const node = form.querySelector(selector).firstChild || form.querySelector(selector);
      const original = node.textContent;
      node.textContent = 'Changed';
      await submit(new Event('submit'));
      node.textContent = original;
    }
    const before = await db.getAll('quizStats');
    const streak = localStorage.getItem('quizStreak');
    const event = new Promise(resolve => window.addEventListener('quizSubmitted', resolve, {once: true}));
    root.querySelector('button.socratiq-quiz-submit').click();
    // Attempt to change the answer between submit and transaction completion.
    inputs[0].click();
    await event;
    const history = await getQuizHistory(title, location.href);
    return {
      ambiguous, matched, unanswered, damaged, before, streak,
      displayed: root.querySelector('#result').textContent,
      selected: inputs[1].checked && inputs[1].disabled,
      score: history[0].score, answer: history[0].answers[0].selectedAnswerText,
      completions: await db.getAll('pageCompletions')
    };
  });
  assert.deepEqual(result, {
    ambiguous: '', matched: 'Alphabet', unanswered: false, damaged: false, before: [], streak: null,
    displayed: 'You got 0 out of 1 questions correct.', selected: true,
    score: {correct: 0, total: 1}, answer: 'B', completions: []
  });
});
