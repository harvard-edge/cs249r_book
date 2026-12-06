// Tutoring modes in the real reader: each action reaches the request as its
// mode, the check-understanding flow moves through ask, respond, reveal, and
// reflect, and mode state follows the passage. Responses are constructed; these
// specs check behavior, not model quality (see tests/reader-mode-eval.mjs).
import {test, expect} from '@playwright/test';

const endpoint = 'https://mlsysbook.ai/api/socratiq/ai/stream**';
const sse = text => `data: ${JSON.stringify({choices: [{delta: {content: text}, finish_reason: null}]})}\n\ndata: ${JSON.stringify({choices: [{delta: {}, finish_reason: 'stop'}]})}\n\ndata: [DONE]\n\n`;
const MARKERS = {
  explain: 'Mode: first explanation.', more: 'Mode: more detail.', simplify: 'Mode: simpler explanation.',
  example: 'Mode: example.', followup: 'Mode: reader question.', check: 'Mode: check understanding, asking.',
  'check-respond': 'Mode: check understanding, responding.', reveal: 'Mode: reveal answer.',
  reflect: 'Mode: end of check.', taxonomy: 'Mode: taxonomy.',
};
function modeOf(system) {
  const found = Object.entries(MARKERS).filter(([, marker]) => system.includes(marker)).map(([mode]) => mode);
  return found.length === 1 ? found[0] : `ambiguous:${found.join(',')}`;
}
function record(request) {
  const messages = request.postDataJSON().messages;
  const user = messages.at(-1).content;
  const data = JSON.parse(user.slice(user.indexOf('{'), user.lastIndexOf('}') + 1));
  return {mode: modeOf(messages[0].content), system: messages[0].content, ...data};
}
async function stub(page, respond = () => ({body: sse('**Answer.**')})) {
  const requests = [];
  await page.route(endpoint, async route => {
    const entry = record(route.request());
    requests.push(entry);
    const {body, status = 200, hold} = await respond(entry, requests.length);
    if (hold) await hold;
    await route.fulfill(status === 200 ? {contentType: 'text/event-stream', body} : {status, contentType: 'application/json', body: '{}'}).catch(() => {});
  });
  return requests;
}
async function select(page, selector) {
  await page.locator(selector).evaluate(node => {
    const range = document.createRange(); range.selectNodeContents(node);
    const selection = window.getSelection(); selection.removeAllRanges(); selection.addRange(range);
    document.dispatchEvent(new Event('selectionchange'));
  });
}
const ready = page => expect(page.locator('#socratiq-reader .reader-status')).toHaveText(/Explanation ready|cut off/);
const composer = page => page.locator('#socratiq-reader .reader-composer textarea');
const learning = (page, name) => page.getByRole('group', {name: 'Learning actions'}).getByRole('button', {name, exact: true});

test('every action reaches the request as its own mode and shows a plain label', async ({page}) => {
  const requests = await stub(page);
  await page.goto('/vol1/chapter/');
  await select(page, '#passage');
  await page.getByRole('button', {name: 'Explain this', exact: true}).click();
  await ready(page);
  for (const [label, mode] of [['Simplify', 'simplify'], ['Show an example', 'example'], ['More detail', 'more'], ['Map to taxonomy', 'taxonomy']]) {
    const before = requests.length;
    await learning(page, label).click();
    await expect.poll(() => requests.length).toBe(before + 1);
    await ready(page);
    expect(requests.at(-1).mode).toBe(mode);
  }
  expect(requests.map(entry => entry.mode)).toEqual(['explain', 'simplify', 'example', 'more', 'taxonomy']);
  expect(requests[0].question).toBe('Explain this passage.');
  const labels = await page.locator('#socratiq-reader .reader-user-text').allTextContents();
  expect(labels).toEqual(['Explain this passage.', 'Explain this more simply.', 'Show me an example.', 'Tell me more.', 'Where does this passage fit in the ML Systems Taxonomy?']);
  for (const label of labels) expect(label).not.toMatch(/Mode:|word/);
  // Taxonomy codes are allowed only in taxonomy mode.
  expect(requests[0].system).toContain('Do not print taxonomy codes');
  expect(requests[4].system).not.toContain('Do not print taxonomy codes');
});

test('a check moves through ask, respond, reveal, and reflect, then returns to questions', async ({page}) => {
  const requests = await stub(page, entry => ({body: sse(entry.mode === 'check' ? 'Why does reuse reduce memory traffic?' : 'Feedback.')}));
  await page.goto('/vol1/chapter/');
  await select(page, '#passage');
  await page.getByRole('toolbar', {name: 'Selection actions'}).getByRole('button', {name: 'Check me', exact: true}).click();
  await ready(page);
  expect(requests[0].mode).toBe('check');
  expect(requests[0].question).toBe('Check my understanding.');

  // During a check the composer asks for an answer and the check controls appear.
  await expect(composer(page)).toHaveAttribute('aria-label', 'Answer the check question');
  await expect(composer(page)).toHaveAttribute('placeholder', 'Type your answer…');
  await expect(learning(page, 'Show the answer')).toBeVisible();
  await expect(learning(page, 'End check')).toBeVisible();
  await expect(learning(page, 'More detail')).toBeHidden();

  await composer(page).fill('Because each loaded value is used many times.');
  await composer(page).press('Enter');
  await ready(page);
  expect(requests[1].mode).toBe('check-respond');
  expect(requests[1].history.map(turn => turn.content)).toEqual(['Check my understanding.', 'Why does reuse reduce memory traffic?']);

  await composer(page).fill('I am not sure about the second part.');
  await composer(page).press('Enter');
  await ready(page);
  expect(requests[2].mode).toBe('check-respond');

  await learning(page, 'Show the answer').click();
  await ready(page);
  expect(requests[3].mode).toBe('reveal');
  // Revealing keeps the check open so the reader can restate the answer.
  await expect(learning(page, 'End check')).toBeVisible();
  await composer(page).fill('Reuse means fewer loads per operation.');
  await composer(page).press('Enter');
  await ready(page);
  expect(requests[4].mode).toBe('check-respond');

  await learning(page, 'End check').click();
  await ready(page);
  expect(requests[5].mode).toBe('reflect');
  await expect(learning(page, 'Show the answer')).toBeHidden();
  await expect(learning(page, 'End check')).toBeHidden();
  await expect(composer(page)).toHaveAttribute('aria-label', 'Ask a follow-up question');

  await composer(page).fill('How does this relate to bandwidth?');
  await composer(page).press('Enter');
  await ready(page);
  expect(requests[6].mode).toBe('followup');
});

test('starting another explanation ends a check, and Start over clears it', async ({page}) => {
  const requests = await stub(page);
  await page.goto('/vol1/chapter/');
  await select(page, '#passage');
  await page.getByRole('toolbar', {name: 'Selection actions'}).getByRole('button', {name: 'Check me', exact: true}).click();
  await ready(page);
  await learning(page, 'Simplify').click();
  await ready(page);
  await expect(learning(page, 'Show the answer')).toBeHidden();
  await composer(page).fill('A follow-up.');
  await composer(page).press('Enter');
  await ready(page);
  expect(requests.map(entry => entry.mode)).toEqual(['check', 'simplify', 'followup']);

  await learning(page, 'Check my understanding').click();
  await ready(page);
  await learning(page, 'Start over').click();
  await expect(learning(page, 'Show the answer')).toBeHidden();
  await expect(composer(page)).toHaveAttribute('aria-label', 'Ask a follow-up question');
});

test('check state belongs to its passage across Recent passages', async ({page}) => {
  const requests = await stub(page);
  await page.goto('/vol1/chapter/');
  await select(page, '#passage');
  await page.getByRole('toolbar', {name: 'Selection actions'}).getByRole('button', {name: 'Check me', exact: true}).click();
  await ready(page);

  await page.getByRole('button', {name: 'Close SocratiQ reader'}).click();
  await select(page, '#math');
  await page.getByRole('button', {name: 'Explain this', exact: true}).click();
  await ready(page);
  await expect(learning(page, 'Show the answer')).toBeHidden();
  await composer(page).fill('Question about the second passage.');
  await composer(page).press('Enter');
  await ready(page);

  const picker = page.getByRole('combobox', {name: 'Recent passages'});
  const firstKey = await picker.locator('option').first().getAttribute('value');
  await picker.selectOption(firstKey);
  await expect(learning(page, 'Show the answer')).toBeVisible();
  await composer(page).fill('My answer to the first check.');
  await composer(page).press('Enter');
  await ready(page);
  expect(requests.map(entry => entry.mode)).toEqual(['check', 'explain', 'followup', 'check-respond']);
  // Labels start with each passage's own words so same-section passages differ.
  const labels = await picker.locator('option').allTextContents();
  expect(new Set(labels).size).toBe(labels.length);
  expect(labels.every(label => label.startsWith('“'))).toBe(true);
});

test('a cut-off answer stays visible, is marked incomplete, and joins the history', async ({page}) => {
  const cut = `data: ${JSON.stringify({choices: [{delta: {content: 'The first part of a long answer.'}, finish_reason: null}]})}\n\ndata: ${JSON.stringify({error: {code: 'upstream_output_too_large'}})}\n\n`;
  const requests = await stub(page, (_, count) => ({body: count === 1 ? cut : sse('The rest.')}));
  await page.goto('/vol1/chapter/');
  await select(page, '#passage');
  await page.getByRole('button', {name: 'Explain this', exact: true}).click();
  await expect(page.locator('#socratiq-reader .reader-status')).toHaveText(/cut off/);
  await expect(page.locator('#socratiq-reader .reader-answer')).toContainText('The first part of a long answer.');
  await expect(page.locator('#socratiq-reader .reader-cutoff')).toHaveText('This answer was cut off before it finished.');
  await expect(page.getByRole('alert')).toBeHidden();
  await learning(page, 'More detail').click();
  await ready(page);
  expect(requests[1].mode).toBe('more');
  expect(requests[1].history.at(-1)).toEqual({role: 'assistant', content: 'The first part of a long answer.'});
});

test('Retry repeats the failed action in its own mode', async ({page}) => {
  const requests = await stub(page, (_, count) => (count === 1 ? {status: 500} : {body: sse('Question?')}));
  await page.goto('/vol1/chapter/');
  await select(page, '#passage');
  await page.getByRole('toolbar', {name: 'Selection actions'}).getByRole('button', {name: 'Check me', exact: true}).click();
  await page.getByRole('button', {name: 'Retry', exact: true}).click();
  await ready(page);
  expect(requests.map(entry => entry.mode)).toEqual(['check', 'check']);
  await expect(learning(page, 'Show the answer')).toBeVisible();
});

test('keyboard focus returns to the composer after an answer', async ({page}) => {
  await stub(page);
  await page.goto('/vol1/chapter/');
  await select(page, '#passage');
  await page.getByRole('button', {name: 'Explain this', exact: true}).click();
  await ready(page);
  await learning(page, 'Simplify').focus();
  await page.keyboard.press('Enter');
  await ready(page);
  await expect(composer(page)).toBeFocused();
});

test('the first-run tour waits until the first answer has finished', async ({page}) => {
  await page.addInitScript(() => localStorage.removeItem('socratiq_reader_tour_v1'));
  let release;
  const hold = new Promise(resolve => { release = resolve; });
  await stub(page, () => ({body: sse('Answer.'), hold}));
  await page.goto('/vol1/chapter/');
  await select(page, '#passage');
  await page.getByRole('button', {name: 'Explain this', exact: true}).click();
  const tour = page.getByRole('dialog', {name: 'SocratiQ guided tour'});
  await expect(page.locator('#socratiq-reader .reader-answer')).toHaveText('Thinking…');
  await page.waitForTimeout(300);
  await expect(tour).toBeHidden();
  release();
  await ready(page);
  await expect(tour).toBeVisible();
});

test('keyboard users can pick a paragraph with arrow keys and Enter', async ({page}) => {
  const requests = await stub(page);
  await page.goto('/vol1/chapter/');
  await page.getByRole('button', {name: 'Ask SocratiQ', exact: true}).click();
  await page.getByRole('button', {name: 'Choose a paragraph', exact: true}).click();
  const banner = page.getByRole('region', {name: 'Choose a book paragraph'});
  await expect(banner).toBeVisible();
  await expect(banner.getByRole('status')).toContainText('Down arrow');
  await page.keyboard.press('ArrowDown');
  await expect(page.locator('#passage')).toHaveAttribute('data-socratiq-candidate', 'true');
  await expect(banner.getByRole('status')).toContainText('Paragraph 1 of');
  await page.keyboard.press('ArrowDown');
  await expect(page.locator('#passage')).not.toHaveAttribute('data-socratiq-candidate', 'true');
  await page.keyboard.press('ArrowUp');
  await expect(page.locator('#passage')).toHaveAttribute('data-socratiq-candidate', 'true');
  await page.keyboard.press('Enter');
  await expect(banner).toBeHidden();
  await expect(page.locator('#socratiq-reader .reader-quote')).toContainText('Memory bandwidth measures');
  await expect(page.locator('[data-socratiq-candidate]')).toHaveCount(0);
  expect(requests).toHaveLength(0);
  await learning(page, 'Explain passage').click();
  await ready(page);
  expect(requests[0].mode).toBe('explain');
});

test('Enter on a book link while picking follows the link instead of picking', async ({page}) => {
  await stub(page);
  await page.goto('/vol1/chapter/');
  await page.locator('main').evaluate(main => main.insertAdjacentHTML('beforeend', '<p>See <a id="qa-link" href="#qa-target">the next part</a>.</p><p id="qa-target">Target.</p>'));
  await page.getByRole('button', {name: 'Ask SocratiQ', exact: true}).click();
  await page.getByRole('button', {name: 'Choose a paragraph', exact: true}).click();
  const banner = page.getByRole('region', {name: 'Choose a book paragraph'});
  await page.keyboard.press('ArrowDown');
  await expect(page.locator('#passage')).toHaveAttribute('data-socratiq-candidate', 'true');
  await page.locator('#qa-link').focus();
  await page.keyboard.press('Enter');
  await expect(page).toHaveURL(/#qa-target$/);
  await expect(banner).toBeVisible();
  await expect(page.locator('#socratiq-reader .reader-quote')).not.toContainText('Memory bandwidth measures');
});

test('book notation macros are expanded before sending and render in answers', async ({page}) => {
  const requests = await stub(page, () => ({body: sse('So $\\CheckpointWriteTime$ grows with $\\CheckpointBytes$.')}));
  await page.goto('/vol1/macros/');
  await select(page, '#macro-math');
  await page.getByRole('button', {name: 'Explain this', exact: true}).click();
  await ready(page);
  expect(requests[0].source.quote).toContain('T_{\\text{write}}');
  expect(requests[0].source.quote).toContain('{S_{\\text{ckpt}}} / {B_{\\text{store}}}');
  expect(requests[0].source.quote).not.toMatch(/\\Checkpoint|\\StorageBandwidth/);
  const answer = page.locator('#socratiq-reader .reader-answer');
  await expect(answer.locator('.katex')).toHaveCount(2);
  await expect(answer.locator('.katex-error, .reader-math-error')).toHaveCount(0);
});
