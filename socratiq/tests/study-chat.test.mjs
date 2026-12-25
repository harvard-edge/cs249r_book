// Authored chapter and constructed SSE responses verify UI wiring, not model quality.
import test from 'node:test';
import assert from 'node:assert/strict';
import {createServer} from 'node:http';
import {readFile, mkdir} from 'node:fs/promises';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import {chromium, expect} from '@playwright/test';
const assets = new URL('../../books/shared/assets/scripts/socratiq/', import.meta.url);
const passage = 'Memory bandwidth measures how much data can move per unit time.';
const cardQuestion = 'What does memory bandwidth measure?';
async function fixture(run) {
  const server = createServer(async (request, response) => {
    const pathname = new URL(request.url, 'http://localhost').pathname;
    if (pathname.startsWith('/assets/')) {
      response.setHeader('Content-Type', 'text/javascript; charset=utf-8');
      response.end(await readFile(new URL(pathname.endsWith('/study.js') ? 'study.js' : 'reader.js', assets)));
    } else {
      response.setHeader('Content-Type', 'text/html; charset=utf-8');
      response.end(`<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Constructed message chapter</title><script src="/assets/reader.js" data-volume="vol2" defer></script></head><body><main id="quarto-document-content"><h1>Memory and latency</h1><section id="memory"><h2>Memory bandwidth</h2><p>${passage}</p><p>Latency measures how long an individual request takes.</p></section></main></body></html>`);
    }
  });
  await new Promise(resolve => server.listen(0, '127.0.0.1', resolve));
  const origin = `http://127.0.0.1:${server.address().port}`;
  let browser;
  let page;
  const errors = [], requests = [];
  try {
    browser = await chromium.launch();
    page = await browser.newPage();
    page.setDefaultTimeout(10000);
    page.on('pageerror', error => errors.push(error.message));
    page.on('console', message => {
      if (message.type() === 'error' && message.text().startsWith('Failed to create flashcards:')) errors.push(message.text());
    });
    await page.route('**/*', async route => {
      const url = new URL(route.request().url());
      if (url.origin === origin) return route.continue();
      if (url.origin + url.pathname !== 'https://mlsysbook.ai/api/socratiq/ai/stream') return route.abort();
      const body = route.request().postData() || '';
      requests.push(body);
      const paragraphId = body.match(/\(id=([^:]+):url=/)?.[1];
      const content = body.includes('flashcards') ? JSON.stringify([{question: cardQuestion, answer: passage}]) : `${passage} <details class="fake">x</details>\n\n{{ref:${paragraphId}:Source passage:${origin}/vol2/chapter/}}`;
      return route.fulfill({status: 200, contentType: 'text/event-stream', body: `data: ${JSON.stringify({choices: [{delta: {content}, finish_reason: null}]})}\n\ndata: ${JSON.stringify({choices: [{delta: {}, finish_reason: 'stop'}]})}\n\ndata: [DONE]\n\n`});
    });
    const study = page.locator('#widget-chat-container');
    let firstOpen = true;
    async function open() {
      await page.getByRole('button', {name: 'Ask SocratiQ', exact: true}).click();
      if (firstOpen) {
        // Message-tool assertions start after the learner dismisses onboarding;
        // independent tour tests cover the full first-use walkthrough.
        const tour = page.getByRole('dialog', {name: 'SocratiQ guided tour'});
        await expect(tour).toBeVisible();
        await tour.getByRole('button', {name: 'Skip tour', exact: true}).click();
        await expect(tour).toBeHidden();
        firstOpen = false;
      }
      await page.getByRole('button', {name: 'Study tools', exact: true}).click();
      await expect(study.getByRole('button', {name: 'Close study tools', exact: true})).toBeVisible({timeout: 60000});
    }
    await page.goto(`${origin}/vol2/chapter/`); await open();
    await run({page, study, origin, requests, open});
    assert.deepEqual(errors, []);
  } catch (error) {
    if (page) {
      const output = process.env.SOCRATIQ_MESSAGE_TEST_OUTPUT || join(tmpdir(), 'socratiq-message-tools');
      await mkdir(output, {recursive: true});
      await page.screenshot({path: join(output, `failure-${Date.now()}.png`)}).catch(() => {});
    }
    throw error;
  } finally {
    await browser?.close();
    await new Promise(resolve => server.close(resolve));
  }
}
async function ask(study, question = 'Explain memory bandwidth.') {
  await study.locator('#user-input').fill(question);
  await study.locator('#enter-btn').click();
  const message = study.locator('#message-container .ai-message-chat').last();
  await expect(message).toContainText(passage);
  await expect(message.locator('.st-send-btn')).toBeVisible();
  return message;
}
const savedRows = page => page.evaluate(() => new Promise(resolve => {
  const request = indexedDB.open('socratiqDB');
  request.onerror = () => resolve([]);
  request.onsuccess = () => {
    const db = request.result;
    if (!db.objectStoreNames.contains('tinyMLDB_chats')) { db.close(); resolve([]); return; }
    const rows = db.transaction('tinyMLDB_chats', 'readonly').objectStore('tinyMLDB_chats').getAll();
    rows.onsuccess = () => { db.close(); resolve(rows.result); };
    rows.onerror = () => { db.close(); resolve([]); };
  };
}));
const savedChats = async (page, text) => JSON.stringify(await savedRows(page)).includes(text);
// Which of the given questions each saved chat holds with their answers, oldest chat first.
const savedQuestions = async (page, questions) => page.evaluate(({rows, questions, passage}) => rows.map(html => {
  const asked = [...new DOMParser().parseFromString(html, 'text/html').querySelectorAll('.user-input-resubmit')];
  const answered = asked.filter(question => question.parentElement.querySelector('.streamdown-wrapper')?.textContent.includes(passage));
  return questions.filter(text => answered.some(question => question.textContent.includes(text)));
}), {rows: (await savedRows(page)).map(row => row.html_content), questions, passage});
// Playwright cannot stream a response, so hand the page one it feeds in two parts:
// the passage now, and the rest when the test calls window.finishAnswer().
const holdNextAnswer = page => page.evaluate(passage => {
  const real = window.realFetch ??= window.fetch, encoder = new TextEncoder();
  const event = delta => encoder.encode(`data: ${JSON.stringify({choices: [delta]})}\n\n`);
  let used = false;
  window.fetch = (input, init) => {
    if (used || !String(input?.url || input).includes('/ai/stream')) return real(input, init);
    used = true;
    return Promise.resolve(new Response(new ReadableStream({start(stream) {
      stream.enqueue(event({delta: {content: `${passage} `}, finish_reason: null}));
      window.finishAnswer = () => {
        stream.enqueue(event({delta: {content: 'Second part.'}, finish_reason: null}));
        stream.enqueue(event({delta: {}, finish_reason: 'stop'}));
        stream.enqueue(encoder.encode('data: [DONE]\n\n'));
        stream.close();
      };
    }}), {headers: {'Content-Type': 'text/event-stream'}}));
  };
}, passage);
test('built message saves a generated card in the visibly selected named deck without legacy chapter storage', {timeout: 90000}, async () => {
  await fixture(async ({page, study, requests, open}) => {
    await study.locator('#flashcards-button').click();
    await study.locator('#newDeckBtn').click();
    await study.locator('#deckNameInput').fill('Constructed message deck');
    await study.locator('#createDeck').click();
    await study.getByText('Constructed message deck', {exact: true}).click();
    await study.locator('#closeModal_sr').click();
    assert.equal(await page.evaluate(() => localStorage.getItem('current_chapter')), null);
    const message = await ask(study);
    await message.locator('.st-send-btn').click();
    await expect.poll(() => requests.some(body => body.includes('flashcards')), {timeout: 15000}).toBe(true);
    await study.locator('#flashcards-button').click();
    await expect(study.getByText(cardQuestion, {exact: true}).filter({visible: true}).first()).toBeVisible({timeout: 15000});
    await study.locator('#closeModal_sr').click();
    await page.reload(); await open();
    await study.locator('#flashcards-button').click();
    await study.getByText('Constructed message deck', {exact: true}).click();
    await expect(study.getByText(cardQuestion, {exact: true}).filter({visible: true}).first()).toBeVisible({timeout: 15000});
  });
});
test('built source pill highlights its passage and preserves the source URL after reload', {timeout: 90000}, async () => {
  await fixture(async ({page, study, origin, open}) => {
    const message = await ask(study);
    const reference = message.getByText('Source passage', {exact: true});
    await expect(reference).toBeVisible();
    assert.equal(await reference.getAttribute('data-source-url'), `${origin}/vol2/chapter/`);
    await reference.click();
    await expect(page.locator('main .custom-reference-highlight')).toHaveText(passage);
    await expect.poll(() => savedChats(page, 'Source passage'), {timeout: 15000}).toBe(true);
    await page.reload(); await open();
    const restored = study.getByText('Source passage', {exact: true});
    await expect(restored).toBeVisible({timeout: 60000});
    assert.equal(await restored.getAttribute('data-source-url'), `${origin}/vol2/chapter/`);
    await restored.click();
    await expect(page.locator('main .custom-reference-highlight')).toHaveText(passage);
  });
});
test('built chat shows the question in an editable box, keeps answer markup as text, and resubmits after reload', {timeout: 90000}, async () => {
  await fixture(async ({page, study, requests, open}) => {
    const question = 'Explain memory bandwidth. <b>%%% bold</b>';
    const message = await ask(study, question);
    const box = message.locator('details.user-input-resubmit');
    await expect(box).toHaveCount(1);
    await box.locator('summary').click();
    await expect(box.locator('.editable-text')).toHaveText(question);
    assert.equal(await box.locator('.editable-text').evaluate(node => node.contentEditable), 'plaintext-only');
    await expect(message).not.toContainText('class="user-input-resubmit"');
    // Copy uses this answer's Markdown, without the box.
    assert.match(await message.getAttribute('data-markdown'), /^Memory bandwidth measures/);
    // The box is ours. The same markup inside an answer stays text.
    await expect(message).toContainText('<details class="fake">');
    await expect(message.locator('details')).toHaveCount(1);
    await expect.poll(() => savedChats(page, 'user-input-resubmit'), {timeout: 15000}).toBe(true);
    await page.reload(); await open();
    const restored = study.locator('details.user-input-resubmit').last();
    await restored.evaluate(box => { box.open = true; });
    const editable = restored.locator('.editable-text');
    await expect(editable).toHaveText(question);
    await editable.fill('What limits latency instead?');
    const sent = requests.length;
    await editable.press('Enter');
    await expect.poll(() => requests.slice(sent).some(body => body.includes('What limits latency instead?')), {timeout: 15000}).toBe(true);
  });
});
test('built chat keeps an edit in progress while the answer streams, and sends it once', {timeout: 90000}, async () => {
  await fixture(async ({page, study, requests}) => {
    await holdNextAnswer(page);
    await study.locator('#user-input').fill('Explain memory bandwidth.');
    await study.locator('#enter-btn').click();
    const message = study.locator('#message-container .ai-message-chat').last();
    await expect(message).toContainText(passage);
    await message.locator('.user-input-resubmit summary').click();
    const editable = message.locator('.editable-text');
    await editable.fill('What limits latency');
    // Sending it now would put two answers in one message, so it waits.
    const before = requests.length;
    await editable.press('Enter');
    await expect(study.getByText('Wait for this answer to finish, then try again.').first()).toBeVisible();
    assert.equal(requests.slice(before).filter(body => body.includes('What limits latency')).length, 0);
    const level = message.locator('.current-difficulty-level');
    const shown = await level.textContent();
    await message.locator('.difficulty-dropdown button').first().click();
    await message.locator('.difficulty-option').nth(2).click();
    await expect(level).toHaveText(shown);
    await page.evaluate(() => window.finishAnswer());
    await expect(message).toContainText('Second part.');
    await expect(message.locator('.st-send-btn')).toBeVisible();
    await expect(message.locator('.user-input-resubmit')).toHaveCount(1);
    await expect(editable).toHaveText('What limits latency');
    await editable.fill('What limits latency instead?');
    const sent = requests.length;
    await editable.press('Enter');
    const resent = () => requests.slice(sent).filter(body => body.includes('What limits latency instead?')).length;
    await expect.poll(resent, {timeout: 15000}).toBeGreaterThan(0);
    await expect(message).toContainText('Source passage');
    assert.equal(resent(), 1);
    await expect(message.locator('.editable-text')).toHaveText('What limits latency instead?');
    await expect(message).not.toHaveAttribute('data-markdown', /Second part/);
    // The save after one answer must not unlock the next one, which is still arriving.
    await holdNextAnswer(page);
    await message.locator('.user-input-resubmit').evaluate(box => { box.open = true; });
    await editable.fill('Third question?');
    await editable.press('Enter');
    await expect(message).not.toContainText('Source passage');
    await expect(message).toContainText(passage);
    await page.waitForTimeout(2500);
    const third = requests.length;
    await message.locator('.user-input-resubmit').evaluate(box => { box.open = true; });
    await editable.fill('Fourth question?');
    await editable.press('Enter');
    await page.waitForTimeout(500);
    assert.equal(requests.length, third);
    await page.evaluate(() => window.finishAnswer());
    await expect(message).toContainText('Second part.');
  });
});
test('built chat shows the question box for follow-up and offline answers', {timeout: 90000}, async () => {
  await fixture(async ({page, study, requests}) => {
    const followUp = 'What limits latency?';
    let offline = false;
    await page.route(/\/ai\/stream/, route => {
      requests.push(route.request().postData() || '');
      if (offline) return route.abort();
      return route.fulfill({status: 200, contentType: 'text/event-stream', body: `data: ${JSON.stringify({choices: [{delta: {content: `${passage}\n\n%%%\n${followUp}`}, finish_reason: 'stop'}]})}\n\ndata: [DONE]\n\n`});
    });
    const answers = study.locator('#message-container .ai-message-chat');
    const message = await ask(study);
    await message.locator('.user-input-resubmit').evaluate(box => { box.open = true; });
    await message.locator('.editable-text').fill('  ');
    const first = requests.length;
    await message.locator('.editable-text').press('Enter');
    await page.waitForTimeout(500);
    assert.equal(requests.length, first, 'an emptied question is not sent');
    await message.locator('.editable-text').fill('帯域幅とは');
    await study.locator('#user-input').fill('帯域幅とは');
    for (const field of [message.locator('.editable-text'), study.locator('#user-input')]) {
      await field.evaluate(node => {
        for (const composing of [{isComposing: true}, {keyCode: 229}]) node.dispatchEvent(new KeyboardEvent('keydown', {key: 'Enter', bubbles: true, cancelable: true, ...composing}));
      });
    }
    await page.waitForTimeout(500);
    assert.equal(requests.length, first, 'Enter that confirms composed characters does not send');
    await expect(study.locator('#user-input')).toHaveValue('帯域幅とは');
    await study.locator('#user-input').fill('');
    await page.evaluate(() => window.addEventListener('aiActionCompleted', event => { if (event.detail.type === 'general') window.followUpPrompt = event.detail.text; }));
    await holdNextAnswer(page);
    await message.getByText(followUp).last().click();
    await expect(answers).toHaveCount(3); // The welcome message is the first.
    assert.match(await page.evaluate(() => window.followUpPrompt), /^Use this question: What limits latency\? .*Explain memory bandwidth\.\s+Memory bandwidth measures/);
    await expect(answers.last()).toContainText(passage);
    await answers.last().locator('.user-input-resubmit').evaluate(box => { box.open = true; });
    const sent = requests.length;
    await answers.last().locator('.editable-text').press('Enter');
    await expect(study.getByText('Wait for this answer to finish, then try again.').first()).toBeVisible();
    assert.equal(requests.length, sent);
    await page.evaluate(() => window.finishAnswer());
    await expect(answers.last().locator('.st-send-btn')).toBeVisible();
    await expect(answers.last().locator('.user-input-resubmit .editable-text')).toHaveText(followUp);
    offline = true;
    await study.locator('#user-input').fill('Explain memory bandwidth again.');
    await study.locator('#enter-btn').click();
    const last = study.locator('#message-container .ai-message-chat').filter({hasText: 'Related Content Found'}).last();
    await expect(last).toBeVisible({timeout: 30000});
    await expect(last.locator('.user-input-resubmit .editable-text')).toHaveText('Explain memory bandwidth again.');
    await expect(last).not.toContainText('class="user-input-resubmit"');
  });
});
test('built chat attaches a diagram requested by editing the question', {timeout: 90000}, async () => {
  await fixture(async ({page, study}) => {
    const message = await ask(study);
    const content = '```mermaid\nflowchart LR\n  A[Memory] --> B[Processor]\n```';
    await page.route(/mlsysbook\.ai\/api\/socratiq\/ai(?!\/stream)/, route => route.fulfill({json: {choices: [{message: {content}, finish_reason: 'stop'}]}}));
    await page.route(/\/ai\/stream/, route => route.fulfill({status: 200, contentType: 'text/event-stream', body: `data: ${JSON.stringify({choices: [{delta: {content: `${passage}\n\n%%%\nWhat limits latency?`}, finish_reason: 'stop'}]})}\n\ndata: [DONE]\n\n`}));
    await message.locator('.user-input-resubmit summary').click();
    await message.locator('.editable-text').fill('Draw a diagram of memory bandwidth.');
    await message.locator('.enter-button').click();
    await expect(message.locator('.generated-diagram svg.flowchart')).toBeVisible({timeout: 30000});
    await expect(message.locator('.generated-diagram')).toHaveCount(1);
    await expect(message.getByText('What limits latency?')).toBeVisible();
  });
});
test('built chat never puts a late diagram in a newer answer, and stops waiting for a failed one', {timeout: 90000}, async () => {
  await fixture(async ({page, study}) => {
    const message = await ask(study);
    const waiting = [];
    await page.route(/mlsysbook\.ai\/api\/socratiq\/ai(?!\/stream)/, route => { waiting.push(route); });
    const resend = async question => {
      const box = message.locator('.user-input-resubmit');
      await box.evaluate(node => { node.open = true; });
      await box.locator('.editable-text').fill(question);
      await box.locator('.enter-button').click();
    };
    await resend('Draw a diagram of memory bandwidth.');
    await expect(message.locator('.skeleton-loader, .loader').first()).toBeAttached();
    await expect(message.getByText('Diagram:')).toBeVisible();
    await resend('What limits latency?');
    await expect(message.locator('.editable-text')).toHaveText('What limits latency?');
    await expect(message.locator('.st-send-btn')).toHaveCount(1);
    const content = '```mermaid\nflowchart LR\n  A[Memory] --> B[Processor]\n```';
    await waiting[0].fulfill({json: {choices: [{message: {content}, finish_reason: 'stop'}]}});
    await page.waitForTimeout(2500);
    await expect(message.locator('.generated-diagram')).toHaveCount(0);
    await resend('Draw a diagram of latency.');
    await expect(message.getByText('Diagram:')).toBeVisible();
    await expect.poll(() => waiting.length).toBe(2);
    // The first of two diagrams fails after its question was replaced.
    await resend('Draw a diagram of throughput.');
    await expect(message.locator('.editable-text')).toHaveText('Draw a diagram of throughput.');
    await expect(message.getByText('Diagram:')).toBeVisible();
    await expect.poll(() => waiting.length).toBe(3);
    await waiting[1].fulfill({status: 500, json: {}});
    await page.waitForTimeout(500);
    await expect(message.locator('.skeleton-loader, .loader').first()).toBeAttached();
    await waiting[2].fulfill({status: 500, json: {}});
    await expect(message.locator('.skeleton-loader, .loader')).toHaveCount(0);
    await expect(message).toContainText(passage);
  });
});
test('built chat saves an edit in the reopened chat and leaves the others alone', {timeout: 90000}, async () => {
  await fixture(async ({page, study, requests, open}) => {
    const [first, second, edited, third] = ['What is bandwidth?', 'What is latency?', 'What limits bandwidth?', 'What is throughput?'];
    const saved = () => savedQuestions(page, [first, second, edited, third]);
    const choose = async row => { await study.locator('#new-chat-btn').click(); await study.locator(row).click(); };
    await ask(study, first);
    await expect.poll(saved, {timeout: 15000}).toEqual([[first]]);
    await choose('#new-chat');
    await ask(study, second);
    // Several saves of a new chat at once still make one chat.
    await page.evaluate(() => { for (let i = 0; i < 2; i += 1) window.dispatchEvent(new CustomEvent('quizSubmitted')); });
    await expect.poll(saved, {timeout: 15000}).toEqual([[first], [second]]);
    await page.waitForTimeout(2500);
    assert.deepEqual(await saved(), [[first], [second]]);

    await choose('#load-chat-1');
    const box = study.locator('details.user-input-resubmit');
    await expect(box.locator('.editable-text')).toHaveText([first]);
    await box.evaluate(node => { node.open = true; });
    const sent = requests.length;
    await box.locator('.editable-text').fill(edited);
    await box.locator('.editable-text').press('Enter');
    await expect.poll(() => requests.length).toBe(sent + 1);
    await expect.poll(saved, {timeout: 15000}).toEqual([[edited], [second]]);

    // Leaving a chat right after an answer keeps the answer in that chat.
    await ask(study, third);
    await choose('#load-chat-2');
    await expect(study.locator('details.user-input-resubmit .editable-text')).toHaveText([second]);
    await page.waitForTimeout(3000);
    assert.deepEqual(await saved(), [[edited, third], [second]]);

    // So does starting a new one, which is saved on its own.
    await ask(study, first);
    await choose('#new-chat');
    await ask(study, third);
    await expect.poll(saved, {timeout: 15000}).toEqual([[edited, third], [first, second], [third]]);
    await page.reload(); await open();
    await expect(study.locator('details.user-input-resubmit .editable-text')).toHaveText([third], {timeout: 60000});

    // A chat deleted right after an answer stays deleted, and an empty chat is not saved.
    await ask(study, second);
    await study.locator('#new-chat-btn').click();
    await study.locator('#delete-chat-3').click();
    await expect(study.locator('#load-chat-3')).toHaveCount(0);
    // It also leaves the screen, so work that finishes late cannot save it again.
    await expect(study.locator('#message-container > *')).toHaveCount(0);
    await page.evaluate(() => window.dispatchEvent(new CustomEvent('quizSubmitted')));
    await study.locator('#new-chat').click();
    await page.evaluate(() => window.dispatchEvent(new CustomEvent('quizSubmitted')));
    await page.waitForTimeout(3000);
    assert.deepEqual(await saved(), [[edited, third], [first, second]]);

    // A reset right after an answer does not bring the chat back. The page stays
    // open here, to give a waiting save its chance.
    await ask(study, first);
    await page.evaluate(() => { const real = window.setTimeout; window.setTimeout = (work, wait, ...rest) => real(work, wait === 1500 ? 60000 : wait, ...rest); });
    page.once('dialog', dialog => dialog.accept());
    await study.locator('#new-chat-btn').click();
    await study.locator('#reset-btn').click();
    await expect.poll(saved, {timeout: 15000}).toEqual([]);
    await page.waitForTimeout(3000);
    assert.deepEqual(await savedRows(page), []);
  });
});

// Records the HTML of every chat that is written from now on.
const recordSaves = page => page.evaluate(() => {
  window.saves = [];
  for (const name of ['put', 'add']) {
    const real = IDBObjectStore.prototype[name];
    IDBObjectStore.prototype[name] = function(row, ...rest) {
      if (this.name === 'tinyMLDB_chats') window.saves.push(row.html_content);
      return real.call(this, row, ...rest);
    };
  }
});
const requestQuiz = page => page.evaluate(text => window.dispatchEvent(new CustomEvent('aiActionCompleted',
  {detail: {type: 'quiz', title: 'Constructed quiz', text}})), `${passage} Latency measures how long an individual request takes. `.repeat(4));

test('built chat never saves a finished quiz as unfinished', {timeout: 90000}, () => fixture(async ({page, study}) => {
  await recordSaves(page);
  await requestQuiz(page);
  await expect(study.locator('#message-container form[data-quiz]')).toBeVisible({timeout: 20000});
  await page.waitForTimeout(5000);
  const saves = await page.evaluate(() => window.saves);
  assert.ok(saves.length > 0);
  for (const html of saves) assert.doesNotMatch(html, /was not finished/);
}));

test('a quiz that is ready after the reader left its chat leaves the new chat alone', {timeout: 90000}, () => fixture(async ({page, study}) => {
  await ask(study);
  await page.waitForTimeout(3000);
  await requestQuiz(page);
  await expect(study.locator('#message-container .ai-message-chat')).toHaveCount(3);
  await study.locator('#new-chat-btn').click();
  await study.getByRole('button', {name: 'New Chat', exact: true}).click();
  await expect(study.locator('#message-container .ai-message-chat')).toHaveCount(0);
  await recordSaves(page);
  // Something the reader is doing in the new chat, with a loading placeholder of its own.
  await study.locator('#message-container').evaluate(container => {
    container.innerHTML = '<div class="ai-message-chat"><div class="skeleton-loader">Constructed loader</div></div>';
  });
  await page.waitForTimeout(8000);
  assert.deepEqual(await page.evaluate(() => window.saves), []);
  await expect(study.locator('#message-container')).toHaveText('Constructed loader');
}));
