import {test, expect} from '@playwright/test';

const endpoint = 'https://mlsysbook.ai/api/socratiq/ai/stream**';
const answer = '**Bandwidth** moves data.';
const sse = text => `data: ${JSON.stringify({choices: [{delta: {content: text}, finish_reason: null}]})}\n\ndata: ${JSON.stringify({choices: [{delta: {}, finish_reason: 'stop'}]})}\n\ndata: [DONE]\n\n`;
const payload = request => {
  const content = request.postDataJSON().messages.at(-1).content;
  return JSON.parse(content.slice(content.indexOf('{'), content.lastIndexOf('}') + 1));
};
async function openSelected(page) {
  await page.goto('/vol1/chapter/');
  await page.locator('#passage').evaluate(node => {
    const range = document.createRange(); range.selectNodeContents(node);
    const selection = window.getSelection(); selection.removeAllRanges(); selection.addRange(range);
    document.dispatchEvent(new Event('selectionchange'));
  });
  await expect(page.getByRole('button', {name: 'Explain this', exact: true})).toBeVisible();
  await page.getByRole('button', {name: 'Ask SocratiQ', exact: true}).click();
}

test('learning actions retain source and completed history, and launcher sends nothing', async ({page}) => {
  const requests = [];
  await page.route(endpoint, route => {
    requests.push(payload(route.request()));
    return route.fulfill({contentType: 'text/event-stream', body: sse(answer)});
  });
  await openSelected(page);
  expect(requests).toHaveLength(0);
  // The composer's accessible name changes while a check is active.
  const input = page.locator('#socratiq-reader .reader-composer textarea');
  await input.fill('Keep my draft');
  const status = page.locator('#socratiq-reader .reader-status');
  for (const [label, ready] of [['Simplify', 'Explanation ready.'], ['Show an example', 'Explanation ready.'],
    ['Check my understanding', 'Question ready. Type your answer.'],
    // Help during a check keeps it open.
    ['Map to taxonomy', 'Explanation ready. Answer the check question when you are ready.']]) {
    await page.getByRole('button', {name: label, exact: true}).click();
    await expect(status).toHaveText(ready);
    await expect(input).toHaveValue('Keep my draft');
  }
  expect(requests[0].history).toEqual([]);
  expect(requests[1].history).toEqual([{role: 'user', content: requests[0].question}, {role: 'assistant', content: answer}]);
  expect(requests[2].source).toEqual(requests[0].source);
  expect(requests[2].question).toBe('Check my understanding.');
  expect(requests[3].question).toContain('ML Systems Taxonomy');
  await input.fill('I think it measures data movement.');
  await page.getByRole('button', {name: 'Send answer'}).click();
  await expect(status).toHaveText(/^Feedback ready/);
  expect(requests[4].history.at(-2).content).toEqual(requests[3].question);
});

test('start over aborts pending work, clears draft and history, and retains passage', async ({page}) => {
  const requests = [];
  let release;
  const pending = new Promise(resolve => {release = resolve;});
  await page.route(endpoint, async route => {
    requests.push(payload(route.request()));
    if (requests.length === 1) await pending;
    await route.fulfill({contentType: 'text/event-stream', body: sse(answer)}).catch(() => {});
  });
  await openSelected(page);
  const input = page.getByRole('textbox', {name: 'Ask a follow-up question'});
  await input.fill('Draft to clear');
  await page.getByRole('button', {name: 'Simplify', exact: true}).click();
  await expect.poll(() => requests.length).toBe(1);
  await expect(page.getByRole('button', {name: 'Show an example', exact: true})).toBeDisabled();
  await page.getByRole('button', {name: 'Start over', exact: true}).click();
  release();
  await expect(input).toHaveValue('');
  await expect(page.locator('#socratiq-reader .reader-turn')).toHaveCount(0);
  await expect(page.locator('#socratiq-reader .reader-source-link')).toBeVisible();
  await page.getByRole('button', {name: 'Show an example', exact: true}).click();
  await expect(page.getByText('Explanation ready.', {exact: true})).toBeVisible();
  expect(requests[1].history).toEqual([]);
  expect(requests[1].source).toEqual(requests[0].source);
  await expect(page.locator('#socratiq-reader .reader-turn')).toHaveCount(2);
});

test('copy keeps Markdown and source provenance and reports clipboard rejection', async ({page}) => {
  await page.addInitScript(() => {
    window.copiedNotes = [];
    Object.defineProperty(navigator, 'clipboard', {configurable: true, value: {writeText: async text => {
      if (window.rejectCopy) throw new Error('Denied');
      window.copiedNotes.push(text);
    }}});
  });
  await page.route(endpoint, route => route.fulfill({contentType: 'text/event-stream', body: sse(answer)}));
  await openSelected(page);
  await page.getByRole('button', {name: 'Simplify', exact: true}).click();
  const copy = page.getByRole('button', {name: 'Copy answer as Markdown'});
  await copy.click();
  await expect(page.getByText('Answer copied as Markdown.', {exact: true})).toBeVisible();
  const copied = await page.evaluate(() => window.copiedNotes[0]);
  expect(copied).toContain(answer);
  expect(copied).toContain('SocratiQ AI explanation');
  expect(copied).toContain('Source:');
  expect(copied).toContain('/vol1/chapter/');
  expect(copied).toContain('> Memory bandwidth');
  await page.evaluate(() => {window.rejectCopy = true;});
  await copy.click();
  await expect(page.getByText('Could not copy the answer. Select the answer text and copy it manually.', {exact: true})).toBeVisible();
  await expect(copy).toBeEnabled();
});

test('failed quick action keeps draft and start over clears retry state', async ({page}) => {
  let calls = 0;
  await page.route(endpoint, route => {
    calls += 1;
    return route.fulfill({status: 400, contentType: 'application/json', body: JSON.stringify({error: 'Invalid request'})});
  });
  await openSelected(page);
  const input = page.getByRole('textbox', {name: 'Ask a follow-up question'});
  await input.fill('A question I am still writing');
  await page.getByRole('button', {name: 'Simplify', exact: true}).click();
  await expect(page.getByRole('button', {name: 'Retry', exact: true})).toBeVisible();
  await expect(input).toHaveValue('A question I am still writing');
  await page.getByRole('button', {name: 'Start over', exact: true}).click();
  await expect(input).toHaveValue('');
  await expect(page.getByRole('button', {name: 'Retry', exact: true})).toBeHidden();
  await expect(page.locator('#socratiq-reader .reader-turn')).toHaveCount(0);
  expect(calls).toBe(1);
});

test('keyboard users can focus and scroll the answer region without trapping book navigation', async ({page}) => {
  const longAnswer = 'A paragraph about bandwidth and latency.\n\n'.repeat(60);
  await page.route(endpoint, route => route.fulfill({contentType: 'text/event-stream', body: sse(longAnswer)}));
  await openSelected(page);
  await page.getByRole('button', {name: 'Simplify', exact: true}).click();
  await expect(page.getByText('Explanation ready.', {exact: true})).toBeVisible();
  const body = page.getByRole('region', {name: 'Selected passage and answers'});
  await page.getByRole('button', {name: 'Close SocratiQ reader'}).focus();
  await page.keyboard.press('Tab');
  await expect(body).toBeFocused();
  await page.keyboard.press('Tab');
  await expect(page.getByText('Learning preferences', {exact: true})).toBeFocused();
  await page.keyboard.press('Tab');
  await expect(page.getByRole('button', {name: 'Study tools', exact: true})).toBeFocused();
  await page.keyboard.press('Shift+Tab');
  await expect(page.getByText('Learning preferences', {exact: true})).toBeFocused();
  await page.keyboard.press('Shift+Tab');
  await expect(body).toBeFocused();
  await body.evaluate(node => {node.scrollTop = 0;});
  await page.keyboard.press('PageDown');
  await expect.poll(() => body.evaluate(node => node.scrollTop)).toBeGreaterThan(0);
  await page.keyboard.press('Escape');
  await expect(page.getByRole('button', {name: 'Ask SocratiQ', exact: true})).toBeFocused();
});

test('short mobile viewport leaves room to read an answer with the composer visible', async ({page}, testInfo) => {
  await page.setViewportSize({width: 390, height: 360});
  await page.route(endpoint, route => route.fulfill({contentType: 'text/event-stream', body: sse(answer)}));
  await openSelected(page);
  await page.getByRole('button', {name: 'Simplify', exact: true}).click();
  await expect(page.getByText('Explanation ready.', {exact: true})).toBeVisible();
  const body = page.getByRole('region', {name: 'Selected passage and answers'});
  await body.evaluate(node => {node.scrollTop = node.scrollHeight;});
  const readingSpace = await body.evaluate(node => {
    const source = node.querySelector('.reader-source');
    const answerNode = node.querySelector('.reader-answer');
    const pinnedHeight = getComputedStyle(source).position === 'sticky' ? source.offsetHeight : 0;
    return {height: node.clientHeight - pinnedHeight, answerBottom: answerNode.getBoundingClientRect().bottom, sourceBottom: source.getBoundingClientRect().bottom};
  });
  expect(readingSpace.height).toBeGreaterThan(40);
  expect(readingSpace.answerBottom).toBeGreaterThan(readingSpace.sourceBottom);
  await expect(page.getByRole('button', {name: 'Send question'})).toBeInViewport();
  await page.screenshot({path: testInfo.outputPath('short-mobile.png')});
});

test('configurable PopClip selection bar supports Ask, Check me, Taxonomy, and custom action toggles', async ({page}) => {
  const requests = [];
  await page.route(endpoint, route => {
    requests.push(payload(route.request()));
    return route.fulfill({contentType: 'text/event-stream', body: sse(answer)});
  });
  await page.goto('/vol1/chapter/');
  const selectPassage = () => page.locator('#passage').evaluate(node => {
    const range = document.createRange(); range.selectNodeContents(node);
    const selection = window.getSelection(); selection.removeAllRanges(); selection.addRange(range);
    document.dispatchEvent(new Event('selectionchange'));
  });
  await selectPassage();

  const clip = page.getByRole('toolbar', {name: 'Selection actions'});
  await expect(clip).toBeVisible();
  for (const label of ['Explain this', 'Ask…', 'Check me', 'Taxonomy', 'Configure selection actions']) {
    await expect(clip.getByRole('button', {name: label, exact: true})).toBeVisible();
  }
  await expect(clip.getByRole('button', {name: 'Simplify', exact: true})).toBeHidden();

  // Configure via gear menu: enable Simplify and persist
  await clip.getByRole('button', {name: 'Configure selection actions', exact: true}).click();
  const menu = clip.getByRole('group', {name: 'Selection clip actions'});
  await expect(menu).toBeVisible();
  await menu.getByLabel('Simplify', {exact: true}).check();
  await expect(clip.getByRole('button', {name: 'Simplify', exact: true})).toBeVisible();

  // Clicking Ask… opens reader and focuses textarea without auto-sending a prompt
  await clip.getByRole('button', {name: 'Ask…', exact: true}).click();
  expect(requests).toHaveLength(0);
  const input = page.getByRole('textbox', {name: 'Ask a follow-up question'});
  await expect(input).toBeFocused();
  await page.getByRole('button', {name: 'Close SocratiQ reader'}).click();

  // Re-select passage: Simplify remains enabled and Taxonomy sends taxonomy prompt
  await selectPassage();
  await expect(clip.getByRole('button', {name: 'Simplify', exact: true})).toBeVisible();
  await clip.getByRole('button', {name: 'Taxonomy', exact: true}).click();
  await expect(page.getByText('Explanation ready.', {exact: true})).toBeVisible();
  expect(requests).toHaveLength(1);
  expect(requests[0].question).toContain('ML Systems Taxonomy');
});

test('Focused Reader footer displays Free shared model status and connects/disconnects a session-only Gemini or Claude model', async ({page}) => {
  await page.goto('/vol1/chapter/');
  await page.getByRole('button', {name: 'Ask SocratiQ', exact: true}).click();

  await expect(page.locator('#socratiq-reader .reader-model-status')).toHaveText('Free shared model');
  const connectLink = page.getByRole('button', {name: 'Connect your own Gemini or Claude', exact: true});
  await expect(connectLink).toBeVisible();
  await connectLink.click();

  const byokBox = page.locator('#socratiq-reader .reader-byok-box');
  await expect(byokBox).toBeVisible();
  await expect(byokBox.locator('.reader-byok-sso')).toContainText('Sign in with OpenRouter');

  await expect(byokBox.locator('.reader-byok-model')).toHaveValue('gemini-3.5-flash-lite');
  await expect(byokBox.locator('.reader-byok-provider option')).toHaveText([
    'Google Gemini (gemini-3.5-flash-lite)',
    'Anthropic Claude (claude-sonnet-5-6)',
    'OpenRouter (Gemini / Claude / GPT)',
    'OpenAI (gpt-6-luna)',
    'Groq (openai/gpt-oss-120b)',
    'Atlas Cloud (deepseek-ai/deepseek-v4.1-flash)',
    'Local Ollama (gemma3:4b)',
  ]);
  await byokBox.locator('.reader-byok-provider').selectOption('anthropic');
  await expect(byokBox.locator('.reader-byok-model')).toHaveValue('claude-sonnet-5-6');
  await byokBox.locator('.reader-byok-key').fill('sk-ant-constructed-session-only-key');
  await byokBox.getByRole('button', {name: 'Connect model', exact: true}).click();

  await expect(page.locator('#socratiq-reader .reader-model-status')).toContainText('Connected: Anthropic Claude');
  const storageCheck = await page.evaluate(() => ({
    session: sessionStorage.getItem('socratiq_byok_session_v1'),
    persisted: localStorage.getItem('socratiq_byok_persisted_v1'),
    legacyKey: JSON.parse(localStorage.getItem('userSettings') || '{}')?.customAPI?.apiKey || '',
  }));
  expect(storageCheck.session).toContain('sk-ant-constructed-session-only-key');
  expect(storageCheck.persisted).toBeNull();
  expect(storageCheck.legacyKey).toBe('');

  // Study Tools can point a key at a proxy. A model edit or a new key here keeps that address, and the panel says so.
  const endpointAfterConnect = () => page.evaluate(() => JSON.parse(sessionStorage.getItem('socratiq_byok_session_v1')).endpoint);
  await page.evaluate(() => {
    const saved = JSON.parse(sessionStorage.getItem('socratiq_byok_session_v1'));
    sessionStorage.setItem('socratiq_byok_session_v1', JSON.stringify({...saved, endpoint: 'https://constructed-proxy.invalid/v1/messages'}));
    window.dispatchEvent(new Event('socratiq:byok-changed'));
  });
  await byokBox.locator('.reader-byok-model').fill('constructed-model');
  await byokBox.getByRole('button', {name: 'Connect model', exact: true}).click();
  expect(await endpointAfterConnect()).toBe('https://constructed-proxy.invalid/v1/messages');
  await byokBox.locator('.reader-byok-key').fill('sk-ant-constructed-another-key');
  await byokBox.getByRole('button', {name: 'Connect model', exact: true}).click();
  expect(await endpointAfterConnect()).toBe('https://constructed-proxy.invalid/v1/messages');
  await expect(byokBox.locator('.reader-byok-status')).toContainText('at your saved custom address.');

  await byokBox.getByRole('button', {name: 'Use free shared model', exact: true}).click();
  await expect(page.locator('#socratiq-reader .reader-model-status')).toHaveText('Free shared model');
});

test('A key saved in one tab is never redirected or replaced by a model edit in another', async ({page, context}) => {
  const oldKey = 'sk-constructed-proxy-key';
  const official = 'https://api.openai.com/v1/chat/completions';
  const record = (apiKey, endpoint) => ({version: 1, modelChecked: true, enabled: true, provider: 'openai', model: 'constructed-model', endpoint, apiKey, saveLocally: true});
  const store = (apiKey, endpoint = 'https://constructed-proxy.invalid/v1') => page.evaluate(value => {
    localStorage.setItem('socratiq_byok_persisted_v1', JSON.stringify(value));
    localStorage.setItem('userSettings', JSON.stringify({customAPI: value}));
  }, record(apiKey, endpoint));
  const open = async () => {
    await page.goto('/vol1/chapter/');
    await page.getByRole('button', {name: 'Ask SocratiQ', exact: true}).click();
    await page.getByRole('button', {name: 'Manage model', exact: true}).click();
  };
  await page.goto('/vol1/chapter/');
  await store(oldKey);
  await open();
  const box = page.locator('#socratiq-reader .reader-byok-box');
  const footer = page.locator('#socratiq-reader .reader-model-status');
  await expect(footer).toHaveText('Connected: OpenAI (constructed-model)');

  // Another tab disconnects, which can also take the key's address away. The reader asks for the key.
  const other = await context.newPage();
  await other.goto('/vol1/chapter/');
  const inStorage = () => page.evaluate(() => JSON.stringify({...sessionStorage, ...localStorage}));
  for (const [endpoint, message] of [['https://constructed-proxy.invalid/v1', 'another tab changed the address for OpenAI'], [official, 'This key is no longer saved here.']]) {
    await store(oldKey, endpoint);
    await open();
    await other.evaluate(() => {localStorage.removeItem('socratiq_byok_persisted_v1'); localStorage.removeItem('userSettings');});
    await expect(footer).toHaveText('Free shared model');
    await box.locator('.reader-byok-model').fill('constructed-edit');
    await box.getByRole('button', {name: 'Connect model', exact: true}).click();
    await expect(box.locator('.reader-byok-status')).toContainText(message);
    await expect(box.locator('.reader-byok-key')).toHaveValue('');
    expect(await inStorage()).not.toContain(oldKey);
  }

  // Pasting the same key again, as asked, can remember it.
  await box.locator('.reader-byok-key').fill(oldKey);
  await box.locator('.reader-byok-remember').check();
  await box.getByRole('button', {name: 'Connect model', exact: true}).click();
  await expect(box.locator('.reader-byok-status')).toContainText('Key remembered in this browser.');

  // A session-only service here does not forget the key that another tab has remembered since.
  await page.evaluate(() => { localStorage.clear(); sessionStorage.clear(); });
  await page.goto('/vol1/chapter/');
  await page.getByRole('button', {name: 'Ask SocratiQ', exact: true}).click();
  await page.getByRole('button', {name: 'Connect your own Gemini or Claude', exact: true}).click();
  await other.evaluate(value => localStorage.setItem('socratiq_byok_persisted_v1', JSON.stringify(value)), record(oldKey, official));
  await expect(footer).toHaveText('Connected: OpenAI (constructed-model)');
  await box.locator('.reader-byok-provider').selectOption('ollama');
  await box.getByRole('button', {name: 'Connect model', exact: true}).click();
  await expect(footer).toContainText('Connected: Ollama');
  expect(await page.evaluate(() => JSON.parse(localStorage.getItem('socratiq_byok_persisted_v1'))?.apiKey)).toBe(oldKey);
  await page.evaluate(() => sessionStorage.clear());

  // Another tab moves the service to a new address while a key for the old one is being typed.
  const typedKey = 'sk-constructed-typed-key';
  await store(oldKey, official);
  await open();
  await box.locator('.reader-byok-key').fill(typedKey);
  await other.evaluate(value => localStorage.setItem('socratiq_byok_persisted_v1', JSON.stringify(value)), record('sk-constructed-newer-key', 'https://openrouter.ai/api/v1/chat/completions'));
  await expect.poll(() => page.evaluate(() => localStorage.getItem('socratiq_byok_persisted_v1'))).toContain('openrouter.ai');
  await box.getByRole('button', {name: 'Connect model', exact: true}).click();
  await expect(box.locator('.reader-byok-status')).toContainText('another tab changed the address for OpenAI');
  await expect(box.locator('.reader-byok-key')).toHaveValue('sk-constructed-newer-key');
  expect(await inStorage()).not.toContain(typedKey);
  // The form now shows the new address, so a key entered from here on is meant for it.
  await box.locator('.reader-byok-key').fill(typedKey);
  await box.getByRole('button', {name: 'Connect model', exact: true}).click();
  await expect(box.locator('.reader-byok-status')).toContainText('at your saved custom address.');
  await page.evaluate(() => sessionStorage.clear());

  // This tab uses its own key while another tab remembers a newer one.
  await store(oldKey);
  await open();
  await box.getByRole('button', {name: 'Connect model', exact: true}).click();
  await store('sk-constructed-newer-key');
  await box.locator('.reader-byok-model').fill('constructed-edit');
  await box.getByRole('button', {name: 'Connect model', exact: true}).click();
  await expect(footer).toHaveText('Connected: OpenAI (constructed-edit)');
  const saved = await page.evaluate(() => [localStorage.getItem('socratiq_byok_persisted_v1'), localStorage.getItem('userSettings'), sessionStorage.getItem('socratiq_byok_session_v1')]);
  for (const newer of saved.slice(0, 2)) expect(newer).toContain('sk-constructed-newer-key');
  expect(JSON.parse(saved[2])).toMatchObject({apiKey: oldKey, model: 'constructed-edit', endpoint: 'https://constructed-proxy.invalid/v1', saveLocally: false});
  await other.close();
});

const connectModel = async (tab, fields) => {
  const box = tab.locator('#socratiq-reader .reader-byok-box');
  for (const [name, value] of Object.entries(fields)) await box.locator(`.reader-byok-${name}`).fill(value);
  await box.getByRole('button', {name: 'Connect model', exact: true}).click();
  return tab.evaluate(() => JSON.parse(sessionStorage.getItem('socratiq_byok_session_v1')));
};
const openModelSettings = async (tab, link) => {
  await tab.goto('/vol1/chapter/');
  await tab.getByRole('button', {name: 'Ask SocratiQ', exact: true}).click();
  await tab.getByRole('button', {name: link, exact: true}).click();
  // The panel focuses the key field a frame later, which would redirect text typed before then.
  await expect(tab.locator('#socratiq-reader .reader-byok-key')).toBeFocused();
};

test('A new tab asks for a session-only key instead of using the shared model', async ({page, context}) => {
  const footer = tab => tab.locator('#socratiq-reader .reader-model-status');
  // Only the reader is used, so Study Tools has saved nothing.
  await openModelSettings(page, 'Connect your own Gemini or Claude');
  await connectModel(page, {key: 'AIzaConstructedSessionKey0000'});
  const other = await context.newPage();
  await openModelSettings(other, 'Manage model');
  await expect(footer(other)).toHaveText('Google Gemini needs its API key');
  await expect(footer(page)).toHaveText('Connected: Google Gemini (gemini-3.5-flash-lite)');
  await other.getByRole('button', {name: 'Use free shared model', exact: true}).click();
  await expect(footer(other)).toHaveText('Free shared model');
  await other.close();
});

test('The reader edits a keyless local service and keeps its address', async ({page}) => {
  await page.goto('/vol1/chapter/');
  const local = 'http://localhost:1234/v1/chat/completions';
  await page.evaluate(endpoint => sessionStorage.setItem('socratiq_byok_session_v1', JSON.stringify({version: 1, modelChecked: true, enabled: true, provider: 'openai', model: 'constructed-model', endpoint, apiKey: '', saveLocally: false})), local);
  await openModelSettings(page, 'Manage model');
  expect(await connectModel(page, {model: 'constructed-edit'})).toMatchObject({enabled: true, model: 'constructed-edit', endpoint: local, apiKey: ''});
  expect(await connectModel(page, {key: 'sk-constructed-another-key'})).toMatchObject({endpoint: local});
  await expect(page.locator('#socratiq-reader .reader-byok-status')).toContainText('at your saved custom address.');
  // An unreadable saved address is kept and reported too, so the key never moves to another host.
  await page.evaluate(() => {
    sessionStorage.setItem('socratiq_byok_session_v1', JSON.stringify({version: 1, modelChecked: true, enabled: true, provider: 'openai', model: 'constructed-model', endpoint: 'not a url', apiKey: 'sk-constructed-old-key', saveLocally: false}));
    window.dispatchEvent(new Event('socratiq:byok-changed'));
  });
  expect(await connectModel(page, {key: 'sk-constructed-third-key'})).toMatchObject({endpoint: 'not a url'});
  await expect(page.locator('#socratiq-reader .reader-byok-status')).toContainText('at your saved custom address.');
});

test('The form shows where a key would go before the reader pastes one', async ({page}) => {
  const useAddress = (endpoint, provider = 'openai') => page.evaluate(value => {
    sessionStorage.setItem('socratiq_byok_session_v1', JSON.stringify({version: 1, modelChecked: true, enabled: true, model: 'constructed-model', apiKey: '', ...value}));
    window.dispatchEvent(new Event('socratiq:byok-changed'));
  }, {endpoint, provider});
  const address = page.locator('#socratiq-reader .reader-byok-address');
  const choose = provider => page.locator('#socratiq-reader .reader-byok-provider').evaluate((select, value) => {select.value = value; select.dispatchEvent(new Event('change'));}, provider);
  await openModelSettings(page, 'Connect your own Gemini or Claude');
  await expect(address).toBeHidden();
  await useAddress('https://constructed-user:constructed-pass@constructed-proxy.invalid:8443/constructed-path?key=constructed-query');
  await expect(address).toBeVisible();
  await expect(address).toHaveText('Your questions and key go to constructed-proxy.invalid:8443, the address set in Study tools.');
  await expect(page.locator('#socratiq-reader .reader-byok-key')).toHaveAccessibleDescription(/constructed-proxy\.invalid:8443/);
  await choose('anthropic');
  await expect(address).toBeHidden();
  await expect(address).toHaveText('');
  await choose('openai');
  await expect(address).toContainText('constructed-proxy.invalid:8443');
  await useAddress('http://localhost:1234/v1/chat/completions');
  await expect(address).toHaveText('Your questions go to localhost:1234, the address set in Study tools.');
  await useAddress('<b>not a url</b>');
  await expect(address).toContainText('go to an address that cannot be read');
  await useAddress('https://api.openai.com/v1/chat/completions');
  await expect(address).toBeHidden();
});
