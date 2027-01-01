import test from 'node:test';
import assert from 'node:assert/strict';
import { spawn } from 'node:child_process';
import { testBrowser } from './study-test-browser.mjs';
import { mkdir, writeFile } from 'node:fs/promises';
import { pathToFileURL } from 'node:url';
import { resolve } from 'node:path';
import { tmpdir } from 'node:os';
const receipt = process.env.SOCRATIQ_TEST_RECEIPT_DIR
  ? pathToFileURL(`${resolve(process.env.SOCRATIQ_TEST_RECEIPT_DIR)}/`)
  : pathToFileURL(`${resolve(tmpdir(), 'socratiq-settings-tests')}/`);

test('constructed legacy settings and import corruption preserve stored data', { timeout: 90000 }, async () => {
  await mkdir(receipt, { recursive: true });
  const server = spawn(process.execPath, ['node_modules/vite/bin/vite.js', '--config', 'vite.config.dev.mjs', '--host', '127.0.0.1', '--port', '4193', '--strictPort'], { cwd: new URL('..', import.meta.url), stdio: 'ignore' });
  let browser;
  const errors = [];
  try {
    for (let attempt = 0; attempt < 100; attempt++) {
      try { if ((await fetch('http://127.0.0.1:4193/js/index.js')).ok) break; } catch {}
      await new Promise(resolve => setTimeout(resolve, 100));
    }
    browser = await testBrowser.launch({ headless: true });
    const context = await browser.newContext();
    const page = await context.newPage();
    page.on('pageerror', error => errors.push(error.message));
    await page.route('**/*', route => (new URL(route.request().url()).origin === 'https://mlsysbook.ai' && new URL(route.request().url()).pathname.startsWith('/api/socratiq/')) ? route.abort() : route.continue());
    await page.addInitScript(() => localStorage.setItem('userSettings', '{constructed broken JSON'));
    await page.goto('http://127.0.0.1:4193/test_website/encryption_textbook/index.html');
    await page.locator('#flashcards-button').waitFor({ state: 'attached' });
    assert.equal(await page.evaluate(() => localStorage.getItem('userSettings')), '{constructed broken JSON');
    const settings = await page.evaluate(async () => {
      const { SettingsManager } = await import('/js/components/settings/settings.js');
      const cases = ['null', '[]', '42', '{}', '{"sliderValue":99,"checkboxes":null,"customAPI":[]}', '{"sliderValue":"3","checkboxes":{"show-answers":true},"customAPI":{"provider":"ollama"},"legacyField":"keep"}'];
      return cases.map(raw => {
        localStorage.setItem('userSettings', raw);
        const host = document.createElement('div');
        const root = host.attachShadow({ mode: 'open' });
        root.innerHTML = '<div id="modal1"><input id="understanding-slider" value="1"><input type="checkbox" id="show-answers"></div>';
        document.body.append(host);
        const manager = new SettingsManager(root);
        manager.init();
        const result = { raw, stored: localStorage.getItem('userSettings'), slider: manager.settings.sliderValue, checkboxes: manager.settings.checkboxes, customAPI: manager.settings.customAPI, legacyField: manager.settings.legacyField };
        host.remove();
        return result;
      });
    });
    for (const result of settings) { assert.equal(result.stored, result.raw); assert.ok(result.slider >= 0 && result.slider <= 3); assert.equal(typeof result.checkboxes, 'object'); assert.equal(typeof result.customAPI, 'object'); }
    assert.equal(settings.at(-1).slider, 3);
    assert.equal(settings.at(-1).checkboxes['show-answers'], true);
    assert.equal(settings.at(-1).legacyField, 'keep');
    const personalModel = await page.evaluate(async () => {
      const { SettingsManager } = await import('/js/components/settings/settings.js');
      const { htmlContent } = await import('/indexHtml.js');
      localStorage.setItem('userSettings', JSON.stringify({ customAPI: { enabled: true, provider: 'anthropic', endpoint: 'https://api.anthropic.com/v1/messages', model: 'claude-sonnet-4-20250514', apiKey: '', saveLocally: false } }));
      const host = document.createElement('div');
      const root = host.attachShadow({ mode: 'open' });
      root.innerHTML = htmlContent;
      document.body.append(host);
      const manager = new SettingsManager(root);
      manager.init();
      const model = root.querySelector('#api-model');
      const endpoint = root.querySelector('#api-endpoint');
      const result = { saved: model.value, placeholder: model.placeholder, defaults: {} };
      for (const { value } of root.querySelector('#ai-provider').options) {
        manager.handleProviderChange(value, model, endpoint);
        result.defaults[value] = [model.value, endpoint.value];
      }
      host.remove();
      return result;
    });
    assert.deepEqual(personalModel, {
      saved: 'claude-sonnet-5-6',
      placeholder: 'Model name (e.g., gemini-3.5-flash-lite, claude-sonnet-5-6)',
      defaults: {
        '': ['', ''],
        'google-gemini': ['gemini-3.5-flash-lite', 'https://generativelanguage.googleapis.com/v1beta/openai/chat/completions'],
        anthropic: ['claude-sonnet-5-6', 'https://api.anthropic.com/v1/messages'],
        'open-router': ['google/gemini-3.5-flash-lite', 'https://openrouter.ai/api/v1/chat/completions'],
        openai: ['gpt-6-luna', 'https://api.openai.com/v1/chat/completions'],
        groq: ['openai/gpt-oss-120b', 'https://api.groq.com/openai/v1/chat/completions'],
        atlascloud: ['deepseek-ai/deepseek-v4.1-flash', 'https://api.atlascloud.ai/v1/chat/completions'],
        ollama: ['gemma3:4b', 'http://localhost:11434/api/generate'],
      },
    });
    // The reader hears that a key is gone only if it is.
    const messages = await page.evaluate(async () => {
      const { SettingsManager } = await import('/js/components/settings/settings.js');
      const { htmlContent } = await import('/indexHtml.js');
      const { setItem, removeItem } = Storage.prototype;
      const seen = {};
      for (const blocked of [false, true]) {
        for (const first of ['erased', 'off', 'reset']) {
          const enabled = first === 'erased';
          localStorage.setItem('userSettings', '{}');
          const host = document.createElement('div');
          const root = host.attachShadow({ mode: 'open' });
          root.innerHTML = htmlContent;
          document.body.append(host);
          const manager = new SettingsManager(root);
          manager.init();
          const update = key => manager.updateCustomAPI('anthropic', 'https://api.anthropic.com/v1/messages', 'claude-haiku-5-5', key, true, key ? true : enabled);
          const lastMessage = () => [...root.querySelectorAll('.popover-socratiq')].at(-1).textContent;
          update('sk-ant-constructed-first-key');
          if (blocked) Storage.prototype.setItem = Storage.prototype.removeItem = () => { throw new DOMException('Constructed blocked storage', 'QuotaExceededError'); };
          // The second time, the form holds no key, but a stored one can remain.
          const heard = [];
          try { for (let i = 0; i < 2; i++) { root.querySelectorAll('.popover-socratiq').forEach(message => message.remove()); if (first === 'reset' && !i) manager.resetCustomAPISettings(); else update(''); heard.push(/could not be removed/.test(lastMessage())); } } finally { Object.assign(Storage.prototype, { setItem, removeItem }); }
          seen[`${blocked ? 'blocked' : 'working'} ${first}`] = heard;
          // The page also keeps a key in memory while storage is blocked.
          manager.resetCustomAPISettings();
          host.remove();
          localStorage.clear();
          sessionStorage.clear();
        }
      }
      return seen;
    });
    assert.deepEqual(messages, { 'working erased': [false, false], 'working off': [false, false], 'working reset': [false, false],
      'blocked erased': [true, true], 'blocked off': [true, true], 'blocked reset': [true, true] });
    // A key that another tab remembers after a failed removal is that tab's own.
    const kept = await page.evaluate(async () => {
      const { SettingsManager } = await import('/js/components/settings/settings.js');
      const { htmlContent } = await import('/indexHtml.js');
      const { setItem, removeItem } = Storage.prototype;
      localStorage.setItem('userSettings', '{}');
      const root = document.body.appendChild(document.createElement('div')).attachShadow({ mode: 'open' });
      root.innerHTML = htmlContent;
      const manager = new SettingsManager(root);
      manager.init();
      const update = (model, key) => manager.updateCustomAPI('anthropic', 'https://api.anthropic.com/v1/messages', model, key, true, true);
      update('claude-haiku-5-5', 'sk-ant-constructed-first-key');
      const [name] = Object.keys(localStorage).filter(name => localStorage.getItem(name).includes('sk-ant-constructed-first-key'));
      Storage.prototype.setItem = Storage.prototype.removeItem = () => { throw new DOMException('Constructed blocked storage', 'QuotaExceededError'); };
      try { update('claude-haiku-5-5', ''); } finally { Object.assign(Storage.prototype, { setItem, removeItem }); }
      localStorage.setItem(name, localStorage.getItem(name).replace('first', 'newer'));
      update('claude-sonnet-5-6', '');
      const stored = localStorage.getItem(name);
      root.host.remove();
      localStorage.clear();
      sessionStorage.clear();
      return stored;
    });
    assert.match(kept ?? '', /sk-ant-constructed-newer-key/);
    // Each scenario starts from a working Anthropic key and records, after every step,
    // what Study sends, what the reader panel would use, the form, and stored keys.
    const otherTab = await context.newPage();
    await otherTab.goto('http://127.0.0.1:4193/indexHtml.js');
    const byokModule = await page.evaluate(() => performance.getEntriesByType('resource').map(entry => entry.name).find(name => name.includes('byok-provider.js')));
    await page.exposeFunction('inOtherTab', apiKey => otherTab.evaluate(async ({ url, apiKey }) => {
      const { clearByokConfig, saveByokConfig } = await import(url);
      if (apiKey) saveByokConfig({ enabled: true, provider: 'openai', apiKey, saveLocally: true }); else clearByokConfig();
    }, { url: byokModule, apiKey }));
    const scenario = (saveLocally, steps, connected = true) => page.evaluate(async ({ saveLocally, steps, connected, module }) => {
      const { SettingsManager, setupModal } = await import('/js/components/settings/settings.js');
      const { htmlContent } = await import('/indexHtml.js');
      const { tryMultipleProvidersSingle } = await import('/js/libs/agents/cloudflareAgent.js');
      const { clearByokConfig, readActiveByokConfig, saveByokConfig } = await import(module);
      const keys = { old: 'sk-ant-constructed-first-key', new: 'sk-constructed-second-key' };
      const keyIn = value => Object.keys(keys).filter(name => value?.includes(keys[name])).join() || 'none';
      localStorage.setItem('userSettings', '{"customAPI":{}}');
      if (!connected) clearByokConfig();
      else saveByokConfig({ enabled: true, provider: 'anthropic', model: 'claude-haiku-5-5', apiKey: keys.old, saveLocally });
      const host = document.createElement('div');
      const root = host.attachShadow({ mode: 'open' });
      root.innerHTML = htmlContent;
      document.body.append(host);
      const field = id => root.querySelector(id);
      new SettingsManager(root).init();
      setupModal(root);
      field('#settings-btn').click();
      const originalFetch = window.fetch;
      const results = [];
      for (const [id, value] of [[], ...steps]) {
        root.querySelectorAll('.popover-socratiq').forEach(popover => popover.remove());
        if (id === 'other tab') {
          // Another tab's storage writes arrive a moment later, userSettings last.
          const arrived = new Promise(resolve => {
            const listen = ({ key }) => { if (key === 'userSettings') { window.removeEventListener('storage', listen); resolve(); } };
            window.addEventListener('storage', listen);
            setTimeout(resolve, 10000);
          });
          await window.inOtherTab(keys[value]);
          await arrived;
        }
        else if (id === 'close') field('#modal1 #close-btn').click();
        else if (id && value === undefined) field(id).click();
        else if (id) {
          field(id).value = keys[value] ?? value;
          for (const type of ['input', 'change']) field(id).dispatchEvent(new Event(type, { bubbles: true }));
        }
        const messages = [...root.querySelectorAll('.popover-socratiq')].map(popover => popover.textContent).join(' ');
        // The shared service receives no personal key, so only the host matters there.
        let study = 'none';
        window.fetch = async (url, options) => { study = `${new URL(url).host} ${keyIn(JSON.stringify(options))}`; return new Response('', { status: 401 }); };
        await tryMultipleProvidersSingle({ prompt: 'Constructed question' }).catch(() => {});
        window.fetch = originalFetch;
        const reader = readActiveByokConfig();
        results.push({
          study,
          reader: reader.enabled ? `${reader.provider} ${keyIn(reader.apiKey)}` : 'shared',
          form: `${field('#ai-provider').value} ${keyIn(field('#api-key').value)} ${field('#save-locally').checked}`,
          stored: [localStorage.getItem('socratiq_byok_persisted_v1'), localStorage.getItem('userSettings'), sessionStorage.getItem('socratiq_byok_session_v1')].map(keyIn).join(),
          status: field('#study-model-status')?.textContent,
          waiting: messages.includes('Your current settings stay active'),
        });
      }
      const { provider, enabled } = JSON.parse(localStorage.getItem('userSettings')).customAPI;
      const result = { results, choice: `${provider} ${enabled}`, model: field('#api-model').value, endpoint: field('#api-endpoint').value };
      host.remove();
      return result;
    }, { saveLocally, steps, connected, module: byokModule });

    for (const saveLocally of [true, false]) {
      const stored = saveLocally ? 'old,none,old' : 'none,none,old';
      const current = { study: 'api.anthropic.com old', reader: 'anthropic old', form: `anthropic old ${saveLocally}`, stored, status: 'Connected: Anthropic Claude (claude-haiku-5-5)', waiting: false };
      const unfinished = provider => ({ ...current, form: `${provider} none false`, waiting: true });
      const check = async (label, steps, expected, end = {}) => {
        const { results, ...last } = await scenario(saveLocally, steps);
        assert.deepEqual(results, [current, ...expected], `${label}, remembered: ${saveLocally}`);
        for (const [name, value] of Object.entries(end)) assert.equal(last[name], value, label);
      };
      const restored = { model: 'claude-haiku-5-5', endpoint: 'https://api.anthropic.com/v1/messages' };
      const anotherHost = 'https://constructed.invalid/v1/messages';

      await check('close an unfinished switch', [['#ai-provider', 'openai'], ['#api-model', 'typed'], ['#show-answers'], ['close']],
        [unfinished('openai'), unfinished('openai'), { ...unfinished('openai'), waiting: false }, current], restored);
      await check('choose the old provider again', [['#ai-provider', 'openai'], ['#ai-provider', 'anthropic']], [unfinished('openai'), current], restored);
      await check('return to the old address', [['#api-endpoint', anotherHost], ['#api-endpoint', restored.endpoint]], [unfinished('anthropic'), current], restored);
      await check('an http address drops the key', [['#api-endpoint', restored.endpoint.replace('https', 'http')], ['close']], [unfinished('anthropic'), current], restored);
      await check('a key the provider would not issue changes nothing', [['#ai-provider', 'openai'], ['#api-key', 'not-a-key'], ['close']],
        [unfinished('openai'), { ...unfinished('openai'), waiting: false }, current], restored);
      await check('a blank provider keeps a key pasted before its address', [['#ai-provider', ''], ['#api-key', 'new'], ['#api-endpoint', anotherHost], ['close']],
        [unfinished(''), { ...unfinished(''), form: ' new false' }, { ...unfinished(''), form: ' new false' }, current], restored);

      const switched = { study: 'api.openai.com new', reader: 'openai new', form: 'openai new false', stored: 'none,none,new', status: 'Connected: OpenAI (gpt-6-luna)', waiting: false };
      await check('a session-only replacement key is not stored', [['#ai-provider', 'openai'], ['#api-key', 'new'], ['#show-answers'], ['close']],
        [unfinished('openai'), switched, switched, switched]);
      await check('a replacement key is remembered only on request', [['#ai-provider', 'openai'], ['#api-key', 'new'], ['#save-locally']],
        [unfinished('openai'), switched, { ...switched, form: 'openai new true', stored: 'new,none,new' }]);
      await check('a local service needs no key', [['#ai-provider', 'ollama']],
        [{ study: 'localhost:11434 none', reader: 'ollama none', form: 'ollama none false', stored: 'none,none,none', status: 'Connected: Ollama (gemma3:4b)', waiting: false }]);

      const off = { study: 'mlsysbook.ai none', reader: 'shared', stored: 'none,none,none', status: 'Free shared model' };
      await check('turning personal AI off removes every copy of the key', [['#custom-api-toggle'], ['#custom-api-toggle'], ['close']],
        [{ ...off, form: 'anthropic none false', waiting: false }, { ...off, form: 'anthropic none false', waiting: true }, { ...off, form: 'anthropic none false', waiting: false }]);

      // This tab keeps its own session copy, but nothing writes the key back to shared storage.
      const cleared = { ...current, stored: 'none,none,old' };
      await check('a key cleared in another tab', [['other tab'], ['#show-answers'], ['#api-model', 'claude-haiku-5-5 ']],
        [cleared, cleared, { ...cleared, form: 'anthropic old false', status: 'Connected: Anthropic Claude (claude-haiku-5-5 )' }]);
      await check('a service chosen after another tab turned personal AI off', [['other tab'], ['#ai-provider', 'openai'], ['#api-key', 'new']],
        [cleared, { ...cleared, form: 'openai none false', waiting: true }, switched], { choice: 'openai true' });
      // A newer key that another tab remembered survives edits here.
      const newer = { ...current, stored: 'new,none,old' };
      const edited = { ...newer, form: 'anthropic old false', status: 'Connected: Anthropic Claude (typed)' };
      await check('another tab remembered a newer key', [['other tab', 'new'], ['#api-model', 'typed'], ['#show-answers']], [newer, edited, edited]);

      const adopted = { study: 'api.openai.com new', reader: 'openai new', form: 'openai new true', stored: 'new,none,none', status: 'Connected: OpenAI (gpt-6-luna)', waiting: false };
      await check('erasing this key uses the service another tab remembered', [['other tab', 'new'], ['#api-key', '']], [newer, adopted]);

      const erased = { study: 'none', reader: 'anthropic none', form: 'anthropic none false', stored: 'none,none,none', status: 'Anthropic Claude needs its API key', waiting: false };
      await check('an erased key stays erased', [['#api-key', ''], ['close']], [erased, erased]);
      await check('another tab remembers a key after this one is erased', [['#api-key', ''], ['other tab', 'new'], ['other tab']], [erased, adopted, erased]);

      const local = { study: 'localhost:1234 none', reader: 'openai none', form: 'openai none false', stored: 'none,none,none', status: 'Connected: OpenAI (gpt-6-luna)', waiting: false };
      await check('a local address needs no key for any provider', [['#ai-provider', 'openai'], ['#api-key', 'new'], ['#api-endpoint', 'http://localhost:1234/v1/chat/completions'], ['close']],
        [unfinished('openai'), switched, local, local]);
    }
    // Open Study Tools follow another tab, unless they hold a key of their own as above.
    const shared = { study: 'mlsysbook.ai none', reader: 'shared', form: ' none false', stored: 'none,none,none', status: 'Free shared model', waiting: false };
    const joined = { study: 'api.openai.com new', reader: 'openai new', form: 'openai new true', stored: 'new,none,none', status: 'Connected: OpenAI (gpt-6-luna)', waiting: false };
    assert.deepEqual((await scenario(false, [['other tab', 'new'], ['other tab'], ['#custom-api-toggle'], ['#custom-api-toggle'], ['other tab', 'new']], false)).results,
      [shared, joined, shared, { ...shared, form: 'google-gemini none false', waiting: true }, { ...shared, form: 'google-gemini none false' }, joined]);
    await otherTab.close();

    // A cut-off reported by the provider is not a network failure.
    const followUps = ['What is constructed?', 'Why is it constructed?', 'Who constructed it?'].join('\n');
    let partialAnswer;
    const cutOff = () => [{ choices: [{ delta: { content: partialAnswer } }] }, { choices: [{ delta: {}, finish_reason: 'length' }] }];
    const quiz = JSON.stringify({ questions: [{ question: 'Constructed paid question', answers: [{ text: 'A', correct: true }, { text: 'B', correct: false }] }] });
    const quizEndings = [{ message: { content: quiz }, finish_reason: 'length' }, { message: { content: null, refusal: 'Declined' }, finish_reason: 'stop' }];
    let quizRequests = 0;
    await page.route('https://api.openai.com/**', route => {
      const headers = { 'access-control-allow-origin': '*', 'access-control-allow-headers': '*' };
      if (route.request().method() !== 'POST') return route.fulfill({ headers });
      if (route.request().postDataJSON().stream) return route.fulfill({ contentType: 'text/event-stream', headers, body: cutOff().map(event => `data: ${JSON.stringify(event)}\n\n`).join('') });
      return route.fulfill({ headers, json: { choices: [quizEndings[quizRequests++ % 2]] } });
    });
    // The note stays in the answer itself and in its copied text, wherever the text stopped.
    const lastAnswer = () => page.evaluate(() => [...document.querySelectorAll('*')].flatMap(element => [...element.shadowRoot?.querySelectorAll('#message-container .markdown-preview-container') ?? []]).at(-1)?.textContent || '');
    const lastCopy = () => page.evaluate(() => [...document.querySelectorAll('*')].flatMap(element => [...element.shadowRoot?.querySelectorAll('#message-container [data-markdown]') ?? []]).at(-1)?.dataset.markdown || '');
    for (const type of ['query', 'general']) for (const [name, rest] of [['plain', ''], ['delimited', `\n\n%%%\n\n${followUps}`], ['undelimited', `\n\n${followUps}`], ['unfinished', '\n\n%%%\n\nWhat is constr'], ['open image', '\n\n![Half of an image descr'], ['question list', '\n\n' + Array.from({ length: 6 }, (_, i) => `Practice question ${i + 1}?`).join('\n')]]) {
      partialAnswer = `Constructed ${type} ${name} answer.${rest}`;
      await page.evaluate(type => {
        window.customAPISettings = { enabled: true, provider: 'openai', endpoint: 'https://api.openai.com/v1/chat/completions', model: 'gpt-6-luna', apiKey: 'sk-constructed-second-key', saveLocally: false };
        window.dispatchEvent(new CustomEvent('aiActionCompleted', { detail: { type, text: 'Constructed cut-off question' } }));
      }, type);
      let answer = '';
      for (let attempt = 0; attempt < 50 && !(answer.includes(`Constructed ${type} ${name} answer.`) && /stopped before the answer|unable to connect/.test(answer)); attempt++) {
        await page.waitForTimeout(100);
        answer = await lastAnswer();
      }
      assert.match(answer, new RegExp(`Constructed ${type} ${name} answer\\.`));
      assert.match(answer, /Your AI provider stopped before the answer was complete/, `${type} ${name}`);
      for (let attempt = 0; attempt < 50 && !(await lastCopy()).includes(`Constructed ${type} ${name} answer.`); attempt++) await page.waitForTimeout(100);
      assert.match((await lastCopy()).split('%%%')[0], /\n> Your AI provider stopped before the answer was complete/, `copied ${type} ${name}`);
      assert.doesNotMatch(answer, /unable to connect|Related Content Found/);
      const boxes = await page.evaluate(() => [...document.querySelectorAll('*')].flatMap(element => [...element.shadowRoot?.querySelectorAll('#message-container .markdown-preview-container') ?? []]).at(-1).querySelectorAll('.user-input-resubmit .editable-text').length);
      assert.equal(boxes, 1, `question box for ${type} ${name}`);
      if (name === 'delimited') assert.match(answer, /Who constructed it\?/);
    }
    await page.route('https://generativelanguage.googleapis.com/**', route => {
      const headers = { 'access-control-allow-origin': '*', 'access-control-allow-headers': '*' };
      if (route.request().method() !== 'POST') return route.fulfill({ headers });
      quizRequests++;
      return route.fulfill({ headers, json: { promptFeedback: { blockReason: 'SAFETY' } } });
    });
    // One quiz request each for a cut-off, a refusal and a blocked prompt: a retry would charge the reader again.
    for (const sent of [1, 2, 3]) {
      if (sent === 3) await page.evaluate(() => { window.customAPISettings = { ...window.customAPISettings, provider: 'google-gemini', endpoint: 'https://generativelanguage.googleapis.com/v1beta', model: 'gemini-3.5-flash-lite' }; });
      await page.evaluate(() => window.dispatchEvent(new CustomEvent('aiActionCompleted', { detail: { type: 'quiz', title: 'Constructed quiz', text: 'Encryption protects constructed data. A constructed key controls access to the protected data.' } })));
      for (let attempt = 0; attempt < 100 && quizRequests < sent; attempt++) await page.waitForTimeout(100);
      await page.waitForTimeout(2500);
      assert.equal(quizRequests, sent);
    }
    // A quiz request that fails is repeated only at the service that failed.
    const personal = { enabled: true, provider: 'openai', endpoint: 'https://api.openai.com/v1/chat/completions', model: 'gpt-6-luna', apiKey: 'sk-constructed-second-key', saveLocally: false };
    const off = { ...personal, enabled: false, apiKey: '' };
    let asked = [], changeTo = null;
    const busy = name => async route => {
      const headers = { 'access-control-allow-origin': '*', 'access-control-allow-headers': '*' };
      if (route.request().method() !== 'POST') return route.fulfill({ headers });
      asked.push(name);
      if (changeTo) await page.evaluate(next => { window.customAPISettings = next; }, changeTo);
      return route.fulfill({ status: 429, headers, json: { error: { message: 'Constructed limit' } } });
    };
    await page.route('https://api.openai.com/**', busy('personal'));
    await page.route('https://mlsysbook.ai/api/socratiq/ai**', busy('shared'));
    for (const [from, to, expected] of [[personal, null, ['personal', 'personal', 'personal']], [personal, off, ['personal']], [off, personal, ['shared']]]) {
      asked = []; changeTo = to;
      await page.evaluate(next => { window.customAPISettings = next; }, from);
      await page.evaluate(() => window.dispatchEvent(new CustomEvent('aiActionCompleted', { detail: { type: 'quiz', title: 'Constructed quiz', text: 'Encryption protects constructed data. A constructed key controls access to the protected data.' } })));
      await page.waitForTimeout(4500);
      assert.deepEqual(asked, expected);
    }
    const readerClear = await page.evaluate(async () => {
      const { SettingsManager } = await import('/js/components/settings/settings.js');
      const { htmlContent } = await import('/indexHtml.js');
      const { saveByokConfig, clearByokConfig } = await import(performance.getEntriesByType('resource').map(entry => entry.name).find(name => name.includes('byok-provider.js')));
      saveByokConfig({ enabled: true, provider: 'anthropic', apiKey: 'sk-ant-constructed-cleared-key', saveLocally: true });
      const host = document.createElement('div');
      const root = host.attachShadow({ mode: 'open' });
      root.innerHTML = htmlContent;
      document.body.append(host);
      const manager = new SettingsManager(root);
      manager.init();
      const loaded = manager.settings.customAPI.apiKey;
      clearByokConfig();
      manager.updateSlider(1);
      host.remove();
      return [loaded, localStorage.getItem('userSettings').includes('constructed-cleared-key'), manager.settings.customAPI.apiKey];
    });
    assert.deepEqual(readerClear, ['sk-ant-constructed-cleared-key', false, '']);
    const imports = await page.evaluate(async () => {
      const { FlashcardStore } = await import('/js/components/spaced_repetition/flashcard-store.js');
      const { getDBInstance } = await import('/js/libs/utils/indexDb.js');
      const handler = new FlashcardStore();
      const manager = await getDBInstance();
      const snapshot = async () => {
        const result = {};
        for (const name of ['chapters', 'cards', 'card_tags', 'current_chapter']) result[name] = await new Promise((resolve, reject) => { const request = manager.db.transaction(name, 'readonly').objectStore(name).getAll(); request.onsuccess = () => resolve(request.result); request.onerror = () => reject(request.error); });
        return JSON.stringify(result);
      };
      const data = { chapter_card_sets: [{ chapter: 876, title: 'Constructed import deck', cards: [{ id: 'constructed-import', question: 'Constructed import question', answer: 'Constructed import answer', tags: ['constructed'], compatibility: 'keep' }] }] };
      await handler.mergeImportedData(data);
      data.chapter_card_sets[0].cards[0].tags = ['constructed-replacement'];
      await handler.mergeImportedData(data);
      const before = await snapshot();
      let rejected = false;
      try { await handler.mergeImportedData({ chapter_card_sets: [data.chapter_card_sets[0], { chapter: 877, cards: [null] }] }); } catch { rejected = true; }
      const after = await snapshot();
      const originalPut = IDBObjectStore.prototype.put;
      let puts = 0;
      IDBObjectStore.prototype.put = function(...args) {
        if (this.name === 'cards' && ++puts === 2) throw new Error('Constructed write failure');
        return originalPut.apply(this, args);
      };
      let writeRejected = false;
      try { await handler.mergeImportedData({ chapter_card_sets: [{ chapter: 879, cards: [{ id: 'constructed-rollback-1', question: 'Q', answer: 'A' }, { id: 'constructed-rollback-2', question: 'Q2', answer: 'A2' }] }] }); } catch { writeRejected = true; }
      IDBObjectStore.prototype.put = originalPut;
      await new Promise(resolve => setTimeout(resolve, 100));
      return { rejected, unchanged: before === after, writeRejected, rolledBack: before === await snapshot(), snapshot: JSON.parse(after) };
    });
    assert.equal(imports.rejected, true);
    assert.equal(imports.unchanged, true);
    assert.equal(imports.writeRejected, true);
    assert.equal(imports.rolledBack, true);
    const card = imports.snapshot.cards.find(card => card.id === 'constructed-import');
    assert.equal(card.chapter, 876);
    assert.equal(card.compatibility, 'keep');
    assert.deepEqual(imports.snapshot.card_tags.filter(tag => tag.card_id === card.id).map(tag => tag.tag), ['constructed-replacement']);
    assert.equal(imports.snapshot.chapters.find(chapter => chapter.chapter === 876).title, 'Constructed import deck');
    await page.screenshot({ path: new URL('legacy-settings-desktop.png', receipt).pathname, fullPage: false });
    await page.evaluate(async () => {
      const { getDBInstance } = await import('/js/libs/utils/indexDb.js');
      const manager = await getDBInstance();
      await new Promise((resolve, reject) => {
        const tx = manager.db.transaction('tinyMLDB_chats', 'readwrite');
        tx.objectStore('tinyMLDB_chats').put({ id: 'constructed-title', title: '<img src=x onerror="window.constructedTitleInjected=true">Constructed title' });
        tx.oncomplete = () => resolve(); tx.onerror = () => reject(tx.error);
      });
    });
    await page.evaluate(async () => {
      const { injectLoad_chats, setupModal_loadchats } = await import('/js/components/settings/previous_conversations.js');
      const host = document.createElement('div'); host.id = 'constructed-history-fixture';
      const root = host.attachShadow({ mode: 'open' });
      root.innerHTML = '<button id="new-chat-btn">Constructed history</button><div id="load_chats"></div>';
      document.body.append(host);
      const widgetRoot = document.querySelector('#socratiq-shadow-host')?.shadowRoot;
      const sourceRoot = widgetRoot || [...document.querySelectorAll('*')].map(element => element.shadowRoot).find(candidate => candidate?.querySelector('#message-container'));
      if (sourceRoot) { root.adoptedStyleSheets = sourceRoot.adoptedStyleSheets; sourceRoot.querySelectorAll('style').forEach(style => root.append(style.cloneNode(true))); }
      injectLoad_chats(root); setupModal_loadchats(root);
      root.querySelector('#new-chat-btn').click();
    });
    await page.locator('[id="chat-constructed-title"]').waitFor({ state: 'attached' });
    assert.equal(await page.locator('[id="chat-constructed-title"] img').count(), 0);
    assert.ok((await page.locator('[id="chat-constructed-title"]').textContent()).includes('<img src=x'));
    assert.equal(await page.evaluate(() => Boolean(window.constructedTitleInjected)), false);
    assert.deepEqual(errors, []);
    await page.screenshot({ path: new URL('history-title-desktop.png', receipt).pathname, fullPage: false });
    await writeFile(new URL('browser-results.json', receipt), JSON.stringify({ settings, imports, historyTitleRenderedAsText: true, pageErrors: errors }, null, 2));
  } finally { await browser?.close(); server.kill(); }
});
