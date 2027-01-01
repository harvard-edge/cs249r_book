// Constructed transport responses and keys: no provider is contacted.
import test from 'node:test';
import assert from 'node:assert/strict';
import { createExplanationRequest } from '../src/reader/transport.mjs';
import {
  BYOK_PERSISTED_KEY,
  BYOK_PROVIDERS,
  BYOK_SESSION_KEY,
  buildByokRequest,
  byokNeedsKey,
  clearByokConfig,
  completeOpenRouterPKCE,
  isByokCleared,
  keepsStoredKey,
  parseByokEvent,
  readActiveByokConfig,
  saveByokConfig,
} from '../src/shared/byok-provider.js';
import { CustomAPIAdapter } from '../src/study/js/libs/agents/custom-api-adapter.js';
import { serviceName, tryMultipleProvidersSingle, tryMultipleProvidersStream } from '../src/study/js/libs/agents/cloudflareAgent.js';

const KEY = 'constructed-key';
const messages = [{ role: 'system', content: 'Policy' }, { role: 'user', content: 'Question' }];
const makeStore = (entries = {}) => {
  const map = new Map(Object.entries(entries));
  return { getItem: k => map.get(k) ?? null, setItem: (k, v) => map.set(k, String(v)), removeItem: k => map.delete(k) };
};
const studyConfig = record => {
  globalThis.window = undefined;
  globalThis.localStorage = makeStore({ userSettings: JSON.stringify({ customAPI: record }) });
  const { model, apiKey } = CustomAPIAdapter.getCustomAPIConfig(CustomAPIAdapter.getRuntimeSettings());
  return [model, apiKey];
};
// Drain a Study Tools stream, keeping what the learner saw and any failure.
const studyStream = async (provider, body) => {
  let seen = '';
  try {
    for await (const chunk of CustomAPIAdapter._parseStreamingResponse(new Response(body), provider)) seen += chunk;
  } catch (error) { return { seen, error }; }
  return { seen };
};
const readerBody = (provider, model) => {
  const { messages: sent, system, ...body } = JSON.parse(buildByokRequest({ config: { enabled: true, provider, model, apiKey: KEY }, messages }).body);
  return body;
};
const studyBody = (provider, model, streaming = true) => {
  const { messages: sent, system, ...body } = CustomAPIAdapter._formatRequestForProvider(messages, { provider, model, endpoint: BYOK_PROVIDERS[provider === 'open-router' ? 'openrouter' : provider].endpoint }, streaming);
  return body;
};
const sse = events => new Response(events.map(event => `data: ${JSON.stringify(event)}\n\n`).join(''), { headers: { 'content-type': 'text/event-stream' } });

const originals = { fetch: globalThis.fetch, localStorage: globalThis.localStorage, window: globalThis.window };
test.afterEach(() => {
  clearByokConfig({ sessionStore: makeStore(), localStore: makeStore() });
  Object.assign(globalThis, originals);
});

test('each provider offers its current models', () => {
  const offered = Object.fromEntries(Object.values(BYOK_PROVIDERS).map(spec => [spec.id, [...spec.presetModels]]));
  assert.deepEqual(offered, {
    openrouter: ['google/gemini-3.5-flash-lite', 'google/gemini-3.8-flash', 'anthropic/claude-sonnet-5.6', 'anthropic/claude-haiku-5.5', 'openai/gpt-6-luna'],
    'google-gemini': ['gemini-3.5-flash-lite', 'gemini-3.8-flash'],
    anthropic: ['claude-sonnet-5-6', 'claude-haiku-5-5'],
    openai: ['gpt-6-luna'],
    groq: ['openai/gpt-oss-120b', 'openai/gpt-oss-20b'],
    atlascloud: ['deepseek-ai/deepseek-v4.1-flash', 'zai-org/glm-5.3-flash'],
    ollama: ['gemma3:4b', 'gemma3:1b', 'gemma3:270m'],
  });
  for (const spec of Object.values(BYOK_PROVIDERS)) assert.equal(spec.defaultModel, spec.presetModels[0]);
});

test('reader requests give built-in models low effort and room to think', () => {
  const expected = [
    ['anthropic', 'claude-sonnet-5-6', { max_tokens: 6144, output_config: { effort: 'low' } }],
    ['anthropic', 'claude-haiku-5-5', { max_tokens: 6144, output_config: { effort: 'low' } }],
    ['google-gemini', 'gemini-3.5-flash-lite', { max_tokens: 6144, reasoning_effort: 'minimal' }],
    ['google-gemini', 'gemini-3.8-flash', { max_tokens: 6144, reasoning_effort: 'low' }],
    ['openai', 'gpt-6-luna', { max_completion_tokens: 2048, reasoning_effort: 'none' }],
    ['openrouter', 'google/gemini-3.5-flash-lite', { max_tokens: 6144, reasoning_effort: 'minimal' }],
    ['openrouter', 'google/gemini-3.8-flash', { max_tokens: 6144, reasoning_effort: 'low' }],
    ['openrouter', 'anthropic/claude-sonnet-5.6', { max_tokens: 6144, reasoning_effort: 'low' }],
    ['openrouter', 'anthropic/claude-haiku-5.5', { max_tokens: 6144, reasoning_effort: 'low' }],
    ['openrouter', 'openai/gpt-6-luna', { max_tokens: 2048, reasoning_effort: 'none' }],
    ['groq', 'openai/gpt-oss-120b', { max_tokens: 2048 }],
    ['groq', 'openai/gpt-oss-20b', { max_tokens: 2048 }],
    ['atlascloud', 'deepseek-ai/deepseek-v4.1-flash', { max_tokens: 2048 }],
    ['atlascloud', 'zai-org/glm-5.3-flash', { max_tokens: 2048 }],
    ['ollama', 'gemma3:4b', { max_tokens: 2048 }],
    ['ollama', 'gemma3:1b', { max_tokens: 2048 }],
    ['ollama', 'gemma3:270m', { max_tokens: 2048 }],
  ];
  for (const [provider, model, fields] of expected) {
    assert.deepEqual(readerBody(provider, model), { model, stream: true, ...fields }, model);
  }
  const covered = expected.map(([provider, model]) => `${provider} ${model}`).sort();
  assert.deepEqual(covered, Object.values(BYOK_PROVIDERS).flatMap(spec => spec.presetModels.map(model => `${spec.id} ${model}`)).sort());
});

test('a model the reader typed keeps its earlier limit and gets no effort level', () => {
  assert.deepEqual(readerBody('openai', 'gpt-4o'), { model: 'gpt-4o', stream: true, max_completion_tokens: 2048 });
  assert.deepEqual(readerBody('google-gemini', 'typed-model'), { model: 'typed-model', stream: true, max_tokens: 2048 });
  assert.deepEqual(readerBody('anthropic', 'claude-haiku-4-5'), { model: 'claude-haiku-4-5', stream: true, max_tokens: 2048 });
});

test('Study Tools requests send no temperature to hosted providers', () => {
  assert.deepEqual(studyBody('anthropic', 'claude-sonnet-5-6'), { model: 'claude-sonnet-5-6', max_tokens: 6144, output_config: { effort: 'low' }, stream: true });
  assert.deepEqual(studyBody('anthropic', 'claude-haiku-4-5'), { model: 'claude-haiku-4-5', max_tokens: 2048, stream: true });
  assert.deepEqual(studyBody('google-gemini', 'gemini-3.5-flash-lite'), { model: 'gemini-3.5-flash-lite', reasoning_effort: 'minimal', stream: true });
  assert.deepEqual(studyBody('google-gemini', 'gemini-3.8-flash'), { model: 'gemini-3.8-flash', reasoning_effort: 'low', stream: true });
  assert.deepEqual(studyBody('openai', 'gpt-6-luna', false), { model: 'gpt-6-luna', reasoning_effort: 'none', stream: false });
  assert.deepEqual(studyBody('open-router', 'anthropic/claude-sonnet-5.6'), { model: 'anthropic/claude-sonnet-5.6', reasoning_effort: 'low', stream: true });
  assert.deepEqual(studyBody('groq', 'openai/gpt-oss-120b'), { model: 'openai/gpt-oss-120b', stream: true });
});

test('native Gemini requests set the documented thinking level for built-in models only', () => {
  const endpoint = 'https://generativelanguage.googleapis.com/v1beta/';
  for (const [model, thinkingLevel] of [['gemini-3.5-flash-lite', 'minimal'], ['gemini-3.8-flash', 'low'], ['typed-model']]) {
    const expected = thinkingLevel && { thinkingConfig: { thinkingLevel } };
    const config = { enabled: true, provider: 'google-gemini', model, endpoint, apiKey: KEY };
    assert.deepEqual(JSON.parse(buildByokRequest({ config, messages }).body).generationConfig, expected);
    assert.deepEqual(CustomAPIAdapter._formatRequestForProvider(messages, config).generationConfig, expected);
  }
});

test('a built-in name on a custom or local endpoint gets no effort level or extra room', () => {
  const body = (provider, model, endpoint) => {
    const { messages: sent, prompt, system, options, ...rest } = CustomAPIAdapter._formatRequestForProvider(messages, { provider, model, endpoint });
    return rest;
  };
  assert.deepEqual(body('openai', 'gpt-6-luna', 'https://constructed.invalid/v1/chat'), { model: 'gpt-6-luna', stream: true });
  assert.deepEqual(body('anthropic', 'claude-sonnet-5-6', 'https://constructed.invalid/v1/messages'), { model: 'claude-sonnet-5-6', max_tokens: 2048, stream: true });
  assert.deepEqual(body('ollama', 'gpt-6-luna', 'http://localhost:11434/v1/chat/completions'), { model: 'gpt-6-luna', stream: true });
  assert.deepEqual(readerBody('ollama', 'gpt-6-luna'), { model: 'gpt-6-luna', stream: true, max_tokens: 2048 });
});

test('Ollama requests and answers follow the endpoint path', async () => {
  const format = endpoint => CustomAPIAdapter._formatRequestForProvider(messages, { provider: 'ollama', model: 'gemma3:4b', endpoint });
  const native = format('http://localhost:11434/api/generate');
  assert.deepEqual([native.prompt, native.system, native.messages], ['Question', 'Policy', undefined]);
  assert.deepEqual(native.options, { temperature: 0.2, num_predict: 2048, num_ctx: 16384 });
  const compatible = format('http://localhost:11434/v1/chat/completions');
  assert.deepEqual([compatible.prompt, compatible.messages], [undefined, messages]);
  const chat = [{ choices: [{ delta: { content: 'Local' } }] }, { choices: [{ delta: {}, finish_reason: 'stop' }] }];
  assert.equal((await studyStream('ollama', chat.map(event => `data: ${JSON.stringify(event)}\n\n`).join('') + 'data: [DONE]\n\n')).seen, 'Local');
});

test('Study Tools reads its defaults from the shared provider list', () => {
  for (const spec of Object.values(BYOK_PROVIDERS)) {
    const provider = spec.id === 'openrouter' ? 'open-router' : spec.id;
    assert.equal(CustomAPIAdapter.getCustomAPIConfig({ customAPI: { provider, endpoint: spec.endpoint } }).model, spec.defaultModel);
  }
});

const moved = [
  ['google-gemini', 'gemini-2.5-flash', 'gemini-3.5-flash-lite'],
  ['google-gemini', 'gemini-2.5-pro', 'gemini-3.8-flash'],
  ['anthropic', 'claude-sonnet-4-20250514', 'claude-sonnet-5-6'],
  ['anthropic', 'claude-3-sonnet-20240229', 'claude-sonnet-5-6'],
  ['anthropic', 'claude-3-5-haiku-latest', 'claude-haiku-5-5'],
  ['openai', 'gpt-4.1', 'gpt-6-luna'],
  ['openai', 'gpt-4.1-mini', 'gpt-6-luna'],
  ['openai', 'gpt-3.5-turbo', 'gpt-6-luna'],
  ['groq', 'llama-3.3-70b-versatile', 'openai/gpt-oss-120b'],
  ['groq', 'llama-3.1-8b-instant', 'openai/gpt-oss-20b'],
  ['openrouter', 'google/gemini-2.5-flash', 'google/gemini-3.5-flash-lite'],
  ['openrouter', 'anthropic/claude-sonnet-4', 'anthropic/claude-sonnet-5.6'],
  ['openrouter', 'openai/gpt-4.1-mini', 'openai/gpt-6-luna'],
];
const kept = [
  ['openrouter', 'meta-llama/llama-4-scout:free'],
  ['openai', 'llama-3.3-70b-versatile'],
  ['ollama', 'gpt-4.1-mini'],
  ['google-gemini', 'gemini-2.5-flash-lite'],
  ['anthropic', 'claude-sonnet-4-6'],
  ['openai', 'gpt-4.1-custom'],
  ['ollama', 'constructor'],
];

test('a saved retired model moves to its replacement and nothing else changes', () => {
  for (const [provider, model, replacement = model] of [...moved, ...kept]) {
    assert.ok(replacement === model || BYOK_PROVIDERS[provider].presetModels.includes(replacement), replacement);
    const record = { version: 1, enabled: true, provider, model, endpoint: BYOK_PROVIDERS[provider].endpoint, apiKey: KEY, saveLocally: true, authMethod: 'manual' };
    const { version, ...config } = record;
    for (const [sessionStore, localStore] of [
      [makeStore({ [BYOK_SESSION_KEY]: JSON.stringify(record) }), makeStore()],
      [makeStore(), makeStore({ [BYOK_PERSISTED_KEY]: JSON.stringify(record) })],
      [makeStore(), makeStore({ userSettings: JSON.stringify({ customAPI: record }) })],
    ]) {
      assert.deepEqual(readActiveByokConfig({ sessionStore, localStore }), { ...config, model: replacement });
    }
    assert.deepEqual(studyConfig(record), [replacement, KEY]);
  }
});

test('a retired name on a custom endpoint is not a retired model', () => {
  assert.deepEqual(studyConfig({ enabled: true, provider: 'openai', model: 'gpt-4.1', endpoint: 'https://constructed.invalid/v1/chat', apiKey: KEY, saveLocally: true }), ['gpt-4.1', KEY]);
});

test('a retired name saved again after migration stays', () => {
  const sessionStore = makeStore();
  const localStore = makeStore({ userSettings: '{}' });
  const model = 'llama-3.3-70b-versatile';
  saveByokConfig({ enabled: true, provider: 'groq', model, apiKey: KEY, saveLocally: true }, { sessionStore, localStore });
  assert.equal(readActiveByokConfig({ sessionStore, localStore }).model, model);
  assert.equal(readActiveByokConfig({ sessionStore: makeStore(), localStore }).model, model);
  assert.equal(readerBody('groq', model).model, model);
  assert.deepEqual(studyConfig(JSON.parse(localStore.getItem('userSettings')).customAPI), [model, KEY]);
});

test('migrating a session-only record writes nothing', () => {
  const writes = [];
  const watch = store => Object.assign(store, { setItem: (...entry) => writes.push(entry) });
  const record = JSON.stringify({ version: 1, enabled: true, provider: 'anthropic', model: 'claude-sonnet-4-20250514', apiKey: KEY, saveLocally: false });
  const sessionStore = watch(makeStore({ [BYOK_SESSION_KEY]: record }));
  const localStore = globalThis.localStorage = watch(makeStore({ userSettings: '{}' }));
  assert.equal(readActiveByokConfig({ sessionStore, localStore }).model, 'claude-sonnet-5-6');
  assert.deepEqual(writes, []);
});

const ask = events => {
  saveByokConfig({ enabled: true, provider: 'anthropic', apiKey: KEY }, { sessionStore: makeStore(), localStore: makeStore() });
  return createExplanationRequest({ fetchImpl: async () => sse(events) })({ source: { quote: 'Passage' }, question: 'Explain this.' });
};
const thinking = { type: 'content_block_delta', delta: { type: 'thinking_delta', thinking: 'Private reasoning' } };
const text = value => ({ type: 'content_block_delta', delta: { type: 'text_delta', text: value } });
const stop = stop_reason => [{ type: 'message_delta', delta: { stop_reason } }, { type: 'message_stop' }];

test('the reader hides thinking and reports a cut-off Claude answer', async () => {
  assert.equal(await ask([thinking, text('Answer.'), ...stop('end_turn')]), 'Answer.');
  await assert.rejects(ask([thinking, ...stop('max_tokens')]), /cut off before it finished/);
  await assert.rejects(ask([text('Partial'), ...stop('max_tokens')]), error => /cut off/.test(error.message) && error.partialAnswer === 'Partial');
  await assert.rejects(ask([text('Partial'), ...stop('model_context_window_exceeded')]), /cut off/);
  await assert.rejects(ask([text('Partial'), { type: 'error', error: { type: 'overloaded_error', message: 'Overloaded' } }]), /Overloaded/);
  await assert.rejects(ask([text('Partial')]), /ended before the answer was complete/);
  for (const events of [[thinking, ...stop('refusal')], [text('Partial'), ...stop('refusal')]]) {
    await assert.rejects(ask(events), error => /^Your AI provider declined/.test(error.message) && error.partialAnswer === undefined);
  }
});

const geminiEvent = (finishReason, ...parts) => ({ candidates: [{ content: { parts }, ...(finishReason ? { finishReason } : {}) }] });

test('native Gemini answers join every text part and leave thoughts out', () => {
  const answer = geminiEvent('STOP', { text: 'Private', thought: true }, { text: 'One ' }, { text: 'two' });
  assert.deepEqual(parseByokEvent(JSON.stringify(answer), 'gemini-native'), { content: 'One two', finishReason: 'stop', done: true });
  assert.equal(CustomAPIAdapter._extractContentFromStreamingResponse(answer, 'google-gemini'), 'One two');
  assert.equal(CustomAPIAdapter._extractContentFromNonStreamingResponse(answer, 'google-gemini'), 'One two');
  assert.equal(parseByokEvent(JSON.stringify(geminiEvent('SAFETY')), 'gemini-native').finishReason, 'SAFETY');
});

test('a personal key counts as cleared only when every copy is gone', () => {
  const key = JSON.stringify({ apiKey: KEY }), old = JSON.stringify({ theme: 'dark', customAPI: { apiKey: KEY } });
  const stores = () => ({ sessionStore: makeStore({ [BYOK_SESSION_KEY]: key }), localStore: makeStore({ [BYOK_PERSISTED_KEY]: key, userSettings: old }) });
  const working = stores();
  assert.equal(isByokCleared(working), false);
  clearByokConfig(working);
  assert.equal(isByokCleared(working), true);
  assert.equal(JSON.parse(working.localStore.getItem('userSettings')).theme, 'dark');
  for (const name of ['sessionStore', 'localStore']) {
    const blocked = stores();
    blocked[name].setItem = blocked[name].removeItem = () => { throw new Error('Constructed blocked storage'); };
    clearByokConfig(blocked);
    assert.equal(isByokCleared(blocked), false, name);
    // The browser refuses access to the store, or to what is in it.
    assert.equal(isByokCleared({ sessionStore: makeStore(), localStore: makeStore(), [name]: null }), false, name);
    assert.equal(isByokCleared({ sessionStore: makeStore(), localStore: makeStore(),
      [name]: { getItem() { throw new Error('Constructed blocked storage'); } } }), false, name);
  }
});

test('two services on one host have different names, and a name holds no key', () => {
  const name = (path, apiKey = KEY) => {
    globalThis.window = undefined;
    globalThis.localStorage = makeStore({ userSettings: JSON.stringify({ customAPI: {
      enabled: true, provider: 'openai', model: 'constructed', apiKey, saveLocally: true, endpoint: `https://user:secret@constructed.example${path}` } }) });
    return serviceName();
  };
  const names = ['/one/v1', '/two/v1', '/v1?tenant=one', '/v1?tenant=two', '/secret/v1'].map(path => name(path));
  assert.equal(new Set(names).size, names.length);
  assert.equal(name('/one/v1'), names[0]);
  // A gateway can tell its services apart by the key alone.
  names.push(name('/one/v1', 'constructed-other-key'));
  assert.notEqual(names.at(-1), names[0]);
  for (const text of names) assert.match(text, /^openai constructed\.example [0-9a-z]+$/);
});

test('signing in for one session keeps a key that another tab remembers', async () => {
  const localStore = makeStore();
  saveByokConfig({ enabled: true, provider: 'anthropic', apiKey: KEY, saveLocally: true }, { sessionStore: makeStore(), localStore });
  const before = localStore.getItem(BYOK_PERSISTED_KEY);
  const sessionStore = makeStore({ 'socratiq_pkce_state_v1': JSON.stringify({ verifier: 'constructed', createdAt: Date.now() }) });
  const signedIn = await completeOpenRouterPKCE({
    sessionStore, localStore,
    locationObj: { href: 'https://mlsysbook.ai/vol1/chapter/?code=constructed' },
    historyObj: { replaceState() {} },
    fetchImpl: async () => Response.json({ key: 'constructed-session-key' }),
  });
  assert.equal(signedIn.apiKey, 'constructed-session-key');
  assert.equal(localStore.getItem(BYOK_PERSISTED_KEY), before);
  assert.equal(readActiveByokConfig({ sessionStore, localStore }).apiKey, 'constructed-session-key');
});

test('an address with a code is left alone unless a sign-in was started', async () => {
  const replaced = [];
  const result = await completeOpenRouterPKCE({
    sessionStore: makeStore(), localStore: makeStore(),
    locationObj: { href: 'https://mlsysbook.ai/vol1/chapter/?code=page-value&state=page-state' },
    historyObj: { replaceState: (...args) => replaced.push(args) },
    fetchImpl: () => assert.fail('no request'),
  });
  assert.deepEqual([result, replaced], [null, []]);
});

test('Study Tools accepts each normal ending and rejects every other one', async () => {
  const lines = (...events) => events.map(event => `data: ${JSON.stringify(event)}\n\n`).join('');
  const chat = (content, finish_reason = null) => ({ choices: [{ delta: { content }, finish_reason }] });
  const local = (...events) => events.map(event => JSON.stringify(event)).join('\n');
  const complete = [
    ['openai', lines(chat('Text')) + 'data: [DONE]\n\n'],
    ['openai', (lines(chat('Text')) + 'data: [DONE]').replaceAll('\n', '\r\n')],
    ['openai', lines(chat('Text', 'stop'))],
    ['openai', lines(chat('Text', 'stop'), { choices: [], usage: {} }) + 'data: [DONE]\n\n'],
    ['openai', lines(chat('Text', 'stop')).trimEnd()],
    ['open-router', ': OPENROUTER PROCESSING\n\n' + lines(chat('Text', 'stop'), chat('', 'stop'))],
    ['anthropic', lines(text('Text'), ...stop('end_turn'))],
    ['google-gemini', lines(geminiEvent('STOP', { text: 'Text' }))],
    ['openai', 'data: {"choices":[{"delta":{"content":"Text"},\ndata: "finish_reason":"stop"}]}\n\n'],
    ['openai', lines(chat('Text')) + 'data: {"choices":[{"delta":{},\r\ndata: "finish_reason":"stop"}]}'],
    ['openai', (lines(chat('Text'), chat('', 'stop'))).replaceAll('\n\n', '\n')],
    ['ollama', local({ response: 'Text', done: false }, { response: '', done: true }) + '\n'],
    ['ollama', local({ response: 'Text', done: false }, { response: '', done: true, done_reason: 'stop' })],
  ];
  for (const [provider, body] of complete) assert.deepEqual(await studyStream(provider, body), { seen: 'Text' }, body);

  const incomplete = [
    ['openai', lines(chat('Text'))],
    ['openai', lines(chat('Text', 'length')).trimEnd()],
    ['openai', lines(chat('Text', 'content_filter')) + 'data: [DONE]\n\n'],
    ['openai', lines(chat('Text')) + 'data: {"choices":[{"delta":{},\ndata: "finish_reason":"length"}]}\n\ndata: [DONE]\n\n'],
    ['openai', lines(chat('Text'), { choices: [{ delta: { content: null, refusal: 'Declined' } }] }, chat('', 'stop'))],
    ['open-router', lines(chat('Text'), { error: { message: 'Upstream' }, choices: [{ delta: { content: '' }, finish_reason: 'error' }] })],
    // A damaged event may have held part of the answer.
    ['openai', lines(chat('Text')) + 'data: {"choices":[{"delta":{"con\n\n' + lines(chat(' more')) + 'data: [DONE]\n\n'],
    ['openai', lines(chat('Text')) + 'data: {"choices":[{"delta":{"con\ndata: [DONE]\n\n'],
    ['openai', lines(chat('Text')) + 'data: broken json\n\ndata: [DONE]\n\n'],
    ['anthropic', lines(text('Text'))],
    ['anthropic', lines(text('Text'), { type: 'error', error: { type: 'overloaded_error', message: 'Overloaded' } })],
    ['anthropic', lines(text('Text'), ...stop('refusal'))],
    ['anthropic', lines(text('Text'), ...stop('model_context_window_exceeded'))],
    ...['SAFETY', 'RECITATION', 'PROHIBITED_CONTENT', 'MAX_TOKENS'].map(reason => ['google-gemini', lines(geminiEvent(null, { text: 'Text' }), geminiEvent(reason))]),
    ['ollama', local({ response: 'Text', done: false })],
    ['ollama', local({ response: 'Text', done: false }, { response: '', done: true, done_reason: 'length' })],
  ];
  for (const [provider, body] of incomplete) {
    const { seen, error } = await studyStream(provider, body);
    assert.deepEqual([seen, error?.incomplete], ['Text', true], body);
  }
});

test('a personal model that is on never falls back to the shared service', async () => {
  // Ask through the reader and Study Tools, recording every host contacted.
  const contacted = async ({ sessionStore = makeStore(), localStore }) => {
    const hosts = [];
    globalThis.window = undefined;
    globalThis.sessionStorage = sessionStore;
    globalThis.localStorage = localStore;
    globalThis.fetch = async url => { hosts.push(new URL(url).host); return new Response('', { status: 500 }); };
    globalThis.__SOCRATIQ_BYOK_SESSION_STORE__ = globalThis.__SOCRATIQ_BYOK_LOCAL_STORE__ = null;
    const messages = [];
    await createExplanationRequest({ fetchImpl: globalThis.fetch })({ source: { quote: 'Passage' }, question: 'Explain this.' }).catch(error => messages.push(error.message));
    await tryMultipleProvidersSingle({ prompt: 'Task' }).catch(error => messages.push(error.message));
    return { hosts, messages };
  };
  const session = globalThis.sessionStorage;
  try {
    const stores = { sessionStore: makeStore(), localStore: makeStore({ userSettings: '{}' }) };
    saveByokConfig({ enabled: true, provider: 'openai', endpoint: 'http://localhost:1234/v1/chat/completions' }, stores);
    assert.deepEqual((await contacted(stores)).hosts, ['localhost:1234', 'localhost:1234']);
    // Without its key a service cannot be used: here, and in a new tab after a session-only key.
    saveByokConfig({ enabled: true, provider: 'openai' }, stores);
    // The second tab opens with no saved Study settings at all.
    const [newTab, unused] = [makeStore({ userSettings: '{}' }), makeStore()];
    for (const localStore of [newTab, unused]) saveByokConfig({ enabled: true, provider: 'openai', apiKey: KEY }, { sessionStore: makeStore(), localStore });
    assert.ok(!unused.getItem('userSettings').includes(KEY));
    for (const incomplete of [stores, { localStore: newTab }, { localStore: unused }]) {
      const { hosts, messages } = await contacted(incomplete);
      assert.deepEqual(hosts, []);
      assert.match(messages[0], /needs its API key/);
      assert.match(messages[1], /Complete your custom API settings/);
    }
    clearByokConfig({ sessionStore: makeStore(), localStore: unused });
    assert.equal(readActiveByokConfig({ sessionStore: makeStore(), localStore: unused }).enabled, false);
    // A model that was never on leaves no record.
    const untouched = makeStore();
    saveByokConfig({ enabled: false }, { sessionStore: makeStore(), localStore: untouched });
    assert.equal(untouched.getItem('userSettings'), null);
  } finally {
    if (session === undefined) delete globalThis.sessionStorage; else globalThis.sessionStorage = session;
  }
});

test('only an address on this computer works without a key', () => {
  const needsKey = (provider, endpoint) => byokNeedsKey({ provider, endpoint, apiKey: '' });
  for (const provider of ['openai', 'ollama']) {
    for (const local of ['http://localhost:1234/v1', 'http://LOCALHOST:1234/v1', 'https://127.0.0.1/v1']) assert.equal(needsKey(provider, local), false, local);
    for (const remote of ['https://constructed.invalid/v1', 'https://localhost:80@constructed.invalid/v1', 'https://localhost.constructed.invalid/v1', 'not a url']) assert.equal(needsKey(provider, remote), true, remote);
  }
  assert.equal(needsKey('ollama', ''), false);
  assert.equal(needsKey('openai', ''), true);
  assert.equal(byokNeedsKey({ provider: 'openai', endpoint: 'https://constructed.invalid/v1', apiKey: KEY }), false);
});

test('only the official OpenAI host gets the newer output limit name', () => {
  const body = endpoint => JSON.parse(buildByokRequest({ config: { enabled: true, provider: 'openai', model: 'typed', endpoint, apiKey: KEY }, messages }).body);
  const [official, local] = [body(BYOK_PROVIDERS.openai.endpoint), body('http://localhost:1234/v1/chat/completions')];
  assert.deepEqual([official.max_completion_tokens, official.max_tokens], [2048, undefined]);
  assert.deepEqual([local.max_completion_tokens, local.max_tokens], [undefined, 2048]);
});

test('the reader sends no key to a server on this computer', () => {
  const headers = (provider, endpoint) => JSON.stringify(buildByokRequest({ config: { enabled: true, provider, model: 'typed', endpoint, apiKey: KEY }, messages }).headers);
  // An older version could save a cloud key with a local address under any provider.
  for (const host of ['http://localhost:1234', 'http://127.0.0.1:1234', 'https://localhost']) {
    for (const [provider, path] of [['openai', '/v1/chat/completions'], ['ollama', '/v1/chat/completions'], ['anthropic', '/v1/messages'], ['google-gemini', '/v1beta']]) {
      assert.ok(!headers(provider, host + path).includes(KEY), `${provider} ${host}`);
    }
  }
  assert.ok(headers('openai', BYOK_PROVIDERS.openai.endpoint).includes(KEY));
});

test('a session-only key never reaches shared storage', () => {
  const sessionStore = makeStore();
  const localStore = makeStore({ userSettings: '{"sliderValue":2}' });
  saveByokConfig({ enabled: true, provider: 'openai', apiKey: KEY, saveLocally: false }, { sessionStore, localStore });
  assert.equal(JSON.parse(sessionStore.getItem(BYOK_SESSION_KEY)).apiKey, KEY);
  assert.equal(localStore.getItem(BYOK_PERSISTED_KEY), null);
  const saved = JSON.parse(localStore.getItem('userSettings'));
  assert.deepEqual([saved.sliderValue, saved.customAPI.provider, saved.customAPI.apiKey], [2, 'openai', '']);
});

test('a remembered key has one place in shared storage', () => {
  const localStore = globalThis.localStorage = makeStore();
  globalThis.window = undefined;
  const save = input => saveByokConfig({ enabled: true, provider: 'openai', apiKey: KEY, saveLocally: true, ...input }, { sessionStore: makeStore(), localStore });
  save();
  assert.ok(!localStore.getItem('userSettings').includes(KEY));
  save({ model: 'typed' }); // The record exists by now.
  assert.ok(!localStore.getItem('userSettings').includes(KEY));
  assert.equal(JSON.parse(localStore.getItem(BYOK_PERSISTED_KEY)).apiKey, KEY);
  globalThis.__SOCRATIQ_BYOK_SESSION_STORE__ = makeStore();
  assert.equal(readActiveByokConfig({ sessionStore: makeStore(), localStore }).apiKey, KEY);
  const { apiKey, model } = CustomAPIAdapter.getRuntimeSettings().customAPI;
  assert.deepEqual([apiKey, model], [KEY, 'typed']);
});

test('empty saved settings record the choice and damaged ones stay as they are', () => {
  const after = userSettings => {
    const localStore = makeStore({ userSettings });
    saveByokConfig({ enabled: true, provider: 'openai', apiKey: KEY }, { sessionStore: makeStore(), localStore });
    return [localStore.getItem('userSettings'), readActiveByokConfig({ sessionStore: makeStore(), localStore }).enabled];
  };
  const [saved, enabled] = after('null');
  assert.deepEqual([JSON.parse(saved).customAPI.provider, enabled], ['openai', true]);
  assert.ok(!saved.includes(KEY));
  assert.equal(after('{constructed broken JSON')[0], '{constructed broken JSON');
  assert.equal(after('[]')[0], '[]');
});

test('a service chosen after another tab turned personal AI off is recorded without a key', () => {
  const previous = { enabled: true, provider: 'anthropic', apiKey: 'constructed-removed-key', saveLocally: true };
  const chosen = [
    { enabled: true, provider: 'openai', apiKey: KEY, saveLocally: false },
    { enabled: true, provider: 'ollama', apiKey: '', saveLocally: false },
    { ...previous, model: 'typed' }, // A plain model edit
  ];
  for (const next of chosen) {
    const localStore = makeStore({ userSettings: '{}' });
    saveByokConfig(previous, { sessionStore: makeStore(), localStore });
    clearByokConfig({ sessionStore: makeStore(), localStore });
    const keepStored = keepsStoredKey(previous, next, localStore);
    assert.equal(keepStored, true);
    saveByokConfig({ ...next, saveLocally: false }, { sessionStore: makeStore(), localStore, keepStored });
    const { enabled, provider, apiKey } = readActiveByokConfig({ sessionStore: makeStore(), localStore });
    assert.deepEqual([enabled, provider, apiKey], [true, next.provider, '']);
    assert.equal(localStore.getItem(BYOK_PERSISTED_KEY), null);
    assert.doesNotMatch(localStore.getItem('userSettings'), /constructed-(removed-)?key/);
  }
});

test('a leftover key that is switched off does not hide a newly chosen service', () => {
  // Older versions kept the key in the saved settings after personal AI was turned off.
  const leftover = { enabled: false, provider: 'anthropic', endpoint: BYOK_PROVIDERS.anthropic.endpoint, apiKey: 'constructed-old-key', saveLocally: true };
  for (const next of [{ enabled: true, provider: 'openai', apiKey: KEY, saveLocally: false }, { enabled: true, provider: 'ollama', apiKey: '', saveLocally: false }]) {
    const localStore = makeStore({ userSettings: JSON.stringify({ customAPI: leftover }) });
    const keepStored = keepsStoredKey(readActiveByokConfig({ sessionStore: makeStore(), localStore }), next, localStore);
    saveByokConfig(next, { sessionStore: makeStore(), localStore, keepStored });
    const { enabled, provider, apiKey } = readActiveByokConfig({ sessionStore: makeStore(), localStore });
    assert.deepEqual([enabled, provider, apiKey], [true, next.provider, '']);
    assert.doesNotMatch(localStore.getItem('userSettings'), /constructed-(old-)?key/);
  }
});

test('a service without its key gives way to a complete one another tab remembered', () => {
  const sessionStore = makeStore();
  const localStore = makeStore({ userSettings: '{}' });
  const active = () => { const { enabled, provider, apiKey } = readActiveByokConfig({ sessionStore, localStore }); return [enabled, provider, apiKey]; };
  const other = (input, sessionStore = makeStore()) => saveByokConfig({ enabled: true, saveLocally: true, ...input }, { sessionStore, localStore });
  saveByokConfig({ enabled: true, provider: 'anthropic' }, { sessionStore, localStore });
  assert.deepEqual(active(), [true, 'anthropic', '']);
  other({ provider: 'groq' });
  assert.deepEqual(active(), [true, 'anthropic', '']);
  other({ provider: 'openai', apiKey: KEY });
  assert.deepEqual(active(), [true, 'openai', KEY]);
  globalThis.window = undefined;
  Object.assign(globalThis, { localStorage: localStore, __SOCRATIQ_BYOK_SESSION_STORE__: sessionStore });
  assert.equal(CustomAPIAdapter.getRuntimeSettings().customAPI.apiKey, KEY);
  // A complete service in this tab, with or without a key, stays.
  other({ provider: 'openai', apiKey: KEY });
  sessionStore.setItem(BYOK_SESSION_KEY, JSON.stringify({ version: 1, enabled: true, provider: 'ollama' }));
  assert.deepEqual(active(), [true, 'ollama', '']);
});

test('a prompt Gemini blocks is a refusal in the reader and Study Tools', async () => {
  const blocked = { promptFeedback: { blockReason: 'SAFETY' } };
  const config = { enabled: true, provider: 'google-gemini', endpoint: 'https://generativelanguage.googleapis.com/v1beta/', apiKey: KEY };
  saveByokConfig(config, { sessionStore: makeStore(), localStore: makeStore() });
  await assert.rejects(createExplanationRequest({ fetchImpl: async () => sse([blocked]) })({ source: { quote: 'Passage' }, question: 'Explain this.' }), /^Error: Your AI provider declined/);
  globalThis.window = { customAPISettings: config };
  globalThis.fetch = async () => Response.json(blocked);
  await assert.rejects(tryMultipleProvidersSingle({ prompt: 'Task' }), error => error.incomplete === true);
  assert.equal((await studyStream('google-gemini', `data: ${JSON.stringify(blocked)}\n\n`)).error?.incomplete, true);
  // Safety ratings alone are not a refusal.
  const rated = { ...geminiEvent('STOP', { text: 'Text' }), promptFeedback: { safetyRatings: [] } };
  assert.deepEqual(await studyStream('google-gemini', `data: ${JSON.stringify(rated)}\n\n`), { seen: 'Text' });
});

test('a null content delta is an empty one', () => {
  assert.deepEqual(parseByokEvent(JSON.stringify({ choices: [{ delta: { content: null, refusal: null }, finish_reason: 'length' }] })), { content: '', finishReason: 'length' });
});

test('the reader reports a refusal sent in its own field', async () => {
  const delta = (fields, finish_reason = null) => ({ choices: [{ delta: fields, finish_reason }] });
  for (const before of [[], [delta({ content: 'Partial' })]]) {
    saveByokConfig({ enabled: true, provider: 'openai', apiKey: KEY }, { sessionStore: makeStore(), localStore: makeStore() });
    const events = [...before, delta({ content: null, refusal: 'Declined' }), delta({}, 'stop')];
    await assert.rejects(createExplanationRequest({ fetchImpl: async () => sse(events) })({ source: { quote: 'Passage' }, question: 'Explain this.' }),
      error => /^Your AI provider declined/.test(error.message) && error.partialAnswer === undefined);
  }
});

test('Study Tools reads the text after a thinking block and rejects a cut-off answer', async () => {
  const useProvider = provider => {
    globalThis.window = undefined;
    globalThis.localStorage = makeStore({ userSettings: JSON.stringify({ customAPI: { enabled: true, provider, endpoint: 'https://constructed.invalid/chat', apiKey: KEY, saveLocally: true } }) });
  };
  const single = body => { globalThis.fetch = async () => Response.json(body); return tryMultipleProvidersSingle({ prompt: 'Task' }); };
  useProvider('anthropic');
  const content = [{ type: 'thinking', thinking: '' }, { type: 'text', text: 'Answer' }];
  assert.equal((await single({ content, stop_reason: 'end_turn' })).trim(), 'Answer');
  for (const stop_reason of ['max_tokens', 'refusal', 'model_context_window_exceeded']) {
    await assert.rejects(single({ content, stop_reason }), /stopped before the answer was complete/);
  }
  useProvider('openai');
  await assert.rejects(single({ choices: [{ message: { content: 'Partial' }, finish_reason: 'length' }] }), /stopped before the answer was complete/);
  await assert.rejects(single({ choices: [{ message: { content: null, refusal: 'Declined' }, finish_reason: 'stop' }] }), /stopped before the answer was complete/);

  useProvider('anthropic');
  globalThis.fetch = async () => sse([thinking, text('Partial'), ...stop('max_tokens')]);
  let seen = '';
  await assert.rejects(async () => { for await (const chunk of tryMultipleProvidersStream({ prompt: 'Task' })) seen += chunk; }, /stopped before the answer was complete/);
  assert.equal(seen, 'Partial');
});

test('a damaged line in an Ollama answer marks the answer as incomplete', async () => {
  const good = JSON.stringify({ response: 'Text', done: false });
  const end = JSON.stringify({ response: '', done: true, done_reason: 'stop' });
  const read = async (body, type = 'application/x-ndjson') => {
    let text = '';
    const response = new Response(body, { headers: { 'content-type': type } });
    for await (const chunk of CustomAPIAdapter._parseStreamingResponse(response, 'ollama')) text += chunk;
    return text;
  };
  assert.equal(await read(`${good}\n${end}\n`), 'Text');
  // Comments and other fields of an event stream hold no text.
  assert.equal(await read(`: keepalive\n\nevent: message\nextension: ignored\nextension\ndata: ${good}\n\nid: 1\ndata: ${end}\n\n`, 'text/event-stream'), 'Text');
  // Some servers name no useful type.
  assert.equal(await read(`: keepalive\nextension\n\ndata: ${good}\n\ndata: ${end}\n\n`, 'application/octet-stream'), 'Text');
  for (const damaged of ['{"response":"lost"', 'garbage']) {
    await assert.rejects(read(`${good}\n${damaged}\n${end}\n`), { incomplete: true });
  }
});
