// Constructed transport responses and keys: no provider is contacted.
import test from 'node:test';
import assert from 'node:assert/strict';
import { createExplanationRequest } from '../src_reader/transport.mjs';
import {
  BYOK_PERSISTED_KEY,
  BYOK_PROVIDERS,
  BYOK_SESSION_KEY,
  buildByokRequest,
  clearByokConfig,
  parseByokEvent,
  readActiveByokConfig,
  saveByokConfig,
} from '../src_shared/byok-provider.js';
import { CustomAPIAdapter } from '../src_shadow/js/libs/agents/custom-api-adapter.js';
import { tryMultipleProvidersSingle, tryMultipleProvidersStream } from '../src_shadow/js/libs/agents/cloudflareAgent.js';

const KEY = 'constructed-key';
const messages = [{ role: 'system', content: 'Policy' }, { role: 'user', content: 'Question' }];
const makeStore = (entries = {}) => {
  const map = new Map(Object.entries(entries));
  return { getItem: k => map.get(k) ?? null, setItem: (k, v) => map.set(k, String(v)), removeItem: k => map.delete(k) };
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
    ollama: ['gemma3:270m'],
  });
  for (const spec of Object.values(BYOK_PROVIDERS)) assert.equal(spec.defaultModel, spec.presetModels[0]);
});

test('reader requests give built-in models low effort and room to think', () => {
  const expected = [
    ['anthropic', 'claude-sonnet-5-6', { max_tokens: 6144, output_config: { effort: 'low' } }],
    ['anthropic', 'claude-haiku-5-5', { max_tokens: 6144, output_config: { effort: 'low' } }],
    ['google-gemini', 'gemini-3.5-flash-lite', { max_tokens: 6144, reasoning_effort: 'minimal' }],
    ['google-gemini', 'gemini-3.8-flash', { max_tokens: 6144, reasoning_effort: 'low' }],
    ['openai', 'gpt-6-luna', { max_completion_tokens: 6144, reasoning_effort: 'none' }],
    ['openrouter', 'google/gemini-3.5-flash-lite', { max_tokens: 6144, reasoning_effort: 'minimal' }],
    ['openrouter', 'google/gemini-3.8-flash', { max_tokens: 6144, reasoning_effort: 'low' }],
    ['openrouter', 'anthropic/claude-sonnet-5.6', { max_tokens: 6144, reasoning_effort: 'low' }],
    ['openrouter', 'anthropic/claude-haiku-5.5', { max_tokens: 6144, reasoning_effort: 'low' }],
    ['openrouter', 'openai/gpt-6-luna', { max_tokens: 6144, reasoning_effort: 'none' }],
    ['groq', 'openai/gpt-oss-120b', { max_tokens: 2048 }],
    ['groq', 'openai/gpt-oss-20b', { max_tokens: 2048 }],
    ['ollama', 'gemma3:270m', { max_tokens: 2048 }],
  ];
  for (const [provider, model, fields] of expected) {
    assert.deepEqual(readerBody(provider, model), { model, stream: true, ...fields }, model);
  }
  const covered = expected.map(([provider, model]) => `${provider} ${model}`).sort();
  assert.deepEqual(covered, Object.values(BYOK_PROVIDERS).flatMap(spec => spec.presetModels.map(model => `${spec.id} ${model}`)).sort());
});

test('a model the reader typed gets no effort level', () => {
  assert.deepEqual(readerBody('openai', 'gpt-4o'), { model: 'gpt-4o', stream: true, max_completion_tokens: 2048 });
  assert.deepEqual(readerBody('google-gemini', 'typed-model'), { model: 'typed-model', stream: true, max_tokens: 2048 });
  assert.deepEqual(readerBody('anthropic', 'claude-haiku-4-5'), { model: 'claude-haiku-4-5', stream: true, max_tokens: 6144 });
});

test('Study Tools requests send no temperature to hosted providers', () => {
  assert.deepEqual(studyBody('anthropic', 'claude-sonnet-5-6'), { model: 'claude-sonnet-5-6', max_tokens: 6144, output_config: { effort: 'low' }, stream: true });
  assert.deepEqual(studyBody('google-gemini', 'gemini-3.8-flash'), { model: 'gemini-3.8-flash', reasoning_effort: 'low', stream: true });
  assert.deepEqual(studyBody('openai', 'gpt-6-luna', false), { model: 'gpt-6-luna', reasoning_effort: 'none', stream: false });
  assert.deepEqual(studyBody('open-router', 'anthropic/claude-sonnet-5.6'), { model: 'anthropic/claude-sonnet-5.6', reasoning_effort: 'low', stream: true });
  assert.deepEqual(studyBody('groq', 'openai/gpt-oss-120b'), { model: 'openai/gpt-oss-120b', stream: true });
  const native = CustomAPIAdapter._formatRequestForProvider(messages, { provider: 'google-gemini', model: 'gemini-3.8-flash', endpoint: 'https://generativelanguage.googleapis.com/v1beta' });
  assert.deepEqual(Object.keys(native).sort(), ['contents', 'systemInstruction']);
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
  ['openrouter', 'meta-llama/llama-4-scout:free', 'google/gemini-3.5-flash-lite'],
];
const kept = [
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
    const study = CustomAPIAdapter.getCustomAPIConfig({ customAPI: record });
    assert.deepEqual([study.model, study.apiKey], [replacement, KEY]);
  }
});

test('reading a session-only record writes no key to local storage', () => {
  const localStore = makeStore();
  localStore.setItem = () => assert.fail('a read must not write');
  const sessionStore = makeStore({ [BYOK_SESSION_KEY]: JSON.stringify({ version: 1, enabled: true, provider: 'anthropic', model: 'claude-sonnet-4-20250514', apiKey: KEY }) });
  assert.equal(readActiveByokConfig({ sessionStore, localStore }).model, 'claude-sonnet-5-6');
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
  await assert.rejects(ask([text('Partial'), ...stop('refusal')]), error => /could not finish/.test(error.message) && error.partialAnswer === undefined);
});

test('a null content delta is an empty one', () => {
  assert.deepEqual(parseByokEvent(JSON.stringify({ choices: [{ delta: { content: null }, finish_reason: 'length' }] })), { content: '', finishReason: 'length' });
});

test('Study Tools reads the text after a thinking block and rejects a cut-off answer', async () => {
  const useProvider = provider => {
    globalThis.window = undefined;
    globalThis.localStorage = makeStore({ userSettings: JSON.stringify({ customAPI: { enabled: true, provider, endpoint: 'https://constructed.invalid/chat' } }) });
  };
  const single = body => { globalThis.fetch = async () => Response.json(body); return tryMultipleProvidersSingle({ prompt: 'Task' }); };
  useProvider('anthropic');
  const content = [{ type: 'thinking', thinking: '' }, { type: 'text', text: 'Answer' }];
  assert.equal((await single({ content, stop_reason: 'end_turn' })).trim(), 'Answer');
  await assert.rejects(single({ content, stop_reason: 'max_tokens' }), /stopped before the answer was complete/);
  useProvider('openai');
  await assert.rejects(single({ choices: [{ message: { content: 'Partial' }, finish_reason: 'length' }] }), /stopped before the answer was complete/);

  useProvider('anthropic');
  globalThis.fetch = async () => sse([thinking, text('Partial'), ...stop('max_tokens')]);
  let seen = '';
  await assert.rejects(async () => { for await (const chunk of tryMultipleProvidersStream({ prompt: 'Task' })) seen += chunk; }, /stopped before the answer was complete/);
  assert.equal(seen, 'Partial');
});
