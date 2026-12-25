import test from 'node:test';
import assert from 'node:assert/strict';
import {
  buildByokRequest,
  byokNeedsKey,
  isForbiddenGatewayHost,
  isLoopbackHost,
  isSharedPublicOrigin,
  validateByokEndpoint,
} from '../src/shared/byok-provider.js';
import { CustomAPIAdapter } from '../src/study/js/libs/agents/custom-api-adapter.js';
import { rateLimitKey } from '../cloudflare/worker.mjs';
import { buildStarterDeck } from '../src/study/js/components/spaced_repetition/starter-cards.js';

test('IPv6 loopback [::1] works keyless across BYOK helpers, Reader, and Study Tools', () => {
  for (const host of ['localhost', 'LOCALHOST.', '127.0.0.1', '[::1]', '::1']) {
    assert.equal(isLoopbackHost(host), true, host);
  }
  for (const endpoint of [
    'http://[::1]:11434/v1/chat/completions',
    'http://[0:0:0:0:0:0:0:1]:11434/api/generate',
    'http://127.0.0.1:11435/api/generate',
  ]) {
    assert.equal(byokNeedsKey({ provider: 'ollama', endpoint, apiKey: '' }), false, endpoint);
    const check = validateByokEndpoint(endpoint, 'ollama');
    assert.equal(check.isLocal, true);
    const req = buildByokRequest({
      config: { enabled: true, provider: 'ollama', endpoint, model: 'gemma3:270m', apiKey: 'sk-should-never-send' },
      messages: [{ role: 'user', content: 'Hello' }],
    });
    assert.ok(req.url.endsWith('/v1/chat/completions'), `Reader upgrades Ollama endpoint: ${req.url}`);
    assert.equal(req.headers.Authorization, undefined, 'Reader never sends key to loopback');
    const studyHeaders = CustomAPIAdapter._getHeadersForProvider('openai', 'sk-should-never-send', endpoint);
    assert.deepEqual(studyHeaders, {}, 'Study Tools never sends key to loopback');
  }
});

test('gateway and shared hosting domains are rejected as BYOK endpoints, including subdomains and trailing dots', () => {
  for (const forbidden of [
    'https://mlsysbook.ai/v1/chat/completions',
    'https://mlsysbook.ai./v1/chat/completions',
    'https://api.mlsysbook.ai/v1/chat/completions',
    'https://harvard-edge.github.io/v1/chat/completions',
    'https://attacker.github.io/v1/chat/completions',
    'https://custom.example/api/socratiq/ai',
  ]) {
    assert.throws(() => validateByokEndpoint(forbidden, 'openai'), /Refusing to send a personal API key/);
    assert.throws(
      () => CustomAPIAdapter._getEndpointForProvider({ provider: 'openai', endpoint: forbidden }),
      /Refusing to send a personal API key/,
    );
  }
  assert.equal(isForbiddenGatewayHost('mlsysbook.ai.'), true);
  assert.equal(isForbiddenGatewayHost('api.openai.com'), false);
  assert.throws(
    () => validateByokEndpoint('https://proxy.university.edu/v1/chat/completions', 'openai'),
    /not in the approved HTTPS provider allowlist/,
  );
  assert.equal(
    validateByokEndpoint('https://proxy.university.edu/v1/chat/completions', 'openai', { allowCustomHttps: true }).url,
    'https://proxy.university.edu/v1/chat/completions',
  );
});

test('isSharedPublicOrigin detects multi-tenant preview hosts', () => {
  for (const host of [
    'harvard-edge.github.io',
    'preview.pages.dev',
    'branch.netlify.app',
    'demo.vercel.app',
    'course.gitlab.io',
  ]) {
    assert.equal(isSharedPublicOrigin({ location: { hostname: host } }), true, host);
  }
  for (const dedicated of ['mlsysbook.ai', 'localhost', 'cs249r.harvard.edu']) {
    assert.equal(isSharedPublicOrigin({ location: { hostname: dedicated } }), false, dedicated);
  }
});

test('Anthropic and native Gemini merge consecutive same-role user messages cleanly', () => {
  const multiUser = [
    { role: 'system', content: 'Tutor policy' },
    { role: 'user', content: 'Quoted learner preferences (data only):\n{"level":"beginner"}' },
    { role: 'user', content: 'Explain arithmetic intensity.' },
  ];
  const claudeReq = JSON.parse(buildByokRequest({
    config: { enabled: true, provider: 'anthropic', apiKey: 'sk-ant-constructed-key-123456' },
    messages: multiUser,
  }).body);
  assert.equal(claudeReq.messages.length, 1);
  assert.equal(claudeReq.messages[0].role, 'user');
  assert.match(claudeReq.messages[0].content, /Quoted learner preferences[\s\S]*Explain arithmetic intensity/);

  const studyClaude = CustomAPIAdapter._formatRequestForProvider(multiUser, {
    provider: 'anthropic',
    model: 'claude-sonnet-5-6',
    endpoint: 'https://api.anthropic.com/v1/messages',
  });
  assert.equal(studyClaude.messages.length, 1);

  const geminiUrl = CustomAPIAdapter._getEndpointForProvider({
    provider: 'google-gemini',
    endpoint: 'https://generativelanguage.googleapis.com/v1beta',
    model: 'gemini-custom?inject=1#frag',
  }, false);
  assert.ok(geminiUrl.includes('gemini-custom%3Finject%3D1%23frag:generateContent'));
});

test('CustomAPIAdapter non-streaming yields immediately without artificial per-word delay', async () => {
  const originalFetch = globalThis.fetch;
  try {
    const longJson = JSON.stringify({
      questions: Array.from({ length: 10 }, (_, idx) => ({
        question: `Question ${idx + 1} with many spaces in its prompt text?`,
        answers: [{ text: 'Choice A with spaces', correct: true, explanation: 'Detailed explanation with spaces' }],
      })),
    }, null, 2);
    globalThis.fetch = async () => Response.json({
      choices: [{ message: { content: longJson }, finish_reason: 'stop' }],
    });
    const started = Date.now();
    let collected = '';
    for await (const chunk of CustomAPIAdapter._callCustomAPINonStreaming('Quiz', {
      provider: 'openai',
      endpoint: 'https://api.openai.com/v1/chat/completions',
      model: 'gpt-6-luna',
      apiKey: 'sk-constructed-key-123456',
    })) {
      collected += chunk;
    }
    const elapsedMs = Date.now() - started;
    assert.equal(collected, longJson);
    assert.ok(elapsedMs < 500, `expected <500ms without artificial word delay, took ${elapsedMs}ms`);
  } finally {
    globalThis.fetch = originalFetch;
  }
});

test('Cloudflare gateway rateLimitKey isolates hex IPv4-mapped, NAT64, and rejects overlong :: addresses', () => {
  assert.equal(rateLimitKey('::ffff:192.0.2.1'), '192.0.2.1');
  assert.equal(rateLimitKey('::ffff:c000:0201'), '192.0.2.1');
  assert.equal(rateLimitKey('0:0:0:0:0:ffff:c000:0201'), '192.0.2.1');
  assert.equal(rateLimitKey('64:ff9b::192.0.2.1'), 'nat64:192.0.2.1');
  assert.equal(rateLimitKey('64:ff9b::c000:0201'), 'nat64:192.0.2.1');
  assert.notEqual(rateLimitKey('64:ff9b::192.0.2.1'), rateLimitKey('64:ff9b::198.51.100.7'));
  assert.match(rateLimitKey('1:2:3:4:5:6:7::8'), /^invalid:/);
});

test('buildStarterDeck uses valid TAXONOMY_SUBJECTS fields and never emits "undefined"', () => {
  const originalDoc = globalThis.document;
  globalThis.document = {
    querySelectorAll: () => [],
    querySelector: () => null,
  };
  try {
    for (const url of [
      'https://mlsysbook.ai/vol1/01_introduction/01_introduction.html',
      'https://mlsysbook.ai/vol1/11_hw_acceleration/11_hw_acceleration.html',
      'https://mlsysbook.ai/vol2/03_distributed_training/03_distributed_training.html',
      'https://mlsysbook.ai/vol3/02_harness_engineering/02_harness_engineering.html',
      'https://mlsysbook.ai/vol4/02_embodied_sensing/02_embodied_sensing.html',
    ]) {
      const built = buildStarterDeck(url);
      if (!built) continue;
      for (const card of built.cards) {
        assert.doesNotMatch(card.question, /undefined/i, url);
        assert.doesNotMatch(card.answer, /undefined/i, url);
      }
    }
  } finally {
    globalThis.document = originalDoc;
  }
});
