// Security-hardened Bring-Your-Own-Key (BYOK) & OpenRouter OAuth PKCE module.
// Shared across the Focused Reader (src/reader) and Study Tools (src/study).

export const BYOK_SESSION_KEY = 'socratiq_byok_session_v1';
export const BYOK_PERSISTED_KEY = 'socratiq_byok_persisted_v1';
const BYOK_PKCE_STATE_KEY = 'socratiq_pkce_state_v1';

export const BYOK_PROVIDERS = Object.freeze({
  openrouter: Object.freeze({
    id: 'openrouter',
    label: 'OpenRouter (1-Click SSO — Gemini, Claude, GPT)',
    shortLabel: 'OpenRouter',
    endpoint: 'https://openrouter.ai/api/v1/chat/completions',
    defaultModel: 'google/gemini-3.5-flash-lite',
    presetModels: Object.freeze([
      'google/gemini-3.5-flash-lite',
      'google/gemini-3.8-flash',
      'anthropic/claude-sonnet-5.6',
      'anthropic/claude-haiku-5.5',
      'openai/gpt-6-luna',
    ]),
    authUrl: 'https://openrouter.ai/auth',
    tokenUrl: 'https://openrouter.ai/api/v1/auth/keys',
    portalUrl: 'https://openrouter.ai/settings/keys',
    portalLabel: 'Get OpenRouter key ↗',
  }),
  'google-gemini': Object.freeze({
    id: 'google-gemini',
    label: 'Google Gemini (Direct API Key)',
    shortLabel: 'Google Gemini',
    endpoint: 'https://generativelanguage.googleapis.com/v1beta/openai/chat/completions',
    defaultModel: 'gemini-3.5-flash-lite',
    presetModels: Object.freeze(['gemini-3.5-flash-lite', 'gemini-3.8-flash']),
    portalUrl: 'https://aistudio.google.com/app/apikey',
    portalLabel: 'Get free Gemini key ↗',
  }),
  anthropic: Object.freeze({
    id: 'anthropic',
    label: 'Anthropic Claude (Direct API Key)',
    shortLabel: 'Anthropic Claude',
    endpoint: 'https://api.anthropic.com/v1/messages',
    defaultModel: 'claude-sonnet-5-6',
    presetModels: Object.freeze(['claude-sonnet-5-6', 'claude-haiku-5-5']),
    portalUrl: 'https://console.anthropic.com/settings/keys',
    portalLabel: 'Get Claude key ↗',
  }),
  openai: Object.freeze({
    id: 'openai',
    label: 'OpenAI (Direct API Key)',
    shortLabel: 'OpenAI',
    endpoint: 'https://api.openai.com/v1/chat/completions',
    defaultModel: 'gpt-6-luna',
    presetModels: Object.freeze(['gpt-6-luna']),
    portalUrl: 'https://platform.openai.com/api-keys',
    portalLabel: 'Get OpenAI key ↗',
  }),
  groq: Object.freeze({
    id: 'groq',
    label: 'Groq (Direct API Key)',
    shortLabel: 'Groq',
    endpoint: 'https://api.groq.com/openai/v1/chat/completions',
    defaultModel: 'openai/gpt-oss-120b',
    presetModels: Object.freeze(['openai/gpt-oss-120b', 'openai/gpt-oss-20b']),
    portalUrl: 'https://console.groq.com/keys',
    portalLabel: 'Get Groq key ↗',
  }),
  atlascloud: Object.freeze({
    id: 'atlascloud',
    label: 'Atlas Cloud (Direct API Key)',
    shortLabel: 'Atlas Cloud',
    endpoint: 'https://api.atlascloud.ai/v1/chat/completions',
    defaultModel: 'deepseek-ai/deepseek-v4.1-flash',
    presetModels: Object.freeze(['deepseek-ai/deepseek-v4.1-flash', 'zai-org/glm-5.3-flash']),
    portalUrl: 'https://console.atlascloud.ai/api-keys?utm_source=github&utm_medium=link&utm_campaign=cs249r_book',
    portalLabel: 'Get Atlas Cloud key ↗',
  }),
  ollama: Object.freeze({
    id: 'ollama',
    label: 'Ollama (Local)',
    shortLabel: 'Ollama',
    endpoint: 'http://localhost:11434/v1/chat/completions',
    defaultModel: 'gemma3:4b',
    presetModels: Object.freeze(['gemma3:4b', 'gemma3:1b', 'gemma3:270m']),
    portalUrl: '',
    portalLabel: '',
  }),
});

// Names that earlier SocratiQ builds filled in and that providers have retired
// or scheduled for shutdown, keyed by provider. Any other saved name is the
// reader's own choice. A free model is never replaced by one that costs money.
const RETIRED_MODELS = new Map([
  ['google-gemini/gemini-2.5-flash', 'gemini-3.5-flash-lite'],
  ['google-gemini/gemini-2.5-pro', 'gemini-3.8-flash'],
  ['anthropic/claude-sonnet-4-20250514', 'claude-sonnet-5-6'],
  ['anthropic/claude-3-sonnet-20240229', 'claude-sonnet-5-6'],
  ['anthropic/claude-3-5-haiku-latest', 'claude-haiku-5-5'],
  ['openai/gpt-4.1', 'gpt-6-luna'],
  ['openai/gpt-4.1-mini', 'gpt-6-luna'],
  ['openai/gpt-3.5-turbo', 'gpt-6-luna'],
  ['groq/llama-3.3-70b-versatile', 'openai/gpt-oss-120b'],
  ['groq/llama-3.1-8b-instant', 'openai/gpt-oss-20b'],
  ['openrouter/google/gemini-2.5-flash', 'google/gemini-3.5-flash-lite'],
  ['openrouter/anthropic/claude-sonnet-4', 'anthropic/claude-sonnet-5.6'],
  ['openrouter/openai/gpt-4.1-mini', 'openai/gpt-6-luna'],
]);

// The lowest effort level each built-in model accepts. Models a reader types are not
// listed because a provider rejects an effort level its model does not support.
const LEAST_EFFORT = new Map([
  ['google-gemini/gemini-3.5-flash-lite', 'minimal'],
  ['google-gemini/gemini-3.8-flash', 'low'],
  ['anthropic/claude-sonnet-5-6', 'low'],
  ['anthropic/claude-haiku-5-5', 'low'],
  ['openai/gpt-6-luna', 'none'],
  ['openrouter/google/gemini-3.5-flash-lite', 'minimal'],
  ['openrouter/google/gemini-3.8-flash', 'low'],
  ['openrouter/anthropic/claude-sonnet-5.6', 'low'],
  ['openrouter/anthropic/claude-haiku-5.5', 'low'],
  ['openrouter/openai/gpt-6-luna', 'none'],
]);

/** True when `endpoint` targets the provider's official built-in HTTPS host. */
export function isOfficialHost({ provider, endpoint }) {
  try {
    const official = BYOK_PROVIDERS[normalizeProviderId(provider)].endpoint;
    return new URL(endpoint || official).host === new URL(official).host;
  } catch { return false; }
}

// The same name on another host can be a different model, so both tables apply
// only at the provider's own address.
function lookupModel(table, config) {
  return isOfficialHost(config) ? table.get(`${normalizeProviderId(config.provider)}/${config.model}`) : undefined;
}

/**
 * Move a saved record from a retired built-in model. Records saved since this
 * check began carry modelChecked, so a retired name a reader enters again stays.
 */
export function migrateSavedModel(saved) {
  const model = saved.modelChecked ? undefined : lookupModel(RETIRED_MODELS, saved);
  return model ? { ...saved, model } : saved;
}

// Thinking counts toward the output limit, so it gets its own room on top of the answer's.
const THINKING_TOKENS = 4096;

/**
 * Output limit and effort fields for a chat request. Omit maxTokens to leave the
 * provider's own limit in place. Anthropic has none, so it always needs a value.
 */
export function byokOutputFields(config, maxTokens) {
  const id = normalizeProviderId(config.provider);
  const effort = lookupModel(LEAST_EFFORT, config);
  const limit = maxTokens && effort && effort !== 'none' ? maxTokens + THINKING_TOKENS : maxTokens;
  // OpenAI's reasoning models reject the older max_tokens name. Compatible servers may know only that one.
  const limitField = id === 'openai' && isOfficialHost(config) ? 'max_completion_tokens' : 'max_tokens';
  return {
    ...(limit ? { [limitField]: limit } : {}),
    ...(effort ? (id === 'anthropic' ? { output_config: { effort } } : { reasoning_effort: effort }) : {}),
  };
}

export function geminiThinkingFields(config) {
  const thinkingLevel = lookupModel(LEAST_EFFORT, config);
  return thinkingLevel ? { generationConfig: { thinkingConfig: { thinkingLevel } } } : {};
}

export function geminiText(payload) {
  return payload?.candidates?.[0]?.content?.parts?.map(part => (part.thought ? '' : part.text || '')).join('') || '';
}

/**
 * Read a provider's own finish reason as 'stop' (complete), 'length' (cut off),
 * null (none given yet), or the provider's word for any other early stop.
 */
export function normalizeFinishReason(reason) {
  if (['stop', 'STOP', 'end_turn', 'stop_sequence', 'eos'].includes(reason)) return 'stop';
  if (['length', 'max_tokens', 'MAX_TOKENS', 'model_context_window_exceeded'].includes(reason)) return 'length';
  return reason || null;
}

/** True when `hostname` is local loopback (`localhost`, `127.0.0.1`, or `[::1]`). */
export function isLoopbackHost(hostname) {
  const clean = String(hostname || '').trim().toLowerCase().replace(/\.$/, '');
  return clean === 'localhost' || clean === '127.0.0.1' || clean === '[::1]' || clean === '::1';
}

/** True when `hostname` is the textbook's shared gateway or a shared GitHub Pages host where personal keys must never go. */
export function isForbiddenGatewayHost(hostname) {
  const clean = String(hostname || '').trim().toLowerCase().replace(/\.$/, '');
  if (!clean) return false;
  return clean === 'mlsysbook.ai'
    || clean.endsWith('.mlsysbook.ai')
    || clean === 'harvard-edge.github.io'
    || clean.endsWith('.github.io');
}

/** The one rule for a complete service: it has a key, or it runs on this computer. */
export function byokNeedsKey({ provider, endpoint, apiKey } = {}) {
  if (apiKey) return false;
  try {
    const address = String(endpoint || '').trim() || (provider === 'ollama' ? BYOK_PROVIDERS.ollama.endpoint : '');
    return !isLoopbackHost(new URL(address).hostname);
  } catch { return true; }
}

function storedKey(localStore) {
  const read = name => { try { return JSON.parse(localStore.getItem(name)); } catch { return null; } };
  // Only a key that a new tab would use counts, not one that was switched off.
  const usable = saved => (saved?.enabled && saved.saveLocally === true && saved.apiKey) || '';
  return isSharedPublicOrigin() ? '' : usable(read(BYOK_PERSISTED_KEY)) || usable(read('userSettings')?.customAPI);
}

/**
 * True when this browser stores a different key from the one this tab was using,
 * so another tab changed it. Only an explicit request to remember a key replaces it.
 */
export function keepsStoredKey(previous, next, localStore = getLocalStorage()) {
  const asksToRemember = next.saveLocally && !(previous.saveLocally && next.apiKey === previous.apiKey);
  return Boolean(next.enabled && !asksToRemember && storedKey(localStore) !== (previous.saveLocally ? previous.apiKey : ''));
}

export const DECLINED_MESSAGE = 'Your AI provider declined or could not finish this answer. Try rephrasing your question.';

const ALLOWED_HTTPS_KEY_HOSTS = new Set([
  'openrouter.ai',
  'generativelanguage.googleapis.com',
  'api.anthropic.com',
  'api.openai.com',
  'api.groq.com',
  'api.atlascloud.ai',
]);

const SHARED_PUBLIC_HOST_SUFFIXES = [
  '.github.io',
  '.gitlab.io',
  '.pages.dev',
  '.netlify.app',
  '.vercel.app',
  '.web.app',
  '.firebaseapp.com',
];

function getMemoryByokConfig() {
  try { return globalThis.__SOCRATIQ_BYOK_MEMORY__ || null; } catch { return null; }
}

function setMemoryByokConfig(val) {
  try { globalThis.__SOCRATIQ_BYOK_MEMORY__ = val || null; } catch {}
}

function getSessionStorage() {
  try { return globalThis.sessionStorage || null; } catch { return null; }
}

function getLocalStorage() {
  try { return globalThis.localStorage || null; } catch { return null; }
}

/** True on multi-tenant preview hosts (e.g. `*.github.io`, `*.pages.dev`) where persistent `localStorage` key storage is disabled. */
export function isSharedPublicOrigin(win = globalThis.window) {
  try {
    const hostname = String(win?.location?.hostname || '').toLowerCase().replace(/\.$/, '');
    return SHARED_PUBLIC_HOST_SUFFIXES.some(suffix => hostname.endsWith(suffix));
  } catch {
    return false;
  }
}

/** Normalize legacy/alias provider IDs (`open-router`, `gemini`, `claude`) to canonical `BYOK_PROVIDERS` keys. */
export function normalizeProviderId(provider) {
  const raw = String(provider || '').trim().toLowerCase();
  if (raw === 'open-router') return 'openrouter';
  if (raw === 'gemini') return 'google-gemini';
  if (raw === 'claude' || raw === 'anthropic-claude') return 'anthropic';
  return BYOK_PROVIDERS[raw] ? raw : '';
}

/** Check whether an entered API key matches the expected prefix/length for a named cloud provider. */
export function validateByokKeyFormat(provider, apiKey) {
  const rawProvider = String(provider || '').trim().toLowerCase();
  const normalized = normalizeProviderId(rawProvider) || rawProvider;
  const key = String(apiKey || '').trim();
  if (normalized === 'ollama' || normalized === 'custom' || normalized === '') {
    return { valid: true, reason: '' };
  }
  if (!key) {
    return { valid: false, reason: 'Please enter an API key before connecting.' };
  }
  if (normalized === 'google-gemini') {
    if (!key.startsWith('AIza') || key.length < 20) {
      return { valid: false, reason: 'Google Gemini API keys begin with "AIza".' };
    }
    return { valid: true, reason: '' };
  }
  if (normalized === 'anthropic') {
    if (!key.startsWith('sk-ant-') || key.length < 16) {
      return { valid: false, reason: 'Anthropic Claude API keys begin with "sk-ant-".' };
    }
    return { valid: true, reason: '' };
  }
  if (normalized === 'openrouter' || normalized === 'openai') {
    if (!key.startsWith('sk-') || key.length < 12) {
      return { valid: false, reason: 'API keys for this provider begin with "sk-".' };
    }
    return { valid: true, reason: '' };
  }
  if (normalized === 'groq') {
    if (!key.startsWith('gsk_') || key.length < 12) {
      return { valid: false, reason: 'Groq API keys begin with "gsk_".' };
    }
    return { valid: true, reason: '' };
  }
  return { valid: true, reason: '' };
}

/** Scrub recognizable API keys, `Bearer` tokens, and `?key=` query parameters from error text. */
export function redactSecrets(input) {
  if (typeof input !== 'string' || !input) return '';
  return input
    .replace(/AIza[0-9A-Za-z_-]{16,}/g, '[REDACTED_API_KEY]')
    .replace(/sk-ant-[0-9A-Za-z_-]{8,}/g, '[REDACTED_API_KEY]')
    .replace(/sk-or-v1-[0-9A-Za-z_-]{8,}/g, '[REDACTED_API_KEY]')
    .replace(/sk-or-[0-9A-Za-z_-]{8,}/g, '[REDACTED_API_KEY]')
    .replace(/sk-[0-9A-Za-z_-]{8,}/g, '[REDACTED_API_KEY]')
    .replace(/gsk_[0-9A-Za-z_-]{8,}/g, '[REDACTED_API_KEY]')
    .replace(/Bearer\s+[0-9A-Za-z._-]{12,}/gi, 'Bearer [REDACTED_API_KEY]')
    .replace(/([?&]key=)[^&\s]+/gi, '$1[REDACTED_API_KEY]');
}

/**
 * Validate that a custom provider endpoint is safe before attaching any user key.
 * User keys are NEVER sent over plaintext HTTP (loopback never receives a key)
 * and NEVER sent to the textbook's shared gateway or shared GitHub Pages origins.
 */
export function validateByokEndpoint(endpoint, provider = '', { allowCustomHttps = false } = {}) {
  const rawProvider = String(provider || '').trim().toLowerCase();
  const normalizedProvider = normalizeProviderId(rawProvider);
  const spec = BYOK_PROVIDERS[normalizedProvider];
  const candidate = String(endpoint || spec?.endpoint || '').trim();
  let parsed;
  try {
    parsed = new URL(candidate);
  } catch {
    throw new Error('Custom provider endpoint must be a valid URL.');
  }
  const host = parsed.hostname.toLowerCase().replace(/\.$/, '');
  if (isForbiddenGatewayHost(host) || parsed.pathname.includes('/api/socratiq')) {
    throw new Error('Refusing to send a personal API key to the shared SocratiQ gateway.');
  }
  parsed.username = '';
  parsed.password = '';
  parsed.searchParams.delete('key');
  parsed.searchParams.delete('api_key');
  if (normalizedProvider === 'ollama' || isLoopbackHost(host)) {
    if (isLoopbackHost(host) && (parsed.protocol === 'http:' || parsed.protocol === 'https:')) {
      return { valid: true, url: parsed.toString(), host, isLocal: true };
    }
    throw new Error('Local Ollama endpoint must target localhost, 127.0.0.1, or [::1].');
  }
  if (parsed.protocol !== 'https:') {
    throw new Error('Custom AI provider endpoints must use HTTPS.');
  }
  if (!allowCustomHttps && rawProvider !== 'custom' && !ALLOWED_HTTPS_KEY_HOSTS.has(host)) {
    throw new Error(`Endpoint host "${host}" is not in the approved HTTPS provider allowlist.`);
  }
  return { valid: true, url: parsed.toString(), host, isLocal: false };
}

function normalizeByokConfig(raw = {}) {
  if (!raw || typeof raw !== 'object' || Array.isArray(raw)) {
    return {
      enabled: false,
      provider: 'google-gemini',
      model: BYOK_PROVIDERS['google-gemini'].defaultModel,
      endpoint: BYOK_PROVIDERS['google-gemini'].endpoint,
      apiKey: '',
      saveLocally: false,
      authMethod: 'manual',
    };
  }
  const provider = normalizeProviderId(raw.provider) || 'google-gemini';
  const spec = BYOK_PROVIDERS[provider] || BYOK_PROVIDERS['google-gemini'];
  const model = typeof raw.model === 'string' && raw.model.trim()
    ? raw.model.trim().slice(0, 160)
    : spec.defaultModel;
  let endpoint = typeof raw.endpoint === 'string' && raw.endpoint.trim()
    ? raw.endpoint.trim().slice(0, 500)
    : spec.endpoint;
  // Upgrade legacy Gemini base URL or legacy Ollama /api/generate URL to OpenAI-compatible endpoint
  if (provider === 'google-gemini' && endpoint === 'https://generativelanguage.googleapis.com/v1beta') {
    endpoint = spec.endpoint;
  } else if (provider === 'ollama' && endpoint === 'http://localhost:11434/api/generate') {
    endpoint = spec.endpoint;
  }
  const apiKey = typeof raw.apiKey === 'string' ? raw.apiKey.trim().slice(0, 512) : '';
  const saveLocally = raw.saveLocally === true;
  // On without a key stays on: requests stop with a message instead of going to the shared service.
  const enabled = Boolean(raw.enabled);
  const authMethod = raw.authMethod === 'oauth-pkce' ? 'oauth-pkce' : 'manual';
  return { enabled, provider, model, endpoint, apiKey, saveLocally, authMethod };
}

/**
 * Read the active BYOK configuration across tab `sessionStorage`, opted-in `localStorage`
 * (suppressed on shared multi-tenant origins), legacy Study `userSettings`, and in-memory fallback.
 * Accepts either a `Window`-like object or `{ win, sessionStore, localStore }`.
 */
export function readActiveByokConfig(options = {}) {
  const isWinArg = options && typeof options === 'object' && 'location' in options && !('sessionStore' in options) && !('localStore' in options);
  const win = isWinArg ? options : (options?.win || globalThis.window);
  const defaultSessionStore = globalThis.__SOCRATIQ_BYOK_SESSION_STORE__ || getSessionStorage();
  const defaultLocalStore = globalThis.__SOCRATIQ_BYOK_LOCAL_STORE__ || getLocalStorage();
  const sessionStore = isWinArg ? (options.sessionStorage ?? defaultSessionStore) : (options?.sessionStore !== undefined ? options.sessionStore : defaultSessionStore);
  const localStore = isWinArg ? (options.localStorage ?? defaultLocalStore) : (options?.localStore !== undefined ? options.localStore : defaultLocalStore);
  const sharedOrigin = isSharedPublicOrigin(win);
  let sessionAccessSucceeded = false;
  let withoutKey = null;
  let keylessSession = null;

  try {
    if (sessionStore && typeof sessionStore.getItem === 'function') {
      const sessionRaw = sessionStore.getItem(BYOK_SESSION_KEY);
      sessionAccessSucceeded = true;
      if (sessionRaw && sessionRaw.length <= 8192) {
        const parsed = JSON.parse(sessionRaw);
        // Turned off in this tab leaves the choice to the browser's saved settings.
        if (parsed?.version === 1 && parsed.enabled) {
          const cfg = normalizeByokConfig(migrateSavedModel(parsed));
          // Without its key, this tab uses a complete service that another tab remembered.
          if (byokNeedsKey(cfg)) keylessSession = cfg;
          else {
            setMemoryByokConfig(cfg);
            return cfg;
          }
        }
      }
    }
  } catch { /* Ignore blocked sessionStorage */ }

  if (!sharedOrigin) {
    try {
      if (localStore && typeof localStore.getItem === 'function') {
        const persistedRaw = localStore.getItem(BYOK_PERSISTED_KEY);
        if (persistedRaw && persistedRaw.length <= 8192) {
          const parsed = JSON.parse(persistedRaw);
          if (parsed?.version === 1 && parsed.saveLocally === true) {
            const cfg = normalizeByokConfig(migrateSavedModel(parsed));
            if (!keylessSession || !byokNeedsKey(cfg)) {
              setMemoryByokConfig(cfg);
              return cfg;
            }
          }
        }
      }
    } catch { /* Ignore blocked localStorage */ }

    // Also check legacy Study Tools userSettings if opted in on non-shared origin
    try {
      if (localStore && typeof localStore.getItem === 'function') {
        const legacyRaw = localStore.getItem('userSettings');
        if (legacyRaw && legacyRaw.length <= 65536) {
          const legacy = JSON.parse(legacyRaw);
          if (legacy?.customAPI?.enabled && legacy?.customAPI?.saveLocally === true && legacy?.customAPI?.apiKey) {
            const cfg = normalizeByokConfig(migrateSavedModel(legacy.customAPI));
            setMemoryByokConfig(cfg);
            return cfg;
          }
        }
      }
    } catch { /* Ignore damaged legacy settings */ }
  }

  if (keylessSession) {
    setMemoryByokConfig(keylessSession);
    return keylessSession;
  }

  // A session-only key is gone in a new tab, but the reader's choice of a personal model is not.
  try {
    const saved = JSON.parse(localStore?.getItem('userSettings') || 'null')?.customAPI;
    if (saved?.enabled === true) withoutKey = normalizeByokConfig(migrateSavedModel({ ...saved, apiKey: '', saveLocally: false }));
  } catch { /* Ignore damaged settings */ }

  const mem = getMemoryByokConfig();
  if (mem && (!sessionAccessSucceeded || (globalThis.__SOCRATIQ_BYOK_SESSION_FALLBACK_ONLY__ === true && mem.enabled))) return { ...mem };
  setMemoryByokConfig(null);
  return withoutKey || normalizeByokConfig({});
}

/**
 * Save a BYOK configuration to tab `sessionStorage` (and to `localStorage` only when
 * `saveLocally` is true on a non-shared origin), synchronizing Study Tools without
 * leaking session-only keys into persistent storage.
 */
export function saveByokConfig(input, {
  sessionStore = getSessionStorage(),
  localStore = getLocalStorage(),
  keepStored = false,
} = {}) {
  const sharedOrigin = isSharedPublicOrigin();
  // With no key left to protect, the choice is still recorded for new tabs.
  if (keepStored) keepStored = Boolean(storedKey(localStore));
  const config = normalizeByokConfig({
    ...input,
    // Never persist API keys to localStorage on shared *.github.io origins
    saveLocally: sharedOrigin ? false : input?.saveLocally === true,
  });
  setMemoryByokConfig(config);
  try {
    globalThis.__SOCRATIQ_BYOK_SESSION_STORE__ = sessionStore || null;
    globalThis.__SOCRATIQ_BYOK_LOCAL_STORE__ = localStore || null;
  } catch {}
  const payload = JSON.stringify({ version: 1, modelChecked: true, ...config });

  let sessionWriteSucceeded = false;
  try {
    if (sessionStore && typeof sessionStore.setItem === 'function') {
      sessionStore.setItem(BYOK_SESSION_KEY, payload);
      sessionWriteSucceeded = true;
    }
  } catch { /* Keep in-memory fallback */ }
  try {
    globalThis.__SOCRATIQ_BYOK_SESSION_FALLBACK_ONLY__ = !sessionWriteSucceeded;
  } catch {}

  try {
    if (keepStored) { /* Another tab's key stays as it is. */ } else if (config.saveLocally && config.enabled && !sharedOrigin) {
      localStore?.setItem(BYOK_PERSISTED_KEY, payload);
    } else {
      localStore?.removeItem(BYOK_PERSISTED_KEY);
    }
  } catch { /* Ignore blocked localStorage */ }

  // Keep Study Tools runtime & legacy record synchronized without leaking keys when saveLocally is false
  try {
    if (globalThis.window) {
      globalThis.window.customAPISettings = {
        enabled: config.enabled,
        provider: config.provider === 'openrouter' ? 'open-router' : config.provider,
        endpoint: config.endpoint,
        model: config.model,
        apiKey: config.apiKey,
        saveLocally: config.saveLocally,
      };
    }
    const rawLegacy = keepStored ? null : localStore?.getItem('userSettings');
    // Without saved settings, still record the choice of a personal model, so a
    // new tab asks for a session-only key instead of using the shared service.
    // Unreadable settings throw here and stay as they are.
    const legacy = keepStored || rawLegacy?.length > 65536 ? null : JSON.parse(rawLegacy || 'null') ?? (config.enabled ? {} : null);
    if (legacy && typeof legacy === 'object' && !Array.isArray(legacy)) {
      legacy.customAPI = {
        enabled: config.enabled,
        provider: config.provider === 'openrouter' ? 'open-router' : config.provider,
        endpoint: config.endpoint,
        model: config.model,
        apiKey: '', // A remembered key has one place, BYOK_PERSISTED_KEY.
        saveLocally: config.saveLocally,
        modelChecked: true,
      };
      localStore.setItem('userSettings', JSON.stringify(legacy));
    }
  } catch { /* Ignore storage errors */ }

  globalThis.dispatchEvent?.(new Event('socratiq:byok-changed'));
  return config;
}

// Removes the saved key and settings from every place that can hold them. Check
// isByokCleared before telling the reader that the key is gone.
export function clearByokConfig({
  sessionStore = getSessionStorage(),
  localStore = getLocalStorage(),
} = {}) {
  setMemoryByokConfig(null);
  try {
    globalThis.__SOCRATIQ_BYOK_SESSION_FALLBACK_ONLY__ = false;
    const activeSession = globalThis.__SOCRATIQ_BYOK_SESSION_STORE__;
    const activeLocal = globalThis.__SOCRATIQ_BYOK_LOCAL_STORE__;
    globalThis.__SOCRATIQ_BYOK_SESSION_STORE__ = null;
    globalThis.__SOCRATIQ_BYOK_LOCAL_STORE__ = null;
    activeSession?.removeItem?.(BYOK_SESSION_KEY);
    activeSession?.removeItem?.(BYOK_PKCE_STATE_KEY);
    activeLocal?.removeItem?.(BYOK_PERSISTED_KEY);
  } catch {}
  try { sessionStore?.removeItem(BYOK_SESSION_KEY); } catch {}
  try { sessionStore?.removeItem(BYOK_PKCE_STATE_KEY); } catch {}
  try { localStore?.removeItem(BYOK_PERSISTED_KEY); } catch {}
  try {
    if (globalThis.window) globalThis.window.customAPISettings = null;
    const rawLegacy = localStore?.getItem('userSettings');
    const legacy = rawLegacy && rawLegacy.length <= 65536 ? JSON.parse(rawLegacy) : null;
    if (legacy && typeof legacy === 'object' && !Array.isArray(legacy) && legacy.customAPI) {
      legacy.customAPI = {
        provider: '',
        endpoint: '',
        model: '',
        apiKey: '',
        saveLocally: false,
        enabled: false,
      };
      localStore.setItem('userSettings', JSON.stringify(legacy));
    }
  } catch {}
  globalThis.dispatchEvent?.(new Event('socratiq:byok-changed'));
  return normalizeByokConfig({});
}

// True if no personal key is left in this browser. False if storage cannot be read.
export function isByokCleared({
  sessionStore = getSessionStorage(),
  localStore = getLocalStorage(),
} = {}) {
  try {
    // A store is null if the browser refuses access to it, and getItem then throws.
    const saved = [sessionStore.getItem(BYOK_SESSION_KEY), localStore.getItem(BYOK_PERSISTED_KEY), localStore.getItem('userSettings')];
    return !saved.some(text => /"apiKey"\s*:\s*"[^"]/.test(text ?? ''));
  } catch {
    return false;
  }
}

export const KEY_NOT_CLEARED = 'Your personal key could not be removed from this browser. Clear the saved data for this site in your browser settings to remove it.';

function base64UrlEncode(bytes) {
  let binary = '';
  for (let i = 0; i < bytes.length; i += 1) {
    binary += String.fromCharCode(bytes[i]);
  }
  return btoa(binary).replace(/\+/g, '-').replace(/\//g, '_').replace(/=+$/, '');
}

/** Generate an RFC 7636 S256 PKCE `{ verifier, challenge, method }` pair using Web Crypto. */
export async function createPkcePair(cryptoImpl = globalThis.crypto) {
  if (!cryptoImpl?.getRandomValues || !cryptoImpl?.subtle?.digest) {
    throw new Error('Web Crypto API is required for OAuth PKCE.');
  }
  const randomBytes = new Uint8Array(32);
  cryptoImpl.getRandomValues(randomBytes);
  const verifier = base64UrlEncode(randomBytes);
  const digest = await cryptoImpl.subtle.digest('SHA-256', new TextEncoder().encode(verifier));
  const challenge = base64UrlEncode(new Uint8Array(digest));
  return { verifier, challenge, method: 'S256' };
}

/** Start 1-click OpenRouter OAuth PKCE sign-in, recording the verifier and chosen model in `sessionStorage`. */
export async function startOpenRouterPKCE({
  model = BYOK_PROVIDERS.openrouter.defaultModel,
  locationObj = globalThis.location,
  sessionStore = getSessionStorage(),
  cryptoImpl = globalThis.crypto,
  navigate = true,
} = {}) {
  const { verifier, challenge, method } = await createPkcePair(cryptoImpl);
  if (!sessionStore) {
    throw new Error('Session storage is required to complete OAuth PKCE sign-in.');
  }
  // The provider needs only the chapter path. Do not forward personal
  // query parameters, embedded credentials, or private fragment state.
  const cleanCallback = new URL(locationObj.href);
  cleanCallback.username = '';
  cleanCallback.password = '';
  cleanCallback.search = '';
  cleanCallback.hash = '';
  sessionStore.setItem(
    BYOK_PKCE_STATE_KEY,
    JSON.stringify({
      version: 1,
      verifier,
      model: model || BYOK_PROVIDERS.openrouter.defaultModel,
      createdAt: Date.now(),
    }),
  );
  const authUrl = new URL(BYOK_PROVIDERS.openrouter.authUrl);
  authUrl.searchParams.set('callback_url', cleanCallback.toString());
  authUrl.searchParams.set('code_challenge', challenge);
  authUrl.searchParams.set('code_challenge_method', method);
  const target = authUrl.toString();
  if (navigate && typeof locationObj?.assign === 'function') {
    locationObj.assign(target);
  }
  return { authUrl: target, challenge, method };
}

/** Exchange an OpenRouter OAuth `?code=` callback for a session-only API key and scrub `code`/`state` from the URL. */
export async function completeOpenRouterPKCE({
  fetchImpl = globalThis.fetch,
  locationObj = globalThis.location,
  historyObj = globalThis.history,
  sessionStore = getSessionStorage(),
  localStore = getLocalStorage(),
} = {}) {
  if (!locationObj?.href) return null;
  let currentUrl;
  try {
    currentUrl = new URL(locationObj.href);
  } catch {
    return null;
  }
  const code = currentUrl.searchParams.get('code');
  if (!code) return null;

  let rawState = null;
  try {
    rawState = sessionStore?.getItem?.(BYOK_PKCE_STATE_KEY) ?? null;
  } catch {}
  // No sign-in was started here, so the code belongs to the page.
  if (!rawState) return null;

  // Take the sign-in code out of the address before any network call.
  currentUrl.searchParams.delete('code');
  currentUrl.searchParams.delete('state');
  const cleanUrl = currentUrl.pathname + currentUrl.search + currentUrl.hash;
  try {
    historyObj?.replaceState?.(historyObj.state ?? {}, '', cleanUrl);
  } catch { /* Ignore history errors in test stubs */ }

  try {
    sessionStore?.removeItem?.(BYOK_PKCE_STATE_KEY);
  } catch {}

  let state;
  try {
    state = JSON.parse(rawState);
  } catch {
    return null;
  }
  if (!state?.verifier || typeof state.verifier !== 'string') return null;
  // Require a valid non-future createdAt timestamp within the 15-minute PKCE window
  const now = Date.now();
  if (typeof state.createdAt !== 'number' || !Number.isFinite(state.createdAt) || state.createdAt > now || now - state.createdAt > 15 * 60 * 1000) {
    return null;
  }

  const response = await fetchImpl(BYOK_PROVIDERS.openrouter.tokenUrl, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json', Accept: 'application/json' },
    body: JSON.stringify({
      code,
      code_verifier: state.verifier,
      code_challenge_method: 'S256',
    }),
  });
  if (!response?.ok) {
    throw new Error(`OpenRouter sign-in exchange failed (HTTP ${response?.status ?? 'unknown'}).`);
  }
  const data = await response.json();
  const apiKey = typeof data?.key === 'string' ? data.key.trim() : '';
  if (!apiKey) {
    throw new Error('OpenRouter sign-in did not return an API key.');
  }
  return saveByokConfig(
    {
      enabled: true,
      provider: 'openrouter',
      model: state.model || BYOK_PROVIDERS.openrouter.defaultModel,
      endpoint: BYOK_PROVIDERS.openrouter.endpoint,
      apiKey,
      saveLocally: false,
      authMethod: 'oauth-pkce',
    },
    // This sign-in lasts for one session, so a remembered key stays.
    { sessionStore, localStore, keepStored: true },
  );
}

function mergeConsecutiveTurns(turns) {
  const merged = [];
  for (const turn of turns) {
    const role = turn.role === 'assistant' ? 'assistant' : 'user';
    const content = String(turn.content ?? '');
    if (merged.length && merged[merged.length - 1].role === role) {
      merged[merged.length - 1].content = `${merged[merged.length - 1].content}\n\n${content}`;
    } else {
      merged.push({ role, content });
    }
  }
  return merged;
}

/**
 * Build provider-specific request URL, headers, and body for direct browser BYOK requests.
 */
export function buildByokRequest({ config, messages, maxTokens = 2048, stream = true }) {
  const normalized = normalizeByokConfig(config);
  if (!normalized.enabled) {
    throw new Error('Custom AI provider is not enabled.');
  }
  if (byokNeedsKey(normalized)) {
    throw new Error('Your personal AI model needs its API key. Enter it in model settings, or switch back to the free shared model.');
  }
  const hasExplicitEndpoint = typeof config?.endpoint === 'string' && config.endpoint.trim().length > 0;
  const check = validateByokEndpoint(normalized.endpoint, normalized.provider, {
    allowCustomHttps: hasExplicitEndpoint,
  });
  let url = check.url;
  if (normalized.provider === 'ollama' && check.isLocal) {
    const parsed = new URL(url);
    if (parsed.pathname === '/api/generate') {
      parsed.pathname = '/v1/chat/completions';
      url = parsed.toString();
    }
  }
  // Older versions could save a cloud key with a local address, so a server on
  // this computer never gets one.
  const sendsKey = Boolean(normalized.apiKey && !check.isLocal);
  const provider = normalized.provider;
  const headers = {
    'Content-Type': 'application/json',
    Accept: stream ? 'text/event-stream' : 'application/json',
  };

  const systemText = messages
    .filter(m => m.role === 'system')
    .map(m => m.content)
    .join('\n\n');
  const conversation = mergeConsecutiveTurns(messages.filter(m => m.role !== 'system'));

  if (provider === 'anthropic') {
    if (sendsKey) {
      headers['x-api-key'] = normalized.apiKey;
    }
    headers['anthropic-version'] = '2023-06-01';
    headers['anthropic-dangerous-direct-browser-access'] = 'true';
    return {
      url,
      provider,
      format: 'anthropic',
      headers,
      body: JSON.stringify({
        model: normalized.model || BYOK_PROVIDERS.anthropic.defaultModel,
        ...byokOutputFields(normalized, maxTokens),
        ...(systemText ? { system: systemText } : {}),
        messages: conversation,
        stream,
      }),
    };
  }

  if (provider === 'google-gemini' && !url.includes('/openai/')) {
    // Native Gemini REST endpoint using x-goog-api-key header (never URL query param)
    if (sendsKey) {
      headers['x-goog-api-key'] = normalized.apiKey;
    }
    const baseUrl = url.replace(/\/$/, '');
    const model = normalized.model || BYOK_PROVIDERS['google-gemini'].defaultModel;
    const action = stream ? 'streamGenerateContent?alt=sse' : 'generateContent';
    return {
      url: `${baseUrl}/models/${encodeURIComponent(model)}:${action}`,
      provider,
      format: 'gemini-native',
      headers,
      body: JSON.stringify({
        contents: conversation.map(m => ({
          role: m.role === 'assistant' ? 'model' : 'user',
          parts: [{ text: m.content }],
        })),
        ...(systemText ? { systemInstruction: { parts: [{ text: systemText }] } } : {}),
        ...geminiThinkingFields(normalized),
      }),
    };
  }

  if (sendsKey) {
    headers.Authorization = `Bearer ${normalized.apiKey}`;
  }

  return {
    url,
    provider,
    format: 'openai',
    headers,
    body: JSON.stringify({
      model: normalized.model,
      messages,
      ...byokOutputFields(normalized, maxTokens),
      stream,
    }),
  };
}

/** Parse one SSE `data:` payload from an OpenAI-compatible, Anthropic, or native Gemini BYOK stream. */
export function parseByokEvent(rawData, format = 'openai') {
  if (rawData === '[DONE]') return { done: true };
  let payload;
  try {
    payload = JSON.parse(rawData);
  } catch {
    const malformed = new Error('The custom AI provider returned an unreadable stream.');
    malformed.malformed = true;
    throw malformed;
  }
  if (payload?.error) {
    const rawMsg = typeof payload.error === 'string'
      ? payload.error
      : (payload.error.message || 'The custom AI provider rejected the request.');
    throw new Error(redactSecrets(rawMsg));
  }

  if (format === 'anthropic') {
    if (payload.type === 'message_stop') return { done: true };
    if (payload.type === 'message_delta') {
      return { content: '', finishReason: normalizeFinishReason(payload.delta?.stop_reason) };
    }
    if (payload.type === 'content_block_delta' && typeof payload.delta?.text === 'string') {
      return { content: payload.delta.text, finishReason: null };
    }
    return { content: '', finishReason: null };
  }

  if (format === 'gemini-native') {
    const candidate = payload?.candidates?.[0];
    // A blocked question has no candidates, only a reason.
    const finish = candidate?.finishReason ?? payload?.promptFeedback?.blockReason;
    return {
      content: geminiText(payload),
      finishReason: normalizeFinishReason(finish),
      done: finish === 'STOP',
    };
  }

  const choice = payload?.choices?.[0];
  if (!choice) return { content: '', finishReason: null };
  if (choice.delta?.refusal) {
    const declined = new Error(DECLINED_MESSAGE);
    declined.discardPartial = true;
    throw declined;
  }
  const content = choice.delta?.content ?? '';
  if (typeof content !== 'string') {
    throw new Error('The custom AI provider returned an unexpected response.');
  }
  return { content, finishReason: normalizeFinishReason(choice.finish_reason) };
}
