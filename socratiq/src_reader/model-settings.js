// The "Connect your own AI" form and the line that names the model in use.
import {
  BYOK_PROVIDERS,
  BYOK_PERSISTED_KEY,
  byokNeedsKey,
  isOfficialHost,
  isSharedPublicOrigin,
  keepsStoredKey,
  readActiveByokConfig,
  saveByokConfig,
  clearByokConfig,
  isByokCleared,
  KEY_NOT_CLEARED,
  startOpenRouterPKCE,
  completeOpenRouterPKCE,
  validateByokKeyFormat,
} from '../src_shared/byok-provider.js';

const specOf = provider => BYOK_PROVIDERS[provider] || BYOK_PROVIDERS['google-gemini'];
// Every provider but the one in use has its own address.
const addressFor = (config, provider) => (config.enabled && config.provider === provider ? config.endpoint : BYOK_PROVIDERS[provider].endpoint);

/** `refreshPreferences` reloads the form that shares the panel with this one. */
export function createModelSettings({ shell, refreshPreferences }) {
  const field = name => shell.querySelector(`.reader-byok-${name}`);
  const panel = shell.querySelector('.reader-preferences');
  const body = shell.querySelector('.reader-body');
  const modelName = shell.querySelector('.reader-model-status');
  const footnoteLink = shell.querySelector('.reader-footnote-link');
  const providerSelect = field('provider');
  const modelInput = field('model');
  const portalLink = field('portal');
  const keyInput = field('key');
  const addressNote = field('address');
  const rememberInput = field('remember');
  const status = field('status');

  // What the form was filled with: the key, as opposed to one the reader entered, and
  // the provider and address.
  let loadedKey = '';
  let loaded = {};

  function open() {
    panel.dataset.byokFocus = 'true';
    panel.open = true;
    refresh();
    requestAnimationFrame(() => {
      body.scrollTop = 0;
      keyInput.focus({ preventScroll: true });
    });
  }

  function updatePortal(provider) {
    const spec = specOf(provider);
    portalLink.hidden = !spec.portalUrl;
    if (!spec.portalUrl) return;
    portalLink.href = spec.portalUrl;
    portalLink.textContent = spec.portalLabel || 'Get API key ↗';
  }

  // Say where a key would go before the reader pastes one. Only the host is
  // shown, because an address can also carry credentials.
  function refreshAddress(provider) {
    const endpoint = addressFor(loaded, provider);
    addressNote.hidden = isOfficialHost({ provider, endpoint });
    let host = 'an address that cannot be read';
    try { host = new URL(endpoint).host || host; } catch { /* Keep the general text. */ }
    // A server on this computer needs no key, and the reader sends it none.
    const sent = byokNeedsKey({ provider, endpoint }) ? 'questions and key' : 'questions';
    addressNote.textContent = addressNote.hidden ? '' : `Your ${sent} go to ${host}, the address set in Study tools.`;
  }

  function refresh() {
    const config = readActiveByokConfig();
    loadedKey = config.apiKey;
    loaded = config;
    const sharedHost = isSharedPublicOrigin();
    providerSelect.value = config.provider;
    modelInput.value = config.model || specOf(config.provider).defaultModel;
    keyInput.value = config.apiKey || '';
    rememberInput.disabled = sharedHost;
    rememberInput.checked = !sharedHost && Boolean(config.saveLocally);
    if (sharedHost) {
      rememberInput.title = 'Keys stay session-only on shared preview domains.';
    } else {
      rememberInput.removeAttribute('title');
    }
    updatePortal(config.provider);
    refreshAddress(config.provider);
    refreshModelName();
  }

  function refreshModelName() {
    const config = readActiveByokConfig();
    const { shortLabel } = specOf(config.provider);
    modelName.textContent = !config.enabled ? 'Free shared model'
      : byokNeedsKey(config) ? `${shortLabel} needs its API key` : `Connected: ${shortLabel} (${config.model})`;
    footnoteLink.textContent = config.enabled ? 'Manage model' : 'Connect your own Gemini or Claude';
  }

  function connect() {
    const provider = providerSelect.value;
    const spec = specOf(provider);
    const apiKey = keyInput.value.trim();
    // Keep the address saved for this provider, which Study Tools can set.
    const active = readActiveByokConfig();
    const sameProvider = active.enabled && active.provider === provider;
    const endpoint = addressFor(active, provider);
    if (endpoint !== addressFor(loaded, provider)) {
      refresh();
      status.textContent = `Nothing was sent or saved, because another tab changed the address for ${spec.shortLabel}. Check the service in Study tools, then enter your key again.`;
      return;
    }
    if (byokNeedsKey({ provider, endpoint, apiKey })) {
      status.textContent = 'Paste an API key or use Sign in with OpenRouter.';
      return;
    }
    const validation = validateByokKeyFormat(provider, apiKey);
    if (apiKey && !validation.valid) {
      status.textContent = validation.reason;
      return;
    }
    if (apiKey && apiKey === loadedKey && !(sameProvider && active.apiKey === apiKey)) {
      loadedKey = keyInput.value = '';
      loaded = { ...loaded, apiKey: '', saveLocally: false };
      refreshModelName();
      status.textContent = 'This key is no longer saved here. Paste your key again. If it needs a custom address, set that in Study tools first.';
      return;
    }
    const next = {
      enabled: true,
      provider,
      model: modelInput.value.trim() || spec.defaultModel,
      endpoint,
      apiKey,
      saveLocally: rememberInput.checked,
      authMethod: 'manual',
    };
    const keepStored = keepsStoredKey(loaded, next);
    const saved = saveByokConfig(keepStored ? { ...next, saveLocally: false } : next, { keepStored });
    refresh();
    status.textContent = `Selected ${spec.shortLabel} (${saved.model})${isOfficialHost(saved) ? '' : ' at your saved custom address'}.`;
    if (saved.saveLocally && apiKey) {
      let confirmed = false;
      try {
        const stored = JSON.parse(localStorage.getItem(BYOK_PERSISTED_KEY));
        confirmed = stored?.provider === provider && stored.apiKey === apiKey && stored.saveLocally === true;
      } catch { /* The current page can still use the configured model. */ }
      status.textContent += confirmed ? ' Key remembered in this browser.' : ' Could not confirm key storage.';
    }
  }

  field('open-inline').addEventListener('click', open);
  footnoteLink.addEventListener('click', () => {
    refreshPreferences();
    open();
  });
  field('back-inline').addEventListener('click', () => {
    delete panel.dataset.byokFocus;
    refreshPreferences();
  });
  providerSelect.addEventListener('change', () => {
    // Credentials and permission to remember them are provider-specific.
    keyInput.value = '';
    rememberInput.checked = false;
    status.textContent = '';
    const spec = specOf(providerSelect.value);
    modelInput.value = spec.defaultModel;
    updatePortal(spec.id);
    refreshAddress(spec.id);
  });
  field('sso').addEventListener('click', () => {
    const chosenModel = providerSelect.value === 'openrouter' && modelInput.value.trim()
      ? modelInput.value.trim()
      : BYOK_PROVIDERS.openrouter.defaultModel;
    void startOpenRouterPKCE({ model: chosenModel }).catch(error => {
      status.textContent = error?.message || 'Could not start OpenRouter sign-in.';
    });
  });
  field('connect').addEventListener('click', connect);
  field('disconnect').addEventListener('click', () => {
    clearByokConfig();
    refresh();
    status.textContent = isByokCleared()
      ? 'Switched back to the free shared model. Personal key cleared.' : KEY_NOT_CLEARED;
  });
  window.addEventListener('socratiq:byok-changed', refresh);
  // Another tab can connect or clear the model that the next question would use.
  window.addEventListener('storage', refreshModelName);

  // OpenRouter sends the reader back to the page with a code in the address.
  if (window.location.search.includes('code=')) {
    void completeOpenRouterPKCE().then(result => {
      if (!result?.enabled) return;
      refresh();
      status.textContent = 'Connected via OpenRouter SSO for this session.';
    }).catch(() => {
      status.textContent = 'The OpenRouter sign-in did not finish. Please try again.';
    });
  }
  refresh();

  return {
    refresh,
    destroy() {
      window.removeEventListener('socratiq:byok-changed', refresh);
      window.removeEventListener('storage', refreshModelName);
    },
  };
}
