import { isComposing } from '../src_shared/composing.js';
import { completeReaderStyles } from './styles.js';
import { renderSafeMarkdown } from './render.js';
import { createParagraphPicker } from './picker.js';
import { createPassageSessions, passageKey } from './passage-sessions.js';
import { createReaderEnvironment } from './environment.js';
import {
  readLearnerPreferences,
  saveLearnerPreferences,
  clearLearnerPreferences,
  SELECTION_CLIP_OPTIONS,
  DEFAULT_CLIP_ACTIONS,
  readClipActions,
  saveClipActions,
} from '../src_shared/preferences.js';
import {showGuide} from './guides.js';
import {createReaderTour} from './onboarding.js';
import {
  BYOK_PROVIDERS,
  BYOK_PERSISTED_KEY,
  byokNeedsKey,
  isOfficialHost,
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
import { resolveChapterTaxonomy } from '../src_shared/taxonomy-map.js';
import {
  HINT_LADDER_ATTEMPTS,
  MODE_QUESTIONS,
  modeHasNotes,
  normalizeCheckKey,
  normalizeConfidence,
  normalizeVerdict,
  redactKeyTermLeaks,
  scrubKeyEchoes,
  NEUTRAL_HINT,
  HELP_WITHHELD,
  splitTutorReply,
  UNCONFIRMED_FEEDBACK,
  verifyCorrectVerdict,
} from '../src_shared/tutor-policy.mjs';

const MAX_HISTORY_MESSAGES = 12;
const MAX_VISIBLE_TURNS = 12;
const INITIAL_QUESTION = MODE_QUESTIONS.explain;
// Explicit reader actions select a tutoring mode; free text never does.
const ACTION_MODES = new Set(['simplify', 'example', 'check', 'taxonomy', 'more', 'reveal', 'reflect']);
// The longest Retry-After the reader waits out before trying once more on its own.
const MAX_AUTO_RETRY_SECONDS = 120;
// Check steps change state only on a complete reply; a cut-off one is retried.
const CHECK_STEP_MODES = new Set(['check', 'check-respond', 'check-restate', 'reveal']);
// Modes that start a new line of explanation and therefore end a check exchange.
// Simplify, Show an example, and Map to taxonomy are help during a check and keep it open.
const CHECK_ENDING_MODES = new Set(['explain', 'more', 'reflect']);
const CHECK_HELP_MODES = new Set(['simplify', 'example', 'taxonomy']);
const HINT_REQUEST = 'Give me a hint.';
const HELP_LABELS = Object.freeze({ simplify: 'Simplify', example: 'an example', taxonomy: 'the taxonomy map' });

/**
 * Mount the focused SocratiQ reader.
 *
 * `captureSelection()` should return a plain snapshot with `quote`, `context`,
 * `title`, `section`, `url`, `volume`, `version`, and a viewport `rect`, or null.
 * `requestExplanation()` receives the active source, current question, prior
 * completed turns, an AbortSignal, and an onChunk callback. `history` contains
 * prior turns only; the current `question` is passed separately. Each history
 * item has the shape `{ role: 'user' | 'assistant', content: string }`.
 */
export function mountReader({ captureSelection, captureParagraph, requestExplanation, onRevealSource, onOpenStudy }) {
  if (typeof captureSelection !== 'function' || typeof requestExplanation !== 'function') {
    throw new TypeError('mountReader requires captureSelection and requestExplanation functions.');
  }

  const host = document.createElement('div');
  host.id = 'socratiq-reader';
  // Tab order follows the DOM. Placing the reader before the page content puts
  // the launcher right after the site header instead of after the chapter's
  // whole table of contents; its controls are fixed-position, so layout is unchanged.
  const contentRoot = document.getElementById('quarto-content');
  if (contentRoot?.parentNode) contentRoot.parentNode.insertBefore(host, contentRoot);
  else document.body.appendChild(host);
  if (!document.getElementById('socratiq-host-layout')) {
    const hostLayoutStyle = document.createElement('style');
    hostLayoutStyle.id = 'socratiq-host-layout';
    hostLayoutStyle.textContent = `
      #tbl-socratiq-controls table.table, #tbl-socratiq-controls table { display: table !important; width: 100% !important; table-layout: fixed !important; }
      #tbl-socratiq-controls th, #tbl-socratiq-controls td { white-space: normal !important; overflow-wrap: break-word !important; word-break: normal !important; }
      html[data-socratiq-picking="true"] main p:hover,
      html[data-socratiq-picking="true"] main li:hover,
      html[data-socratiq-picking="true"] main blockquote:hover,
      html[data-socratiq-picking="true"] main figcaption:hover,
      html[data-socratiq-picking="true"] main dd:hover,
      html[data-socratiq-picking="true"] [data-socratiq-candidate] {
        cursor: pointer !important;
        outline: 2px dashed rgba(165, 28, 48, 0.55) !important;
        outline-offset: 4px !important;
        border-radius: 4px !important;
      }
      @media (max-width: 800px) {
        #quarto-back-to-top { bottom: 4.5rem !important; }
        body { padding-bottom: 4.25rem; }
      }
    `;
    document.head.appendChild(hostLayoutStyle);
  }
  const root = host.attachShadow({ mode: 'open' });

  const style = document.createElement('style');
  style.textContent = completeReaderStyles;
  root.appendChild(style);

  const shell = document.createElement('div');
  shell.className = 'reader-shell';
  shell.innerHTML = `
    <button class="reader-launcher" type="button" aria-expanded="false" aria-controls="reader-panel">
      <span class="reader-mark" aria-hidden="true">S</span>
      <span>Ask SocratiQ</span>
    </button>
    <div class="selection-clip" role="toolbar" aria-label="Selection actions" hidden>
      <div class="selection-clip-bar">
        <button class="selection-action" type="button" data-clip-action="explain" title="Explain this passage">
          <span class="reader-mark" aria-hidden="true">S</span>
          <span>Explain this</span>
        </button>
        <button class="selection-clip-btn" type="button" data-clip-action="ask" title="Ask a custom question about this passage">Ask…</button>
        <button class="selection-clip-btn" type="button" data-clip-action="check" title="Quiz me on this passage">Check me</button>
        <button class="selection-clip-btn" type="button" data-clip-action="taxonomy" title="Map this passage to the ML Systems Taxonomy">Taxonomy</button>
        <button class="selection-clip-btn" type="button" data-clip-action="simplify" title="Rewrite this passage in simpler terms" hidden>Simplify</button>
        <button class="selection-clip-btn" type="button" data-clip-action="example" title="Give a concrete worked example" hidden>Example</button>
        <button class="selection-clip-btn" type="button" data-clip-action="study" title="Open Study Tools with this passage" hidden>Study tools</button>
        <button class="selection-clip-config-btn" type="button" aria-label="Configure selection actions" aria-expanded="false" title="Configure selection actions">
          <span aria-hidden="true">⚙</span>
        </button>
      </div>
      <div class="selection-clip-menu" role="group" aria-label="Selection clip actions" hidden>
        <p class="selection-clip-menu-title">Selection bar actions</p>
        <div class="selection-clip-options"></div>
      </div>
    </div>
    <section class="reader-panel" id="reader-panel" role="region" aria-label="SocratiQ focused reader" hidden>
      <header class="reader-header">
        <div class="reader-heading">
          <p class="reader-eyebrow">SocratiQ reader</p>
          <h2 class="reader-title">Ask about the text</h2>
          <p class="reader-header-note">A focused explanation, grounded in this passage.</p>
        </div>
        <button class="reader-icon-button reader-close" type="button" aria-label="Close SocratiQ reader" title="Close">
          <span aria-hidden="true">×</span>
        </button>
      </header>
      <label class="reader-sessions" hidden>Recent passages
        <select class="reader-session-select" aria-label="Recent passages"></select>
      </label>
      <p class="reader-privacy">The selected passage and surrounding section are sent with your learning preferences for AI explanation when you ask.</p>
      <div class="reader-body" role="region" aria-label="Selected passage and answers" tabindex="0">
      <details class="reader-preferences">
        <summary>Learning preferences</summary>
        <div class="reader-preferences-fields">
          <label>Explanation level<select class="reader-level"><option value="beginner">Beginner — define the essentials</option><option value="intermediate">Intermediate — connect concepts</option><option value="advanced">Advanced — examine trade-offs</option></select></label>
          <label>What do you already know? <span>(optional)</span><textarea class="reader-background" rows="1" maxlength="1200" placeholder="For example: I know Python; hardware is new to me."></textarea></label>
          <label>How should explanations help you? <span>(optional)</span><textarea class="reader-teaching" rows="1" maxlength="800" placeholder="For example: Define symbols and use everyday analogies."></textarea></label>
          <fieldset class="reader-clip-prefs">
            <legend>Selection bar actions</legend>
            <div class="reader-clip-prefs-options"></div>
          </fieldset>
          <fieldset class="reader-byok-box">
            <legend>Connect your own AI (optional) <button type="button" class="reader-byok-back-inline">← Learning preferences</button></legend>
            <button type="button" class="reader-byok-sso">Sign in with OpenRouter (Gemini / Claude / GPT)</button>
            <label>Provider<select class="reader-byok-provider"><option value="google-gemini">Google Gemini (${BYOK_PROVIDERS['google-gemini'].defaultModel})</option><option value="anthropic">Anthropic Claude (${BYOK_PROVIDERS.anthropic.defaultModel})</option><option value="openrouter">OpenRouter (Gemini / Claude / GPT)</option><option value="openai">OpenAI (${BYOK_PROVIDERS.openai.defaultModel})</option><option value="groq">Groq (${BYOK_PROVIDERS.groq.defaultModel})</option><option value="ollama">Local Ollama (${BYOK_PROVIDERS.ollama.defaultModel})</option></select></label>
            <label>Model<input type="text" class="reader-byok-model" value="${BYOK_PROVIDERS['google-gemini'].defaultModel}" maxlength="160"></label>
            <p class="reader-byok-address" id="reader-byok-address" hidden></p>
            <label>API key <a class="reader-byok-portal" href="https://aistudio.google.com/app/apikey" target="_blank" rel="noopener noreferrer">Get free Gemini key ↗</a><input type="password" class="reader-byok-key" aria-describedby="reader-byok-address" autocomplete="off" spellcheck="false" maxlength="512" placeholder="Paste API key (session-only by default)"></label>
            <label class="selection-clip-option"><input type="checkbox" class="reader-byok-remember"><span>Remember key in this browser</span></label>
            <div class="reader-preference-actions"><button type="button" class="reader-byok-connect">Connect model</button><button type="button" class="reader-byok-disconnect">Use free shared model</button></div>
            <p class="reader-byok-status" role="status" aria-live="polite"></p>
          </fieldset>
          <p>Saved in this browser. Included when you ask AI; avoid sensitive details. Changes apply to your next question.</p>
          <div class="reader-preference-actions"><button type="button" class="reader-preferences-save">Save preferences</button><button type="button" class="reader-preferences-clear">Clear preferences</button><button type="button" class="reader-byok-open-inline" aria-label="Personal AI model (Gemini, Claude, OpenRouter)…" title="Personal AI model (Gemini, Claude, OpenRouter)…">Personal AI model…</button></div>
          <p class="reader-preferences-status" role="status" aria-live="polite"></p>
        </div>
      </details>
      <div class="reader-tools" hidden>
        <button class="reader-study" type="button">Study tools</button>
        <button class="reader-tour-replay" type="button">Replay tour</button>
        <button class="reader-tour-replay reader-guides" type="button" aria-haspopup="dialog">Guides</button>
        <span class="reader-study-status" role="status" aria-live="polite"></span>
      </div>
        <section class="reader-source" aria-label="Selected source" hidden>
          <div class="reader-source-head">
            <p class="reader-source-label">Selected passage</p>
            <span class="reader-taxonomy-badge" hidden></span>
          </div>
          <a class="reader-source-link" target="_blank" rel="noopener noreferrer"></a>
          <p class="reader-quote"></p>
        </section>
        <div class="reader-instruction">
          <strong>Select a passage to begin.</strong>
          Choose a paragraph to preview, or highlight text and select “Explain this.”<span class="reader-keyboard-tip"> For a selection, press <kbd>Ctrl</kbd>+<kbd>Shift</kbd>+<kbd>E</kbd>.</span>
          <button class="reader-choose" type="button">Choose a paragraph</button>
        </div>
        <div class="reader-thread" role="log" aria-label="Explanation conversation" aria-live="off"></div>
        <div class="reader-learning" role="group" aria-label="Learning actions" hidden>
          <button class="reader-explain" type="button">Explain passage</button>
          <button type="button" data-learning="simplify">Simplify</button>
          <button type="button" data-learning="example">Show an example</button>
          <button type="button" data-learning="check">Check my understanding</button>
          <button type="button" data-learning="taxonomy">Map to taxonomy</button>
          <button type="button" data-learning="more" hidden>More detail</button>
          <button type="button" class="reader-reset">Start over</button>
          <button class="reader-choose" type="button">Choose another paragraph</button>
        </div>
      </div>
      <p class="reader-status" role="status" aria-live="polite"></p>
      <div class="reader-error" hidden>
        <span class="reader-error-text" role="alert"></span>
        <span class="reader-retry-countdown" aria-hidden="true"></span>
        <button class="reader-retry" type="button">Retry</button>
      </div>
      <div class="reader-check-bar" role="group" aria-label="Check actions" hidden>
        <p class="reader-check-progress" id="socratiq-reader-check-progress" hidden></p>
        <button type="button" data-learning="hint" hidden>Give me a hint</button>
        <button type="button" data-learning="reveal" hidden>Show the answer</button>
        <button type="button" data-learning="next" hidden>Next question</button>
        <button type="button" data-learning="reflect" hidden>End check</button>
      </div>
      <div class="reader-confidence" role="group" aria-label="How sure are you? Optional" hidden>
        <span class="reader-confidence-label" aria-hidden="true">How sure are you?</span>
        <button type="button" data-confidence="guess" aria-pressed="false">Guessing</button>
        <button type="button" data-confidence="fair" aria-pressed="false">Fairly sure</button>
        <button type="button" data-confidence="sure" aria-pressed="false">Sure</button>
      </div>
      <form class="reader-composer" aria-disabled="true">
        <textarea rows="1" aria-label="Ask a follow-up question" aria-describedby="socratiq-reader-footnote" placeholder="Select a passage to begin" disabled></textarea>
        <button class="reader-send" type="submit" aria-label="Send question" title="Send" disabled>
          <span aria-hidden="true">↑</span>
        </button>
        <button class="reader-stop" type="button" aria-label="Stop explanation" hidden>Stop</button>
      </form>
      <p id="socratiq-reader-footnote" class="reader-footnote">SocratiQ uses AI and can make mistakes. Check claims in the book.</p>
      <p class="reader-model-bar"><span class="reader-model-status">Free shared model</span> · <button type="button" class="reader-footnote-link">Connect your own Gemini or Claude</button></p>
    </section>
  `;
  root.appendChild(shell);

  const sessionPicker = shell.querySelector('.reader-session-select');
  const studyButton = shell.querySelector('.reader-study');
  const studyStatus = shell.querySelector('.reader-study-status');
  shell.querySelector('.reader-tools').hidden = false;
  studyButton.hidden = typeof onOpenStudy !== 'function';
  const sessionControl = shell.querySelector('.reader-sessions');
  const launcher = shell.querySelector('.reader-launcher');
  const panel = shell.querySelector('.reader-panel');
  const closeButton = shell.querySelector('.reader-close');
  const selectionClip = shell.querySelector('.selection-clip');
  const clipButtons = [...shell.querySelectorAll('[data-clip-action]')];
  const clipConfigButton = shell.querySelector('.selection-clip-config-btn');
  const clipMenu = shell.querySelector('.selection-clip-menu');
  const clipOptionsBox = shell.querySelector('.selection-clip-options');
  const prefsClipOptionsBox = shell.querySelector('.reader-clip-prefs-options');
  const sourceCard = shell.querySelector('.reader-source');
  const sourceLink = shell.querySelector('.reader-source-link');
  const sourceQuote = shell.querySelector('.reader-quote');
  const instruction = shell.querySelector('.reader-instruction');
  const learningActions = shell.querySelector('.reader-learning');
  const learningButtons = [...shell.querySelectorAll('[data-learning]')];
  const resetButton = shell.querySelector('.reader-reset');
  const confidenceGroup = shell.querySelector('.reader-confidence');
  const confidenceButtons = [...shell.querySelectorAll('[data-confidence]')];
  const explainButton = shell.querySelector('.reader-explain');
  const chooseButtons = [...shell.querySelectorAll('.reader-choose')];
  const thread = shell.querySelector('.reader-thread');
  const status = shell.querySelector('.reader-status');
  const errorBox = shell.querySelector('.reader-error');
  const errorText = shell.querySelector('.reader-error-text');
  const retryCountdown = shell.querySelector('.reader-retry-countdown');
  const checkProgress = shell.querySelector('.reader-check-progress');
  const checkBar = shell.querySelector('.reader-check-bar');
  const retryButton = shell.querySelector('.reader-retry');
  const composer = shell.querySelector('.reader-composer');
  const input = shell.querySelector('.reader-composer textarea');
  input.maxLength = 2000;
  const sendButton = shell.querySelector('.reader-send');
  const stopButton = shell.querySelector('.reader-stop');
  const readerBody = shell.querySelector('.reader-body');
  const sessions = createPassageSessions({
    thread, body: readerBody, input, status, errorText, errorBox, retryButton,
    select: sessionPicker, control: sessionControl,
  });
  const environment = createReaderEnvironment({ host, shell });
  const preferencesControl = shell.querySelector('.reader-preferences');
  const levelInput = shell.querySelector('.reader-level');
  const backgroundInput = shell.querySelector('.reader-background');
  const teachingInput = shell.querySelector('.reader-teaching');
  const preferenceStatus = shell.querySelector('.reader-preferences-status');
  const modelStatusNode = shell.querySelector('.reader-model-status');
  const footnoteLink = shell.querySelector('.reader-footnote-link');
  const byokSsoBtn = shell.querySelector('.reader-byok-sso');
  const byokProviderSelect = shell.querySelector('.reader-byok-provider');
  const byokModelInput = shell.querySelector('.reader-byok-model');
  const byokPortalLink = shell.querySelector('.reader-byok-portal');
  const byokKeyInput = shell.querySelector('.reader-byok-key');
  const byokAddressNode = shell.querySelector('.reader-byok-address');
  const byokRememberInput = shell.querySelector('.reader-byok-remember');
  const byokConnectBtn = shell.querySelector('.reader-byok-connect');
  const byokDisconnectBtn = shell.querySelector('.reader-byok-disconnect');
  const byokStatusNode = shell.querySelector('.reader-byok-status');
  const byokOpenInlineBtn = shell.querySelector('.reader-byok-open-inline');
  const byokBackInlineBtn = shell.querySelector('.reader-byok-back-inline');

  byokOpenInlineBtn?.addEventListener('click', () => {
    preferencesControl.dataset.byokFocus = 'true';
    preferencesControl.open = true;
    refreshByokUI();
    requestAnimationFrame(() => {
      readerBody.scrollTop = 0;
      byokKeyInput?.focus({ preventScroll: true });
    });
  });

  byokBackInlineBtn?.addEventListener('click', () => {
    delete preferencesControl.dataset.byokFocus;
    refreshPreferences();
  });

  function updateByokPortal(providerId) {
    const spec = BYOK_PROVIDERS[providerId] || BYOK_PROVIDERS['google-gemini'];
    if (byokPortalLink) {
      if (spec.portalUrl) {
        byokPortalLink.href = spec.portalUrl;
        byokPortalLink.textContent = spec.portalLabel || 'Get API key ↗';
        byokPortalLink.hidden = false;
      } else {
        byokPortalLink.hidden = true;
      }
    }
  }

  // The key this form was filled with, as opposed to one the reader entered.
  let loadedKey = '';
  // The provider and address it was filled with. Every other provider uses its own address.
  let loaded = {};
  const addressFor = (config, provider) => (config.enabled && config.provider === provider ? config.endpoint : BYOK_PROVIDERS[provider].endpoint);

  // Say where a key would go before the reader pastes one. Only the host is
  // shown, because an address can also carry credentials.
  function refreshByokAddress(provider) {
    const endpoint = addressFor(loaded, provider);
    byokAddressNode.hidden = isOfficialHost({ provider, endpoint });
    let host = 'an address that cannot be read';
    try { host = new URL(endpoint).host || host; } catch { /* Keep the general text. */ }
    // A server on this computer needs no key, and the reader sends it none.
    const sent = byokNeedsKey({ provider, endpoint }) ? 'questions and key' : 'questions';
    byokAddressNode.textContent = byokAddressNode.hidden ? '' : `Your ${sent} go to ${host}, the address set in Study tools.`;
  }

  function refreshByokUI() {
    const cfg = readActiveByokConfig();
    const spec = BYOK_PROVIDERS[cfg.provider] || BYOK_PROVIDERS['google-gemini'];
    loadedKey = cfg.apiKey;
    loaded = cfg;
    if (byokProviderSelect) byokProviderSelect.value = cfg.provider;
    if (byokModelInput) byokModelInput.value = cfg.model || spec.defaultModel;
    if (byokKeyInput) byokKeyInput.value = cfg.apiKey || '';
    if (byokRememberInput) byokRememberInput.checked = Boolean(cfg.saveLocally);
    updateByokPortal(cfg.provider);
    refreshByokAddress(cfg.provider);
    refreshByokStatus();
  }

  function refreshByokStatus() {
    const cfg = readActiveByokConfig();
    const spec = BYOK_PROVIDERS[cfg.provider] || BYOK_PROVIDERS['google-gemini'];
    if (cfg.enabled) {
      if (modelStatusNode) modelStatusNode.textContent = byokNeedsKey(cfg) ? `${spec.shortLabel} needs its API key` : `Connected: ${spec.shortLabel} (${cfg.model})`;
      if (footnoteLink) footnoteLink.textContent = 'Manage model';
    } else {
      if (modelStatusNode) modelStatusNode.textContent = 'Free shared model';
      if (footnoteLink) footnoteLink.textContent = 'Connect your own Gemini or Claude';
    }
  }
  refreshByokUI();

  footnoteLink?.addEventListener('click', () => {
    preferencesControl.dataset.byokFocus = 'true';
    preferencesControl.open = true;
    refreshPreferences();
    refreshByokUI();
    requestAnimationFrame(() => {
      readerBody.scrollTop = 0;
      byokKeyInput?.focus({ preventScroll: true });
    });
  });

  byokProviderSelect?.addEventListener('change', () => {
    const spec = BYOK_PROVIDERS[byokProviderSelect.value] || BYOK_PROVIDERS['google-gemini'];
    // Credentials and permission to remember them are provider-specific.
    byokKeyInput.value = '';
    byokRememberInput.checked = false;
    byokStatusNode.textContent = '';
    byokModelInput.value = spec.defaultModel;
    updateByokPortal(spec.id);
    refreshByokAddress(spec.id);
  });

  byokSsoBtn?.addEventListener('click', () => {
    void startOpenRouterPKCE().catch((err) => {
      if (byokStatusNode) byokStatusNode.textContent = err?.message || 'Could not start OpenRouter sign-in.';
    });
  });

  byokConnectBtn?.addEventListener('click', () => {
    const provider = byokProviderSelect.value;
    const spec = BYOK_PROVIDERS[provider] || BYOK_PROVIDERS['google-gemini'];
    const apiKey = byokKeyInput.value.trim();
    // Keep the address saved for this provider, which Study Tools can set.
    const active = readActiveByokConfig();
    const sameProvider = active.enabled && active.provider === provider;
    const endpoint = addressFor(active, provider);
    if (endpoint !== addressFor(loaded, provider)) {
      refreshByokUI();
      byokStatusNode.textContent = `Nothing was sent or saved, because another tab changed the address for ${spec.shortLabel}. Check the service in Study tools, then enter your key again.`;
      return;
    }
    if (byokNeedsKey({ provider, endpoint, apiKey })) {
      byokStatusNode.textContent = 'Paste an API key or use Sign in with OpenRouter.';
      return;
    }
    const validation = validateByokKeyFormat(provider, apiKey);
    if (apiKey && !validation.valid) {
      byokStatusNode.textContent = validation.reason;
      return;
    }
    if (apiKey && apiKey === loadedKey && !(sameProvider && active.apiKey === apiKey)) {
      loadedKey = byokKeyInput.value = '';
      loaded = { ...loaded, apiKey: '', saveLocally: false };
      refreshByokStatus();
      byokStatusNode.textContent = 'This key is no longer saved here. Paste your key again. If it needs a custom address, set that in Study tools first.';
      return;
    }
    const next = {
      enabled: true,
      provider,
      model: byokModelInput.value.trim() || spec.defaultModel,
      endpoint,
      apiKey,
      saveLocally: byokRememberInput.checked,
      authMethod: 'manual',
    };
    const keepStored = keepsStoredKey(loaded, next);
    const saved = saveByokConfig(keepStored ? { ...next, saveLocally: false } : next, { keepStored });
    refreshByokUI();
    const label = `Selected ${spec.shortLabel} (${saved.model})${isOfficialHost(saved) ? '' : ' at your saved custom address'}.`;
    byokStatusNode.textContent = label;
    if (saved.saveLocally && apiKey) {
      let confirmed = false;
      try {
        const stored = JSON.parse(localStorage.getItem(BYOK_PERSISTED_KEY));
        confirmed = stored?.provider === provider && stored.apiKey === apiKey && stored.saveLocally === true;
      } catch { /* The current page can still use the configured model. */ }
      byokStatusNode.textContent += confirmed ? ' Key remembered in this browser.' : ' Could not confirm key storage.';
    }
  });

  byokDisconnectBtn?.addEventListener('click', () => {
    clearByokConfig();
    refreshByokUI();
    byokStatusNode.textContent = isByokCleared()
      ? 'Switched back to the free shared model. Personal key cleared.' : KEY_NOT_CLEARED;
  });

  const handleByokChanged = () => refreshByokUI();
  window.addEventListener('socratiq:byok-changed', handleByokChanged);
  // Another tab can connect or clear the model that the next question would use.
  window.addEventListener('storage', refreshByokStatus);

  if (typeof window !== 'undefined' && window.location?.search?.includes('code=')) {
    void completeOpenRouterPKCE().then((res) => {
      if (res?.enabled) {
        refreshByokUI();
        if (byokStatusNode) byokStatusNode.textContent = 'Connected via OpenRouter SSO for this session.';
      }
    }).catch(() => {
      if (byokStatusNode) byokStatusNode.textContent = 'The OpenRouter sign-in did not finish. Please try again.';
    });
  }
  function renderClipOptionCheckboxes(container) {
    if (!container) return;
    container.replaceChildren();
    for (const option of SELECTION_CLIP_OPTIONS) {
      if (option.id === 'study' && typeof onOpenStudy !== 'function') continue;
      const label = document.createElement('label');
      label.className = 'selection-clip-option';
      const checkbox = document.createElement('input');
      checkbox.type = 'checkbox';
      checkbox.value = option.id;
      checkbox.dataset.clipOption = option.id;
      checkbox.addEventListener('change', () => {
        const checked = [...container.querySelectorAll('input[data-clip-option]:checked')].map(el => el.value);
        saveClipActions(checked);
        syncClipButtons();
        if (!selectionClip.hidden && pendingSource?.rect) {
          environment.positionSelectionAction(selectionClip, pendingSource.rect);
        }
      });
      const text = document.createElement('span');
      text.textContent = option.shortLabel;
      label.append(checkbox, text);
      container.appendChild(label);
    }
  }
  renderClipOptionCheckboxes(clipOptionsBox);
  renderClipOptionCheckboxes(prefsClipOptionsBox);

  function syncClipButtons() {
    const enabled = new Set(readClipActions());
    for (const button of clipButtons) {
      const action = button.dataset.clipAction;
      if (action === 'study' && typeof onOpenStudy !== 'function') {
        button.hidden = true;
        continue;
      }
      button.hidden = !enabled.has(action);
    }
    for (const checkbox of shell.querySelectorAll('input[data-clip-option]')) {
      checkbox.checked = enabled.has(checkbox.dataset.clipOption);
    }
  }
  syncClipButtons();

  function closeClipMenu() {
    if (!clipMenu) return;
    clipMenu.hidden = true;
    clipConfigButton?.setAttribute('aria-expanded', 'false');
  }

  function refreshPreferences() {
    const preferences = readLearnerPreferences();
    levelInput.value = preferences.level;
    backgroundInput.value = preferences.background;
    teachingInput.value = preferences.instructions;
    syncClipButtons();
  }
  refreshPreferences();
  preferencesControl.querySelector('summary').addEventListener('click', () => {
    delete preferencesControl.dataset.byokFocus;
    if (!preferencesControl.open) {refreshPreferences(); preferenceStatus.textContent = '';}
  });
  shell.querySelector('.reader-preferences-save').addEventListener('click', () => {
    const {persisted} = saveLearnerPreferences({level: levelInput.value, background: backgroundInput.value, instructions: teachingInput.value});
    refreshPreferences();
    preferenceStatus.textContent = persisted ? 'Preferences saved in this browser.' : 'Preferences apply on this page. Browser storage is unavailable.';
  });
  shell.querySelector('.reader-preferences-clear').addEventListener('click', () => {
    const {persisted} = clearLearnerPreferences();
    saveClipActions([...DEFAULT_CLIP_ACTIONS]);
    refreshPreferences();
    preferenceStatus.textContent = persisted ? 'Preferences cleared. Explanation level reset to Intermediate.' : 'Preferences cleared for this page. Browser storage is unavailable.';
  });
  const tour = createReaderTour({shell, targets: {
    preferences: () => preferencesControl.querySelector('summary'),
    choose: () => [...shell.querySelectorAll('.reader-choose')].find(button => button.getClientRects().length) || sourceCard,
    study: () => studyButton.hidden ? shell.querySelector('.reader-tour-replay') : studyButton,
  }});
  shell.querySelector('.reader-tour-replay').addEventListener('click', () => tour.start({replay: true}));

  shell.querySelector('.reader-guides').addEventListener('click', event => {
    tour.stop({restoreFocus: false});
    showGuide('passages', event.currentTarget);
  });

  let pendingSource = null;
  let activeSource = null;
  let history = [];
  let activeController = null;
  let activeAnswerNode = null;
  let lastFailedQuestion = null;
  let lastFailedMode = 'followup';
  let failedUserTurn = null;
  // Check my understanding: null, or {phase, current, log, asked}. phase is
  // 'asking' (answers are graded), 'restate' (the answer was shown; the next
  // message is a restatement), or 'done' (finished; offer Next question).
  let check = null;
  let pendingConfidence = null;
  let retryTimer = 0;
  let retryPlainMessage = '';
  let activeMode = null;
  let activeAttempt = '';
  let activeUserTurn = null;
  let autoRetryUsed = false;
  let visibleTurns = 0;
  let selectionTimer = 0;
  let selectionActionPressed = false;
  let studyBusy = false;
  let studyActive = false;
  let destroyed = false;

  function publishActiveSource(source = activeSource) {
    try {
      const payload = source ? {
        quote: source.quote,
        section: source.section,
        title: source.title,
        volume: source.volume,
        url: source.url,
      } : null;
      window.__SOCRATIQ_ACTIVE_SOURCE__ = payload;
      window.dispatchEvent(new CustomEvent('socratiq:active-source-updated', { detail: payload }));
    } catch {
      // Ignore environments where window properties are read-only.
    }
  }
  publishActiveSource(null);

  studyButton.addEventListener('click', async () => {
    if (studyBusy || studyActive || typeof onOpenStudy !== 'function') return;
    let needsReload = false;
    studyBusy = true;
    studyButton.disabled = true;
    studyStatus.textContent = 'Loading study tools…';
    stopRequest('Response stopped because study tools were opened.');
    clearTimeout(selectionTimer);
    picker?.stop();
    pendingSource = null;
    hideSelectionAction();
    publishActiveSource(activeSource);
    try {
      await onOpenStudy();
      if (!destroyed) suspendForStudy();
    } catch (error) {
      if (destroyed) return;
      needsReload = error?.cause === 'study-version';
      studyStatus.textContent = needsReload
        ? 'This reader and Study tools are different versions. Reload the page to update both.'
        : 'Study tools could not open. Check your connection and try again.';
      studyButton.textContent = needsReload ? 'Study tools' : 'Retry study tools';
    } finally {
      studyBusy = false;
      studyButton.disabled = needsReload;
    }
  });

  function suspendForStudy() {
    if (destroyed) return;
    studyActive = true;
    publishActiveSource(activeSource);
    clearTimeout(selectionTimer);
    picker?.stop();
    pendingSource = null;
    hideSelectionAction();
    closePanel({restoreFocus: false});
    shell.hidden = true;
  }

  function resumeFromStudy() {
    if (!studyActive || destroyed) return;
    studyActive = false;
    refreshPreferences();
    refreshByokUI();
    shell.hidden = false;
    studyStatus.textContent = '';
    studyButton.textContent = 'Study tools';
    openPanel('study');
    requestAnimationFrame(() => studyButton.focus({preventScroll: true}));
  }
  window.addEventListener('socratiq:open', suspendForStudy);
  window.addEventListener('socratiq:study-open', suspendForStudy);
  window.addEventListener('socratiq:close', resumeFromStudy);

  const picker = typeof captureParagraph === 'function' ? createParagraphPicker({
    shell, host, captureParagraph,
    onPick(source) {
      setActiveSource(source);
      preferencesControl.open = false;
      openPanel('picker');
      if (!visibleTurns) status.textContent = 'Passage ready. Choose Explain passage or ask a question.';
    },
    onCancel() { openPanel('launcher'); },
  }) : null;
  chooseButtons.forEach(button => {
    button.hidden = !picker;
    button.addEventListener('click', () => {
      clearTimeout(selectionTimer);
      pendingSource = null;
      hideSelectionAction();
      closePanel({restoreFocus: false});
      launcher.hidden = true;
      picker.start();
    });
  });
  explainButton.addEventListener('click', () => void submitQuestion(INITIAL_QUESTION, {mode: 'explain', initial: true}));

  sessionPicker.addEventListener('change', () => {
    const source = sessions.sourceForKey(sessionPicker.value);
    if (source) setActiveSource(source);
    pendingSource = null;
    hideSelectionAction();
  });

  launcher.addEventListener('click', () => {
    if (pendingSource) setActiveSource(pendingSource);
    openPanel('launcher');
  });

  selectionClip.addEventListener('pointerdown', (event) => {
    selectionActionPressed = true;
    if (event.pointerType !== 'touch' && !event.target.closest('input, label')) {
      event.preventDefault();
    }
  });
  selectionClip.addEventListener('pointercancel', () => {
    selectionActionPressed = false;
    pendingSource = null;
    hideSelectionAction();
  });
  clipConfigButton.addEventListener('click', () => {
    selectionActionPressed = false;
    const nextOpen = clipMenu.hidden;
    clipMenu.hidden = !nextOpen;
    clipConfigButton.setAttribute('aria-expanded', String(nextOpen));
    if (pendingSource?.rect) {
      environment.positionSelectionAction(selectionClip, pendingSource.rect);
    }
  });
  clipButtons.forEach((button) => {
    button.addEventListener('click', () => {
      selectionActionPressed = false;
      const source = pendingSource || activeSource;
      if (!source) return;
      const action = button.dataset.clipAction;
      hideSelectionAction();
      setActiveSource(source);
      if (action === 'study') {
        publishActiveSource(source);
        studyButton.click();
        return;
      }
      if (action === 'ask') {
        openPanel('selection', { focusInput: true });
        if (!visibleTurns) status.textContent = 'Passage ready. Type your question below.';
        return;
      }
      openPanel('selection');
      if (action === 'explain') {
        if (!history.length && !thread.childElementCount) {
          void submitQuestion(INITIAL_QUESTION, { mode: 'explain', initial: true });
        }
      } else if (ACTION_MODES.has(action)) {
        void submitQuestion(MODE_QUESTIONS[action], { mode: action, initial: !history.length && !thread.childElementCount });
      }
    });
  });

  learningButtons.forEach(button => button.addEventListener('click', () => {
    const action = button.dataset.learning;
    // A hint request is a try: it gets the current rung's hint, never the answer.
    if (action === 'hint') { void submitQuestion(HINT_REQUEST, { mode: 'check-respond' }); return; }
    const mode = action === 'next' ? 'check' : action;
    void submitQuestion(MODE_QUESTIONS[action], { mode });
  }));
  confidenceButtons.forEach(button => button.addEventListener('click', () => {
    const level = normalizeConfidence(button.dataset.confidence);
    pendingConfidence = pendingConfidence === level ? null : level;
    syncConfidenceButtons();
  }));
  resetButton.addEventListener('click', () => {
    clearConversation();
    updateComposerState();
    status.textContent = 'Conversation cleared. Ask about the same passage.';
    input.focus({ preventScroll: true });
  });
  closeButton.addEventListener('click', closePanel);
  sourceLink.addEventListener('click', event => {
    if (event.button !== 0 || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
    if (typeof onRevealSource !== 'function' || !activeSource) return;
    if (onRevealSource(activeSource)) {
      event.preventDefault();
      closePanel({restoreFocus: false});
    }
  });
  stopButton.addEventListener('click', () => stopRequest('Response stopped.'));
  retryButton.addEventListener('click', () => {
    if (!lastFailedQuestion || !activeSource) return;
    errorBox.hidden = true;
    void submitQuestion(lastFailedQuestion, { mode: lastFailedMode, reuseUserTurn: failedUserTurn, isRetry: true });
  });

  composer.addEventListener('submit', (event) => {
    event.preventDefault();
    const question = input.value.trim();
    if (!question || !activeSource || activeController) return;
    input.value = '';
    input.style.height = '';
    void submitQuestion(question, { mode: composerMode() });
  });

  input.addEventListener('keydown', (event) => {
    if (event.key === 'Enter' && !event.shiftKey && !isComposing(event)) {
      event.preventDefault();
      composer.requestSubmit();
    }
  });
  input.addEventListener('input', () => {
    input.style.height = 'auto';
    input.style.height = `${Math.min(input.scrollHeight, 110)}px`;
  });

  document.addEventListener('selectionchange', scheduleSelectionCapture);
  document.addEventListener('pointerup', scheduleSelectionCapture, true);
  // Keep compatibility with browsers that do not dispatch Pointer Events.
  document.addEventListener('mouseup', scheduleSelectionCapture, true);
  document.addEventListener('scroll', hideSelectionAction, { capture: true, passive: true });
  document.addEventListener('keydown', handleEscape, true);
  document.addEventListener('keydown', handleSelectionShortcut, true);

  function openPanel(origin, { focusInput = false } = {}) {
    if (studyActive) return;
    panel.dataset.launchOrigin = origin;
    panel.hidden = false;
    launcher.hidden = true;
    launcher.setAttribute('aria-expanded', 'true');
    hideSelectionAction();
    updateComposerState();
    requestAnimationFrame(() => {
      if (!panel.hidden && activeSource) {
        // Reading an explanation on touch should not open the software keyboard unless Ask… was explicitly chosen.
        const target = !input.disabled && (focusInput || !window.matchMedia('(pointer: coarse)').matches)
          ? input : readerBody;
        // The preview lives in a nested scroller. Keep the action in reach
        // without scrolling the book away from the selected paragraph.
        if (origin === 'picker' && !explainButton.hidden) {
          const body = readerBody.getBoundingClientRect();
          const source = sourceCard.getBoundingClientRect();
          const action = explainButton.getBoundingClientRect();
          readerBody.scrollTop += Math.max(source.top - body.top, action.bottom - body.bottom + 8);
        }
        target.focus({ preventScroll: true });
      }
      else if (!panel.hidden) closeButton.focus({ preventScroll: true });
      // Never cover an answer that is being generated; the tour waits for it.
      if (!panel.hidden && !activeController) tour.start();
    });
  }

  function closePanel({restoreFocus = true} = {}) {
    if (panel.hidden) return;
    tour.stop({restoreFocus: false});
    stopRequest('Response stopped because the reader was closed.');
    cancelRetryCountdown();
    panel.hidden = true;
    launcher.hidden = false;
    launcher.setAttribute('aria-expanded', 'false');
    hideSelectionAction();
    if (restoreFocus) requestAnimationFrame(() => environment.focusLauncher());
  }

  function handleEscape(event) {
    if (event.key !== 'Escape' || document.querySelector('dialog[data-sq-ui][open]')) return;
    if (!panel.hidden) {
      event.preventDefault();
      event.stopPropagation();
      closePanel();
    } else if (!selectionClip.hidden) {
      event.preventDefault();
      if (!clipMenu.hidden) closeClipMenu();
      else hideSelectionAction();
    }
  }

  function handleSelectionShortcut(event) {
    if (picker?.active || studyBusy || studyActive || document.querySelector('dialog[data-sq-ui][open]')) return;
    if (event.key.toLowerCase() !== 'e' || !event.shiftKey || event.altKey || (event.ctrlKey === event.metaKey)) return;
    let source;
    try {
      source = captureSelection();
    } catch {
      return;
    }
    // Without a selection the browser keeps its own shortcut.
    if (!source || !String(source.quote || '').trim()) return;
    event.preventDefault();
    event.stopPropagation();
    pendingSource = source;
    setActiveSource(source);
    hideSelectionAction();
    openPanel('selection');
    if (!history.length && !thread.childElementCount) void submitQuestion(INITIAL_QUESTION, { mode: 'explain', initial: true });
  }

  function stopRequest(message) {
    if (!activeController) return;
    const controller = activeController;
    activeController = null;
    controller.abort();
    const stoppedMode = activeMode;
    activeMode = null;
    // A stopped answer to a check is not lost: it goes back into the composer, and
    // its turn leaves the thread so resending does not show it twice.
    if ((stoppedMode === 'check-respond' || stoppedMode === 'check-restate') && activeAttempt && activeAttempt !== HINT_REQUEST && !input.value.trim()) {
      input.value = activeAttempt;
      if (activeUserTurn?.isConnected) {
        activeAnswerNode?.closest('.reader-turn')?.remove();
        activeUserTurn.remove();
        visibleTurns = Math.max(0, visibleTurns - 1);
        activeAnswerNode = null;
      }
    }
    activeAttempt = '';
    activeUserTurn = null;
    if (activeAnswerNode && (activeAnswerNode.textContent === 'Thinking…' || CHECK_STEP_MODES.has(stoppedMode))) {
      activeAnswerNode.textContent = 'Response stopped.';
    }
    activeAnswerNode = null;
    stopButton.hidden = true;
    sendButton.hidden = false;
    input.disabled = !activeSource;
    updateComposerState();
    status.textContent = message;
  }

  function scheduleSelectionCapture(event) {
    if (picker?.active || studyBusy) return;
    if (event?.composedPath?.().includes(host)) return;
    if (selectionActionPressed) return;
    if (selectionIsInsideReader()) return;
    clearTimeout(selectionTimer);
    selectionTimer = window.setTimeout(readSelection, event?.type === 'selectionchange' ? 90 : 40);
  }

  function readSelection() {
    if (studyBusy) return;
    if (studyActive) {
      try {
        const source = captureSelection();
        if (source && String(source.quote || '').trim()) {
          setActiveSource(source, { preserveInput: true });
        }
      } catch {
        // Ignore selection errors while Study Tools is open.
      }
      return;
    }
    try {
      const source = captureSelection();
      if (!source || !String(source.quote || '').trim()) {
        pendingSource = null;
        if (!panel.hidden) return;
        hideSelectionAction();
        return;
      }
      pendingSource = source;
      syncClipButtons();
      closeClipMenu();
      selectionClip.hidden = false;
      environment.positionSelectionAction(selectionClip, source.rect);
    } catch (error) {
      pendingSource = null;
      hideSelectionAction();
      openPanel('launcher');
      showCaptureError(error);
    }
  }

  function selectionIsInsideReader() {
    const selection = window.getSelection();
    return Boolean(selection?.anchorNode && selection.anchorNode.getRootNode() === root);
  }

  function hideSelectionAction() {
    closeClipMenu();
    selectionClip.hidden = true;
  }

  function setActiveSource(source, { preserveInput = false } = {}) {
    if (!source) return;
    pendingSource = null;
    clearTimeout(selectionTimer);
    const savedInputValue = preserveInput ? input.value : '';
    const savedInputHeight = preserveInput ? input.style.height : '';
    if (passageKey(source) !== passageKey(activeSource)) {
      stopRequest('Response stopped.');
      cancelRetryCountdown();
      sessions.save(activeSource, { history, visibleTurns, lastFailedQuestion, lastFailedMode, failedUserTurn, check, pendingConfidence });
      clearConversation();
      const restored = sessions.activate(source);
      activeSource = restored.source;
      if (restored.conversation) {
        ({ history, visibleTurns, lastFailedQuestion, lastFailedMode, failedUserTurn, check } = restored.conversation);
        pendingConfidence = restored.conversation.pendingConfidence ?? null;
      }
      syncConfidenceButtons();
    } else {
      activeSource = source;
    }
    if (preserveInput && savedInputValue) {
      input.value = savedInputValue;
      input.style.height = savedInputHeight;
    }
    publishActiveSource(activeSource);
    renderSource(activeSource);
    sessions.render(activeSource);
    updateComposerState();
  }

  function renderSource(source) {
    const url = safeSourceUrl(source.url);
    const heading = String(source.section || source.title || 'Textbook passage');
    sourceLink.textContent = heading;
    sourceLink.setAttribute('aria-label', `Return to passage: ${heading}`);
    sourceLink.title = 'Return to this passage in the book';
    if (url) {
      sourceLink.href = url;
      sourceLink.hidden = false;
    } else {
      sourceLink.removeAttribute('href');
      sourceLink.hidden = false;
    }
    const volumeNumber = {vol1: 'I', vol2: 'II', vol3: 'III', vol4: 'IV'}[source.volume] || String(source.volume || '');
    const volumeLabel = source.volume ? ` · Volume ${volumeNumber || source.volume}` : '';
    sourceCard.title = source.version ? `Published version: ${source.version}` : '';
    sourceCard.querySelector('.reader-source-label').textContent = `Selected passage${volumeLabel}`;
    const taxBadge = sourceCard.querySelector('.reader-taxonomy-badge');
    if (taxBadge) {
      const tax = resolveChapterTaxonomy(source.url || (typeof window !== 'undefined' ? window.location?.href : ''));
      if (tax) {
        taxBadge.textContent = `${tax.primaryGroup} · ${tax.groupTitle}`;
        taxBadge.title = `ML Systems Taxonomy: ${tax.primaryGroup} (${tax.groupTitle})${tax.subjects?.length ? ' · ' + tax.subjects.join(', ') : ''}`;
        taxBadge.hidden = false;
      } else {
        taxBadge.hidden = true;
      }
    }
    sourceQuote.textContent = String(source.quote || '');
    sourceCard.hidden = false;
    instruction.hidden = true;
  }

  function safeSourceUrl(value) {
    try {
      const url = new URL(String(value || ''), window.location.href);
      return ['http:', 'https:'].includes(url.protocol) ? url.href : '';
    } catch {
      return '';
    }
  }

  function clearConversation() {
    stopRequest('');
    cancelRetryCountdown();
    history = [];
    visibleTurns = 0;
    thread.replaceChildren();
    errorBox.hidden = true;
    retryButton.hidden = false;
    status.textContent = '';
    lastFailedQuestion = null;
    lastFailedMode = 'followup';
    failedUserTurn = null;
    check = null;
    pendingConfidence = null;
    syncConfidenceButtons();
    input.value = '';
    input.style.height = '';
    errorText.textContent = '';
  }

  const triesUsed = () => (check?.current?.attempts || 0) > HINT_LADDER_ATTEMPTS;

  function updateComposerState() {
    learningActions.hidden = !activeSource;
    explainButton.hidden = !activeSource || visibleTurns > 0;
    explainButton.disabled = !activeSource || Boolean(activeController);
    resetButton.hidden = !activeSource || (visibleTurns === 0 && thread.childElementCount === 0);
    learningButtons.forEach(button => {
      const mode = button.dataset.learning;
      if (mode === 'check') button.hidden = Boolean(check);
      // Before a first try, the offer is a hint; the answer is available after one try.
      if (mode === 'hint') button.hidden = check?.phase !== 'asking' || (check.current?.attempts || 0) > 0;
      if (mode === 'reveal') button.hidden = check?.phase !== 'asking' || (check.current?.attempts || 0) === 0;
      if (mode === 'next') button.hidden = !check || check.phase === 'asking';
      if (mode === 'reflect') button.hidden = !check;
      if (mode === 'more') button.hidden = visibleTurns === 0 || Boolean(check);
      button.disabled = !activeSource || Boolean(activeController);
    });
    confidenceGroup.hidden = !activeSource || check?.phase !== 'asking' || triesUsed();
    // A check's own controls sit in a bar outside the scrolling area, above the answer
    // box, so they are always in view and come right before it in the tab order.
    checkBar.hidden = !activeSource || !check;
    checkBar.toggleAttribute('data-tries-used', Boolean(check?.phase === 'asking' && triesUsed()));
    shell.toggleAttribute('data-checking', Boolean(activeSource && check));
    const tries = check?.current?.attempts || 0;
    checkProgress.hidden = !activeSource || check?.phase !== 'asking';
    checkProgress.textContent = check?.phase !== 'asking' ? ''
      : tries > HINT_LADDER_ATTEMPTS ? 'Your tries are used. Send anything, or choose Show the answer.'
      : tries >= HINT_LADDER_ATTEMPTS ? `Try ${tries + 1} of ${HINT_LADDER_ATTEMPTS + 1}. After this try, the answer is shown.`
        : `Try ${tries + 1} of ${HINT_LADDER_ATTEMPTS + 1}. A wrong try gets a hint, not the answer.`;
    confidenceButtons.forEach(button => { button.disabled = Boolean(activeController); });
    // Stop remains available while the input and send controls are disabled.
    composer.setAttribute('aria-disabled', String(!activeSource));
    input.disabled = !activeSource || Boolean(activeController);
    sendButton.disabled = !activeSource || Boolean(activeController);
    const phase = check?.phase;
    input.placeholder = !activeSource ? 'Select a passage to begin'
      : phase === 'asking' && triesUsed() ? 'Send to see the answer…'
      : phase === 'asking' ? 'Type your answer…'
        : phase === 'restate' ? 'Restate it in your own words…'
          : phase === 'done' ? 'Ask a follow-up, or choose Next question…' : 'Ask a follow-up…';
    input.setAttribute('aria-label', phase === 'asking' && triesUsed() ? 'Ask to see the answer'
      : phase === 'asking' ? 'Answer the check question'
      : phase === 'restate' ? 'Restate the answer in your own words' : 'Ask a follow-up question');
    sendButton.setAttribute('aria-label', phase === 'asking' || phase === 'restate' ? 'Send answer' : 'Send question');
    const describedBy = [...(phase === 'asking' ? ['socratiq-reader-check-progress'] : []), 'socratiq-reader-footnote'];
    input.setAttribute('aria-describedby', describedBy.join(' '));
  }

  function syncConfidenceButtons() {
    confidenceButtons.forEach(button => button.setAttribute('aria-pressed', String(button.dataset.confidence === pendingConfidence)));
  }

  // Typed text never chooses a mode; the state of a check exchange does.
  function composerMode() {
    // With every try used (the answer was withheld), what the reader sends asks for the answer.
    if (check?.phase === 'asking' && triesUsed()) return 'reveal';
    if (check?.phase === 'asking') return 'check-respond';
    if (check?.phase === 'restate') return 'check-restate';
    return 'followup';
  }

  // The check state sent with a request. The application, not the model, counts attempts.
  function checkPayload(mode, question = '') {
    if (!check && mode !== 'check') return undefined;
    const current = check?.current;
    const log = [...(check?.log || [])];
    if (mode === 'reflect' && current && !current.logged && current.attempts > 0) log.push(current);
    return {
      question: current?.question || '',
      key: current?.key || null,
      attempt: mode === 'check-respond' ? (current?.attempts || 0) + 1 : current?.attempts || 0,
      // A hint request is not an answer, so no confidence goes with it.
      confidence: mode === 'check-respond' && question !== HINT_REQUEST ? pendingConfidence : null,
      // Help prompts guard the question only while it is still open.
      open: check?.phase === 'asking',
      asked: check?.asked || [],
      log: log.map(({ question: asked, attempts, outcome, confidences, verdicts, restated, help, key }) => ({ question: asked, attempts, outcome, confidences, verdicts, restated, help, key })),
    };
  }

  function finishCurrentQuestion(outcome) {
    const current = check?.current;
    if (!current || current.logged) return;
    current.outcome = outcome;
    current.logged = true;
    check.log = [...check.log, current].slice(-6);
  }

  // Stopping a countdown puts back the plain message, so a frozen number is never
  // left on screen or saved with the passage.
  function cancelRetryCountdown() {
    if (!retryTimer) return;
    clearInterval(retryTimer);
    retryTimer = 0;
    retryCountdown.textContent = '';
    if (retryPlainMessage) errorText.textContent = retryPlainMessage;
    retryPlainMessage = '';
  }

  // Identifies the service that the next question would use.
  function activeService() {
    const { enabled, provider, endpoint, model, apiKey } = readActiveByokConfig();
    return enabled ? JSON.stringify([provider, endpoint, model, apiKey]) : 'shared';
  }

  // The service reports how long to wait. Count it down, then try once more, but
  // only with that service: the reader decides whether to ask a different one.
  // The alert text is set once; the ticking number is hidden from screen readers
  // so the alert is not re-announced every second.
  function startRetryCountdown(seconds, message, service) {
    cancelRetryCountdown();
    const failedKey = passageKey(activeSource);
    const reason = message.replace(/\s*Wait a moment, then try again\.$/, '');
    let remaining = seconds;
    retryPlainMessage = message;
    errorText.textContent = `${reason} Trying again automatically in about ${seconds} seconds. You can also connect your own model below.`;
    retryCountdown.textContent = `${remaining} s`;
    retryTimer = setInterval(() => {
      remaining -= 1;
      if (remaining > 0) { retryCountdown.textContent = `${remaining} s`; return; }
      const stillWaiting = !activeController && lastFailedQuestion && !panel.hidden && passageKey(activeSource) === failedKey && activeService() === service;
      cancelRetryCountdown();
      if (!stillWaiting) return;
      autoRetryUsed = true;
      errorBox.hidden = true;
      void submitQuestion(lastFailedQuestion, { mode: lastFailedMode, reuseUserTurn: failedUserTurn, isRetry: true, isAutoRetry: true });
    }, 1000);
  }

  function appendUserTurn(question) {
    const turn = document.createElement('article');
    turn.className = 'reader-turn reader-turn-user';
    const label = document.createElement('p');
    label.className = 'reader-turn-label';
    label.textContent = 'You';
    const text = document.createElement('p');
    text.className = 'reader-user-text';
    text.textContent = question;
    turn.append(label, text);
    thread.appendChild(turn);
    visibleTurns += 1;
    trimVisibleTurns();
    return turn;
  }

  function appendAssistantTurn() {
    const turn = document.createElement('article');
    turn.className = 'reader-turn reader-turn-assistant';
    const label = document.createElement('p');
    label.className = 'reader-turn-label';
    label.textContent = 'SocratiQ';
    const answer = document.createElement('div');
    answer.className = 'reader-answer';
    turn.append(label, answer);
    thread.appendChild(turn);
    return answer;
  }

  async function submitQuestion(question, { mode = 'followup', initial = false, reuseUserTurn = null, isRetry = false, isAutoRetry = false } = {}) {
    if (!activeSource || activeController) return;
    cancelRetryCountdown();
    if (!isAutoRetry) autoRetryUsed = false;
    const requestCheck = checkPayload(mode, question);
    const hintRequest = mode === 'check-respond' && question === HINT_REQUEST;
    const notesMode = modeHasNotes(mode);
    // Hints must not give the answer away; this is enforced here, not only in the prompt.
    // The reader's own count decides when the answer is due, so the full answer on the
    // last try is never redacted, whatever verdict the model writes.
    const hintRung = mode === 'check-respond' && requestCheck?.key && requestCheck.attempt <= HINT_LADDER_ATTEMPTS;
    // Naming a listed misconception is asked for, and the reader's own words are theirs.
    const guardHint = text => (hintRung
      ? scrubKeyEchoes(redactKeyTermLeaks(text, requestCheck.key, { question: requestCheck.question, attempt: question, attemptNumber: requestCheck.attempt }).text,
        requestCheck.key, { question: requestCheck.question, attempt: question, passage: String(requestSource?.quote || ''), misconceptions: false }).text || NEUTRAL_HINT
      : text);
    // Help during an open question (Simplify, an example, the taxonomy map) must not
    // give its answer away either; such a reply is checked whole before it is shown.
    const helpKey = CHECK_HELP_MODES.has(mode) && check?.phase === 'asking' ? check.current?.key : null;
    const guardHelp = text => {
      if (!helpKey) return text;
      // Words already on screen (the question and the selected passage) give nothing away.
      const known = `${check?.current?.question || ''} ${requestSource?.quote || ''}`;
      const redacted = redactKeyTermLeaks(text, helpKey, { question: known, nudge: false }).text;
      const scrubbed = scrubKeyEchoes(redacted, helpKey, { question: known, glossary: true });
      const body = scrubbed.text.replace(HELP_WITHHELD, '').trim();
      // Whatever was left out, the reader is told so.
      return scrubbed.removed || redacted.includes(HELP_WITHHELD) ? `${body}${body ? '\n\n' : ''}${HELP_WITHHELD}` : scrubbed.text;
    };
    let usedBackup = false;
    const userTurn = reuseUserTurn || appendUserTurn(question);
    const answerNode = appendAssistantTurn();
    answerNode.textContent = 'Thinking…';
    // Bring the start of the new exchange into view; the stream then grows below it
    // without moving the reader's place.
    scrollAnswerToStart(initial ? answerNode : userTurn);
    errorBox.hidden = true;
    status.textContent = busyMessage(mode, hintRequest);
    input.disabled = true;
    sendButton.hidden = true;
    stopButton.hidden = false;
    sendButton.disabled = true;
    const requestSource = activeSource;
    const controller = new AbortController();
    activeAttempt = mode === 'check-respond' || mode === 'check-restate' ? question : '';
    activeUserTurn = userTurn;
    let historyTrimmed = false;
    let succeeded = false;
    const service = activeService();
    activeController = controller;
    activeAnswerNode = answerNode;
    activeMode = mode;
    updateComposerState();
    environment.updateViewport();

    try {
      const answer = await requestExplanation({
        source: requestSource,
        question,
        mode,
        check: requestCheck,
        onBackupModel: () => { usedBackup = true; },
        allowBackup: !isAutoRetry,
        history: boundHistory(history),
        learnerPreferences: readLearnerPreferences(),
        onContextBudget: (budget) => {
          // Trimming the surrounding section is routine; only dropped turns are worth a note.
          if (!budget?.omittedHistoryMessages) return;
          historyTrimmed = true;
          if (activeController === controller) status.textContent = `${busyMessage(mode, hintRequest)} Older turns were left out to fit this request.`;
        },
        signal: controller.signal,
        onChunk: (accumulatedAnswer) => {
          if (controller.signal.aborted || activeController !== controller) return;
          // Questions, feedback and checked help appear whole, after the checks are done:
          // no key, praise, or give-away word is ever shown and then taken back.
          if (notesMode || helpKey) return;
          answerNode.innerHTML = renderSafeMarkdown(splitTutorReply(accumulatedAnswer || '', { streaming: true }).visible);
        },
      });
      if (controller.signal.aborted || activeController !== controller) return;
      const reply = splitTutorReply(String(answer || ''), { notesMode });
      if (mode === 'check') {
        // A key written out in another format (a table, YAML, "Answer: ...") never
        // reaches the page; the question itself is kept.
        // Words from the selected passage are already on the reader's screen: a question
        // that quotes them gives nothing away.
        reply.visible = scrubKeyEchoes(reply.visible, reply.notes, { keepQuestions: true, keyTerms: true, question: String(requestSource?.quote || '') }).text;
        // A reply sent as one object with a "question" field still has its question.
        if (!reply.visible.trim() && typeof reply.notes?.question === 'string') reply.visible = reply.notes.question.trim();
      }
      if (helpKey) reply.visible = guardHelp(reply.visible);
      let verdict = normalizeVerdict(reply.notes);
      // "Correct" stands only if the model's quotes of the reader's words are really in
      // the attempt and the attempt is not a request to the grader. Otherwise the
      // reader sees a neutral message, never praise for words they did not write.
      let unconfirmed = null;
      let uncounted = false;
      let answerWithheld = false;
      let appendedAnswer = '';
      const lastTry = (requestCheck?.attempt || 0) > HINT_LADDER_ATTEMPTS;
      // On the last try the answer is due. Word matching cannot tell a hint from a stated
      // answer, so the key's answer is always shown after the model's reply, which is left
      // as written. Showing it twice is harmless; hiding it is not. The status line and the
      // answer box ask for the restatement. A last-try hint request gets the answer too.
      const keyAnswer = normalizeCheckKey(requestCheck?.key)?.answer;
      if (mode === 'check-respond' && lastTry && keyAnswer && verdict !== 'correct') {
        appendedAnswer = keyAnswer;
      } else if (mode === 'check-respond' && lastTry && !keyAnswer && !['correct', 'revealed'].includes(verdict)) {
        // Without a key, an answer the model did not mark as given is not claimed as shown:
        // the question stays open and Show the answer asks for it.
        answerWithheld = true;
      }
      // A hint request before the last try is never graded; on the last try it cannot be correct.
      if (mode === 'check-respond' && verdict === 'correct' && !(hintRequest && !lastTry)) {
        const decision = hintRequest ? { accepted: false, reason: 'evidence' } : verifyCorrectVerdict(question, reply.notes, { question: requestCheck?.question });
        if (!decision.accepted) {
          const answerKey = keyAnswer;
          if (lastTry && answerKey) {
            // The answer is due: show it from the key rather than unconfirmed praise.
            verdict = 'revealed';
            unconfirmed = `That could not be confirmed as correct. Here is the answer:\n\n${answerKey}\n\nRestate the key step in your own words.`;
          } else if (!lastTry && check?.current && !check.current.recheckUsed) {
            // The model may have paraphrased the reader instead of quoting them (or an
            // honest answer looked like a request to the grader). The first time on a question, the try is not counted.
            check.current.recheckUsed = true;
            uncounted = true;
            unconfirmed = decision.reason === 'request'
              ? `${UNCONFIRMED_FEEDBACK.request} This try was not counted.`
              : 'I could not check that answer against your exact words, so this try was not counted. Please send it again in a sentence or two.';
          } else {
            // "Correct" never stands once rejected. Without a key, Show the answer asks for it.
            verdict = 'not confirmed';
            answerWithheld = lastTry;
            unconfirmed = lastTry
              ? 'That could not be confirmed as correct.'
              : UNCONFIRMED_FEEDBACK[decision.reason];
          }
        }
      }
      // A hint request gets a hint: it is never graded, and never turned into an early reveal.
      if (hintRequest && !lastTry) verdict = 'asked for a hint';
      const notes = reply.notes || verdict ? { ...(reply.notes || {}), verdict } : reply.notes;
      // Feedback that confirms a correct answer or gives the full answer may use the key's terms.
      const completeAnswer = (unconfirmed || (verdict === 'correct' || verdict === 'revealed' ? reply.visible : guardHint(reply.visible))).trim();
      // A check step that leaves no text to show, such as a reply with only notes, is
      // offered again; it is not counted.
      // The key's answer is rendered on its own, so no Markdown in the reply (an open code
      // fence, an image) can absorb or hide it.
      const answerBlock = appendedAnswer ? `**Answer:** ${appendedAnswer}` : '';
      const shownAnswer = [completeAnswer, answerBlock].filter(Boolean).join('\n\n');
      if (!shownAnswer && CHECK_STEP_MODES.has(mode)) {
        throw new Error('SocratiQ did not return a usable reply. Retry to get the complete reply.');
      }
      answerNode.innerHTML = (completeAnswer || !answerBlock ? renderSafeMarkdown(completeAnswer || 'SocratiQ did not return an explanation.') : '')
        + (answerBlock ? renderSafeMarkdown(answerBlock) : '');
      if (usedBackup) {
        const note = document.createElement('p');
        note.className = 'reader-backup-note';
        note.textContent = 'Answered by the smaller backup model because the main model was busy.';
        answerNode.appendChild(note);
      }
      // Questions and hints are not worth copying; explanations and shown answers are.
      if (shownAnswer && (!CHECK_STEP_MODES.has(mode) || verdict === 'revealed' || mode === 'reveal')) addCopyButton(answerNode, shownAnswer, requestSource);
      history.push({ role: 'user', content: question }, { role: 'assistant', content: shownAnswer });
      history = boundHistory(history);
      trimVisibleTurns();
      lastFailedQuestion = null;
      failedUserTurn = null;
      updateCheckState(mode, shownAnswer, notes, { hintRequest, uncounted, answerWithheld });
      succeeded = true;
      const ready = uncounted ? 'That answer could not be checked, so the try was not counted. Please send it again.'
        : helpKey && shownAnswer.includes(HELP_WITHHELD) ? `${readyMessage(mode, verdict)} Part was left out to protect the check question.`
          : readyMessage(mode, verdict);
      status.textContent = historyTrimmed ? `${ready} Older turns were left out to fit this request.` : ready;
    } catch (error) {
      if (controller.signal.aborted || activeController !== controller) return;
      const partial = splitTutorReply(String(error?.partialAnswer || ''), { notesMode }).visible.trim();
      // A cut-off check step has lost its notes (verdict or key); counting it
      // would move the hint ladder. Offer the same step again instead.
      // Help cut off during an open question is unchecked text: it is offered again too.
      const cutOffCheckStep = Boolean(partial) && (CHECK_STEP_MODES.has(mode) || Boolean(helpKey));
      if (partial && !cutOffCheckStep) {
        // Keep what the reader already saw, clearly marked as incomplete.
        answerNode.innerHTML = renderSafeMarkdown(partial);
        const notice = document.createElement('p');
        notice.className = 'reader-cutoff';
        notice.textContent = 'This answer was cut off before it finished.';
        answerNode.appendChild(notice);
        addCopyButton(answerNode, partial, requestSource);
        history.push({ role: 'user', content: question }, { role: 'assistant', content: partial });
        history = boundHistory(history);
        trimVisibleTurns();
        lastFailedQuestion = null;
        failedUserTurn = null;
        updateCheckState(mode, partial, null);
        succeeded = true;
        status.textContent = check
          ? 'The answer was cut off. Reply to continue the check.'
          : 'The answer was cut off. Choose More detail or ask a follow-up to continue.';
        return;
      }
      answerNode.closest('.reader-turn')?.remove();
      lastFailedQuestion = question;
      lastFailedMode = mode;
      failedUserTurn = userTurn;
      errorText.textContent = cutOffCheckStep
        ? 'The reply was cut off before it finished. Retry to get the complete reply.'
        : getReadableError(error);
      retryButton.hidden = false;
      errorBox.hidden = false;
      status.textContent = '';
      const wait = Number(error?.retryAfterSeconds);
      if (Number.isFinite(wait) && wait > 0 && wait <= MAX_AUTO_RETRY_SECONDS && !autoRetryUsed) {
        startRetryCountdown(Math.ceil(wait), getReadableError(error), service);
      }
    } finally {
      if (activeController === controller) {
        activeController = null;
        activeAnswerNode = null;
        activeMode = null;
        activeAttempt = '';
        activeUserTurn = null;
        stopButton.hidden = true;
        sendButton.hidden = false;
        updateComposerState();
        restoreLostFocus();
        // A new question puts a keyboard user in the answer box (touch users keep their view).
        if (succeeded && mode === 'check' && !input.disabled && !window.matchMedia('(pointer: coarse)').matches) input.focus({ preventScroll: true });
        // The introduction never covers an error message.
        if (!panel.hidden && succeeded) requestAnimationFrame(() => { if (!panel.hidden && !activeController) tour.start(); });
      }
    }
  }

  function updateCheckState(mode, visibleAnswer, notes, { hintRequest = false, uncounted = false, answerWithheld = false } = {}) {
    // Feedback that could not be matched to the reader's words is not counted as a try.
    if (uncounted) return;
    if (mode === 'check') {
      if (check?.current && check.current.attempts > 0) finishCurrentQuestion('open');
      check = {
        phase: 'asking',
        log: check?.log || [],
        asked: [...(check?.asked || []), visibleAnswer].filter(Boolean).slice(-4),
        current: { question: visibleAnswer, key: normalizeCheckKey(notes), attempts: 0, confidences: [], verdicts: [], restated: false, help: [], outcome: 'open', logged: false },
      };
    } else if (mode === 'check-respond' && check?.current) {
      const current = check.current;
      current.attempts += 1;
      // A hint request leaves the reader's confidence choice for their real answer.
      current.confidences = [...current.confidences, hintRequest ? null : pendingConfidence].slice(-6);
      if (!hintRequest) pendingConfidence = null;
      syncConfidenceButtons();
      const verdict = ['asked for a hint', 'not confirmed'].includes(notes?.verdict) ? notes.verdict : normalizeVerdict(notes);
      // An unsuccessful last try shows the answer, unless there was no key and the model
      // gave none.
      const shown = verdict === 'revealed' || (current.attempts > HINT_LADDER_ATTEMPTS && !answerWithheld);
      current.verdicts = [...(current.verdicts || []), verdict === 'correct' ? 'correct' : shown ? 'revealed' : verdict].slice(-6);
      if (verdict === 'correct') {
        finishCurrentQuestion('correct');
        check.phase = 'done';
      } else if (shown) {
        finishCurrentQuestion('revealed');
        check.phase = 'restate';
      }
    } else if (mode === 'reveal' && check) {
      finishCurrentQuestion('revealed');
      check.phase = 'restate';
    } else if (mode === 'check-restate' && check) {
      if (check.current) {
        const how = normalizeVerdict(notes);
        check.current.restated = ['correct', 'partial', 'wrong'].includes(how) ? how : true;
      }
      check.phase = 'done';
    } else if (CHECK_HELP_MODES.has(mode) && check?.phase === 'asking' && check.current) {
      check.current.help = [...(check.current.help || []), HELP_LABELS[mode]].slice(-3);
    } else if (CHECK_ENDING_MODES.has(mode)) {
      check = null;
      pendingConfidence = null;
      syncConfidenceButtons();
    }
  }

  function busyMessage(mode, hintRequest) {
    if (mode === 'check') return 'Writing a question…';
    if (mode === 'check-respond') return hintRequest ? 'Getting a hint…' : 'Checking your answer…';
    if (mode === 'check-restate') return 'Checking your restatement…';
    if (mode === 'reveal') return 'Getting the answer…';
    if (mode === 'reflect') return 'Summarizing your check…';
    return 'Generating an explanation…';
  }

  // Step-specific status text, announced once, so a screen-reader user hears the result.
  function readyMessage(mode, verdict) {
    if (mode === 'check') return 'Question ready. Type your answer.';
    if (mode === 'check-respond') {
      if (check?.phase === 'done') return 'Feedback ready: correct.';
      const label = verdict === 'partial' ? ': partly right' : verdict === 'wrong' ? ': not yet' : verdict === 'not confirmed' ? ': not confirmed' : '';
      if (check?.phase === 'asking' && triesUsed()) return verdict === 'not confirmed' ? 'Not confirmed. Your tries are used.' : `Feedback ready${label}. Your tries are used.`;
      if (check?.phase === 'restate') return 'Answer shown. Restate it in your own words.';
      const tries = check?.current?.attempts || 0;
      const last = tries >= HINT_LADDER_ATTEMPTS ? ' Your next try shows the answer.' : '';
      if (verdict === 'not confirmed') return `Not confirmed: your answer did not clearly cover the key idea yet.${last}`;
      if (verdict === 'asked for a hint') return `Hint ${Math.min(tries, HINT_LADDER_ATTEMPTS)} of ${HINT_LADDER_ATTEMPTS} ready.${last}`;
      return `Feedback ready${label}. Hint ${Math.min(tries, HINT_LADDER_ATTEMPTS)} of ${HINT_LADDER_ATTEMPTS}.${last}`;
    }
    if (mode === 'reveal') return 'Answer shown. Restate it in your own words.';
    if (mode === 'check-restate') return 'Feedback on your restatement is ready.';
    if (mode === 'reflect') return 'Check summary ready.';
    if (check && CHECK_HELP_MODES.has(mode)) return 'Explanation ready. Answer the check question when you are ready.';
    return 'Explanation ready.';
  }

  // A control that was disabled during the request drops focus to the page;
  // return it to the reader so keyboard users keep their place.
  function restoreLostFocus() {
    if (panel.hidden) return;
    const active = document.activeElement;
    if (active && active !== document.body && active !== document.documentElement) return;
    const target = !input.disabled && !window.matchMedia('(pointer: coarse)').matches ? input : readerBody;
    target.focus({ preventScroll: true });
  }

  function addCopyButton(answerNode, markdown, source) {
    const title = String(source.section || source.title || 'Textbook passage');
    const url = safeSourceUrl(source.url);
    const quote = String(source.quote || '').split('\n').map(line => `> ${line}`).join('\n');
    const notes = `SocratiQ AI explanation — check against the source.\n\n${markdown}\n\nSource: ${title}${url ? ` — ${url}` : ''}\n\n${quote}`;
    const button = document.createElement('button');
    button.type = 'button';
    button.className = 'reader-copy';
    button.textContent = 'Copy answer';
    button.setAttribute('aria-label', 'Copy answer as Markdown');
    button.addEventListener('click', async () => {
      button.disabled = true;
      try {
        if (!navigator.clipboard?.writeText) throw new Error('Clipboard unavailable');
        await navigator.clipboard.writeText(notes);
        if (!button.isConnected) return;
        status.textContent = 'Answer copied as Markdown.';
      } catch {
        if (!button.isConnected) return;
        status.textContent = 'Could not copy the answer. Select the answer text and copy it manually.';
      } finally {
        button.disabled = false;
      }
    });
    answerNode.after(button);
  }

  function trimVisibleTurns() {
    while (visibleTurns > MAX_VISIBLE_TURNS) {
      const firstTurn = thread.querySelector('.reader-turn-user');
      const nextTurn = firstTurn?.nextElementSibling;
      const followingAnswer = nextTurn?.classList.contains('reader-turn-assistant') ? nextTurn : null;
      firstTurn?.remove();
      followingAnswer?.remove();
      visibleTurns -= 1;
    }
  }

  function boundHistory(turns) {
    const bounded = [];
    let totalCharacters = 0;
    for (const turn of turns.slice(-MAX_HISTORY_MESSAGES).reverse()) {
      const content = String(turn.content || '').slice(0, 6000);
      const remaining = 12000 - totalCharacters;
      if (remaining <= 0) break;
      const keptContent = content.length > remaining ? content.slice(0, remaining) : content;
      bounded.push({ role: turn.role, content: keptContent });
      totalCharacters += keptContent.length;
    }
    return bounded.reverse();
  }

  function scrollAnswerToStart(node) {
    // A long message of the reader's would push the reply out of view: show the reply's start.
    const turn = node.closest?.('.reader-turn');
    const answerNode = turn?.classList.contains('reader-turn-user') && turn.getBoundingClientRect().height > readerBody.clientHeight * 0.4
      ? (turn.nextElementSibling || node) : node;
    const bodyTop = readerBody.getBoundingClientRect().top;
    const answerTop = answerNode.getBoundingClientRect().top;
    const sourceHeight = !sourceCard.hidden && getComputedStyle(sourceCard).position === 'sticky'
      ? sourceCard.getBoundingClientRect().height : 0;
    readerBody.scrollTop = Math.max(0, readerBody.scrollTop + answerTop - bodyTop - sourceHeight);
  }

  function showCaptureError(error) {
    const message = getReadableError(error, true);
    errorText.textContent = message;
    retryButton.hidden = true;
    errorBox.hidden = false;
    status.textContent = '';
  }

  function getReadableError(error, captureFailure = false) {
    const rawMessage = String(error?.message || '');
    if (captureFailure && /large|length|too many|limit|maximum|exceed|shorter passage/i.test(rawMessage)) {
      return 'That passage is too long to explain at once. Select a shorter passage and try again.';
    }
    if (captureFailure) return 'That passage could not be captured. Select a shorter passage and try again.';
    return rawMessage && rawMessage.length < 180
      ? rawMessage
      : 'The explanation could not be completed. Check your connection and try again.';
  }

  return {
    host,
    destroy() {
      destroyed = true;
      publishActiveSource(null);
      window.removeEventListener('socratiq:open', suspendForStudy);
      window.removeEventListener('socratiq:study-open', suspendForStudy);
      window.removeEventListener('socratiq:close', resumeFromStudy);
      window.removeEventListener('socratiq:byok-changed', handleByokChanged);
      window.removeEventListener('storage', refreshByokStatus);
      document.getElementById('socratiq-host-layout')?.remove();
      picker?.destroy();
      stopRequest('Response stopped.');
      cancelRetryCountdown();
      clearTimeout(selectionTimer);
      document.removeEventListener('selectionchange', scheduleSelectionCapture);
      document.removeEventListener('pointerup', scheduleSelectionCapture, true);
      document.removeEventListener('mouseup', scheduleSelectionCapture, true);
      document.removeEventListener('scroll', hideSelectionAction, true);
      document.removeEventListener('keydown', handleEscape, true);
      document.removeEventListener('keydown', handleSelectionShortcut, true);
      tour.destroy();
      environment.destroy();
      host.remove();
    },
  };
}
