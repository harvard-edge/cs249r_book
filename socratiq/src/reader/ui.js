// Focused Reader Shadow DOM panel controller: manages passage selection actions,
// multi-turn passage sessions, the 2-rung Socratic check state machine, keyboard
// focus restoration, and hand-off to Study tools.
import { isComposing } from '../shared/composing.js';
import { completeReaderStyles } from './styles.js';
import { renderSafeMarkdown } from './render.js';
import { createParagraphPicker } from './picker.js';
import { createPassageSessions, passageKey } from './passage-sessions.js';
import { createReaderEnvironment } from './environment.js';
import { readLearnerPreferences } from '../shared/preferences.js';
import {showGuide} from './guides.js';
import {createReaderTour} from './onboarding.js';
import { readActiveByokConfig } from '../shared/byok-provider.js';
import { resolveChapterTaxonomy } from '../shared/taxonomy-map.js';
import {
  HINT_LADDER_ATTEMPTS, HELP_WITHHELD, MODE_QUESTIONS, modeHasNotes, normalizeConfidence, splitTutorReply,
} from '../shared/tutor-policy.mjs';
import { hostLayoutStyles, readerMarkup } from './markup.js';
import { createPreferences } from './preferences.js';
import { createModelSettings } from './model-settings.js';
import {
  advanceCheck, busyMessage, CHECK_ENDING_MODES, CHECK_STEP_MODES, checkPayload, composerMode, HINT_REQUEST,
  keyToProtect, readyMessage, triesUsed,
} from './check-steps.js';
import { reviewReply } from './review-reply.js';
import { boundHistory, createCopyButton, createTurn, getReadableError, safeSourceUrl } from './turns.js';

const MAX_VISIBLE_TURNS = 12;
const INITIAL_QUESTION = MODE_QUESTIONS.explain;
// Explicit reader actions select a tutoring mode; free text never does.
const ACTION_MODES = new Set(['simplify', 'example', 'check', 'taxonomy', 'more', 'reveal', 'reflect']);
// The longest Retry-After the reader waits out before trying once more on its own.
const MAX_AUTO_RETRY_SECONDS = 120;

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
    hostLayoutStyle.textContent = hostLayoutStyles;
    document.head.appendChild(hostLayoutStyle);
  }
  const root = host.attachShadow({ mode: 'open' });

  const style = document.createElement('style');
  style.textContent = completeReaderStyles;
  root.appendChild(style);

  const shell = document.createElement('div');
  shell.className = 'reader-shell';
  shell.innerHTML = readerMarkup;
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




  const preferences = createPreferences({
    shell,
    hasStudy: typeof onOpenStudy === 'function',
    onClipChange() {
      if (!selectionClip.hidden && pendingSource?.rect) environment.positionSelectionAction(selectionClip, pendingSource.rect);
    },
  });
  const modelSettings = createModelSettings({ shell, refreshPreferences: preferences.refresh });

  function closeClipMenu() {
    clipMenu.hidden = true;
    clipConfigButton.setAttribute('aria-expanded', 'false');
  }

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
  // Check my understanding; see check-steps.js.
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
    preferences.refresh();
    modelSettings.refresh();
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
    void submitQuestion(lastFailedQuestion, { mode: lastFailedMode, reuseUserTurn: failedUserTurn });
  });

  composer.addEventListener('submit', (event) => {
    event.preventDefault();
    const question = input.value.trim();
    if (!question || !activeSource || activeController) return;
    input.value = '';
    input.style.height = '';
    void submitQuestion(question, { mode: composerMode(check) });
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
        hideSelectionAction();
        return;
      }
      pendingSource = source;
      preferences.syncClipButtons();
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
    confidenceGroup.hidden = !activeSource || check?.phase !== 'asking' || triesUsed(check);
    // A check's own controls sit in a bar outside the scrolling area, above the answer
    // box, so they are always in view and come right before it in the tab order.
    checkBar.hidden = !activeSource || !check;
    checkBar.toggleAttribute('data-tries-used', Boolean(check?.phase === 'asking' && triesUsed(check)));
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
      : phase === 'asking' && triesUsed(check) ? 'Send to see the answer…'
      : phase === 'asking' ? 'Type your answer…'
        : phase === 'restate' ? 'Restate it in your own words…'
          : phase === 'done' ? 'Ask a follow-up, or choose Next question…' : 'Ask a follow-up…';
    input.setAttribute('aria-label', phase === 'asking' && triesUsed(check) ? 'Ask to see the answer'
      : phase === 'asking' ? 'Answer the check question'
      : phase === 'restate' ? 'Restate the answer in your own words' : 'Ask a follow-up question');
    sendButton.setAttribute('aria-label', phase === 'asking' || phase === 'restate' ? 'Send answer' : 'Send question');
    const describedBy = [...(phase === 'asking' ? ['socratiq-reader-check-progress'] : []), 'socratiq-reader-footnote'];
    input.setAttribute('aria-describedby', describedBy.join(' '));
  }

  function syncConfidenceButtons() {
    confidenceButtons.forEach(button => button.setAttribute('aria-pressed', String(button.dataset.confidence === pendingConfidence)));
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
      void submitQuestion(lastFailedQuestion, { mode: lastFailedMode, reuseUserTurn: failedUserTurn, isAutoRetry: true });
    }, 1000);
  }

  function appendTurn(role, content) {
    const turn = createTurn(role, content);
    thread.appendChild(turn);
    return turn;
  }

  function appendUserTurn(question) {
    const turn = appendTurn('user', question);
    visibleTurns += 1;
    trimVisibleTurns();
    return turn;
  }

  async function submitQuestion(question, { mode = 'followup', initial = false, reuseUserTurn = null, isAutoRetry = false } = {}) {
    if (!activeSource || activeController) return;
    cancelRetryCountdown();
    if (!isAutoRetry) autoRetryUsed = false;
    const hintRequest = mode === 'check-respond' && question === HINT_REQUEST;
    const requestCheck = checkPayload(check, mode, { hintRequest, confidence: pendingConfidence });
    const notesMode = modeHasNotes(mode);
    const protectedKey = keyToProtect(check, mode);
    let usedBackup = false;
    const userTurn = reuseUserTurn || appendUserTurn(question);
    const answerNode = appendTurn('assistant', 'Thinking…').querySelector('.reader-answer');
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
          if (notesMode || protectedKey) return;
          answerNode.innerHTML = renderSafeMarkdown(splitTutorReply(accumulatedAnswer || '', { streaming: true }).visible);
        },
      });
      if (controller.signal.aborted || activeController !== controller) return;
      const { text, dueAnswer, verdict, notes, uncounted, answerWithheld } = reviewReply(String(answer || ''), {
        mode, question, hintRequest, check, sentCheck: requestCheck, protectedKey, passage: String(requestSource.quote || ''),
      });
      // The key's answer is rendered on its own, so no Markdown in the reply (an open code
      // fence, an image) can absorb or hide it.
      const answerBlock = dueAnswer ? `**Answer:** ${dueAnswer}` : '';
      const shownAnswer = [text, answerBlock].filter(Boolean).join('\n\n');
      // A check step that leaves no text to show, such as a reply with only notes, is
      // offered again; it is not counted.
      if (!shownAnswer && CHECK_STEP_MODES.has(mode)) {
        throw new Error('SocratiQ did not return a usable reply. Retry to get the complete reply.');
      }
      answerNode.innerHTML = (text || !answerBlock ? renderSafeMarkdown(text || 'SocratiQ did not return an explanation.') : '')
        + (answerBlock ? renderSafeMarkdown(answerBlock) : '');
      if (usedBackup) {
        const note = document.createElement('p');
        note.className = 'reader-backup-note';
        note.textContent = 'Answered by the smaller backup model because the main model was busy.';
        answerNode.appendChild(note);
      }
      // Questions and hints are not worth copying; explanations and shown answers are.
      if (shownAnswer && (!CHECK_STEP_MODES.has(mode) || verdict === 'revealed' || mode === 'reveal')) answerNode.after(createCopyButton(shownAnswer, requestSource, status));
      history.push({ role: 'user', content: question }, { role: 'assistant', content: shownAnswer });
      history = boundHistory(history);
      trimVisibleTurns();
      lastFailedQuestion = null;
      failedUserTurn = null;
      finishStep(mode, shownAnswer, notes, { hintRequest, uncounted, answerWithheld });
      succeeded = true;
      const ready = uncounted ? 'That answer could not be checked, so the try was not counted. Please send it again.'
        : protectedKey && shownAnswer.includes(HELP_WITHHELD) ? `${readyMessage(check, mode, verdict)} Part was left out to protect the check question.`
          : readyMessage(check, mode, verdict);
      status.textContent = historyTrimmed ? `${ready} Older turns were left out to fit this request.` : ready;
    } catch (error) {
      if (controller.signal.aborted || activeController !== controller) return;
      const partial = splitTutorReply(String(error?.partialAnswer || ''), { notesMode }).visible.trim();
      // A cut-off check step has lost its notes (verdict or key); counting it
      // would move the hint ladder. Offer the same step again instead.
      // Help cut off during an open question is unchecked text: it is offered again too.
      const cutOffCheckStep = Boolean(partial) && (CHECK_STEP_MODES.has(mode) || Boolean(protectedKey));
      if (partial && !cutOffCheckStep) {
        // Keep what the reader already saw, clearly marked as incomplete.
        answerNode.innerHTML = renderSafeMarkdown(partial);
        const notice = document.createElement('p');
        notice.className = 'reader-cutoff';
        notice.textContent = 'This answer was cut off before it finished.';
        answerNode.appendChild(notice);
        answerNode.after(createCopyButton(partial, requestSource, status));
        history.push({ role: 'user', content: question }, { role: 'assistant', content: partial });
        history = boundHistory(history);
        trimVisibleTurns();
        lastFailedQuestion = null;
        failedUserTurn = null;
        finishStep(mode, partial, null);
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

  function finishStep(mode, reply, notes, { hintRequest = false, ...outcome } = {}) {
    check = advanceCheck(check, mode, reply, notes, { hintRequest, ...outcome, confidence: pendingConfidence });
    // A hint request leaves the reader's confidence choice for their real answer.
    if ((mode === 'check-respond' && !hintRequest && !outcome.uncounted) || CHECK_ENDING_MODES.has(mode)) pendingConfidence = null;
    syncConfidenceButtons();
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

  return {
    host,
    destroy() {
      destroyed = true;
      publishActiveSource(null);
      window.removeEventListener('socratiq:open', suspendForStudy);
      window.removeEventListener('socratiq:study-open', suspendForStudy);
      window.removeEventListener('socratiq:close', resumeFromStudy);
      modelSettings.destroy();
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
