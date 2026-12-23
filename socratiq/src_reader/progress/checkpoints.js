import {needsReview, withProgressLock} from './ledger.mjs';

// Enhance quizzes.lua's HTML in place so print and no-script readers
// keep the same ordered choices, answer disclosures and deep links.
const mounted = new WeakMap();
let groupNumber = 0;

function installStyles() {
  if (document.getElementById('sq-check-styles')) return;
  const style = document.createElement('style');
  style.id = 'sq-check-styles';
  style.textContent = `
    .quiz-item {--sq-ink:var(--sq-accent,#8e1537); --sq-positive:#146450; --sq-review:#874800}
    .quiz-item .sq-choice {display:grid;grid-template-columns:1.1rem minmax(0,1fr);align-items:baseline;
      gap:.65rem;cursor:pointer;padding:.6rem .75rem;margin:0;color:inherit;font:inherit;
      border:1px solid color-mix(in srgb,currentColor 24%,transparent);border-radius:.6rem;min-height:44px;box-sizing:border-box}
    .quiz-item .sq-choice input {width:1.05rem;height:1.05rem;align-self:start;margin:.22em 0 0;accent-color:var(--sq-ink)}
    .quiz-item .sq-choice:has(input:disabled) {cursor:default}
    .quiz-item .sq-choice:has(input:enabled):hover {border-color:currentColor}
    .quiz-item .sq-choice:has(input:checked) {background:color-mix(in srgb,var(--sq-ink) 7%,transparent);border-color:var(--sq-ink)}
    .quiz-item:has(.sq-check[data-result=correct]) .sq-choice:has(input:checked) {border-color:var(--sq-positive);background:color-mix(in srgb,var(--sq-positive) 8%,transparent)}
    .quiz-item:has(.sq-check[data-result=missed]) .sq-choice:has(input:checked) {border-color:var(--sq-review);background:color-mix(in srgb,var(--sq-review) 10%,transparent)}
    .quiz-item > ol[role=radiogroup] {padding-inline-start:1.25em}
    .quiz-item > ol[role=radiogroup] > li {margin:.4rem 0}
    .sq-check {display:flex;flex-wrap:wrap;gap:.5rem;align-items:center;margin:.7rem 0;font:normal .9rem/1.45 system-ui,sans-serif}
    .sq-check button {font:inherit;font-weight:600;color:inherit;background:transparent;border:1px solid currentColor;
      border-radius:.55rem;padding:.5rem .85rem;cursor:pointer;min-height:44px}
    .sq-check button:hover {background:color-mix(in srgb,currentColor 8%,transparent)}
    .sq-check button[data-primary] {background:var(--sq-ink);border-color:transparent;color:white}
    .sq-check button[data-primary]:hover {filter:brightness(1.12)}
    .sq-check button:focus-visible,.sq-choice:has(input:focus-visible) {outline:2px solid currentColor;outline-offset:3px}
    .quiz-reveal summary > [data-sq-ui][hidden],.sq-check [hidden],.sq-check [role=status]:empty {display:none}
    .sq-check [role=status] {flex-basis:100%}
    .sq-check:is([data-result=practice],[data-result=correct]) [role=status] {font-weight:650;color:var(--sq-positive)}
    .sq-check:is([data-result=missed],[data-result=deferred]) [role=status] {font-weight:650;color:var(--sq-review)}
    .sq-check-progress {display:inline-block;border-radius:1rem;padding:.15rem .55rem;margin-inline-start:.45rem;
      background:color-mix(in srgb,currentColor 8%,transparent);font:600 .78rem/1.5 system-ui,sans-serif}
    .callout-quiz-question > summary:has(.sq-check-progress) {flex-wrap:wrap;row-gap:.3rem}
    @media (prefers-color-scheme:dark) {
      body:not(.quarto-light) .quiz-item {--sq-ink:#b6d8ff;--sq-positive:#9be7ca;--sq-review:#ffcf91}
      body:not(.quarto-light) .sq-check button[data-primary] {color:#14212d}
    }
    :is(.quarto-dark,[data-bs-theme=dark]) .quiz-item {--sq-ink:#b6d8ff;--sq-positive:#9be7ca;--sq-review:#ffcf91}
    :is(.quarto-dark,[data-bs-theme=dark]) .sq-check button[data-primary] {color:#14212d}
    @media print {.sq-check,.sq-choice input,.sq-check-progress {display:none}
      .quiz-item .sq-choice {display:block;padding:0;border:none;min-height:0}}
  `;
  document.head.append(style);
}

// Keep keys stable across reorderings. Exclude answers and typesetter output.
function questionKey(item) {
  const copy = item.cloneNode(true);
  copy.querySelectorAll('details,[data-sq-ui]').forEach(node => node.remove());
  for (const math of copy.querySelectorAll('.math')) {
    const tex = math.querySelector('annotation[encoding="application/x-tex"]')?.textContent ?? math.textContent;
    math.textContent = tex.replace(/^\\[([]|\\[)\]]$/g, '').trim();
  }
  const text = (item.dataset.key || '') + ':' + copy.textContent.replace(/\s+/g, ' ').trim();
  let hash = 2166136261;
  for (const char of text) hash = Math.imul(hash ^ char.codePointAt(0), 16777619);
  return 'q-' + (hash >>> 0).toString(36);
}

function addChoices(item, number) {
  const key = Number(item.dataset.key);
  const list = item.querySelector(':scope > ol:last-of-type');
  if (!Number.isInteger(key) || key < 1 || !list || key > list.children.length) return [];
  const name = 'sq-choice-' + ++groupNumber;
  list.setAttribute('role', 'radiogroup');
  list.setAttribute('aria-label', 'Question ' + number + ' choices');
  return Array.from(list.children, (choice, index) => {
    const label = document.createElement('label');
    label.className = 'sq-choice';
    const radio = document.createElement('input');
    radio.type = 'radio';
    radio.name = name;
    radio.value = String(index + 1);
    radio.dataset.sqUi = '';
    radio.dataset.socratiqIgnore = '';
    const text = document.createElement('span');
    text.append(...choice.childNodes);
    label.append(radio, text);
    radio.addEventListener('change', () => {
      item.querySelector('.sq-check [role=status]').textContent = '';
    });
    choice.append(label);
    choice.setAttribute('role', 'none');
    return radio;
  });
}

function enhance(item, reveal, number, initial, save) {
  const radios = addChoices(item, number);
  const controls = document.createElement('div');
  controls.className = 'sq-check';
  controls.dataset.sqUi = '';
  controls.dataset.socratiqIgnore = '';
  const status = document.createElement('span');
  status.setAttribute('role', 'status');
  const button = (text, action) => {
    const node = document.createElement('button');
    node.type = 'button';
    node.textContent = text;
    node.addEventListener('click', action);
    controls.append(node);
    return node;
  };
  let result = initial;
  let retrying = false;
  function record(value) {
    // Reflect the result only after the ledger has acquired its write lock.
    // A caller can then navigate as soon as the confirmation is visible.
    withProgressLock(() => {
      const focusRetry = document.activeElement === check;
      result = value;
      retrying = false;
      save(value);
      render();
      if (focusRetry) retry.focus();
    });
  }
  const check = button('Check answer', () => {
    if (reveal.open) return;
    const selected = radios.find(input => input.checked);
    if (!selected) {
      status.textContent = 'Choose an answer first.';
      radios[0].focus();
      return;
    }
    record(selected.value === item.dataset.key ? 'correct' : 'missed');
  });
  const gotIt = button('I recalled it', () => record('practice'));
  const review = button('Review later', () => record('deferred'));
  function beginRetry() {
    if (retrying && !reveal.open) return;
    retrying = true;
    reveal.open = false;
    radios.forEach(input => { input.checked = false; });
    render();
  }
  const retry = button('Try again', () => {
    beginRetry();
    (radios[0] || reveal.querySelector('summary'))?.focus();
  });
  check.dataset.primary = '';
  gotIt.dataset.primary = '';
  const disclosure = reveal.querySelector('summary');
  const explanation = document.createElement('span');
  explanation.dataset.sqUi = '';
  explanation.dataset.socratiqIgnore = '';
  disclosure?.append(explanation);
  // Store outcomes only. Restored radio groups have no selected answer.
  const restored = document.createElement('span');
  restored.textContent = 'Previous attempt · Your choice was not saved.';
  controls.prepend(restored, status);
  if (radios.length) reveal.before(controls);
  else reveal.after(controls);

  function render() {
    const current = retrying ? null : result;
    const locked = Boolean(current || reveal.open);
    radios.forEach(input => { input.disabled = locked; });
    check.hidden = !radios.length || locked;
    gotIt.hidden = review.hidden = Boolean(radios.length || !reveal.open);
    controls.dataset.result = current || '';
    retry.hidden = !locked;
    restored.hidden = !radios.length || !['correct', 'missed'].includes(current) || radios.some(radio => radio.checked);
    explanation.hidden = !radios.length || current !== 'missed';
    explanation.textContent = explanation.hidden ? '' : ' and explanation';
    status.textContent = ({
      correct: 'Correct.',
      missed: 'Saved for review.',
      deferred: 'Saved for review.',
      practice: 'You marked this as recalled.',
      reviewed: 'Answer viewed.',
    })[current] || (radios.length ? '' : 'Recall your answer before opening the explanation.');
    if (radios.length && current === 'missed') status.textContent = 'Not quite. Saved for review.';
  }

  function onToggle() {
    // Viewing a solution never earns a correct answer or erases an attempt.
    if (reveal.open && !result) record('reviewed');
    else render();
  }
  reveal.addEventListener('toggle', onToggle);
  onToggle();

  function sync(next) {
    // A write to another question must not interrupt an unfinished retry.
    if (result === next) return;
    result = next;
    retrying = false;
    reveal.open = false;
    radios.forEach(input => { input.checked = false; });
    render();
  }
  return {sync, beginRetry, get result() { return result; }};
}

// Keep the saved outcome until a new answer is submitted. A second visit
// during an unfinished attempt should not discard a selected choice.
export function prepareQuestion(section, mode, key) {
  const items = [...section.querySelectorAll('.quiz-item')].filter(item => mounted.has(item));
  const item = items.find(item => {
    const view = mounted.get(item);
    if (mode === 'practice') return key ? key === view.key : ['correct', 'practice'].includes(view.result);
    if (mode === 'start') return !view.result || view.result === 'reviewed';
    return needsReview(view.result);
  });
  if (item) mounted.get(item).beginRetry();
  return item;
}

// Keep a collapsed self-check useful on return. Never infer practice from
// opening the answer, and keep a missed item visible until it is resolved.
function updateSummary(section, answers) {
  for (const box of section.querySelectorAll('details.callout-quiz-question')) {
    const heading = box.querySelector(':scope > summary');
    const items = [...box.querySelectorAll('.quiz-item')].filter(item => mounted.has(item));
    if (!heading || !items.length) continue;
    let progress = heading.querySelector('.sq-check-progress');
    if (!progress) {
      progress = document.createElement('span');
      progress.className = 'sq-check-progress';
      progress.dataset.sqUi = '';
      progress.dataset.socratiqIgnore = '';
      heading.append(progress);
    }
    const results = items.map(item => answers[mounted.get(item).key]);
    const pending = results.filter(needsReview).length;
    const attempts = results.filter(result => result && result !== 'reviewed' && result !== 'deferred').length;
    progress.textContent = pending ? pending + ' to review'
      : attempts ? attempts + '/' + items.length + ' practiced'
      : items.length + (items.length === 1 ? ' question' : ' questions');
  }
}

export function syncChecks(sectionElement, answers) {
  updateSummary(sectionElement, answers);
  for (const item of sectionElement.querySelectorAll('.quiz-item')) {
    const view = mounted.get(item);
    if (view) view.sync(answers[view.key]);
  }
}

export function mountChecks(sectionElement, sectionKey, ledger, onChange) {
  const keys = [];
  const answers = ledger.get(sectionKey).answers;
  for (const item of sectionElement.querySelectorAll('.quiz-item')) {
    const reveal = item.querySelector(':scope > details.quiz-reveal');
    if (!reveal) continue;
    const key = mounted.get(item)?.key || questionKey(item);
    keys.push(key);
    if (mounted.has(item)) continue;
    const view = enhance(item, reveal, keys.length, answers[key], result => {
      ledger.answer(sectionKey, key, result, sectionElement.querySelector('h2')?.textContent.trim());
      updateSummary(sectionElement, ledger.get(sectionKey).answers);
      onChange(item, result);
    });
    view.key = key;
    mounted.set(item, view);
  }
  if (keys.length) {
    installStyles();
    updateSummary(sectionElement, answers);
  }
  return keys;
}
