// Enhance inject_quizzes.lua's HTML in place so print and no-script readers
// keep the same ordered choices, answer disclosures and deep links.
const mounted = new WeakMap();
let groupNumber = 0;

function installStyles() {
  if (document.getElementById('sq-check-styles')) return;
  const style = document.createElement('style');
  style.id = 'sq-check-styles';
  style.textContent = `
    .quiz-item .sq-choice {display:block; cursor:pointer; padding:.25rem; margin:0; color:inherit; font:inherit}
    .quiz-item .sq-choice input {margin:0 .55rem 0 0; width:1rem; height:1rem; vertical-align:middle; accent-color:var(--bs-link-color,currentColor)}
    .quiz-item .sq-choice:has(input:checked) {background:color-mix(in srgb,currentColor 9%,transparent); border-radius:.4rem}
    .sq-check {display:flex; flex-wrap:wrap; gap:.5rem; align-items:center; margin:.5rem 0; font:normal .9rem/1.45 system-ui,sans-serif}
    .sq-check button {font:inherit; font-weight:600; color:inherit; background:transparent; border:1px solid currentColor; border-radius:.5rem; padding:.45rem .75rem; cursor:pointer}
    .sq-check button:hover {background:color-mix(in srgb,currentColor 10%,transparent)}
    .sq-check button:focus-visible, .sq-choice input:focus-visible {outline:2px solid currentColor; outline-offset:3px}
    .sq-check [hidden] {display:none}
    .sq-check [role=status]:empty {display:none}
    @media print {.sq-check,.sq-choice input {display:none}}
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
    label.append(radio, ...choice.childNodes);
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
    result = value;
    retrying = false;
    save(value);
    render();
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
    retry.focus();
  });
  const gotIt = button('I recalled it', () => record('practice'));
  const review = button('Review later', () => record('missed'));
  const retry = button('Try again', () => {
    retrying = true;
    reveal.open = false;
    radios.forEach(input => { input.checked = false; });
    render();
    (radios[0] || reveal.querySelector('summary'))?.focus();
  });
  controls.append(status);
  if (radios.length) reveal.before(controls);
  else reveal.after(controls);

  function render() {
    const current = retrying ? null : result;
    const locked = Boolean(current || reveal.open);
    radios.forEach(input => { input.disabled = locked; });
    check.hidden = !radios.length || locked;
    gotIt.hidden = review.hidden = Boolean(radios.length || !reveal.open);
    retry.hidden = !locked;
    status.textContent = ({
      correct: 'Correct.',
      missed: 'Saved for review.',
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

  return next => {
    // A write to another question must not interrupt an unfinished retry.
    if (result === next) return;
    result = next;
    retrying = false;
    reveal.open = false;
    radios.forEach(input => { input.checked = false; });
    render();
  };
}

export function syncChecks(sectionElement, answers) {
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
    const sync = enhance(item, reveal, keys.length, answers[key], result => {
      ledger.answer(sectionKey, key, result, sectionElement.querySelector('h2')?.textContent.trim());
      onChange();
    });
    mounted.set(item, {key, sync});
  }
  if (keys.length) installStyles();
  return keys;
}
