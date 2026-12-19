import {canPickParagraph, readableText} from './context.js';

// Explicit selection mode: preview a paragraph before sending it to the service.
// Pointer users tap a paragraph; keyboard users move with the arrow keys and
// press Enter. Nothing is sent until the reader asks a question.
const CANDIDATES = 'main p, main li, main blockquote, main figcaption, main dd, article p, [role="main"] p';
const CANDIDATE_ATTRIBUTE = 'data-socratiq-candidate';

export function createParagraphPicker({shell, host, captureParagraph, onPick, onCancel}) {
  const banner = document.createElement('div');
  banner.className = 'reader-picker';
  banner.hidden = true;
  banner.setAttribute('role', 'region');
  banner.setAttribute('aria-label', 'Choose a book paragraph');
  const message = document.createElement('p');
  message.setAttribute('role', 'status');
  const cancel = document.createElement('button');
  cancel.type = 'button';
  cancel.textContent = 'Cancel picking';
  banner.append(message, cancel);
  shell.appendChild(banner);

  let candidates = [];
  let candidateIndex = -1;

  function clearCandidate() {
    const current = document.querySelector(`[${CANDIDATE_ATTRIBUTE}]`);
    if (!current) return;
    if (current.dataset.socratiqTabindex === 'added') current.removeAttribute('tabindex');
    delete current.dataset.socratiqTabindex;
    current.removeAttribute(CANDIDATE_ATTRIBUTE);
  }
  function stop() {
    banner.hidden = true;
    clearCandidate();
    candidates = [];
    candidateIndex = -1;
    delete document.documentElement.dataset.socratiqPicking;
  }
  function visible(element) {
    return element.getClientRects().length > 0 && canPickParagraph(element);
  }
  function moveCandidate(step) {
    if (!candidates.length) {
      const found = [...document.querySelectorAll(CANDIDATES)].filter(visible);
      // A list item or quote that wraps paragraphs is covered by those paragraphs; visit the text once.
      candidates = found.filter(element => !found.some(other => other !== element && other.tagName === 'P' && element.contains(other)));
    }
    if (!candidates.length) {
      message.textContent = 'No book paragraphs were found on this page.';
      return;
    }
    if (candidateIndex < 0) {
      // Start from the first paragraph in view rather than the top of the page.
      const first = candidates.findIndex(element => element.getBoundingClientRect().bottom > 0);
      candidateIndex = step > 0 ? Math.max(0, first) : Math.max(0, first - 1);
    } else {
      candidateIndex = Math.min(candidates.length - 1, Math.max(0, candidateIndex + step));
    }
    const element = candidates[candidateIndex];
    clearCandidate();
    element.setAttribute(CANDIDATE_ATTRIBUTE, 'true');
    // Focus the paragraph so assistive technology reads it and Enter picks it.
    if (!element.hasAttribute('tabindex')) {
      element.setAttribute('tabindex', '-1');
      element.dataset.socratiqTabindex = 'added';
    }
    element.focus({preventScroll: true});
    element.scrollIntoView({block: 'center', behavior: matchMedia('(prefers-reduced-motion: reduce)').matches ? 'instant' : 'smooth'});
    const words = readableText(element).split(' ').slice(0, 10).join(' ');
    message.textContent = `Paragraph ${candidateIndex + 1} of ${candidates.length}: “${words}…” Press Enter to preview it, arrow keys to move, or Escape to cancel.`;
  }
  function pick(target, event) {
    let source;
    try { source = captureParagraph(target); }
    catch {
      message.textContent = 'That paragraph is too long. Choose a shorter paragraph, or cancel and highlight a few sentences.';
      return false;
    }
    if (!source) {
      message.textContent = 'Choose a paragraph in the main book text. Links and controls still work normally.';
      return false;
    }
    event.preventDefault();
    event.stopPropagation();
    stop();
    onPick(source);
    return true;
  }
  function cancelPicking() {
    if (banner.hidden) return;
    stop();
    onCancel();
  }
  cancel.addEventListener('click', cancelPicking);
  const EDITABLE = 'input, textarea, select, [contenteditable]:not([contenteditable="false"])';
  function handleKey(event) {
    if (banner.hidden || document.querySelector('dialog[data-sq-ui][open]')) return;
    const origin = event.composedPath()[0];
    if (event.key === 'Escape') {
      event.preventDefault();
      event.stopImmediatePropagation();
      cancelPicking();
      return;
    }
    // Arrow keys keep their meaning inside text fields.
    if ((event.key === 'ArrowDown' || event.key === 'ArrowUp') && !(origin instanceof Element && origin.closest(EDITABLE))) {
      event.preventDefault();
      event.stopImmediatePropagation();
      moveCandidate(event.key === 'ArrowDown' ? 1 : -1);
    } else if (event.key === 'Enter' && candidateIndex >= 0 && origin === candidates[candidateIndex]) {
      // Only the focused candidate is picked; Enter on a link or control keeps its own action.
      event.stopImmediatePropagation();
      pick(candidates[candidateIndex], event);
    }
  }
  function handleClick(event) {
    if (banner.hidden || event.composedPath().includes(host)) return;
    const target = event.target instanceof Element ? event.target : event.target?.parentElement;
    if (!target || target.closest('a, button, input, textarea, select, [role="button"], [contenteditable]')) return;
    pick(target, event);
  }
  document.addEventListener('keydown', handleKey, true);
  document.addEventListener('click', handleClick, true);

  return {
    get active() { return !banner.hidden; },
    start() {
      message.textContent = 'Tap or click a paragraph in the book to preview it, or press the Down arrow to move through paragraphs. Nothing is sent yet.';
      banner.hidden = false;
      document.documentElement.dataset.socratiqPicking = 'true';
      cancel.focus({preventScroll: true});
    },
    stop,
    destroy() {
      stop();
      document.removeEventListener('keydown', handleKey, true);
      document.removeEventListener('click', handleClick, true);
      banner.remove();
    },
  };
}
