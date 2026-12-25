import {prepareQuestion} from './checkpoints.js';

// Keep the book's existing section and quiz fragment URLs. A native fragment
// jump scrolls the page but can leave keyboard focus on the document body.
function focusHeading(section) {
  const heading = section.querySelector(':scope > h2');
  if (!heading) return;
  if (!heading.hasAttribute('tabindex')) heading.tabIndex = -1;
  heading.focus({preventScroll: true});
}

function reviewTarget(entry) {
  if (entry.reviewRecall && entry.recall) return entry.recall;
  return entry.section.querySelector('[id^="quiz-question-"]') || entry.recall || entry.section;
}

// Quarto can move the page after the fragment jump, including when its
// announcement slides into view. Correct only while this prompt owns focus.
// Stop at the first user gesture so the page never fights manual scrolling.
function landOn(prompt) {
  prompt.focus({preventScroll: true});
  prompt.scrollIntoView({block: 'start', behavior: 'instant'});
  const controller = new AbortController();
  const stop = () => controller.abort();
  for (const type of ['wheel', 'pointerdown', 'keydown', 'touchstart']) {
    window.addEventListener(type, stop, {signal: controller.signal, passive: true});
  }
  const align = () => {
    if (controller.signal.aborted || document.activeElement !== prompt) return;
    const header = document.getElementById('quarto-header');
    const inset = Math.max(0, header?.getBoundingClientRect().bottom || 0) + 12;
    const top = prompt.getBoundingClientRect().top;
    if (top < inset || top > innerHeight - 48) {
      window.scrollBy({top: top - inset, behavior: 'instant'});
    }
  };
  window.addEventListener('scrollend', align, {signal: controller.signal});
  requestAnimationFrame(align);
  setTimeout(() => { align(); stop(); }, 800);
}

function openReview(entry, mode) {
  const item = mode === 'recall' ? null : prepareQuestion(entry.section, mode, mode === 'practice' ? entry.recheckKey : null);
  const details = item?.closest('details.callout-quiz-question') ||
    entry.recall || entry.section.querySelector('details.callout-quiz-question');
  if (!details) return;
  details.open = true;
  const prompt = item || details.querySelector('summary');
  if (!prompt) return;
  if (item) item.tabIndex = -1;
  landOn(prompt);
}

export function reviewLink(entry, link) {
  return link('Review ' + entry.title, '#' + reviewTarget(entry).id);
}

export function wireNavigation(entries, panel) {
  if (!entries.length) return;
  function arrive(hash) {
    const section = entries.find(e => hash === '#' + e.section.id);
    if (section) return focusHeading(section.section);
    const match = /^#(quiz-question|sq-recall|sq-practice|sq-start)-(sec-.+)$/.exec(hash);
    if (!match) return;
    const review = entries.find(e => e.section.id === match[2]);
    if (review) openReview(review, match[1].replace(/^sq-/, ''));
  }

  // Run after the browser's own fragment scroll and the host's initial layout.
  // Only handle links we created. Repeating the same hash fires no hashchange.
  document.addEventListener('click', event => {
    const anchor = event.target.closest?.('a.sq-jump[data-sq-ui]');
    if (!anchor || event.defaultPrevented || event.button || event.metaKey || event.ctrlKey ||
        event.shiftKey || event.altKey || anchor.origin !== location.origin ||
        anchor.pathname !== location.pathname || !anchor.hash) return;
    if (panel.open) panel.close();
    // Firefox can perform its native focus reset after the next animation
    // frame. Wait for the actual navigation before focusing the new target.
    const hash = anchor.hash;
    const origin = document.activeElement;
    const focusTarget = () => requestAnimationFrame(() => {
      // Do not interrupt a learner who already moved to the next control.
      const active = document.activeElement;
      if (active !== origin && active !== anchor && active?.matches('button,input,textarea,select,summary,a[href]')) return;
      if (location.hash === hash) arrive(hash);
    });
    if (location.hash === hash) focusTarget();
    else window.addEventListener('hashchange', focusTarget, {once: true});
  });
  if (location.hash) {
    const hash = location.hash;
    const afterLoad = () => requestAnimationFrame(() => {
      if (location.hash === hash && document.activeElement === document.body) arrive(hash);
    });
    if (document.readyState === 'complete') afterLoad();
    else window.addEventListener('load', afterLoad, {once: true});
  }
}
