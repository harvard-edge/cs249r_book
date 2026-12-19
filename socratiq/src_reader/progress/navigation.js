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

function openReview(entry) {
  const target = reviewTarget(entry);
  const details = target === entry.recall ? target : target.querySelector('details.callout-quiz-question');
  if (!details) return;
  details.open = true;
  // A later question can be several screens below the quiz heading. Keep
  // the answer closed and put the learner at the beginning of the prompt.
  const item = details.querySelector('.quiz-item:has(.sq-check[data-result="missed"])');
  const prompt = item || details.querySelector('summary');
  if (!prompt) return;
  if (item) item.tabIndex = -1;
  prompt.focus({preventScroll: true});
  prompt.scrollIntoView({block: 'start', behavior: 'instant'});
}

export function reviewLink(entry, link) {
  return link('Review ' + entry.title, '#' + reviewTarget(entry).id);
}

export function wireNavigation(entries, panel) {
  if (!entries.length) return;
  function arrive(hash) {
    const section = entries.find(e => hash === '#' + e.section.id);
    if (section) return focusHeading(section.section);
    const review = entries.find(e => hash === '#quiz-question-' + e.section.id || hash === '#sq-recall-' + e.section.id);
    if (review) openReview(review);
  }

  // Run after the browser's own fragment scroll and the host's initial layout.
  // Only handle links we created. Repeating the same hash fires no hashchange.
  document.addEventListener('click', event => {
    const anchor = event.target.closest?.('a.sq-jump[data-sq-ui]');
    if (!anchor || event.defaultPrevented || event.button || event.metaKey || event.ctrlKey ||
        event.shiftKey || event.altKey || anchor.origin !== location.origin ||
        anchor.pathname !== location.pathname || !anchor.hash) return;
    if (panel.open) panel.close();
    requestAnimationFrame(() => arrive(anchor.hash));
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
