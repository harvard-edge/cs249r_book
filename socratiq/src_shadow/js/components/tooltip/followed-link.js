// Scrolls to the passage that a source link on another page asked for.
// ?scroll-to= holds a paragraph ID (streamdown_markdown.js), and ?scrollTo= a scroll
// position (persistentTooltip.js). The reader starts Study tools hidden on a page
// opened with either one (src_reader/study.js).
import {scrollToCustomReference} from '../markdown/streamdown_markdown.js';
import {safeSourcePosition} from './source-url.js';

// Takes parameters that were acted on out of the address, so a reload or a copied
// link does not repeat them. The rest of the address stays.
export function removeFromAddress(...names) {
  const url = new URL(window.location.href);
  if (!names.some(name => url.searchParams.has(name))) return;
  for (const name of names) url.searchParams.delete(name);
  window.history.replaceState(window.history.state, '', url);
}

// Tries every 100 ms, for up to ten seconds, while the page is still loading.
async function retry(find) {
  for (let attempt = 0; attempt < 100; attempt++) {
    const found = find();
    if (found) return found;
    await new Promise(resolve => setTimeout(resolve, 100));
  }
  return null;
}

export async function scrollToLinkedPassage() {
  const params = new URLSearchParams(window.location.search);
  const id = params.get('scroll-to');
  const position = safeSourcePosition(params.get('scrollTo'));
  removeFromAddress('scroll-to', 'scrollTo');
  if (id) {
    const passage = await retry(() => document.querySelector(`[data-fuzzy-id="${CSS.escape(id)}"]`) || document.getElementById(id));
    if (passage) scrollToCustomReference(passage);
  } else if (position > 0) {
    await retry(() => document.documentElement.scrollHeight > position);
    window.scrollTo({top: position, behavior: 'smooth'});
  }
}
