import {chapterAt} from './collection.mjs';

const labels = {
  started: 'Chapter in progress',
  earned: 'Chapter badge earned',
};

// Match the link's text color, including active, dark and forced-color themes.
// A dotted ring signals activity without implying a known fraction of the book.
const styles = `
#quarto-sidebar a[data-sq-chapter] {
  display:flex;align-items:center;gap:.45em;white-space:normal
}
#quarto-sidebar .sq-chapter-mark {
  box-sizing:border-box;display:grid;place-items:center;flex:none;margin-inline-start:auto;
  width:1em;height:1em;border:2px dotted currentColor;border-radius:50%
}
#quarto-sidebar [data-sq-chapter=earned] .sq-chapter-mark {border:1.5px solid currentColor}
#quarto-sidebar [data-sq-chapter=earned] .sq-chapter-mark::before {
  content:"";width:.32em;height:.55em;box-sizing:border-box;
  border:solid currentColor;border-width:0 2px 2px 0;transform:translateY(-.06em) rotate(45deg)
}
/* Quarto sizes its phone drawer to the longest unwrapped title. Keep
   the status column on screen and the floating reader out of its way. */
@media (max-width:991.98px) {
  #quarto-sidebar:is(.show,.collapsing) {max-width:calc(100vw - 1rem)}
  #quarto-sidebar:is(.show,.collapsing) .sidebar-menu-container {white-space:normal}
  body:has(#quarto-sidebar:is(.show,.collapsing)) #socratiq-reader {--sq-launcher-visibility:hidden}
}
@media print {#quarto-sidebar .sq-chapter-mark {display:none}}
`;

function element(tag) {
  const node = document.createElement(tag);
  node.dataset.sqUi = '';
  node.dataset.socratiqIgnore = '';
  return node;
}

export function mountSidebar(volume, ledger) {
  const links = [];
  for (const link of document.querySelectorAll('#quarto-sidebar a.sidebar-link[href]')) {
    if (link.origin !== location.origin && link.origin !== 'https://mlsysbook.ai') continue;
    if (link.hash || !/^https?:$/.test(link.protocol)) continue;
    const chapter = chapterAt(volume, link.pathname);
    if (!chapter) continue;
    // Keep Quarto's title, accessible name and link target intact. Navigation
    // and the Study tools both read chapter titles from the link's text.
    const mark = element('span');
    mark.className = 'sq-chapter-mark';
    mark.setAttribute('aria-hidden', 'true');
    links.push({link, mark, id: chapter.id, description: link.getAttribute('aria-description')});
  }
  if (!links.length) return () => {};
  const style = element('style');
  style.textContent = styles;
  document.head.append(style);

  const chapterId = path => chapterAt(volume, path)?.id;
  return () => {
    const earned = new Set(ledger.chapterAwards().map(stamp => chapterId(stamp.path)));
    const started = new Set(ledger.startedChapters().map(chapterId));
    for (const {link, mark, id, description} of links) {
      const state = earned.has(id) ? 'earned' : started.has(id) ? 'started' : undefined;
      if (link.dataset.sqChapter === state) continue;
      if (state) {
        link.dataset.sqChapter = state;
        mark.title = labels[state];
        link.setAttribute('aria-description', [description, mark.title].filter(Boolean).join(' · '));
        link.append(mark);
      } else {
        delete link.dataset.sqChapter;
        if (description === null) link.removeAttribute('aria-description');
        else link.setAttribute('aria-description', description);
        mark.remove();
      }
    }
  };
}
