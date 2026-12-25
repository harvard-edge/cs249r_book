import {resumeKey} from './storage-keys.mjs';
import {catalog, volumes} from './catalog.mjs';
import {chapterAt} from './collection.mjs';
import {savedCourse} from './reports/plan-store.mjs';

const styles = `
.sq-panel .sq-volume-overview {margin:12px 0;border:1px solid var(--line);border-radius:12px;overflow-wrap:anywhere;
  background:linear-gradient(color-mix(in srgb,var(--accent) 5%,white),white 140px);font-size:14px}
.sq-volume-overview .sq-book-heading {display:grid;grid-template-columns:32px minmax(0,1fr);gap:12px;align-items:center;padding:14px 14px 0}
.sq-volume-overview .sq-spine {background:var(--accent);color:white;display:grid;place-items:center;height:42px;
  border-radius:3px 6px 6px 3px;box-shadow:inset 4px 0 #0002;font:bold 16px Georgia,serif}
.sq-volume-overview strong {display:block;line-height:1.3;font-size:15px}
.sq-volume-overview small {display:block;color:var(--muted);font-size:13px;line-height:1.4;margin-top:3px}
.sq-volume-overview .sq-book-meter {display:block;appearance:none;accent-color:var(--accent);width:100%;height:9px;
  background:#e0e6ee;border:0;border-radius:6px;overflow:hidden;margin:11px 0 2px}
.sq-book-meter::-webkit-progress-bar {background:#e0e6ee}
.sq-book-meter::-webkit-progress-value {background:var(--accent);border-radius:6px}
.sq-book-meter::-moz-progress-bar {background:var(--accent);border-radius:6px}
.sq-volume-overview .sq-book-actions {margin:0 14px 4px}
.sq-panel .sq-volume-overview a {display:block;color:var(--accent)!important;font-weight:650;
  text-decoration:underline;text-underline-offset:3px;padding:9px 0}
.sq-volume-overview .sq-book-actions small:empty {display:none}
.sq-volume-overview .sq-book-actions small {margin:-4px 0 10px}
.sq-volume-overview [data-overdue] {color:#922919;font-weight:650}
.sq-panel .sq-chapter-checklist {border-top:1px solid var(--line);padding:0 14px;margin:0}
.sq-panel .sq-chapter-checklist>summary {cursor:pointer;color:var(--ink)!important;font-weight:650;padding:12px 0}
.sq-panel .sq-chapter-checklist ol {list-style:none;margin:0;padding:0}
.sq-panel .sq-chapter-checklist li {border-top:1px solid var(--line);padding:0;margin:0}
.sq-panel .sq-chapter-checklist a {display:grid;grid-template-columns:26px minmax(0,1fr);gap:10px;text-decoration:none;padding:11px 0}
.sq-chapter-checklist a small {font-weight:400}
.sq-chapter-checklist .sq-chapter-title {text-decoration:underline;text-underline-offset:3px}
.sq-chapter-checklist .sq-chapter-index {display:grid;place-items:center;border:1px solid #9caabc;
  color:var(--muted);border-radius:50%;width:24px;height:24px;box-sizing:border-box;font-size:12px}
.sq-chapter-checklist [data-state=started] .sq-chapter-index {border:2px dotted var(--accent);color:var(--accent)}
.sq-chapter-checklist [data-state=complete] .sq-chapter-index {background:var(--accent);border-color:var(--accent);color:white}
`;

// Only pass catalog paths here. Keep the book's deployment prefix, dropping
// query strings, private fragments and prefixes from imported progress.
export function localPath(volume, path) {
  const start = location.pathname.indexOf('/' + volume + '/');
  const prefix = start > 0 ? location.pathname.slice(0, start) : '';
  return (prefix + path).replace(/^\/+/, '/');
}

function bookmark(volume, ledger) {
  try {
    const {path, id} = JSON.parse(localStorage.getItem(resumeKey(volume)));
    if (typeof path !== 'string' || !/^\/(?:[\w.-]+\/)+[\w.-]+$/.test(path) ||
        /\/\.{1,2}\//.test(path) || typeof id !== 'string' || (id && !/^sec-[\w.-]{1,256}$/.test(id))) return;
    const chapter = chapterAt(volume, path);
    if (chapter && (!id || !ledger.get(localPath(volume, chapter.path) + '#' + id).read)) return {chapter, id};
  } catch { /* Missing or inaccessible bookmark. */ }
}

// Treat deadlines and completions as local calendar days, including across DST.
function formatDate(day) {
  const date = new Date(day + 'T12:00:00');
  return date.toLocaleDateString('en-US', {month: 'short', day: 'numeric', year: 'numeric'});
}

function deadline(node, day, complete) {
  const today = new Date();
  today.setHours(0, 0, 0, 0);
  const due = new Date(day + 'T00:00:00');
  const overdue = !complete && due < today;
  const label = overdue ? 'Overdue' : !complete && +due === +today ? 'Due today' : 'Due';
  node.textContent = label + ' · ' + formatDate(day);
  node.toggleAttribute('data-overdue', overdue);
}

export function mountOverview({panel, volume, ledger, ui}) {
  const book = volumes.get(volume);
  if (!book) return () => {};
  const chapters = catalog(volume);
  const overview = ui('div', 'sq-volume-overview');
  overview.setAttribute('role', 'group');
  overview.setAttribute('aria-label', 'Volume ' + book.numeral + ' reading progress');
  const heading = ui('div', 'sq-book-heading');
  const spine = ui('span', 'sq-spine', book.numeral);
  spine.setAttribute('aria-hidden', 'true');
  const text = ui('div', '');
  const title = ui('strong', '');
  const summary = ui('small', '');
  text.append(title, summary);
  heading.append(spine, text);
  const actions = ui('div', 'sq-book-actions');
  const meter = ui('progress', 'sq-book-meter');
  const links = ui('div', '');
  actions.append(meter, links);
  const checklist = ui('details', 'sq-chapter-checklist');
  const toggle = ui('summary', '', 'Chapter checklist');
  const list = ui('ol', '');
  checklist.append(toggle, list);
  overview.append(ui('style', '', styles), heading, actions, checklist);
  panel.append(overview);

  function jump(chapter, label) {
    const a = ui('a', 'sq-jump', label);
    a.href = localPath(volume, chapter.path);
    a.onclick = () => panel.close();
    return a;
  }

  // Keep the same links and disclosure when another tab updates this volume.
  const rows = chapters.map((chapter, index) => {
    const item = ui('li', '');
    const anchor = jump(chapter);
    if (location.pathname.endsWith(chapter.path)) {
      anchor.setAttribute('aria-current', 'page');
      anchor.classList.add('sq-current-chapter');
    }
    const number = ui('span', 'sq-chapter-index', String(index + 1));
    const content = ui('span', '');
    const state = ui('small', '');
    const due = ui('small', '');
    content.append(ui('span', 'sq-chapter-title', chapter.title), state, due);
    if (anchor.hasAttribute('aria-current')) content.prepend(ui('small', 'sq-kicker', 'Current chapter'));
    anchor.append(number, content);
    item.append(anchor);
    list.append(item);
    return {chapter, item, state, due};
  });

  function update() {
    const course = savedCourse(volume);
    const plan = new Set(course.paths);
    const assigned = chapters.filter(c => plan.has(c.path));
    const planned = assigned.length > 0;
    const target = planned ? assigned : chapters;
    const awards = new Map(ledger.chapterAwards().map(stamp => [chapterAt(volume, stamp.path), stamp]));
    const activity = ledger.chapterActivity();
    const started = c => {
      const row = activity.get(c.path);
      return row && (row.read || row.attempted || row.review);
    };
    const due = c => plan.has(c.path) && course?.due?.[c.path];
    const count = target.filter(c => awards.has(c)).length;
    const label = planned ? 'Reading plan' : 'Volume ' + book.numeral;
    title.textContent = planned ? course?.title || label : book.title;
    const progress = count + ' of ' + target.length + (planned ? ' assigned' : '') +
      (target.length === 1 ? ' chapter' : ' chapters') + ' complete';
    const all = chapters.filter(c => awards.has(c)).length;
    summary.textContent = progress + (planned ? ' · ' + all + ' of ' + chapters.length + ' in volume' : '') +
      (course.unavailable ? ' · Saved plan unavailable' : '') +
      (ledger.persistent ? '' : ' · This page only');
    meter.setAttribute('aria-label', label + ' chapter progress');
    meter.setAttribute('aria-valuetext', progress);
    meter.max = target.length;
    meter.value = count;

    const saved = ledger.persistent && bookmark(volume, ledger);
    const resume = saved && (saved.id || !awards.has(saved.chapter)) ? saved.chapter : null;
    const unfinished = target.filter(c => !awards.has(c));
    // Earlier deadlines win. Equal or unspecified deadlines keep book order.
    const next = planned ? unfinished.sort((a, b) => (due(a) || 'z').localeCompare(due(b) || 'z'))[0]
      : resume || unfinished.find(started) || unfinished[0];
    const focus = document.activeElement;
    const content = ui('div', '');
    function action(chapter, verb) {
      const a = jump(chapter, verb + chapter.title);
      if (chapter === resume && saved.id) a.href = localPath(volume, chapter.path + '#' + saved.id);
      content.append(a);
      if (due(chapter) && !awards.has(chapter)) {
        const when = ui('small', '');
        deadline(when, due(chapter), false);
        content.append(when);
      }
    }
    if (next) action(next, planned ? 'Next assignment · ' : next === resume || started(next) ? 'Resume ' :
      count ? 'Continue to ' : 'Start with ');
    if (resume && resume !== next) action(resume, 'Resume ');
    if (!links.isEqualNode(content)) {
      const restore = links.contains(focus);
      links.replaceChildren(...content.childNodes);
      if (restore) (links.querySelector('a') || toggle).focus({preventScroll: true});
    }

    for (const {chapter, item, state, due: when} of rows) {
      const stamp = awards.get(chapter);
      const counts = activity.get(chapter.path);
      item.dataset.state = stamp ? 'complete' : started(chapter) ? 'started' : 'new';
      const status = [stamp ? 'Complete' : started(chapter) ? 'In progress' : 'Not started'];
      if (stamp?.completedOn) status.push(formatDate(stamp.completedOn));
      if (planned) status.push(plan.has(chapter.path) ? 'Assigned' : 'Outside plan');
      if (counts?.read) status.push(counts.read + (counts.read === 1 ? ' section read' : ' sections read'));
      if (counts?.attempted) status.push(counts.attempted + ' practiced');
      if (counts?.review) status.push(counts.review + ' to review');
      if (stamp?.revisited) status.push('Revisited');
      state.textContent = status.join(' · ');
      when.hidden = !due(chapter);
      if (!when.hidden) deadline(when, due(chapter), !!stamp);
      else when.textContent = '';
    }
  }
  update();
  return update;
}
