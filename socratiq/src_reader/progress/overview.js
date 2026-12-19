import {catalog, volumes} from './catalog.mjs';
import {chapterAt} from './collection.mjs';
import {createLedger} from './ledger.mjs';

const styles = `
.sq-book .sq-book-meter {width:100%;height:9px;display:block;accent-color:var(--book);margin:6px 0}
.sq-panel .sq-series-overview {border-bottom:1px solid var(--line);margin:0}
.sq-panel .sq-series-overview>summary {padding:12px 0}
.sq-panel .sq-series-overview .sq-book {
  display:grid;grid-template-columns:32px minmax(0,1fr);gap:10px;padding:12px 0 6px;border-top:1px solid var(--line)
}
.sq-book .sq-spine {
  background:var(--book);color:white;display:grid;place-items:center;height:40px;
  border-radius:3px 6px 6px 3px;box-shadow:inset 4px 0 #0002;font:bold 16px Georgia,serif
}
.sq-book small {display:block;color:var(--muted);font-size:13px;margin:2px 0;font-weight:400;text-wrap:balance}
.sq-book .sq-book-actions {display:flex;gap:0 16px;flex-wrap:wrap}
.sq-panel .sq-book a {
  display:block;max-width:100%;padding:10px 0;color:var(--book)!important;font-weight:600;
  text-decoration:underline;text-underline-offset:3px
}
.sq-panel .sq-book details {margin:0}
.sq-panel .sq-book summary {cursor:pointer;color:var(--ink)!important;font-size:13px;font-weight:650;padding:8px 0}
.sq-panel .sq-book ul {margin:0;padding:0;list-style:none}
.sq-panel .sq-book li {margin:0;padding:0;border-top:1px solid var(--line)}
.sq-panel .sq-book li a {display:flex;align-items:baseline;justify-content:space-between;gap:0 10px;
  flex-wrap:wrap;text-decoration:none;padding:8px 0}
.sq-book li a span {text-decoration:underline;text-underline-offset:3px}
`;

// Only pass catalog paths here. Keep the book's deployment prefix, dropping
// query strings, private fragments and prefixes from imported progress.
export function localPath(volume, path) {
  const start = location.pathname.indexOf('/' + volume + '/');
  const prefix = start > 0 ? location.pathname.slice(0, start) : '';
  return (prefix + path).replace(/^\/+/, '/');
}

const sectionID = /^sec-[\w.-]{1,256}$/;

function bookmark(book, reader) {
  try {
    const {path, id} = JSON.parse(localStorage.getItem('socratiq_resume_v1:' + book));
    if (typeof path !== 'string' || !/^\/(?:[\w.-]+\/)+[\w.-]+$/.test(path) ||
        /\/\.{1,2}\//.test(path) || typeof id !== 'string' || (id && !sectionID.test(id))) return;
    const chapter = chapterAt(book, path);
    // The ledger uses the active book's prefix and root paths for other books.
    if (chapter && (!id || !reader.get(localPath(book, chapter.path) + '#' + id).read)) return {chapter, id};
  } catch { /* Missing or inaccessible bookmark. */ }
}

// A missed question takes precedence over an optional spaced return.
function review(book, reader) {
  for (const mode of ['pending', 'rechecks']) {
    let task;
    for (const {key, recall} of reader[mode]()) {
      const [path, id, extra] = key.split('#');
      const chapter = chapterAt(book, path);
      if (!chapter || extra !== undefined || !sectionID.test(id)) continue;
      const practice = mode === 'rechecks';
      const fragment = practice ? 'sq-practice-' : recall ? 'sq-recall-' : 'quiz-question-';
      task ??= {chapter, practice, count: 0, path: chapter.path + '#' + fragment + id};
      task.count++;
    }
    if (task) return task;
  }
}

function count(n, noun) {
  return n + ' ' + noun + (n === 1 ? '' : 's');
}

export function mountOverview({panel, volume, ledger, ui}) {
  if (!volumes.has(volume)) return () => {};
  const overview = ui('details', 'sq-dash-more sq-series-overview');
  const body = ui('div', '');
  overview.append(ui('summary', '', 'All volumes'), ui('style', '', styles), body);
  panel.append(overview);

  function jump(path, label) {
    const a = ui('a', 'sq-jump', label);
    a.href = localPath(volume, path);
    a.onclick = () => panel.close();
    return a;
  }

  // Only the chapter stamp establishes completion. An attempt or a partial
  // read can open a chapter in this list without granting a stage.
  function activity(numeral, active, completed, expanded) {
    const history = ui('details', 'sq-chapter-activity');
    const summary = ui('summary', '', 'Chapter activity');
    summary.setAttribute('aria-label', 'Chapter activity · Volume ' + numeral);
    const list = ui('ul', '');
    for (const chapter of active) {
      const stamp = completed.get(chapter);
      const stage = stamp ? ['Read', stamp.practiced && 'Practiced', stamp.revisited && 'Revisited']
        .filter(Boolean).join(' · ') : 'In progress';
      const item = ui('li', '');
      const link = jump(chapter.path);
      link.append(ui('span', '', chapter.title), ui('small', '', stage));
      item.append(link);
      list.append(item);
    }
    history.append(summary, list);
    history.open = expanded;
    return history;
  }

  function row(book, {title, numeral, color}, expanded) {
    const reader = book === volume ? ledger : createLedger(book);
    const group = ui('div', 'sq-book');
    group.dataset.volume = book;
    group.setAttribute('role', 'group');
    group.setAttribute('aria-label', 'Volume ' + numeral);
    group.style.setProperty('--book', color);
    const spine = ui('span', 'sq-spine', numeral);
    spine.setAttribute('aria-hidden', 'true');
    const text = ui('div', '');
    const status = ui('small', '');
    const actions = ui('div', 'sq-book-actions');
    text.append(ui('strong', '', title), status, actions);
    group.append(spine, text);
    function link(label, path, context = '') {
      const a = jump(path, label);
      a.setAttribute('aria-label', label + context + ' · Volume ' + numeral);
      actions.append(a);
    }

    if (!reader.persistent && book !== volume) {
      status.textContent = 'Saved progress unavailable';
      link('Open volume', '/' + book + '/');
      return group;
    }
    const chapters = catalog(book);
    const completed = new Map();
    for (const item of reader.chapterAwards()) {
      const chapter = chapterAt(book, item.path);
      if (chapter) completed.set(chapter, item);
    }
    const {read, attempted} = reader.stats();
    const pending = review(book, reader);
    const details = [completed.size + ' of ' + chapters.length + ' chapter badges'];
    if (read) details.push(count(read, 'section') + ' read');
    if (attempted) details.push(count(attempted, 'question') + ' practiced');
    if (pending) details.push(pending.count + (pending.practice ? ' to revisit' : ' to review'));
    if (!reader.persistent) details.push('Session only');
    const meter = ui('progress', 'sq-book-meter');
    meter.setAttribute('aria-label', 'Chapter badges · Volume ' + numeral);
    meter.max = chapters.length;
    meter.value = completed.size;
    status.before(meter);
    status.textContent = details.join(' · ');

    const saved = reader.persistent && bookmark(book, reader);
    const started = new Set(reader.startedChapters().map(path => chapterAt(book, path)));
    const unfinished = chapters.filter(chapter => !completed.has(chapter));
    const next = saved && (saved.id || !completed.has(saved.chapter))
      ? saved.chapter : unfinished.find(chapter => started.has(chapter)) || unfinished[0];
    if (next) {
      const id = saved?.id || '';
      const action = id || started.has(next) ? 'Resume ' : read || attempted || saved ? 'Continue to ' : 'Start with ';
      link(action + next.title, next.path + (id ? '#' + id : ''));
    }
    if (pending) {
      const label = pending.practice ? 'Practice again' : 'Review';
      const context = ' · ' + pending.chapter.title;
      if (pending.chapter === next) link(label, pending.path, context);
      else link(label + context, pending.path);
    }
    if (!next && !pending) link('Browse volume', '/' + book + '/');

    const active = chapters.filter(chapter => completed.has(chapter) || started.has(chapter));
    if (active.length) text.append(activity(numeral, active, completed, expanded));
    return group;
  }

  function update() {
    if (!overview.open) return;
    const focus = document.activeElement;
    for (const [book, meta] of volumes) {
      const old = body.querySelector('[data-volume="' + book + '"]');
      const current = row(book, meta, !!old?.querySelector('details[open]'));
      if (!old) body.append(current);
      else if (!old.isEqualNode(current)) old.replaceWith(current);
    }
    if (focus && !focus.isConnected) {
      const label = focus.getAttribute('aria-label');
      const target = [...body.querySelectorAll('a, summary')].find(el =>
        el.getAttribute('aria-label') === label && (label || el.href === focus.href));
      (target || overview.querySelector('summary')).focus({preventScroll: true});
    }
  }
  overview.ontoggle = update;
  return update;
}
