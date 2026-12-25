// In-page reading progress controller: discovers anchored chapter sections and
// inline self-checks, mounts the top progress bar and section "Mark as read"
// controls, and synchronizes updates across open tabs.
import {resumeKey, isResumeKey, activityChanged, otherActivityChanged} from './storage-keys.mjs';
import {createLedger, needsReview, withProgressLock} from './ledger.mjs';
import {progressChanged} from './backup.js';
import {mountSidebar} from './sidebar.js';
import {mountChecks, syncChecks} from './checkpoints.js';
import {wireNavigation, reviewLink as reviewAnchor} from './navigation.js';
import {collection, chapterAt, newlyEarned} from './collection.mjs';
import {accentFor} from './enamel.js';
import {awardIcon, showDashboard, watchCalendar} from './dashboard.js';
import {showBadge} from './badge.js';
import {progressStyles} from './styles.js';

function ui(tag, cls, label) {
  const el = document.createElement(tag);
  el.className = cls;
  el.dataset.sqUi = '';
  el.dataset.socratiqIgnore = '';
  if (label) el.textContent = label;
  if (tag === 'button') el.type = 'button';
  return el;
}

function link(label, href) {
  const a = ui('a', 'sq-jump', label);
  a.href = href;
  return a;
}

// A save can finish between Tab and Enter. Keep the focused link attached
// while its action is still available, even when adjacent actions change.
function renderLinks(host, ...children) {
  const active = document.activeElement;
  if (active?.parentElement === host && active.matches('a')) {
    const index = children.findIndex(child => child.href === active.href && child.textContent === active.textContent);
    if (index !== -1) {
      for (const node of [...host.childNodes]) if (node !== active) node.remove();
      active.before(...children.slice(0, index));
      active.after(...children.slice(index + 1));
      return;
    }
  }
  host.replaceChildren(...children);
}

// Bookmarks contain only the local chapter path and section anchor, never query parameters.
function sectionURL(volume, path, id) {
  if (typeof path !== 'string' || !path.startsWith('/') || path.startsWith('//') ||
      !path.split('/').includes(volume) || (id !== '' && !/^sec-[\w.-]+$/.test(id))) return null;
  const url = new URL(path, location.origin);
  if (url.origin !== location.origin || url.pathname !== path) return null;
  // Reading records can come from an earlier deployment prefix.
  const root = '/' + volume + '/';
  if (!path.includes(root)) return null;
  url.pathname = location.pathname.split(root)[0] + path.slice(path.indexOf(root));
  url.hash = id;
  return url;
}

// Use the book's own links. A downloadable preview may link back to the
// online book, but a backup file must never supply its own destination host.
function chapterLinks(volume) {
  const chapters = new Map();
  for (const anchor of document.querySelectorAll('#quarto-sidebar a.sidebar-link[href]')) {
    if (!['http:', 'https:'].includes(anchor.protocol)) continue;
    const url = sectionURL(volume, anchor.pathname, '');
    if (!url || !isChapter(volume, url.pathname)) continue;
    const title = anchor.textContent.trim();
    if (title) chapters.set(url.pathname, {title, href: anchor.origin + anchor.pathname});
  }
  return chapters;
}

function isChapter(volume, path) {
  const tail = path.split('/' + volume + '/')[1];
  return Boolean(tail && !/^(index\.html$|studysheets\.html$|frontmatter\/|shared\/|backmatter\/|parts\/)/.test(tail));
}

function bookmark(volume, chapters) {
  const key = resumeKey(volume);
  return {
    save(entry, nextChapter) {
      try {
        const target = entry ? {path: location.pathname, id: entry.section.id, title: entry.title} : nextChapter;
        if (!target) localStorage.removeItem(key);
        else localStorage.setItem(key, JSON.stringify({...target, title: target.title.slice(0, 160)}));
      } catch { return false; }
      return true;
    },
    load() {
      try {
        const {path, id, title} = JSON.parse(localStorage.getItem(key));
        const url = sectionURL(volume, path, id);
        if (!url || typeof title !== 'string') return null;
        if (id === '') {
          if (!isChapter(volume, url.pathname) || location.pathname === url.pathname) return null;
          const chapter = chapters.get(url.pathname);
          return link('Continue → ' + (chapter?.title || title.slice(0, 120)), chapter?.href || url.href);
        }
        return link('Resume ' + title.slice(0, 120), url.href);
      } catch { return null; }
    }
  };
}

function count(n, noun) {
  return n + ' ' + noun + (n === 1 ? '' : 's');
}

// Give sections without an authored quiz a voluntary, ungraded recall exercise.
function mountRecall(entry, ledger, onChange) {
  const card = ui('details', 'sq-recall');
  card.id = 'sq-recall-' + entry.section.id;
  const got = ui('button', 'sq-action', 'I recalled it');
  const missed = ui('button', 'sq-action', 'Review later');
  const status = ui('span', '');
  status.setAttribute('role', 'status');
  card.append(ui('summary', '', 'Practice recall'), ui('p', '',
    'Without looking back, explain the main idea of “' + entry.title + '” and give an example. Then compare with the text.'),
    got, missed, status);
  entry.mark.parentElement.before(card);
  function save(result) {
    withProgressLock(() => {
      ledger.answer(entry.key, 'recall', result, entry.title);
      onChange(null, result);
    });
  }
  got.onclick = () => save('practice');
  missed.onclick = () => save('deferred');
  entry.syncRecall = result => {
    status.textContent = result === 'practice' ? 'Self-assessed as recalled.' : needsReview(result) ? 'Saved for review.' : '';
  };
  entry.items.push('recall');
  entry.recall = card;
}

const reviewLink = entry => reviewAnchor(entry, link);

export function mountProgress(volume, reportPDF) {
  const main = document.querySelector('main#quarto-document-content');
  if (!main || !/^vol\d+$/.test(volume) || main.querySelector('.sq-track')) return;
  const ledger = createLedger(volume);
  const refreshSidebar = mountSidebar(volume, ledger);
  const home = location.pathname.endsWith('/' + volume + '/') || location.pathname.endsWith('/' + volume + '/index.html');
  const untracked = /\/(?:frontmatter|backmatter|parts)\//.test(location.pathname);
  const sections = home || untracked ? [] : [...main.querySelectorAll('section.level2[id^="sec-"]')]
    .filter(section => section.querySelector(':scope > h2') && !section.matches('.unlisted,.unnumbered'));
  if (!home && !sections.length) {
    refreshSidebar();
    window.addEventListener('pageshow', refreshSidebar);
    window.addEventListener('storage', ({key}) => {
      if (activityChanged(key, volume)) refreshSidebar();
    });
    return;
  }

  const chapters = chapterLinks(volume);
  const resume = bookmark(volume, chapters);
  const chapter = chapterAt(volume, location.pathname);
  const awards = collection(volume, ledger);
  const accent = accentFor(volume);
  document.documentElement.style.setProperty('--sq-accent', accent);
  const bar = ui('div', 'sq-track sq-overview');
  bar.setAttribute('role', 'region');
  bar.setAttribute('aria-label', home ? 'Volume progress' : 'Chapter progress');
  const headline = ui('div', 'sq-headline');
  const summaryGroup = ui('div', 'sq-summary');
  const activity = ui('span', 'sq-activity');
  const streak = ui('span', 'sq-streak');
  const summary = ui('span', 'sq-count');
  const meter = ui('span', 'sq-meter');
  meter.setAttribute('role', 'progressbar');
  meter.setAttribute('aria-label', 'Chapter sections read');
  meter.setAttribute('aria-valuemax', sections.length);
  const open = ui('button', 'sq-action sq-primary', 'My progress');
  open.setAttribute('aria-haspopup', 'dialog');
  const actionsGroup = ui('div', 'sq-actions');
  actionsGroup.append(open);
  const note = ui('span', 'sq-note');
  const jumps = ui('div', 'sq-jumps');
  summaryGroup.append(summary, activity, streak);
  headline.append(summaryGroup, actionsGroup);
  bar.append(headline);
  const map = ui('details', 'sq-map');
  const mapTitle = ui('summary', '', 'Section checklist');
  const list = ui('ol', '');
  map.append(mapTitle, list);
  if (!home) bar.append(meter);
  bar.append(jumps);
  // The chapter bar is one thin row, so its hint waits inside the checklist.
  bar.classList.toggle('sq-slim', !home);
  if (!home) bar.append(map);
  (home ? bar : map).append(note);
  document.head.append(ui('style', '', progressStyles));
  // A chapter's subtitle stays directly under its title, so the bar follows it.
  (main.querySelector('.chapter-subtitle') || main.querySelector('section.level1 > h1') || main.querySelector('h1') || main.querySelector('#title-block-header') || main.firstElementChild)?.after(bar);
  const panel = ui('dialog', 'sq-panel');
  panel.setAttribute('aria-label', 'My progress');
  document.body.append(panel);
  let following = document.querySelector('.nav-page-next a.pagination-link[href]');
  // A part divider has no progress controls. Keep Quarto's own footer
  // intact, but let the progress shortcut open the next readable chapter.
  if (following?.pathname.includes('/parts/')) {
    const paths = [...chapters.keys()];
    const currentIndex = paths.indexOf(location.pathname);
    const successor = currentIndex >= 0 && chapters.get(paths[currentIndex + 1]);
    if (successor) following = link(successor.title, successor.href);
  }
  const nextTitle = (following?.querySelector('.nav-page-text') || following)?.textContent.trim();
  const destination = following && sectionURL(volume, following.pathname, '');
  const nextChapter = destination && nextTitle && isChapter(volume, destination.pathname) &&
    (following.origin === location.origin || chapters.has(destination.pathname))
    ? {path: destination.pathname, id: '', title: nextTitle} : null;
  const entries = sections.map(section => {
    const heading = section.querySelector('h2').cloneNode(true);
    heading.querySelectorAll('.anchorjs-link, .header-section-number').forEach(node => node.remove());
    const title = heading.textContent.trim();
    const segment = ui('span', '');
    segment.title = title;
    meter.append(segment);
    const row = ui('li', '');
    const jump = link(title, '#' + section.id);
    const indicator = ui('span', 'sq-state');
    jump.append(indicator);
    row.append(jump);
    list.append(row);
    const key = location.pathname + '#' + section.id;
    const footer = ui('div', 'sq-track sq-end');
    const mark = ui('button', 'sq-action');
    const status = ui('span', 'sq-count');
    status.setAttribute('role', 'status');
    const next = ui('span', 'sq-next');
    const progress = ui('button', 'sq-view', 'View progress');
    progress.setAttribute('aria-haspopup', 'dialog');
    progress.onclick = launch;
    const reward = ui('div', 'sq-track sq-reward');
    reward.setAttribute('aria-live', 'polite');
    footer.append(mark, status, progress, next, reward);
    section.append(footer);
    const toc = [...document.querySelectorAll('#TOC a')].find(a => a.hash === '#' + section.id);
    const icon = ui('span', 'sq-tick');
    toc?.append(icon);
    return {section, title, key, mark, status, next, icon, indicator, segment, progress, reward, items: []};
  });

  function updateResume() {
    const saved = resume.load();
    const old = jumps.querySelector('[data-resume]');
    if (!saved || (!home && entries.every(entry => entry.read))) {
      old?.remove();
    } else if (old?.href !== saved.href) {
      saved.dataset.resume = '';
      old?.remove();
      jumps.prepend(saved);
    }
  }

  let lastMarked;
  function refresh() {
    const stats = ledger.stats();
    refreshSidebar();
    let read = 0, attempted = 0, total = 0, recalls = 0, recalled = 0;
    const reviews = [];
    let untried;
    for (const entry of entries) {
      const {answers, read: done} = ledger.get(entry.key);
      entry.syncRecall?.(answers.recall);
      entry.reviewRecall = needsReview(answers.recall);
      if (done) read++;
      entry.read = done;
      entry.mark.textContent = done ? 'Mark as unread' : 'Mark as read';
      entry.icon.textContent = done ? ' ✓' : '';
      entry.icon.title = done ? 'Read' : '';
      const attemptedItem = k => answers[k] === 'deferred' ? ledger.attempted(entry.key, k)
        : answers[k] && answers[k] !== 'reviewed';
      const tried = entry.items.filter(attemptedItem).length;
      const missed = entry.items.filter(k => needsReview(answers[k])).length;
      entry.indicator.textContent = [done ? '✓ Read' : 'Unread', missed ? 'Review' : tried ? tried + '/' + entry.items.length + ' practiced' : ''].filter(Boolean).join(' · ');
      entry.segment.dataset.read = String(done);
      entry.indicator.dataset.read = String(done);
      entry.indicator.dataset.newCheck = String(entry.items.some(k => k !== 'recall' && (!answers[k] || answers[k] === 'reviewed')));
      entry.progress.hidden = !done && !tried;
      entry.mark.classList.toggle('sq-undo', done);

      if (missed) reviews.push(entry);
      if (tried < entry.items.length) untried ??= entry;
      if (entry.recall) {
        recalls++;
        const triedRecall = Boolean(attemptedItem('recall'));
        entry.recall.dataset.attempted = String(triedRecall);
        if (triedRecall) recalled++;
      }
      attempted += tried;
      total += entry.items.length;
      entry.status.textContent = [done ? '✓ Read' : '', entry.items.length ? tried + '/' + entry.items.length + ' practiced' : '',
        missed ? missed + ' to review' : '', !ledger.persistent ? 'Session only' : ''].filter(Boolean).join(' · ');
    }
    meter.setAttribute('aria-valuenow', read);
    const complete = !home && read === sections.length;
    const continuation = complete && nextChapter
      ? link('Continue → ' + nextTitle, following.origin + following.pathname) : null;
    const firstPractice = complete && untried && !reviews.length
      ? link('Practice ' + untried.title, '#sq-start-' + untried.section.id) : null;
    const label = complete ? 'Reading complete' : read + ' of ' + sections.length + ' sections read';
    summary.textContent = home ? count(stats.read, 'section') + ' read' : label;
    activity.textContent = stats.xp ? stats.xp + ' XP' : '';
    streak.textContent = stats.streak ? stats.streak + '-day streak' : '';
    // A long first section can hide the completion control several screens below.
    const hint = !home && !stats.xp ? 'Choose “Mark as read” at the end of a section. ' : '';
    note.textContent = ledger.persistent ? hint + 'Saved in this browser' : 'Storage unavailable. Progress lasts only on this page.';
    note.classList.toggle('sq-warning', !ledger.persistent);
    // A reader must see that progress will be lost without opening the checklist.
    if (!home) (ledger.persistent ? map : bar).append(note);
    updateResume();
    const otherReviews = [];
    for (const pending of ledger.pending()) {
      const [path, id] = pending.key.split('#');
      if (path === location.pathname || !pending.title) continue;
      const url = sectionURL(volume, path, id);
      if (!url) continue;
      url.hash = (pending.recall ? 'sq-recall-' : 'quiz-question-') + id;
      otherReviews.push(link('Review ' + pending.title, url.href));
    }
    // A voluntary spaced retry is secondary to an unresolved miss.
    for (const entry of entries) entry.recheckKey = null;
    let recheck;
    for (const {key, title, itemKey} of ledger.rechecks()) {
      const [path, id] = key.split('#');
      const url = sectionURL(volume, path, id);
      if (!url || !title) continue;
      if (url.pathname === location.pathname) {
        const entry = entries.find(e => e.key === key);
        if (!entry || !entry.items.includes(itemKey)) continue;
        entry.recheckKey ??= itemKey;
      }
      url.hash = 'sq-practice-' + id;
      recheck ??= link('Practice again · ' + title, url.href);
    }
    const practice = reviews.length || otherReviews.length ? null : recheck || firstPractice;
    const review = reviews.length ? reviewLink(reviews[0]) : otherReviews[0];
    const actions = [jumps.querySelector('[data-resume]'), continuation, practice, review];
    renderLinks(jumps, ...actions.filter(Boolean).map(action => action.cloneNode(true)));
    for (const [i, entry] of entries.entries()) {
      const next = entry.read && (entries.slice(i + 1).find(e => !e.read) || entries.find(e => !e.read));
      if (next) {
        renderLinks(entry.next, link('Continue → ' + next.title, '#' + next.section.id));
      } else if (entry.read && (i === entries.length - 1 || entry === lastMarked)) {
        const links = continuation ? [' ', continuation.cloneNode(true)] : [];
        renderLinks(entry.next, 'Reading complete', ...links);
      } else {
        entry.next.replaceChildren();
      }
    }
    return {stats, label, attempted, total, recalls, recalled, reviews, otherReviews, continuation, practice};
  }

  let previous = awards();
  let lastXP = ledger.stats().xp;
  function celebrate(entry, question, result) {
    if (chapter) ledger.recordChapter(entries);
    const {stats} = refresh();
    if (stats.xp > lastXP) entry.status.append(' · +' + (stats.xp - lastXP) + ' XP');
    lastXP = stats.xp;
    const current = awards(stats);
    const unlocked = newlyEarned(previous, current);
    previous = current;
    if (unlocked.length) announce(entry, question, unlocked);
    if (result !== 'reviewed') progressChanged(entry.reward, volume, ledger, unlocked);
  }
  function announce(entry, question, unlocked) {
    for (const other of entries) other.reward.replaceChildren();
    // Place the announcement beside the triggering question, even on a phone
    // where the next prompt can be several screens away from the footer.
    if (question) question.querySelector('.sq-check').after(entry.reward);
    else entry.mark.parentElement.append(entry.reward);
    const award = ui('div', 'sq-unlocked');
    for (const badge of unlocked) {
      const row = ui('div', 'sq-new-award');
      const title = ui('div', '');
      const marks = ['Read', badge.practiced && 'Practiced', badge.revisited && 'Revisited'];
      const label = badge.kind === 'chapter' ? marks.filter(Boolean).join(' · ') : 'Badge earned';
      title.append(ui('span', '', label), ui('strong', '', badge.name));
      const share = ui('button', 'sq-action', 'Share badge');
      share.setAttribute('aria-label', 'Share badge · ' + badge.name);
      share.onclick = () => {
        share.focus({preventScroll: true});
        showBadge(badge, volume);
      };
      row.append(awardIcon(badge, volume, 42), title, share);
      award.append(row);
    }
    entry.reward.append(award);
  }
  for (const entry of entries) {
    const onChange = (question, result) => {
      // Reviewing a finished section must not replace the next unread bookmark.
      if (!entry.read) resume.save(entry);
      celebrate(entry, question, result);
    };
    entry.items = mountChecks(entry.section, entry.key, ledger, onChange);
    // Legacy chapters have a question list and a separate answer link, but
    // no machine-readable key. Offer recall without inferring a correct answer.
    // Keep an existing recall task reachable after structured quizzes arrive.
    if (!entry.items.length || ledger.get(entry.key).answers.recall) mountRecall(entry, ledger, onChange);
    entry.mark.onclick = () => {
      // Two clicks queued behind the same lock have the same intent.
      const done = !entry.read;
      return withProgressLock(() => {
        if (ledger.get(entry.key).read === done) return;
        ledger.mark(entry.key, done, chapter ? entries : undefined);
        lastMarked = done ? entry : null;
        const next = entries.slice(entries.indexOf(entry) + 1).find(e => !ledger.get(e.key).read)
          || entries.find(e => !ledger.get(e.key).read);
        resume.save(done ? next : entry, nextChapter);
        celebrate(entry);
      });
    };
  }
  const matchPage = () => {
    ledger.reconcileSections(entries.map(entry => entry.key));
    for (const entry of entries) {
      const structured = entry.items.filter(k => k !== 'recall');
      const hasQuizCallout = Boolean(entry.section.querySelector('.callout-quiz-question'));
      ledger.reconcileQuestions(entry.key, structured, { allowEmpty: !hasQuizCallout });
    }
  };
  withProgressLock(() => {
    matchPage();
    // Backfill previously completed chapters without replaying old celebrations.
    if (chapter) ledger.recordChapter(entries);
    previous = awards();
    refresh();
  });
  wireNavigation(entries, panel);
  refresh();
  // Scrolling updates only the bookmark. Reading credit requires a deliberate mark.
  let timer;
  if (entries.length) window.addEventListener('scroll', () => {
    clearTimeout(timer);
    timer = setTimeout(() => {
      const y = innerHeight * .35;
      const current = entries.find(({section}) => {
        const rect = section.getBoundingClientRect();
        return rect.top <= y && rect.bottom > y;
      });
      if (current && !current.read) {
        withProgressLock(() => {
          if (!ledger.get(current.key).read) resume.save(current);
          updateResume();
        });
      }
    }, 350);
  }, {passive: true});
  let dashboard;
  function refreshProgress() {
    const data = refresh();
    lastXP = data.stats.xp;
    previous = awards(data.stats);
    if (panel.open) dashboard.update(data, previous);
  }
  function reconcile() {
    for (const entry of entries) {
      entry.reward.replaceChildren();
      syncChecks(entry.section, ledger.get(entry.key).answers);
    }
    refreshProgress();
  }
  window.addEventListener('pageshow', event => {
    // Another edition of this chapter may have been open since.
    if (event.persisted) withProgressLock(() => { matchPage(); reconcile(); });
    else reconcile();
  });
  window.addEventListener('storage', event => {
    if (isResumeKey(event.key)) {
      const local = event.key === resumeKey(volume);
      if (local) updateResume();
      if (panel.open) dashboard.updateBookmark(local);
      return;
    }
    if (activityChanged(event.key, volume)) reconcile();
    else if (otherActivityChanged(event.key)) refreshProgress(); // Shared milestones can change in another volume.
  });
  function launch(event) {
    dashboard = showDashboard({panel, entries, reportPDF, awards, open: event.currentTarget, volume, home, chapters, ledger, resume, refresh, reviewLink, ui});
  }
  open.onclick = launch;
  watchCalendar(refreshProgress);
}
