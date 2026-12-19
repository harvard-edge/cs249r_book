import {createLedger} from './ledger.mjs';
import {mountChecks, syncChecks} from './checkpoints.js';
import {mountLeague, clearLeague} from './league.js';
import {showBadge} from './badge.js';
import {progressStyles} from './progressStyles.js';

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

// Bookmarks contain only the local chapter path and section anchor, never query parameters.
function sectionURL(volume, path, id) {
  if (typeof path !== 'string' || !path.startsWith('/') || path.startsWith('//') ||
      !path.split('/').includes(volume) || !/^sec-[\w.-]+$/.test(id)) return null;
  const url = new URL(path, location.origin);
  if (url.origin !== location.origin || url.pathname !== path) return null;
  url.hash = id;
  return url;
}

function bookmark(volume) {
  const key = 'socratiq_resume_v1:' + volume;
  return {
    save(entry) {
      try {
        if (!entry) localStorage.removeItem(key);
        else localStorage.setItem(key, JSON.stringify({path: location.pathname, id: entry.section.id, title: entry.title}));
      } catch { /* Storage is optional. */ }
    },
    load() {
      try {
        const {path, id, title} = JSON.parse(localStorage.getItem(key));
        const url = sectionURL(volume, path, id);
        if (!url || typeof title !== 'string') return null;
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
    ledger.answer(entry.key, 'recall', result, entry.title);
    onChange();
  }
  got.onclick = () => save('practice');
  missed.onclick = () => save('missed');
  entry.syncRecall = result => {
    status.textContent = result === 'practice' ? 'Self-assessed as recalled.' : result === 'missed' ? 'Saved for review.' : '';
  };
  entry.items = ['recall'];
  entry.recall = card;
}

function reviewLink(entry) {
  const target = entry.recall || entry.section.querySelector('[id^="quiz-question-"]') || entry.section;
  const jump = link('Review ' + entry.title, '#' + target.id);
  jump.addEventListener('click', () => {
    jump.closest('dialog')?.close();
    const details = entry.recall || target.querySelector('details.callout-quiz-question');
    if (details) {
      details.open = true;
      requestAnimationFrame(() => details.querySelector('summary')?.focus({preventScroll: true}));
    }
  });
  return jump;
}

export function mountProgress(volume) {
  const main = document.querySelector('main#quarto-document-content');
  if (!main || !/^vol\d+$/.test(volume) || main.querySelector('.sq-track')) return;
  const home = location.pathname.endsWith('/' + volume + '/') || location.pathname.endsWith('/' + volume + '/index.html');
  const sections = home ? [] : [...main.querySelectorAll('section.level2[id^="sec-"]')]
    .filter(section => section.querySelector(':scope > h2') && !section.matches('.unlisted,.unnumbered'));
  if (!home && !sections.length) return;

  const ledger = createLedger(volume);
  const resume = bookmark(volume);
  const bar = ui('div', 'sq-track');
  const summary = ui('span', 'sq-count');
  const meter = ui('progress', 'sq-meter');
  meter.setAttribute('aria-label', 'Chapter sections read');
  meter.max = sections.length || 1;
  const open = ui('button', 'sq-action', 'My progress');
  const note = ui('span', 'sq-note');
  const jumps = ui('div', 'sq-jumps');
  bar.append(summary);
  if (!home) bar.append(meter);
  bar.append(open, jumps, note);
  document.head.append(ui('style', '', progressStyles));
  (main.querySelector('h1') || main.querySelector('#title-block-header') || main.firstElementChild)?.after(bar);
  const panel = ui('dialog', 'sq-panel');
  panel.setAttribute('aria-label', 'My progress');
  document.body.append(panel);
  const entries = sections.map(section => {
    const title = section.querySelector('h2').textContent.trim();
    const key = location.pathname + '#' + section.id;
    const footer = ui('div', 'sq-track sq-end');
    const mark = ui('button', 'sq-action');
    const status = ui('span', 'sq-count');
    status.setAttribute('role', 'status');
    const next = ui('span', 'sq-next');
    footer.append(mark, status, next);
    section.append(footer);
    const toc = [...document.querySelectorAll('#TOC a')].find(a => a.hash === '#' + section.id);
    const icon = ui('span', 'sq-tick');
    toc?.append(icon);
    return {section, title, key, mark, status, next, icon, items: []};
  });

  function updateResume() {
    const saved = resume.load();
    const old = jumps.querySelector('[data-resume]');
    if (!saved || (!home && saved.pathname === location.pathname && entries.every(entry => entry.read))) {
      old?.remove();
    } else if (old?.href !== saved.href) {
      saved.dataset.resume = '';
      old?.remove();
      jumps.prepend(saved);
    }
  }

  function refresh() {
    const stats = ledger.stats();
    let read = 0, attempted = 0, total = 0;
    const reviews = [];
    for (const entry of entries) {
      const {answers, read: done} = ledger.get(entry.key);
      entry.syncRecall?.(answers.recall);
      if (done) read++;
      entry.read = done;
      entry.mark.textContent = done ? 'Mark as unread' : 'Mark as read';
      entry.icon.textContent = done ? ' ✓' : '';
      entry.icon.title = done ? 'Read' : '';
      const tried = entry.items.filter(k => answers[k] && answers[k] !== 'reviewed').length;
      const missed = entry.items.filter(k => answers[k] === 'missed').length;
      if (missed) reviews.push(entry);
      attempted += tried;
      total += entry.items.length;
      entry.status.textContent = [done ? '✓ Read' : '', entry.items.length ? tried + '/' + entry.items.length + ' practiced' : '',
        missed ? missed + ' to review' : '', !ledger.persistent ? 'Session only' : ''].filter(Boolean).join(' · ');
    }
    meter.value = read;
    const complete = read === sections.length;
    const label = complete ? 'Chapter complete' : read + ' of ' + sections.length + ' sections read';
    summary.textContent = (home ? count(stats.read, 'section') + ' read' : label) + (stats.streak ? ' · ' + stats.streak + '-day streak' : '');
    note.textContent = ledger.persistent ? 'Saved in this browser' : 'Storage unavailable. Progress lasts only on this page.';
    jumps.replaceChildren();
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
    if (reviews.length) jumps.append(reviewLink(reviews[0]));
    else if (otherReviews.length) jumps.append(otherReviews[0].cloneNode(true));
    for (const [i, entry] of entries.entries()) {
      entry.next.replaceChildren();
      if (ledger.get(entry.key).read) {
        const next = entries.slice(i + 1).find(e => !ledger.get(e.key).read) || entries.find(e => !ledger.get(e.key).read);
        if (next) entry.next.append(link('Continue →', '#' + next.section.id));
        else if (i === entries.length - 1) entry.next.textContent = 'Chapter complete';
      }
    }
    return {stats, label, attempted, total, reviews, otherReviews};
  }

  let previous = ledger.stats();
  function celebrate(entry) {
    const {stats} = refresh();
    if (stats.xp > previous.xp) entry.status.append(' · +' + (stats.xp - previous.xp) + ' XP');
    const earned = stats.badges.find((b, i) => b.earned && !previous.badges[i]?.earned);
    previous = stats;
    if (earned) {
      const share = ui('button', 'sq-action', 'Share badge · ' + earned.name);
      share.onclick = () => showBadge(earned, volume);
      entry.status.append(' ', share);
    }
  }
  for (const entry of entries) {
    const onChange = () => {
      resume.save(entry);
      celebrate(entry);
    };
    entry.items = mountChecks(entry.section, entry.key, ledger, onChange);
    if (!entry.items.length && !entry.section.querySelector('.callout-quiz-question')) mountRecall(entry, ledger, onChange);
    entry.mark.onclick = () => {
      const done = !entry.read;
      ledger.mark(entry.key, done);
      const next = entries.slice(entries.indexOf(entry) + 1).find(e => !ledger.get(e.key).read)
        || entries.find(e => !ledger.get(e.key).read);
      resume.save(done ? next : entry);
      celebrate(entry);
    };
  }
  const arrival = entries.find(e => location.hash === '#quiz-question-' + e.section.id || location.hash === '#sq-recall-' + e.section.id);
  if (arrival) {
    const target = document.getElementById(location.hash.slice(1));
    const details = arrival.recall || target?.querySelector('details.callout-quiz-question');
    if (details) details.open = true;
  }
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
        resume.save(current);
        updateResume();
      }
    }, 350);
  }, {passive: true});
  function reconcile() {
    for (const entry of entries) syncChecks(entry.section, ledger.get(entry.key).answers);
    previous = refresh().stats;
  }
  window.addEventListener('pageshow', reconcile);
  window.addEventListener('storage', event => {
    if (event.key === 'socratiq_resume_v1:' + volume) updateResume();
    if (!event.key || event.key === 'socratiq_ledger_v1:' + volume) {
      if (panel.open) panel.close();
      reconcile();
    }
  });
  open.onclick = () => {
    const {stats, label, attempted, total, reviews, otherReviews} = refresh();
    const close = ui('button', 'sq-action', 'Close');
    close.onclick = () => panel.close();
    const head = ui('div', 'sq-heading');
    head.append(ui('strong', '', 'My progress · Volume ' + volume.slice(3)), close);
    panel.replaceChildren(head);
    if (!home) panel.append(ui('p', '', label + (total ? ' · ' + attempted + ' of ' + total + ' questions practiced' : '')));
    for (const entry of reviews) {
      const review = reviewLink(entry);
      panel.append(review);
    }
    panel.append(...otherReviews);
    panel.append(ui('div', 'sq-score', stats.xp + ' XP · ' + (stats.streak ? stats.streak + '-day streak' : 'Start a streak')),
      ui('p', '', 'Volume total · ' + count(stats.read, 'section') + ' read · ' + count(stats.attempted, 'question') + ' practiced · Best streak ' + count(stats.best, 'day')),
      ui('p', '', 'Earn 10 XP for each new section marked read and 5 XP for each first attempt, including self-assessments. Earn 5 more once per question by resolving a mistake on a later day. Earning XP keeps your streak going.'),
      ui('strong', '', 'Badges'));
    for (const badge of stats.badges) {
      const row = ui('div', 'sq-award');
      const text = ui('div', '');
      text.append(ui('strong', '', (badge.earned ? '✓ ' : '') + badge.name), ui('div', '', badge.description));
      row.append(text);
      if (badge.earned) {
        const share = ui('button', 'sq-action', 'Share');
        share.setAttribute('aria-label', 'Share ' + badge.name);
        share.onclick = () => showBadge(badge, volume);
        row.append(share);
      } else row.append(ui('small', '', 'Locked'));
      panel.append(row);
    }
    const league = ui('details', 'sq-board');
    const host = ui('div', '');
    league.append(ui('summary', '', 'Weekly leaderboard'), host);
    league.ontoggle = () => { if (league.open) mountLeague(host, volume, ledger.stats()); };
    const clear = ui('button', 'sq-action', 'Reset volume progress');
    clear.onclick = () => {
      if (!confirm('Erase reading progress, badges, streak and friends board for this volume in this browser? Study tools history will stay.')) return;
      const cleared = ledger.reset();
      resume.save(null);
      const leagueCleared = clearLeague(volume);
      if (!cleared || !leagueCleared) alert('Browser storage unavailable. Some saved progress may remain.');
      location.reload();
    };
    panel.append(league, ui('p', '', note.textContent + '. Study tools quizzes keep their own history.'), clear);
    // WebKit does not focus a button on pointer activation. Give the dialog a return target.
    open.focus({preventScroll: true});
    panel.showModal();
    panel.scrollTop = 0;
  };
}
