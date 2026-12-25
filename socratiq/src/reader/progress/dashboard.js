// "My progress" dialog: renders XP, daily streaks, chapter checklists, earned
// badges, reading plans, reading reports, backups, and the optional weekly leaderboard.
import {chapterAt} from './collection.mjs';
import {mountReports} from './reports/dialog.js';
import {withProgressLock} from './ledger.mjs';
import {volumes} from './catalog.mjs';
import {localPath, mountOverview} from './overview.js';
import {mountBackup} from './backup.js';
import {drawAward} from './enamel.js';
import {showGuide} from '../guides.js';
import {version} from '../version.js';
import {showBadge} from './badge.js';
import {mountLeague, clearLeague} from './league.js';

const styles = `
dialog.sq-panel {
  --ink:#19283f;--muted:#526074;--line:#dfe5ed;--accent:var(--sq-accent,#8e1537);
  color-scheme:light;color:var(--ink);background:white;font:normal 15px/1.45 system-ui,sans-serif;
  overflow-wrap:anywhere;box-sizing:border-box;width:min(540px,95vw);padding:0 clamp(14px,4vw,24px) 20px;
  max-height:92dvh;overflow:auto;overscroll-behavior:contain;scroll-padding-block:84px 18px;
  margin:auto;border:0;border-radius:18px;box-shadow:0 20px 90px #07162d55;
}
.sq-panel::backdrop {background:#0e192e85}
.sq-panel :focus-visible {outline:2px solid currentColor;outline-offset:2px}
.sq-panel .sq-dash-more>p {font:inherit;margin:0;color:inherit}
.sq-panel .sq-dash-row {display:flex;align-items:center;justify-content:space-between;gap:12px}
.sq-panel .sq-dash-head {position:sticky;top:0;background:white;z-index:2;padding:16px 0}
.sq-panel .sq-dash-head strong {display:block;font-size:22px;line-height:1.2;letter-spacing:-.5px}
.sq-panel .sq-kicker {color:var(--accent);font-size:11px;font-weight:750;letter-spacing:1.4px;text-transform:uppercase}
.sq-panel .sq-dash-btn {color:var(--accent);background:white;font:600 14px system-ui;border-radius:9px;border:1px solid #b5bfcb;padding:8px 12px;min-height:40px;cursor:pointer}
.sq-panel .sq-dash-btn:enabled:hover {background:#f4f6fa}
.sq-panel .sq-dash-btn:disabled {background:#eef1f5;color:#526074;border-color:#d5dce4;cursor:not-allowed}
.sq-panel .sq-hero {color:white;padding:16px 18px;border-radius:12px;
  background:repeating-radial-gradient(circle at 110% -10%,transparent 0 11px,#ffffff0d 11px 12px),linear-gradient(105deg,#14243b 18%,var(--accent))}
.sq-panel .sq-hero strong {display:block;font-size:clamp(19px,5vw,25px);line-height:1.3;letter-spacing:-.5px}
.sq-panel .sq-hero small {display:block;font-size:13px;margin-top:5px}
.sq-panel .sq-hero .sq-personal {display:block;font-size:13px;color:#ffe8ab;font-weight:600}
.sq-panel .sq-dash-more {font-size:14px;margin-top:10px}
.sq-panel .sq-dash-more>summary {cursor:pointer;color:var(--ink)!important;font-weight:650;padding:8px 0}
.sq-panel .sq-dash-more>p {color:var(--muted);margin-bottom:12px}
.sq-panel .sq-dash-board {border:1px solid var(--line);border-radius:12px;padding:0 14px;margin:12px 0 10px}
.sq-panel .sq-dash-board>summary {padding:12px 0;font-size:15px}
.sq-panel .sq-dash-board>summary span {float:right;color:var(--accent);font-size:13px;line-height:22px}
.sq-panel .sq-dash-next {padding:0 0 14px;font-size:14px;color:var(--muted)}
.sq-panel .sq-dash-next a[hidden] {display:none}
.sq-panel .sq-dash-next a {display:block;font-size:15px;line-height:1.4;margin:4px 0 0;text-decoration:underline;text-underline-offset:3px;color:var(--accent)!important;font-weight:650}
.sq-panel .sq-award {display:grid;grid-template-columns:44px minmax(0,1fr) auto;gap:12px;align-items:center;padding:9px 0;border-bottom:1px solid var(--line)}
.sq-panel .sq-award small,.sq-panel .sq-dash-note {display:block;font-size:13px;color:var(--muted)}
.sq-panel .sq-collection {margin:0;border-bottom:1px solid var(--line)}
.sq-panel .sq-collection>summary {padding:12px 0;outline-offset:-1px}
.sq-panel .sq-collection>summary small {color:var(--muted);font-size:13px;font-weight:500}
.sq-panel .sq-collection .sq-award:last-child {border:0}
.sq-panel .sq-habits {margin-top:16px}
.sq-panel .sq-award .sq-stage {color:var(--accent);font-weight:650}
.sq-panel .sq-dash-note {margin:16px 0 8px}
.sq-panel .sq-dash-note.sq-dash-row {display:flex;flex-wrap:wrap;gap:4px 12px;margin:10px 0 0}
.sq-panel .sq-dash-note>span {flex:1 1 220px}
.sq-panel .sq-reset {border:0;padding:6px 0;color:var(--muted);text-decoration:underline;font-size:13px}
.sq-panel .sq-dash-tools {display:flex;gap:6px;flex-wrap:wrap}
.sq-panel .sq-dash-tools button:first-child {border-color:transparent}
.sq-panel .sq-backup-host {margin:0 0 18px}
.sq-panel .sq-award-count {white-space:nowrap;font-variant-numeric:tabular-nums}
.sq-panel .sq-award-step {display:inline-block;padding:4px 0;color:var(--accent)!important;text-decoration:underline;text-underline-offset:3px;font-weight:600;font-size:13px}
.sq-panel .sq-award progress {display:block;width:100%;height:7px;accent-color:var(--accent);margin-top:6px}
.sq-panel .sq-badge-more {margin:2px 0 0}
.sq-panel .sq-badge-more>summary {color:var(--accent)!important;min-height:36px}
.sq-panel .sq-dash-version {color:var(--muted);font-size:12px;margin-top:6px}
@media (max-width:400px) {
  .sq-panel .sq-dash-board>summary span {float:none;display:block;padding-left:16px}
  .sq-panel .sq-award {gap:8px}
  .sq-panel .sq-dash-head {gap:4px}
  .sq-panel .sq-dash-head strong {font-size:18px}
  .sq-panel .sq-dash-head .sq-kicker {letter-spacing:.5px;font-size:10px}
  .sq-panel .sq-dash-tools {gap:2px;flex-wrap:nowrap}
  .sq-panel .sq-dash-btn {padding-inline:8px}
  .sq-panel .sq-hero {padding:14px}
}
`;

function count(n, noun) {
  return n + ' ' + noun + (n === 1 ? '' : 's');
}

// Foreground tabs roll over at local midnight, including on DST changes.
// Suspended tabs may miss that timer, so also reconcile when they return.
export function watchCalendar(refresh) {
  let day = new Date().toDateString();
  let timer;
  function check() {
    clearTimeout(timer);
    const now = new Date();
    const midnight = new Date(now.getFullYear(), now.getMonth(), now.getDate() + 1);
    timer = setTimeout(check, midnight - now);
    if (day === now.toDateString()) return;
    day = now.toDateString();
    refresh();
  }
  window.addEventListener('focus', check);
  window.addEventListener('pageshow', check);
  document.addEventListener('visibilitychange', check);
  check();
}

function streakLabel(stats) {
  return stats.xp + ' XP · ' + (stats.streak ? stats.streak + '-day streak' : 'Start a streak');
}

export function showDashboard({panel, entries, reportPDF, open, volume, home, chapters, ledger, resume, refresh, reviewLink, ui, awards}) {
  const data = refresh();
  const close = ui('button', 'sq-dash-btn', 'Close');
  close.onclick = () => panel.close();
  const head = ui('div', 'sq-dash-head sq-dash-row');
  const title = ui('div', '');
  title.append(ui('div', 'sq-kicker', 'SocratiQ · Volume ' + volume.slice(3)), ui('strong', '', 'My progress'));
  const help = ui('button', 'sq-dash-btn', 'Guides');
  help.setAttribute('aria-haspopup', 'dialog');
  help.onclick = event => {
    event.currentTarget.focus({preventScroll: true});
    showGuide('progress', event.currentTarget);
  };
  const tools = ui('div', 'sq-dash-tools');
  tools.append(help, close);
  head.append(title, tools);
  panel.replaceChildren(ui('style', '', styles), head);

  const hero = ui('div', 'sq-hero');
  const next = ui('div', 'sq-dash-next');
  function renderProgress(data) {
    redraw(next, host => renderReading(host, hero, data, {panel, home, volume, chapters, resume, reviewLink, ui}));
  }
  renderProgress(data);
  const updateChecklist = mountOverview({panel, volume, ledger, ui});
  function updateOverview() {
    updateChecklist();
    // The course card and the section resume control can point to the same
    // bookmark. Keep the single, higher action in that case.
    const targets = new Set([...panel.querySelectorAll('.sq-book-actions a')].map(a => a.href));
    for (const a of next.querySelectorAll('a[data-reading]')) a.hidden = targets.has(a.href);
  }
  if (volumes.has(volume)) {
    mountReports({panel, volume, ledger, entries, reportPDF, ui, updateOverview});
  }
  panel.append(next, hero);
  updateOverview();
  const league = ui('details', 'sq-dash-more sq-dash-board');
  const host = ui('div', '');
  const heading = ui('summary', '');
  const weekly = ui('span', '', data.stats.weeklyXP + ' XP this week');
  heading.append(ui('strong', '', 'Weekly leaderboard'), weekly);
  league.append(heading, host);
  let updateLeague;
  league.ontoggle = () => {
    if (league.open && !updateLeague) updateLeague = mountLeague(host, volume, ledger.stats());
  };
  panel.append(league);

  const backup = ui('div', 'sq-backup-host');
  panel.append(backup);
  const stopAutomaticBackup = mountBackup(backup, volume, ledger.persistent);
  const shelf = awards(data.stats);
  const updateChapters = appendCollection(panel, 'chapters', 'Chapter badges', shelf.chapters, volume, ui);
  const updateMilestones = appendCollection(panel, 'milestones', 'Collection milestones', shelf.milestones, volume, ui);
  const habits = ui('div', '');
  panel.append(habits);
  appendHabits(habits, shelf.habits, volume, ui);

  const rules = ui('details', 'sq-dash-more');
  rules.append(ui('summary', '', 'How XP and streaks work'), ui('p', '',
    'Earn 10 XP for each new section marked read and 5 XP for each first attempt, including self-assessments. Earn 5 more once per question for recalling or answering it correctly on a later day. Earn XP each day to keep your streak going.'));
  const clear = ui('button', 'sq-dash-btn sq-reset', 'Reset volume progress');
  clear.onclick = async () => {
    if (!confirm('Erase reading progress, bookmarks, badges, streak and friends board for this volume in this browser? Study tools history will stay.')) return;
    stopAutomaticBackup?.();
    const cleared = await withProgressLock(() => {
      const reset = ledger.reset();
      const bookmarkCleared = resume.save(null);
      return reset && bookmarkCleared;
    });
    const leagueCleared = await clearLeague(volume);
    if (!cleared || !leagueCleared) alert('Browser storage unavailable. Some saved progress may remain.');
    location.reload();
  };
  const note = ledger.persistent ? 'Saved in this browser.' : 'Storage unavailable. Progress lasts only on this page.';
  const footer = ui('div', 'sq-dash-note sq-dash-row');
  footer.append(ui('span', '', note + ' Study quizzes have a separate history.'), clear);
  panel.append(rules, footer, ui('div', 'sq-dash-version', 'SocratiQ ' + version));
  // Give WebKit a focus target for keyboard users returning from the dialog.
  open.focus({preventScroll: true});
  panel.showModal();
  panel.scrollTop = 0;

  // A storage event must not replace a pending restore's original snapshot,
  // close a guide, or discard a draft on the friends board.
  function update(current, badges) {
    renderProgress(current);
    weekly.textContent = current.stats.weeklyXP + ' XP this week';
    updateLeague?.(current.stats);
    updateOverview();
    updateChapters?.(badges.chapters);
    updateMilestones?.(badges.milestones);
    redraw(habits, host => appendHabits(host, badges.habits, volume, ui));
  }
  function updateBookmark(local) {
    if (!local) return;
    renderProgress(refresh());
    updateOverview();
  }
  return {update, updateBookmark};
}

function redraw(host, draw) {
  const content = host.cloneNode(false);
  draw(content);
  const expanded = new Set([...host.querySelectorAll('details[open]')].map(el => el.className));
  for (const details of content.querySelectorAll('details')) details.open = expanded.has(details.className);
  // Keep existing targets for a guide or share dialog over an unchanged shelf.
  if (host.isEqualNode(content)) return;
  const focused = document.activeElement;
  const restore = host.contains(focused);
  host.replaceChildren(...content.childNodes);
  if (restore) {
    const label = focused.getAttribute('aria-label');
    const target = [...host.querySelectorAll('a,button,summary')].find(el =>
      label ? el.getAttribute('aria-label') === label : el.tagName === focused.tagName && el.href === focused.href);
    (target || host.closest('dialog').querySelector('button')).focus({preventScroll: true});
  }
}

function renderReading(next, hero, data, {panel, home, volume, chapters, resume, reviewLink, ui}) {
  const {stats, label, attempted, total, recalls, recalled, reviews, otherReviews, continuation, practice} = data;
  const streak = ui('strong', '', streakLabel(stats));
  hero.replaceChildren(streak,
    ui('small', '', count(stats.read, 'section') + ' read · ' + count(stats.attempted, 'question') + ' practiced'));
  if (stats.best) hero.append(ui('span', 'sq-personal', 'Personal best · ' + count(stats.best, 'day')));

  if (!home) {
    const summary = [label];
    if (total > recalls) summary.push((attempted - recalled) + ' of ' + (total - recalls) + ' self-checks tried');
    if (recalls) summary.push(recalled + ' of ' + recalls + ' recall prompts tried');
    next.append(ui('div', '', summary.join(' · ')));
  }
  const saved = resume.load();
  const links = [...reviews.map(entry => reviewLink(entry)), ...otherReviews];
  const reading = continuation || saved;
  if (reading) reading.dataset.reading = '';
  for (const action of [reading, practice]) {
    if (!action) continue;
    action.addEventListener('click', () => panel.close());
    next.append(action);
  }
  if (links.length) {
    const more = ui('details', 'sq-dash-more sq-review-more');
    more.append(ui('summary', '', 'More to review (' + (links.length - 1) + ')'));
    for (const [i, link] of links.entries()) {
      link.addEventListener('click', () => panel.close());
      (i ? more : next).append(link);
    }
    if (links.length > 1) next.append(more);
  }
  if (home && !reading && chapters.size && ![...chapters.keys()].some(key => chapterAt(volume, key))) {
    // Quarto's sidebar may be collapsed. Surface the actual links here
    // instead of closing the dialog and hoping the learner finds the menu.
    const choose = ui('details', 'sq-dash-more sq-choose');
    choose.append(ui('summary', '', 'Choose a chapter'));
    for (const {title, href} of chapters.values()) {
      const item = ui('a', '', title);
      item.href = href;
      item.onclick = () => panel.close();
      choose.append(item);
    }
    next.append(choose);
  } else if (!reading && !links.length && !practice) {
    const back = ui('button', 'sq-dash-btn', home ? 'Return to book' : 'Return to chapter');
    back.onclick = () => panel.close();
    back.style.marginTop = '6px';
    next.append(back);
  }
}

// Render at double density but choose fine details based on the display size.
// The adjacent text always supplies the badge name and status.
export function awardIcon(badge, volume, size) {
  const canvas = document.createElement('canvas');
  canvas.setAttribute('aria-hidden', 'true');
  canvas.width = canvas.height = size * 2;
  canvas.style.width = canvas.style.height = size + 'px';
  const ctx = canvas.getContext('2d');
  if (ctx) {
    ctx.scale(2, 2);
    drawAward(ctx, size, badge, volume);
  }
  return canvas;
}

// Pin this chapter, then follow book order. Defer the gallery of canvases until
// the learner opens it, leaving backups and habit awards within easy reach.
function appendCollection(panel, group, label, badges, volume, ui) {
  if (!badges.length) return;
  const shelf = ui('details', 'sq-dash-more sq-collection sq-' + group);
  const heading = ui('summary', '', label);
  const count = ui('small', '');
  heading.append(count);
  const rows = ui('div', '');
  shelf.append(heading);
  if (group === 'chapters') shelf.append(ui('p', '',
    'Mark every section read to earn a badge. Try all self-checks to add a checkmark. If there are no quizzes, use section recall. Answer correctly or recall again on a later day to add a star.'));
  shelf.append(rows);
  function render() {
    if (!shelf.open) return;
    shelf.ontoggle = null;
    const current = group === 'chapters' && badges.find(b => location.pathname.endsWith(b.path));
    redraw(rows, host => {
      if (current) host.append(awardRow(current, volume, ui));
      for (const badge of badges) if (badge !== current) host.append(awardRow(badge, volume, ui));
    });
  }
  function update(next) {
    badges = next.filter(item => item.kind !== 'series' || item.earned);
    count.textContent = ' · ' + badges.filter(b => b.earned).length + ' of ' + badges.length + ' earned';
    shelf.ontoggle = render;
    if (shelf.open) render();
  }
  panel.append(shelf);
  update(badges);
  return update;
}

// Earned cards stay directly shareable. Surface a few reachable goals before
// the rest so a growing catalog never hides the controls behind a long list.
function appendHabits(panel, badges, volume, ui) {
  const earned = badges.filter(badge => badge.earned);
  // Honor previously earned series badges without sending learners out of this book.
  const pending = badges.filter(badge => !badge.earned && badge.name !== 'Beyond the chapter');
  pending.sort((a, b) => b.current / b.target - a.current / a.target);
  const heading = ui('div', 'sq-dash-row sq-habits');
  heading.append(ui('strong', '', 'Habit badges'), ui('span', 'sq-kicker', earned.length + ' of ' + badges.length + ' earned'));
  panel.append(heading);
  for (const badge of earned) panel.append(awardRow(badge, volume, ui));
  const featured = earned.length ? 2 : 3;
  for (const badge of pending.slice(0, featured)) panel.append(awardRow(badge, volume, ui));
  if (pending.length > featured) {
    const more = ui('details', 'sq-dash-more sq-badge-more');
    more.append(ui('summary', '', 'More badges to earn (' + (pending.length - featured) + ')'));
    for (const badge of pending.slice(featured)) more.append(awardRow(badge, volume, ui));
    panel.append(more);
  }
}

// Only catalog metadata and the reader's own checklist supply destinations.
function nextStep(badge, volume, ui) {
  const chapter = badge.kind === 'chapter' ? badge : badge.nextChapter;
  const step = ui('a', 'sq-award-step');
  if (chapter && !location.pathname.endsWith(chapter.path)) {
    step.href = localPath(volume, chapter.path);
    const book = chapter.path.split('/')[1];
    const destination = book === volume ? '' : 'Volume ' + volumes.get(book).numeral + ' · ';
    step.textContent = badge.kind === 'chapter' ? 'Open chapter' : 'Next · ' + destination + chapter.title;
    step.setAttribute('aria-label', step.textContent + ' for ' + badge.name);
    return step;
  }
  if (chapter || badge.name === 'First page') {
    const remaining = document.querySelectorAll('.sq-map .sq-state[data-read="false"]');
    const jump = remaining[0]?.closest('a');
    if (jump && badge.name !== 'Beyond the chapter') {
      step.href = jump.hash;
      step.textContent = count(remaining.length, 'section') + ' left · Continue';
    }
  }
  if (!step.hash && ['Curious', 'In practice', 'Deep practice', 'Beyond the chapter'].includes(badge.name)) {
    // The checklist reflects saved attempts even while a retry form is open.
    const check = document.querySelector('.sq-map .sq-state[data-new-check="true"]')?.closest('a');
    const recall = document.querySelector('.sq-recall[data-attempted="false"]');
    if (check || recall) {
      step.href = check ? '#sq-start-' + check.hash.slice(1) : '#' + recall.id;
      step.textContent = check ? 'Try a practice question' : 'Practice recall';
    }
  }
  if (!step.hash) return null;
  step.classList.add('sq-jump');
  step.setAttribute('aria-label', step.textContent + ' for ' + badge.name);
  return step;
}

function awardRow(badge, volume, ui) {
  const row = ui('div', 'sq-award');
  row.dataset.kind = badge.kind || 'habit';
  row.dataset.earned = String(badge.earned);
  const text = ui('div', '');
  text.append(ui('strong', '', badge.name));
  if (badge.title) text.append(ui('small', '', badge.title));
  if (badge.kind === 'chapter' && badge.earned) {
    const marks = ['Read', badge.practiced && 'Practiced', badge.revisited && 'Revisited'];
    text.append(ui('small', 'sq-stage', marks.filter(Boolean).join(' · ')));
  } else if (badge.description && badge.description !== badge.title) {
    text.append(ui('small', '', badge.description));
  }
  if (!badge.earned) {
    const step = nextStep(badge, volume, ui);
    if (step) text.append(step);
  }
  row.append(awardIcon(badge, volume, 44), text);
  if (badge.earned) {
    const share = ui('button', 'sq-dash-btn', 'Share');
    share.setAttribute('aria-label', 'Share ' + badge.name);
    share.onclick = () => {
      share.focus({preventScroll: true});
      showBadge(badge, volume);
    };
    row.append(share);
  } else if (badge.current > 0 && badge.target > 1) {
    const meter = ui('progress', '');
    meter.max = badge.target;
    meter.value = badge.current;
    meter.setAttribute('aria-label', badge.name);
    text.append(meter);
    const counter = ui('small', 'sq-award-count', badge.current + ' / ' + badge.target);
    counter.setAttribute('aria-hidden', 'true');
    row.append(counter);
  } else row.append(ui('small', '', 'Locked'));
  return row;
}
