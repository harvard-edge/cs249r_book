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
.sq-panel .sq-dash-btn:hover {background:#f4f6fa}
.sq-panel .sq-hero {color:white;padding:16px 18px;border-radius:12px;
  background:repeating-radial-gradient(circle at 110% -10%,transparent 0 11px,#ffffff0d 11px 12px),linear-gradient(105deg,#14243b 18%,var(--accent))}
.sq-panel .sq-hero strong {display:block;font-size:clamp(19px,5vw,25px);line-height:1.3;letter-spacing:-.5px}
.sq-panel .sq-hero small {display:block;font-size:13px;margin-top:5px}
.sq-panel .sq-hero .sq-personal {display:block;font-size:13px;color:#ffe8ab;font-weight:600}
.sq-panel .sq-dash-more {font-size:14px;margin-top:10px}
.sq-panel .sq-dash-more>summary {cursor:pointer;color:var(--ink)!important;font-weight:650;padding:8px 0}
.sq-panel .sq-dash-more>p {color:var(--muted);margin-bottom:12px}
.sq-panel .sq-dash-board {border:1px solid var(--line);border-radius:12px;padding:0 14px;margin:12px 0 18px}
.sq-panel .sq-dash-board>summary {padding:12px 0;font-size:15px}
.sq-panel .sq-dash-board>summary span {float:right;color:var(--accent);font-size:13px;line-height:22px}
.sq-panel .sq-dash-next {padding:12px 0 0;font-size:14px;color:var(--muted)}
.sq-panel .sq-dash-next a {display:block;font-size:15px;line-height:1.4;margin:4px 0 0;text-decoration:underline;text-underline-offset:3px;color:var(--accent)!important;font-weight:650}
.sq-panel .sq-award {display:grid;grid-template-columns:42px minmax(0,1fr) auto;gap:12px;align-items:center;padding:9px 0;border-bottom:1px solid var(--line)}
.sq-panel .sq-award small,.sq-panel .sq-dash-note {display:block;font-size:13px;color:var(--muted)}
.sq-panel .sq-medal {display:grid;place-items:center;width:40px;height:40px;border-radius:50%;background:#f0f3f7;color:#616d80;border:1px solid #d5dce4;box-sizing:border-box}
.sq-panel .sq-medal[data-earned] {background:#fff2cd;color:#844615;border:1px solid #c38b35;box-shadow:inset 0 0 0 3px #fff9ea,inset 0 0 0 4px #efca7d}
.sq-panel .sq-dash-note {margin:16px 0 8px}
.sq-panel .sq-dash-note.sq-dash-row {display:flex;flex-wrap:wrap;gap:4px 12px;margin:10px 0 0}
.sq-panel .sq-dash-note>span {flex:1 1 220px}
.sq-panel .sq-reset {border:0;padding:6px 0;color:var(--muted);text-decoration:underline;font-size:13px}
@media (max-width:400px) {
  .sq-panel .sq-dash-board>summary span {float:none;display:block;padding-left:16px}
  .sq-panel .sq-award {gap:8px}
  .sq-panel .sq-hero {padding:14px}
}
`;

// Only these local paths are interpolated into the SVG.
const icons = {
  'First page': 'M12 6Q7 3 2 5v14q5-2 10 1 5-3 10-1V5Q17 3 12 6v14',
  'Curious': 'M16 16l5 5M18 10.5a7.5 7.5 0 1 0-15 0 7.5 7.5 0 0 0 15 0M7 10a4 4 0 0 1 3-3',
  'On a roll': 'M11 2Q12 8 7 11L6 8C-1 22 18 27 20 15Q21 8 11 2ZM12 13q-6 7 0 8 6-1 0-8Z',
  'In practice': 'M20.7 10a9 9 0 1 1-7-7M16.5 11a5 5 0 1 1-4-4M12 12l6-6V4l3-2v2h2l-2 3h-4',
  'Second look': 'M4 8a9 9 0 1 1-1 7M3 3v6h6M8 13l3 3 5-6'
};

function count(n, noun) {
  return n + ' ' + noun + (n === 1 ? '' : 's');
}

export function showDashboard({panel, open, volume, home, ledger, resume, refresh, reviewLink, ui}) {
  const {stats, label, attempted, total, reviews, otherReviews} = refresh();
  const close = ui('button', 'sq-dash-btn', 'Close');
  close.onclick = () => panel.close();
  const head = ui('div', 'sq-dash-head sq-dash-row');
  const title = ui('div', '');
  title.append(ui('div', 'sq-kicker', 'SocratiQ · Volume ' + volume.slice(3)), ui('strong', '', 'My progress'));
  head.append(title, close);
  panel.replaceChildren(ui('style', '', styles), head);

  const hero = ui('div', 'sq-hero');
  hero.append(ui('strong', '', stats.xp + ' XP · ' + (stats.streak ? stats.streak + '-day streak' : 'Start a streak')),
    ui('small', '', count(stats.read, 'section') + ' read · ' + count(stats.attempted, 'question') + ' practiced'));
  if (stats.best) hero.append(ui('span', 'sq-personal', 'Personal best · ' + count(stats.best, 'day')));
  panel.append(hero);

  const next = ui('div', 'sq-dash-next');
  if (!home) next.append(ui('div', '', label + (total ? ' · ' + attempted + ' of ' + total + ' questions practiced' : '')));
  const saved = resume.load();
  const links = [...reviews.map(entry => reviewLink(entry)), ...otherReviews];
  if (saved && !links.length) links.push(saved);
  if (links.length) {
    const more = ui('details', 'sq-dash-more');
    more.append(ui('summary', '', 'More to review (' + (links.length - 1) + ')'));
    for (const [i, link] of links.entries()) {
      link.addEventListener('click', () => panel.close());
      (i ? more : next).append(link);
    }
    if (links.length > 1) next.append(more);
  } else {
    const back = ui('button', 'sq-dash-btn', home ? 'Choose a chapter' : 'Return to chapter');
    back.onclick = () => panel.close();
    back.style.marginTop = '6px';
    next.append(back);
  }
  panel.append(next);

  const league = ui('details', 'sq-dash-more sq-dash-board');
  const host = ui('div', '');
  const heading = ui('summary', '');
  heading.append(ui('strong', '', 'Weekly leaderboard'), ui('span', '', stats.weeklyXP + ' XP this week'));
  league.append(heading, host);
  league.ontoggle = () => {
    if (league.open && !host.firstChild) mountLeague(host, volume, ledger.stats());
  };
  panel.append(league);

  const badges = ui('div', 'sq-dash-row');
  const earned = stats.badges.filter(b => b.earned).length;
  badges.append(ui('strong', '', 'Badges'), ui('span', 'sq-kicker', earned + ' of ' + stats.badges.length + ' earned'));
  panel.append(badges);
  for (const badge of stats.badges) {
    const row = ui('div', 'sq-award');
    const medal = ui('span', 'sq-medal');
    medal.setAttribute('aria-hidden', 'true');
    medal.innerHTML = '<svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linejoin="round" stroke-linecap="round"><path d="' +
      (icons[badge.name] || icons['First page']) + '"/></svg>';
    const text = ui('div', '');
    text.append(ui('strong', '', badge.name), ui('small', '', badge.description));
    row.append(medal, text);
    if (badge.earned) {
      medal.dataset.earned = '';
      const share = ui('button', 'sq-dash-btn', 'Share');
      share.setAttribute('aria-label', 'Share ' + badge.name);
      share.onclick = () => {
        share.focus({preventScroll: true});
        showBadge(badge, volume);
      };
      row.append(share);
    } else row.append(ui('small', '', 'Locked'));
    panel.append(row);
  }
  const rules = ui('details', 'sq-dash-more');
  rules.append(ui('summary', '', 'How XP and streaks work'), ui('p', '',
    'Earn 10 XP for each new section marked read and 5 XP for each first attempt, including self-assessments. Earn 5 more once per question by resolving a mistake on a later day. Earn XP each day to keep your streak going.'));
  const clear = ui('button', 'sq-dash-btn sq-reset', 'Reset volume progress');
  clear.onclick = () => {
    if (!confirm('Erase reading progress, badges, streak and friends board for this volume in this browser? Study tools history will stay.')) return;
    const cleared = ledger.reset();
    resume.save(null);
    const leagueCleared = clearLeague(volume);
    if (!cleared || !leagueCleared) alert('Browser storage unavailable. Some saved progress may remain.');
    location.reload();
  };
  const note = ledger.persistent ? 'Saved in this browser.' : 'Storage unavailable. Progress lasts only on this page.';
  const footer = ui('div', 'sq-dash-note sq-dash-row');
  footer.append(ui('span', '', note + ' Study quizzes have a separate history.'), clear);
  panel.append(rules, footer);
  // Give WebKit a focus target for keyboard users returning from the dialog.
  open.focus({preventScroll: true});
  panel.showModal();
  panel.scrollTop = 0;
}
