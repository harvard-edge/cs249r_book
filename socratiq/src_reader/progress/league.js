// Friends exchange readable, self-reported snapshots. No account or remote service.
const key = volume => 'socratiq_league_v1:' + volume;
const validAlias = alias => typeof alias === 'string' && /^[\p{L}\p{N}_-]{1,20}$/u.test(alias);
const validXP = xp => Number.isSafeInteger(xp) && xp >= 0;
const same = (a, b) => a.toLowerCase() === b.toLowerCase();
const limit = 50;

// Writers share a lock with leave/reset. On browsers without Web Locks, the
// snapshot check below still rejects an edit made from an outdated board.
function withLeagueLock(volume, action) {
  if (!navigator.locks) return action();
  return navigator.locks.request(key(volume), async () => {
    const result = action();
    // A queued WebKit tab can still see the prior board until the writer
    // yields to storage delivery. Keep the lock across that turn.
    await new Promise(resolve => setTimeout(resolve, 16));
    return result;
  });
}

function removeBoard(volume) {
  try {
    localStorage.removeItem(key(volume));
    return true;
  } catch { return false; }
}

export async function clearLeague(volume) {
  try { return await withLeagueLock(volume, () => removeBoard(volume)); }
  catch { return false; }
}

function read(volume) {
  try { return localStorage.getItem(key(volume)); }
  catch { return undefined; } // Storage unavailable, distinct from a cleared board.
}

function decode(raw, week) {
  try {
    if (!raw || raw.length > 10000) return null;
    const board = JSON.parse(raw);
    if (!validAlias(board?.alias)) return null;
    const friends = [];
    if (board.week === week && Array.isArray(board.friends)) {
      for (const entry of board.friends.slice(0, limit)) {
        if (validAlias(entry?.alias) && validXP(entry.xp) && !same(entry.alias, board.alias)
            && !friends.some(friend => same(friend.alias, entry.alias))) {
          friends.push({alias: entry.alias, xp: entry.xp});
        }
      }
    }
    return {alias: board.alias, week, friends};
  } catch { return null; }
}

const subscriptions = new WeakMap();

export function mountLeague(container, volume, {week, weeklyXP}) {
  let revision = read(volume);
  let board = decode(revision, week);
  container.innerHTML = `
    <style>
      .sq-league {--ink:#18283f;--muted:#4c5d72;--accent:var(--sq-accent,#8e1537);
        font:14px/1.5 system-ui,sans-serif;color:var(--ink);overflow-wrap:anywhere;container-type:inline-size}
      .sq-league p {margin:8px 0;color:var(--muted);font:inherit}
      .sq-league .sq-league-intro {background:#f4f6f9;padding:12px 14px;border-radius:10px;margin-top:8px}
      .sq-league .sq-league-intro strong {display:block;font-size:16px;margin-bottom:4px}
      .sq-league label {display:block;font-weight:650;margin:14px 0 5px}
      .sq-league .sq-fields {display:flex;align-items:stretch;gap:8px;flex-wrap:wrap}
      .sq-league input,.sq-league button {font:inherit;color:inherit;background:#fff;
        border:1px solid #798899;border-radius:8px;padding:8px 12px;min-height:44px;box-sizing:border-box}
      .sq-league input {flex:1 1 140px;min-width:0;width:100%;font-size:16px}
      .sq-league input[readonly] {font:13px ui-monospace,monospace;background:#f7f9fc;flex-basis:100%}
      .sq-league button {cursor:pointer;font-weight:650;color:var(--accent);border-color:currentColor}
      .sq-league input:not([readonly]) + button {background:var(--accent);color:white;border-color:var(--accent)}
      .sq-league input[readonly] ~ button {flex:1 1 auto}
      .sq-league button:hover {box-shadow:inset 0 0 0 100px #14223412}
      .sq-league :focus-visible {outline:2px solid var(--accent);outline-offset:2px}
      /* The book's phone stylesheet turns all tables into scrolling blocks. */
      .sq-league table {display:table!important;border-collapse:separate;border-spacing:0;width:100%;margin:8px 0 12px;
        color:inherit;table-layout:fixed;font:inherit;font-variant-numeric:tabular-nums}
      .sq-league .sq-week {font-size:13px;color:var(--muted);margin:0 0 6px}
      .sq-league th,.sq-league td {padding:9px 8px;text-align:left;border:0;border-bottom:1px solid #dce2eb;
        background:none;box-shadow:none;color:inherit;vertical-align:middle;white-space:normal}
      .sq-league th {font-size:13px;color:var(--muted);background:#f4f6f9}
      .sq-league :is(th,td):first-child {width:3em;text-align:center}
      .sq-league :is(th,td):last-child {width:24%;text-align:right;font-weight:650}
      .sq-league td:nth-child(2) {unicode-bidi:plaintext}
      .sq-league tr.sq-me td {background:color-mix(in srgb,var(--accent) 6%,white);font-weight:700;color:var(--accent)}
      .sq-league tr.sq-me td:first-child {box-shadow:inset 3px 0 var(--accent)}
      .sq-league details {margin-top:12px}
      .sq-league summary {cursor:pointer;color:var(--muted);padding:8px 0;font-size:13px}
      .sq-league [role=status]:not(:empty) {font-weight:600;color:var(--ink);margin-top:10px}
      .sq-league .sq-league-note {font-size:13px;color:var(--muted);margin:12px 0 0}
      @container (max-width:310px) {.sq-league input:not([readonly]) + button {flex:1 1 100%}}
    </style>
    <div class="sq-league" data-sq-ui data-socratiq-ignore>
      <div class="sq-league-content"></div>
      <p role="status"></p>
      <p class="sq-league-note">Scores are self-reported and saved in this browser. Nothing is shared automatically.</p>
    </div>`;
  const panel = container.querySelector('.sq-league-content');
  const status = container.querySelector('[role=status]');
  const tell = text => { status.textContent = text; };
  function save() {
    try {
      const raw = JSON.stringify(board);
      localStorage.setItem(key(volume), raw);
      revision = raw;
      return '';
    } catch { return ' Changes last only until this board closes.'; }
  }

  function refreshBoard() {
    const raw = read(volume);
    if (raw === revision) return false;
    revision = raw;
    board = decode(raw, week);
    const focused = panel.contains(document.activeElement);
    const input = render();
    if (focused) input.focus({preventScroll: true});
    tell(raw === undefined ? 'Browser storage unavailable.' : 'Leaderboard updated in another tab.');
    return true;
  }

  // A storage event can arrive after a click. Check again inside the lock
  // before applying the action, including when the other tab opted out.
  function edit(button, action, input) {
    button.onclick = async () => {
      if (panel.hasAttribute('aria-busy')) return;
      panel.setAttribute('aria-busy', 'true');
      const value = input?.value;
      try {
        await withLeagueLock(volume, () => {
          if (button.isConnected && !refreshBoard()) action(value);
        });
      } catch { tell('Could not update the leaderboard. Try again.'); }
      finally { panel.removeAttribute('aria-busy'); }
    };
  }

  function field(title, action, maxLength, onAction, readOnly = false) {
    const label = document.createElement('label');
    const row = document.createElement('div');
    const input = document.createElement('input');
    const button = document.createElement('button');
    row.className = 'sq-fields';
    input.id = 'sq-league-' + action.toLowerCase().replaceAll(' ', '-');
    label.htmlFor = input.id;
    label.textContent = title;
    input.autocomplete = 'off';
    input.spellcheck = false;
    input.autocapitalize = 'off';
    input.setAttribute('autocorrect', 'off');
    input.maxLength = maxLength;
    button.type = 'button';
    button.textContent = action;
    if (readOnly) button.onclick = () => { if (!refreshBoard()) onAction(input); };
    else edit(button, onAction, input);
    input.onkeydown = event => {
      if (event.key === 'Enter' && !event.isComposing) {
        event.preventDefault();
        button.click();
      }
    };
    row.append(input, button);
    panel.append(label, row);
    return input;
  }

  let refreshScores;
  function render() {
    refreshScores = null;
    panel.replaceChildren();
    if (!board) {
      panel.innerHTML = `<div class="sq-league-intro">
        <strong>Study with friends</strong>
        Choose a nickname and swap weekly XP codes with friends reading the same volume.
        Each code includes your nickname, volume, week and score.
      </div>`;
      return field('Choose an alias', 'Start leaderboard', 40, value => {
        const alias = value.trim().normalize();
        if (!validAlias(alias)) return tell('Use 1–20 letters, numbers, underscores or hyphens.');
        board = {week, alias, friends: []};
        tell('Leaderboard started.' + save());
        render().focus();
      });
    }
    panel.innerHTML = `
      <p class="sq-week" id="sq-week"></p>
      <table aria-label="Weekly leaderboard" aria-describedby="sq-week">
        <thead><tr><th>Rank</th><th>Learner</th><th>XP</th></tr></thead>
        <tbody></tbody>
      </table>
      <p>Swap codes to update scores. A new week starts on Monday.</p>`;
    const caption = panel.querySelector('.sq-week');
    caption.textContent = 'Volume ' + volume.slice(3) + ' · Week of ' + new Intl.DateTimeFormat('en-US',
      {month:'short', day:'numeric', year:'numeric', timeZone:'UTC'}).format(new Date(week + 'T00:00:00Z'));
    const body = panel.querySelector('tbody');
    const code = field('Your weekly code', 'Copy code', 128, async input => {
      try {
        await navigator.clipboard.writeText(input.value);
        tell('Code copied.');
      } catch {
        input.focus();
        input.select();
        tell('Copy the selected code manually.');
      }
    }, true);
    code.readOnly = true;
    // Other tabs can change XP mid-entry. Only the ranking and code change.
    refreshScores = () => {
      code.value = ['SQ1', volume, week, board.alias, weeklyXP].join('/');
      body.replaceChildren();
      const me = {alias: board.alias, xp: weeklyXP};
      const rows = [me, ...board.friends].sort((a,b) => b.xp - a.xp || a.alias.localeCompare(b.alias));
      let rank;
      rows.forEach((entry, index) => {
        if (!index || entry.xp !== rows[index - 1].xp) rank = index + 1;
        const row = body.insertRow();
        if (entry === me) row.className = 'sq-me';
        row.insertCell().textContent = rank;
        row.insertCell().textContent = entry.alias + (entry === me ? ' (you)' : '');
        row.insertCell().textContent = entry.xp;
      });
    };
    refreshScores();
    if (typeof navigator.share === 'function') {
      const share = document.createElement('button');
      share.type = 'button';
      share.textContent = 'Share code';
      share.onclick = async () => {
        if (share.disabled || refreshBoard()) return;
        share.disabled = true;
        try {
          await navigator.share({text: code.value});
        } catch (error) {
          if (error?.name !== 'AbortError') tell('Sharing unavailable. Use Copy code instead.');
        } finally { share.disabled = false; }
      };
      code.parentElement.append(share);
    }
    const friend = field('Paste a friend’s code', 'Add score', 128, value => {
      const parts = value.trim().split('/');
      const [tag, book, date, alias, points] = parts;
      const xp = Number(points);
      if (parts.length !== 5 || tag !== 'SQ1' || !validAlias(alias) || !validXP(xp) || String(xp) !== points) {
        return tell('Check the code and paste it in full.');
      }
      if (book !== volume || date !== week) return tell('Use a code for this volume and week.');
      if (same(alias, board.alias)) return tell('That alias is yours. Friends need distinct aliases.');
      const existing = board.friends.find(entry => same(entry.alias, alias));
      if (existing) {
        if (existing.xp >= xp) return tell('This alias already has that score or higher.');
        existing.xp = xp;
      } else {
        if (board.friends.length >= limit) return tell('The board is full this week.');
        board.friends.push({alias, xp});
      }
      tell('Score saved for ' + alias + '.' + save());
      render().focus();
    });
    friend.placeholder = 'SQ1/…';
    const clear = document.createElement('details');
    clear.innerHTML = `<summary>Leave leaderboard</summary>
      <p>Remove your alias and friends’ scores for this volume from this browser. Your learning progress stays.</p>
      <button type="button">Clear leaderboard</button>`;
    edit(clear.querySelector('button'), () => {
      const removed = removeBoard(volume);
      if (removed) revision = null;
      board = null;
      tell(removed ? 'Leaderboard cleared.' : 'Board closed. Browser storage could not be cleared.');
      render().focus();
    });
    panel.append(clear);
    return friend;
  }
  // The dashboard reuses its dialog and rebuilds its contents on each open.
  const dialog = container.closest('dialog');
  const host = dialog || container;
  subscriptions.get(host)?.abort();
  const controller = new AbortController();
  subscriptions.set(host, controller);
  const {signal} = controller;
  dialog?.addEventListener('close', () => controller.abort(), {once: true, signal});
  window.addEventListener('storage', event => {
    if (event.key === null || event.key === key(volume)) refreshBoard();
  }, {signal});
  window.addEventListener('pageshow', refreshBoard, {signal});
  render();
  return current => {
    if (week === current.week && weeklyXP === current.weeklyXP) return;
    const newWeek = week !== current.week;
    week = current.week;
    weeklyXP = current.weeklyXP;
    if (!board) return; // Keep any draft alias.
    if (!newWeek) return refreshScores();
    board = {alias: board.alias, week, friends: []};
    const focused = panel.contains(document.activeElement);
    const friend = render();
    if (focused) friend.focus({preventScroll: true});
    tell('A new week has started. Exchange fresh codes with friends.');
  };
}
