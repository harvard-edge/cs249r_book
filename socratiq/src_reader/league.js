// Friends exchange readable, self-reported snapshots. No account or remote service.
const key = volume => 'socratiq_league_v1:' + volume;
const validAlias = alias => typeof alias === 'string' && /^[\p{L}\p{N}_-]{1,20}$/u.test(alias);
const validXP = xp => Number.isSafeInteger(xp) && xp >= 0;
const same = (a, b) => a.toLowerCase() === b.toLowerCase();
const limit = 50;

export function clearLeague(volume) {
  try {
    localStorage.removeItem(key(volume));
    return true;
  } catch { return false; }
}

function load(volume, week) {
  try {
    const raw = localStorage.getItem(key(volume));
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

export function mountLeague(container, volume, {week, weeklyXP}) {
  let board = load(volume, week);
  container.innerHTML = `
    <style>
      .sq-league {font:inherit;color:inherit;overflow-wrap:anywhere;line-height:1.45}
      .sq-league p {margin:.55rem 0}
      .sq-league label {display:block;font-weight:600;margin:.75rem 0 .25rem}
      .sq-league .sq-fields {display:flex;align-items:center;gap:.4rem;flex-wrap:wrap}
      .sq-league input,.sq-league button {font:inherit;color:inherit;background:transparent;
        border:1px solid #778692;border-radius:7px;padding:.45rem .65rem;min-height:42px;box-sizing:border-box}
      .sq-league input {flex:1 1 13rem;min-width:0;width:100%}
      .sq-league button {cursor:pointer;font-weight:600}
      .sq-league button:hover {background:#7583941a}
      .sq-league :focus-visible {outline:2px solid currentColor;outline-offset:2px}
      .sq-league table {border-collapse:collapse;width:100%;margin:.6rem 0;color:inherit}
      .sq-league th,.sq-league td {padding:.35rem;text-align:left;border-bottom:1px solid #8894a34d}
      .sq-league th:last-child,.sq-league td:last-child {text-align:right;white-space:nowrap}
      .sq-league tr.sq-me {background:#39847b1c;font-weight:650}
      .sq-league details {margin-top:.75rem}
      .sq-league summary {cursor:pointer}
    </style>
    <div class="sq-league" data-sq-ui>
      <p>Compare weekly XP with friends on this browser. Scores are self-reported.
         Nothing is sent automatically.</p>
      <div class="sq-board"></div>
      <p role="status"></p>
    </div>`;
  const panel = container.querySelector('.sq-board');
  const status = container.querySelector('[role=status]');
  const tell = text => { status.textContent = text; };
  function save() {
    try {
      localStorage.setItem(key(volume), JSON.stringify(board));
      return '';
    } catch { return ' Changes last only until this board closes.'; }
  }

  function field(title, action, maxLength, onAction) {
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
    input.maxLength = maxLength;
    button.type = 'button';
    button.textContent = action;
    button.onclick = () => onAction(input);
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

  function render() {
    panel.replaceChildren();
    if (!board) {
      return field('Choose an alias', 'Start leaderboard', 40, input => {
        const alias = input.value.trim().normalize();
        if (!validAlias(alias)) return tell('Use 1–20 letters, numbers, underscores or hyphens.');
        board = {week, alias, friends: []};
        tell('Leaderboard started.' + save());
        render().focus();
      });
    }
    panel.innerHTML = `
      <table aria-label="Weekly leaderboard">
        <thead><tr><th>Rank</th><th>Learner</th><th>XP</th></tr></thead>
        <tbody></tbody>
      </table>
      <p>Send your code to a friend. Exchange fresh codes to update scores. The board resets on Monday.</p>`;
    const caption = panel.querySelector('table').createCaption();
    caption.textContent = volume + ' · Week of ' + week;
    const body = panel.querySelector('tbody');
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
    const code = field('Your weekly code', 'Copy code', 128, async input => {
      try {
        await navigator.clipboard.writeText(input.value);
        tell('Code copied.');
      } catch {
        input.focus();
        input.select();
        tell('Copy the selected code manually.');
      }
    });
    code.readOnly = true;
    code.value = ['SQ1', volume, week, board.alias, weeklyXP].join('/');
    const friend = field('Paste a friend’s code', 'Add score', 128, input => {
      const parts = input.value.trim().split('/');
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
    const clear = document.createElement('details');
    clear.innerHTML = `<summary>Leave leaderboard</summary>
      <p>Remove your alias and friends’ scores for this volume from this browser. Your learning progress stays.</p>
      <button type="button">Clear leaderboard</button>`;
    clear.querySelector('button').onclick = () => {
      const removed = clearLeague(volume);
      board = null;
      tell(removed ? 'Leaderboard cleared.' : 'Board closed. Browser storage could not be cleared.');
      render().focus();
    };
    panel.append(clear);
    return friend;
  }
  render();
}
