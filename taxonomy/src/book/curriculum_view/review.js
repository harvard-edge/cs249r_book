'use strict';

const $ = id => document.getElementById(id);
const data = JSON.parse($('data').textContent);
const escapeText = value => String(value ?? '').replaceAll('&', '&amp;')
  .replaceAll('<', '&lt;').replaceAll('>', '&gt;').replaceAll('"', '&quot;');
const volumes = {
  vol1: ['I', 'Single node'], vol2: ['II', 'Scaling'],
  vol3: ['III', 'Agentic'], vol4: ['IV', 'Physical AI'],
};
const volumeIds = Object.keys(volumes);
const scope = {focus: 'Focus', support: 'Support', context: 'Subject only', open: 'Open'};
const signals = {
  g: ['G', 'Goal link'], p: ['P', 'Passage'], e: ['E', 'Example'], o: ['W', 'Wording'], n: ['–', 'No record'],
};
const relations = {
  'mapped-to': 'Direct mapping', 'broader-than': 'Broader goal', 'narrower-than': 'Narrower goal',
  'out-of-scope': 'Chapter-local', 'candidate-new': 'Candidate addition', unreviewed: 'Unreviewed',
};
const fieldFilters = {
  '': 'All concepts', 'focus-without': 'Focus without goal link',
  'focus-review': 'Focus awaiting review', ...scope,
  any: 'Any evidence', g: 'Has goal link', p: 'Passage without goal',
  e: 'Example without G or P', examples: 'Has chapter example', o: 'Wording only',
  n: 'No record', without: 'No goal link', ai: 'AI proposals', human: 'Human reviews',
};
const goalFilters = {
  '': 'All goals', stale: 'Stale decisions', unreviewed: 'Unreviewed',
  ai: 'Current AI proposals', human: 'Current human reviews',
  ...Object.fromEntries(data.unassigned.map(g => [g.relation, relations[g.relation] || g.relation])),
};
const concepts = Object.values(data.records).sort((a, b) => a.label.localeCompare(b.label));
const inVolume = (rows, v) => v ? rows.filter(r => r.chapter.startsWith(v + '/')) : rows;
const title = row => data.chapters[row.chapter].title;

function signal(r, v) {
  if (inVolume(r.goals, v).length) return 'g';
  if (inVolume(r.passages, v).length) return 'p';
  if (inVolume(r.examples || [], v).length) return 'e';
  return inVolume(r.leads, v).length ? 'o' : 'n';
}

function matches(r, v, filter) {
  if (!filter) return true;
  if (filter === 'ai' || filter === 'human') {
    return inVolume(r.goals || [r], v).some(g => g.status === 'current' && g.reviewer === filter);
  }
  if (filter === 'examples') return inVolume(r.examples || [], v).length > 0;
  if (!r.goals) return r.status === filter || r.relation === filter;
  // A link in another book cannot satisfy this book's plan.
  if (filter === 'focus-review') {
    return (v ? [v] : volumeIds).some(id => r.scope[id] === 'focus' &&
      !inVolume(r.goals, id).some(g => g.role === 'primary' && g.status === 'current' && g.reviewer === 'human'));
  }
  if (filter === 'focus-without' || Object.hasOwn(scope, filter)) {
    return (v ? [v] : volumeIds).some(id => filter === 'focus-without'
      ? r.scope[id] === 'focus' && signal(r, id) !== 'g' : r.scope[id] === filter);
  }
  const s = signal(r, v);
  return filter === 'any' ? s !== 'n' : filter === 'without' ? s !== 'g' : s === filter;
}

const index = new Map([...concepts, ...data.unassigned].map(r => {
  const rows = r.goals ? [...r.goals, ...r.passages, ...(r.examples || []), ...r.leads] : [r];
  return [r.id, [r.id, r.label, r.code, r.subject, r.areaName, ...(r.aliases || []),
    ...rows.flatMap(row => [title(row), row.label, row.relationship, row.question])].join(' ').toLowerCase()];
}));

function tag(key, v) {
  const [letter, label] = signals[key];
  const name = v ? `Volume ${volumes[v][0]} · ${label}` : label;
  return `<span class="tag ${key}" title="${name}" aria-label="${name}">${letter}</span>`;
}

function chapterLink(row, anchor, label = title(row)) {
  const url = data.chapters[row.chapter].url;
  if (!url?.startsWith('https://mlsysbook.ai/')) return escapeText(label);
  const href = url + (anchor ? '#' + encodeURIComponent(anchor) : '');
  return `<a target="_blank" rel="noopener" href="${escapeText(href)}">${escapeText(label)}&nbsp;↗</a>`;
}

function metadata(g) {
  const reviewer = {ai: 'AI proposal', human: 'Human review'}[g.reviewer];
  const parts = [g.role + ' goal', relations[g.relation] || g.relation, reviewer];
  if (g.status === 'stale') parts.unshift('Stale decision');
  return `<p class="meta">${escapeText(parts.filter(Boolean).join(' · '))}</p>`;
}

function resource(item) {
  const label = escapeText(item.label);
  const link = item.url?.startsWith('https://')
    ? `<a target="_blank" rel="noopener" href="${escapeText(item.url)}">${label}&nbsp;↗</a>` : label;
  const kind = item.kind === 'lego' ? 'LEGO' : item.kind;
  return `<p class="resource">${escapeText(kind)} · ${link} · ${escapeText(item.basis)}</p>`;
}

function evidence(g) {
  const stale = g.status === 'stale';
  const targets = g.targets.map(id => data.records[id]?.label || id);
  const linked = stale ? 'Previous targets' : 'Linked set';
  return [
    g.status === 'unreviewed' ? '<p>No review decision recorded.</p>' : '',
    stale ? '<p><b>Recheck this decision.</b> Prior excerpts or field targets may have changed.</p>' : '',
    g.stale_reasons?.length ? `<p>${escapeText(g.stale_reasons.map(reason => reason.replaceAll('-', ' ')).join(' · '))}</p>` : '',
    targets.length > (stale ? 0 : 1) ? `<p>${linked} · ${escapeText(targets.join(' · '))}</p>` : '',
    g.why ? `<p>${escapeText(g.why)}</p>` : '',
    ...g.evidence.map(e => `<blockquote>${escapeText(e.quote)}<br>
      ${chapterLink(g, stale ? '' : e.anchor, !stale && e.anchor ? 'Read section' : 'Read chapter')}</blockquote>`),
    ...(g.resources || []).map(resource),
  ].join('');
}

function goal(g) {
  return `<div class="row">${chapterLink(g, g.evidence[0]?.anchor)} · ${escapeText(g.label)}
    ${metadata(g)}
    <details><summary>Rationale and excerpts</summary>${evidence(g)}</details></div>`;
}

function example(e) {
  const term = id => `<a href="#concept=${encodeURIComponent(id)}">${escapeText(data.records[id].label)}</a>`;
  return `<div class="row">Example · ${chapterLink(e, 'chapter-concepts')} · ${escapeText(e.question)}
    <details><summary>Field relationship and conditions</summary>
      <p>${term(e.source)} ${escapeText(e.predicate)} ${term(e.target)}</p>
      <p>${escapeText(e.conditions)}</p>
      <p>${chapterLink(e, e.section, 'Read the supporting section')}</p>
      <code>${escapeText(e.relationship)}</code>
    </details></div>`;
}

function section(r, v) {
  const [number, name] = volumes[v];
  const state = signal(r, v);
  const passages = inVolume(r.passages, v).map(p =>
    `<p class="row">Related passage · ${chapterLink(p, p.anchor, title(p) + ' / ' + p.label)}</p>`);
  const examples = inVolume(r.examples || [], v).map(example);
  const words = inVolume(r.leads, v).map(l =>
    `<p class="row">${chapterLink(l, data.chapters[l.chapter].objectiveId)} · ${escapeText(l.text)}</p>`).join('');
  const focusGap = r.scope[v] === 'focus' && state !== 'g';
  return `<section>
    <div class="volume"><h3>${number} · ${name}</h3>
      <span>Plan · ${scope[r.scope[v]]}</span><span>${tag(state)} ${signals[state][1]}</span></div>
    ${focusGap ? '<p class="notice">Planned focus without a current goal link.</p>' : ''}
    ${inVolume(r.goals, v).map(goal).join('')}${passages.join('')}${examples.join('')}
    ${words ? `<details ${state === 'o' ? 'open' : ''}><summary>Matching objective wording</summary>${words}</details>` : ''}
    ${state === 'n' ? '<p class="note">No current goal link, related passage, example or matching objective wording.</p>' : ''}
  </section>`;
}

function overview(r) {
  if (!r) return '<p class="overview">No matches. Clear the search or change a filter.</p>';
  const back = '<button class="mobile">↑ Back to results</button>';
  if (!r.goals) {
    const v = r.chapter.split('/')[0];
    return `${back}<div class="overview">
      <p>Volume ${volumes[v][0]} · ${chapterLink(r)}</p>
      <h2>${escapeText(r.label)}</h2>${metadata(r)}
    </div><section>${evidence(r)}</section>`;
  }
  return `${back}<div class="overview">
    <div class="crumb">${escapeText(r.areaName)} &nbsp; / &nbsp; ${escapeText(r.code)} ${escapeText(r.subject)}</div>
    <h2>${escapeText(r.label)}</h2><p>${escapeText(r.definition)}</p>
    <a target="_blank" rel="noopener" href="https://mlsysbook.ai/taxonomy/#concept=${encodeURIComponent(r.id)}">Field entry and relationships&nbsp;↗</a> <code>${escapeText(r.id)}</code>
  </div>${volumeIds.map(v => section(r, v)).join('')}`;
}

let field = true;
let selected;
let rows;
let pendingHash;

function select(r, action = 'filter') {
  clearTimeout(pendingHash);
  selected = r;
  const v = $('volume').value;
  const question = data.plans?.[v]?.question;
  const plan = question ? `<div class="plan"><b>Volume ${volumes[v].join(' · ')}</b>
    <p>${escapeText(question)}</p></div>` : '';
  $('panel').innerHTML = plan + overview(r);
  const active = $('list').querySelector('[aria-current]');
  if (active) {
    active.removeAttribute('aria-current');
    active.tabIndex = -1;
  }
  if (!r) return;
  const entry = $('list').children[rows.indexOf(r)];
  entry.setAttribute('aria-current', 'true');
  entry.tabIndex = 0;
  const hash = '#' + encodeURIComponent(r.id);
  // WebKit limits history writes. Coalesce rapid searches and held arrow keys.
  if (location.hash !== hash) {
    const updateHash = () => history.replaceState(null, '', hash);
    if (action === 'click') updateHash();
    else pendingHash = setTimeout(updateHash, 150);
  }
  if (action === 'filter') {
    $('list').scrollTop = entry.offsetTop;
  } else if (action === 'click' && (matchMedia('(max-width: 900px)').matches || $('panel').getBoundingClientRect().top < 0)) {
    $('panel').focus({preventScroll: true});
    $('panel').scrollIntoView();
  }
}

function entry(r) {
  const v = r.chapter?.split('/')[0];
  const subtitle = field ? [r.code, r.subject]
    : [volumes[v][0], title(r), r.status === 'stale' ? 'Stale decision' : relations[r.relation]];
  const badges = field ? volumeIds.map(id => tag(signal(r, id), id)).join('') : '';
  return `<button tabindex="-1" class="entry ${field ? 'grid' : ''}" data-id="${escapeText(r.id)}">
    <span><b>${escapeText(r.label)}</b><small>${escapeText(subtitle.join(' · '))}</small></span>${badges}</button>`;
}

function refresh() {
  const v = $('volume').value;
  const query = $('search').value.trim().toLowerCase();
  const inventory = field ? concepts : inVolume(data.unassigned, v);
  rows = inventory.filter(r => index.get(r.id).includes(query) && matches(r, v, $('filter').value));
  const columns = volumeIds.map(id => `<span class="${id === v ? 'active' : ''}">${volumes[id][0]}</span>`);
  $('counts').className = field ? 'grid' : '';
  $('counts').innerHTML = `<span>${rows.length} ${field ? 'concept' : 'goal'}${rows.length === 1 ? '' : 's'}</span>
    ${field ? columns.join('') : ''}`;
  $('list').innerHTML = rows.map(entry).join('');
  select(rows.includes(selected) ? selected : rows[0]);
}

function switchTab(isField, id) {
  field = isField;
  selected = field ? data.records[id] : data.unassigned.find(g => g.id === id);
  $('field').setAttribute('aria-pressed', String(field));
  $('local').setAttribute('aria-pressed', String(!field));
  $('search').value = $('volume').value = '';
  $('search').placeholder = field ? 'Concept, subject or chapter' : 'Search goals or chapters';
  $('filter').replaceChildren(...Object.entries(field ? fieldFilters : goalFilters)
    .map(([key, name]) => new Option(name, key)));
  $('legend').hidden = !field;
  refresh();
}

function start() {
  let id;
  try { id = decodeURIComponent(location.hash.slice(1).replace(/^concept=/, '')); } catch { /* Use default. */ }
  if (data.unassigned.some(g => g.id === id)) switchTab(false, id);
  else switchTab(true, Object.hasOwn(data.records, id) ? id : 'mlsys.latency-budget');
}

$('volume').add(new Option('All volumes', ''));
for (const v of volumeIds) $('volume').add(new Option(volumes[v].join(' · '), v));
$('legend').innerHTML = Object.keys(signals).map(k => `<span>${tag(k)} ${signals[k][1]}</span>`).join('');
$('version').textContent = 'Editorial draft · ' + data.version;
$('audit').textContent = data.gate
  ? 'All primary goals have current human reviews.'
  : 'The review requires a current human decision for each primary goal and no orphaned decisions.';
$('field').onclick = () => switchTab(true, 'mlsys.latency-budget');
$('local').onclick = () => switchTab(false);
$('guide').onclick = () => {
  $('method').hidden = !$('method').hidden;
  $('guide').setAttribute('aria-expanded', String(!$('method').hidden));
};
$('list').onclick = event => {
  const button = event.target.closest('button');
  if (button) select(rows.find(r => r.id === button.dataset.id), 'click');
};
// Keep a single tab stop in the inventory, even with the full taxonomy open.
$('list').onkeydown = event => {
  const active = $('list').querySelector('[aria-current]');
  if (!active) return;
  const next = {ArrowUp: active.previousElementSibling, ArrowDown: active.nextElementSibling,
    Home: $('list').firstElementChild, End: $('list').lastElementChild}[event.key];
  if (next) {
    event.preventDefault();
    select(rows.find(r => r.id === next.dataset.id), 'key');
    next.focus();
  }
};
$('panel').onclick = event => {
  if (event.target.matches('.mobile')) $('list').querySelector('[aria-current]').focus();
};
$('search').oninput = $('filter').onchange = refresh;
$('volume').onchange = () => {
  if (field && $('volume').value && !$('filter').value) $('filter').value = 'any';
  refresh();
};
window.addEventListener('hashchange', () => {
  start();
  $('panel').focus({preventScroll: true});
  $('panel').scrollIntoView();
});
start();
