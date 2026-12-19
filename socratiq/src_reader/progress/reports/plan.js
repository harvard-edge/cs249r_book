import {catalog, volumes} from '../catalog.mjs';
import {withProgressLock} from '../ledger.mjs';

export const planKey = 'socratiq_reading_plan_v1';

function parsePlan(raw) {
  if (raw?.length > 65536) throw new Error('Plan too large');
  const paths = JSON.parse(raw ?? '[]');
  if (!Array.isArray(paths)) throw new Error('Invalid plan');
  return paths;
}

export function savedPlan() {
  try { return parsePlan(localStorage.getItem(planKey)); }
  catch { return []; }
}
const styles = `
.sq-reading-plan {font:14px/1.45 system-ui,sans-serif;overflow-wrap:anywhere;margin:12px 0;color:#19283f}
.sq-reading-plan .sq-plan-row {display:flex;align-items:center;flex-wrap:wrap;gap:6px 12px}
.sq-reading-plan .sq-plan-row strong {flex:1 1 auto;font-size:16px}
.sq-reading-plan p {font:inherit;color:#526074;margin:6px 0 10px}
.sq-reading-plan details {border-top:1px solid #dfe5ed}
.sq-reading-plan summary {cursor:pointer;padding:12px 0;font-weight:650}
.sq-reading-plan summary span {color:#526074;font-weight:500;white-space:nowrap}
.sq-reading-plan label {display:flex;gap:10px;align-items:center;cursor:pointer;min-height:42px;margin:0;padding:2px 8px;font:inherit}
.sq-reading-plan label:first-child {background:#f1f5fa;border-radius:6px;font-weight:650}
.sq-reading-plan input[type=checkbox] {appearance:auto;flex:none;position:static;margin:0;width:18px;height:18px;accent-color:var(--sq-accent,#8e1537)}
.sq-reading-plan button {font:600 14px system-ui;min-height:42px;padding:8px 12px;color:var(--sq-accent,#8e1537);background:white;border:1px solid #a9b4c5;border-radius:8px;cursor:pointer}
.sq-reading-plan button:first-child {background:var(--sq-accent,#8e1537);color:white;border-color:transparent}
.sq-reading-plan button:disabled {background:#eef1f5;color:#526074;cursor:not-allowed}
.sq-reading-plan :focus-visible {outline:2px solid #19283f;outline-offset:2px}
.sq-reading-plan [role=status] {margin-top:6px;color:#526074}
`;

// Only canonical catalog entries can reach the report, even if browser data
// contains old paths, duplicate selections or unrelated strings.
export function mountPlan(host, onChange = () => {}) {
  host.classList.add('sq-reading-plan');
  host.dataset.sqUi = '';
  host.dataset.socratiqIgnore = '';
  host.innerHTML = `
    <style>${styles}</style>
    <div class="sq-plan-row"><strong>Semester reading plan</strong><span></span></div>
    <p>Select chapters from any volume. The report includes all saved activity for these chapters, regardless of term dates. Save the plan to reuse it in this browser.</p>
    <div class="sq-plan-books"></div>
    <div class="sq-plan-row"><button type="button">Save plan</button><button type="button">Clear selection</button>
      <button type="button" hidden>Reload plan</button></div>
    <div role="status"></div>`;
  const total = host.querySelector('span');
  const books = host.querySelector('.sq-plan-books');
  const [save, clear, reload] = host.querySelectorAll('button');
  const status = host.querySelector('[role=status]');
  const choices = new Map();
  const groups = [];

  function checkbox(group, name) {
    const label = document.createElement('label');
    const box = document.createElement('input');
    box.type = 'checkbox';
    label.append(box, name);
    group.append(label);
    return box;
  }

  for (const [volume, {numeral, title}] of volumes) {
    const details = document.createElement('details');
    const summary = document.createElement('summary');
    const count = document.createElement('span');
    const group = document.createElement('div');
    const name = 'Volume ' + numeral;
    group.setAttribute('role', 'group');
    group.setAttribute('aria-label', name);
    summary.append(name + ' · ', count);
    details.append(summary, group);
    books.append(details);
    const all = checkbox(group, 'Select all of ' + name);
    const items = catalog(volume).map(chapter => {
      const item = checkbox(group, chapter.title);
      choices.set(chapter.path, item);
      return item;
    });
    all.onchange = () => { for (const item of items) item.checked = all.checked; };
    groups.push(() => {
      const n = items.filter(item => item.checked).length;
      count.textContent = n + ' of ' + items.length;
      all.checked = n === items.length;
      all.indeterminate = n > 0 && !all.checked;
    });
    summary.title = title;
  }

  const read = () => [...choices.keys()].filter(path => choices.get(path).checked);
  function update() {
    for (const render of groups) render();
    const n = read().length;
    total.textContent = n + (n === 1 ? ' chapter selected' : ' chapters selected');
  }
  function select(paths) {
    for (const [path, box] of choices) box.checked = paths.has(path);
  }
  let revision, edited = false;
  function conflict() {
    status.textContent = 'The saved plan changed in another tab. Reload plan to discard your edits before saving.';
    reload.hidden = false;
    save.disabled = true;
  }
  function refresh() {
    let raw;
    try { raw = localStorage.getItem(planKey); }
    catch { status.textContent = 'Browser storage unavailable. You can still preview this plan.'; return; }
    if (raw === revision) return;
    if (edited) return conflict();
    revision = raw;
    try {
      select(new Set(parsePlan(raw)));
      status.textContent = '';
    } catch {
      select(new Set());
      status.textContent = 'Could not read the saved plan. Choose chapters to create a new plan.';
    }
    update();
  }
  function changed() {
    edited = true;
    update();
    if (reload.hidden) status.textContent = 'Preview updated. Save plan to remember this selection.';
    onChange();
  }
  books.onchange = changed;
  clear.onclick = () => {
    select(new Set());
    changed();
  };
  reload.onclick = () => {
    edited = save.disabled = false;
    revision = undefined;
    reload.hidden = true;
    refresh();
    onChange();
    save.focus();
  };
  save.onclick = async () => {
    const before = revision;
    const paths = read();
    try {
      await withProgressLock(() => {
        // A storage notification can arrive after the Save click.
        if (localStorage.getItem(planKey) !== before) return conflict();
        const next = paths.length ? JSON.stringify(paths) : null;
        if (next) localStorage.setItem(planKey, next);
        else localStorage.removeItem(planKey);
        revision = next;
        edited = JSON.stringify(paths) !== JSON.stringify(read());
        if (edited) return;
        status.textContent = paths.length ? 'Plan saved in this browser.' : 'Saved plan cleared.';
      });
    } catch { status.textContent = 'Could not save the plan. You can still use this selection in the report.'; }
  };
  update();
  refresh();
  return {read, refresh};
}
