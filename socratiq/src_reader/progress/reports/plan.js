import {catalog, volumes} from '../catalog.mjs';
import {withProgressLock} from '../ledger.mjs';
import {encodeCourse, legacyCourse, maxPlanBytes, parseCourse, titleLimit} from './course.mjs';

const legacyKey = 'socratiq_reading_plan_v1';
export const planKey = volume => 'socratiq_reading_plan_v2:' + volume;

// Leave the shared 1.4 list untouched. Each volume independently supersedes
// its own slice on the first explicit save, including a saved empty plan.
function snapshot(volume) {
  const raw = localStorage.getItem(planKey(volume));
  const legacy = raw === null ? localStorage.getItem(legacyKey) : null;
  return {raw, legacy};
}

function decode({raw, legacy}, volume) {
  return raw === null ? legacyCourse(legacy, volume) : parseCourse(raw, volume, true);
}

export function savedCourse(volume) {
  try { return decode(snapshot(volume), volume); }
  catch { return {paths: [], title: '', due: {}, unavailable: true}; }
}

const styles = `
.sq-reading-plan {font:14px/1.45 system-ui,sans-serif;overflow-wrap:anywhere;margin:8px 0 12px;color:var(--ink,#19283f)}
.sq-reading-plan .sq-dash-head {gap:6px}
.sq-reading-plan .sq-dash-head button {flex-shrink:0;padding:8px}
.sq-reading-plan .sq-dash-head strong {margin-right:auto;font-size:19px}
@media(max-width:390px){.sq-reading-plan .sq-dash-head strong {font-size:16px}}
.sq-reading-plan .sq-plan-row {display:flex;align-items:center;flex-wrap:wrap;gap:6px 10px}
.sq-reading-plan p {font:inherit;color:#526074;margin:6px 0 10px}
.sq-reading-plan details {border-block:1px solid #dfe5ed;margin:12px 0}
.sq-reading-plan summary {cursor:pointer;padding:12px 0;font-weight:650}
.sq-reading-plan summary span {color:#526074;font-weight:500;white-space:nowrap}
.sq-reading-plan label {display:flex;gap:10px;align-items:center;cursor:pointer;min-height:42px;margin:0;padding:2px 8px;font:inherit}
.sq-reading-plan label.sq-plan-all {background:#f1f5fa;border-radius:6px;font-weight:650}
.sq-reading-plan input[type=checkbox] {appearance:auto;flex:none;position:static;margin:0;width:18px;height:18px;accent-color:var(--accent,#8e1537)}
.sq-reading-plan input:is([type=text],[type=date]) {box-sizing:border-box;width:100%;min-width:0;max-width:100%;min-height:40px;margin:4px 0;padding:6px 8px;font:16px system-ui;color:#19283f;background:white;border:1px solid #798899;border-radius:7px}
.sq-reading-plan label.sq-plan-title {display:block;padding:0;margin:14px 0 8px;font-weight:600}
.sq-reading-plan label.sq-plan-date {margin-left:28px;color:#526074;flex-wrap:wrap;gap:2px 8px;padding-bottom:8px}
.sq-reading-plan label.sq-plan-date input {width:10.5em}
.sq-reading-plan .sq-plan-preview {margin:10px 0;background:#f1f5fa;border-radius:8px;padding:12px}
.sq-reading-plan .sq-plan-preview ul {padding-left:18px;margin:8px 0;max-height:28dvh;overflow:auto}
.sq-reading-plan .sq-plan-preview time {white-space:nowrap}
.sq-reading-plan button {font:600 14px system-ui;min-height:42px;padding:8px 12px;color:var(--accent,#8e1537);background:white;border:1px solid #a9b4c5;border-radius:8px;cursor:pointer}
.sq-reading-plan .sq-plan-save {background:var(--accent,#8e1537);color:white;border-color:transparent}
.sq-reading-plan button:disabled {background:#eef1f5;color:#526074;cursor:not-allowed}
.sq-reading-plan :focus-visible {outline:2px solid #19283f;outline-offset:2px}
.sq-reading-plan [role=status]:not(:empty) {margin:8px 0;color:#526074}
.sq-reading-plan [hidden] {display:none!important}
`;

export function mountPlan(host, volume) {
  const chapters = catalog(volume);
  const name = 'Volume ' + volumes.get(volume).numeral;
  host.classList.add('sq-reading-plan');
  host.dataset.sqUi = '';
  host.dataset.socratiqIgnore = '';
  host.innerHTML = `
    <style>${styles}</style>
    <div class="sq-plan-row">
      <button type="button">Import plan</button>
      <input hidden type="file" accept=".json,application/json" aria-label="Choose plan file">
      <button type="button">Download plan</button>
    </div>
    <p>Share a JSON file with the course title, selected chapters and optional due dates. Your profile and progress stay private.</p>
    <section class="sq-plan-preview" aria-label="Plan preview" hidden>
      <strong></strong><ul></ul>
      <p>Use this plan to replace your draft. Your saved plan stays unchanged until you save.</p>
      <div class="sq-plan-row"><button type="button">Use this plan</button><button type="button">Cancel import</button></div>
    </section>
    <label class="sq-plan-title">Course title (optional)<input type="text" maxlength="${titleLimit}" autocomplete="off"></label>
    <p>Select a chapter to add a due date. Reports include all saved activity for the selected chapters, regardless of term dates.</p>
    <div class="sq-plan-row"><button type="button" class="sq-plan-save">Save plan</button>
      <button type="button">Clear selection</button><button type="button" hidden>Reload plan</button></div>
    <div role="status"></div>
    <details open><summary>${name} · <span></span></summary><div role="group" aria-label="${name}"></div></details>`;
  const [choose, download, use, cancel, save, clear, reload] = host.querySelectorAll('button');
  const file = host.querySelector('input[type=file]');
  const title = host.querySelector('input[type=text]');
  const preview = host.querySelector('.sq-plan-preview');
  const books = host.querySelector('[role=group]');
  const status = host.querySelector('[role=status]');
  const total = host.querySelector('summary span');
  const tell = message => { status.textContent = message; };

  function checkbox(text) {
    const label = document.createElement('label');
    const input = document.createElement('input');
    input.type = 'checkbox';
    label.append(input, text);
    books.append(label);
    return input;
  }
  const all = checkbox('Select all of ' + name);
  all.parentElement.className = 'sq-plan-all';
  const rows = chapters.map(chapter => {
    const box = checkbox(chapter.title);
    const label = document.createElement('label');
    label.className = 'sq-plan-date';
    const date = document.createElement('input');
    date.type = 'date';
    date.min = '0001-01-01';
    date.max = '9999-12-31';
    date.setAttribute('aria-label', 'Due date for ' + chapter.title);
    label.append('Due date', date);
    books.append(label);
    return {box, date, path: chapter.path};
  });

  const selected = () => rows.filter(row => row.box.checked);
  const read = () => selected().map(row => row.path);
  const course = () => ({title: title.value.trim(),
    due: Object.fromEntries(selected().filter(row => row.date.value).map(row => [row.path, row.date.value]))});
  function update() {
    const n = read().length;
    total.textContent = n + (n === 1 ? ' chapter selected' : ' chapters selected');
    all.checked = n === rows.length;
    all.indeterminate = n > 0 && !all.checked;
    download.disabled = !n;
    for (const {box, date} of rows) date.parentElement.hidden = !box.checked;
  }
  function select(data) {
    title.value = data.title;
    for (const row of rows) {
      row.box.checked = data.paths.includes(row.path);
      row.date.value = data.due[row.path] || '';
    }
    update();
  }
  let revision, edited = false;
  function conflict() {
    tell('The saved plan changed in another tab. Reload plan to discard your edits before saving.');
    reload.hidden = false;
    save.disabled = true;
  }
  const unchanged = state => state.raw === revision?.raw && state.legacy === revision?.legacy;
  function refresh() {
    let state;
    try { state = snapshot(volume); }
    catch { tell('Browser storage unavailable. You can still download your plan.'); return; }
    if (unchanged(state)) return;
    if (edited) return conflict();
    revision = state;
    try {
      select(decode(state, volume));
      tell('');
    } catch {
      select({title: '', paths: [], due: {}});
      tell('Could not read the saved plan. Choose chapters to create a new plan.');
    }
  }
  function changed() {
    edited = true;
    update();
    if (reload.hidden) tell('Unsaved changes. Save plan to remember them in this browser.');
  }
  all.onchange = () => { for (const row of rows) row.box.checked = all.checked; };
  books.onchange = title.oninput = changed;
  clear.onclick = () => {
    select({title: '', paths: [], due: {}});
    changed();
  };
  reload.onclick = () => {
    edited = save.disabled = false;
    revision = undefined;
    reload.hidden = true;
    refresh();
    save.focus();
  };

  function serialize() {
    for (const {date} of selected()) if (!date.reportValidity()) return;
    try { return encodeCourse(volume, read(), course(), true); }
    catch { tell('Check the course title and due dates.'); }
  }
  save.onclick = async () => {
    const before = revision;
    const raw = serialize();
    if (!raw) return;
    try {
      await withProgressLock(() => {
        if (!host.isConnected) return;
        if (revision !== before || !unchanged(snapshot(volume))) return conflict();
        localStorage.setItem(planKey(volume), raw);
        revision = {raw, legacy: null};
        if (raw !== serialize()) return;
        edited = false;
        tell(read().length ? 'Plan saved in this browser.' : 'Saved plan cleared.');
        status.scrollIntoView({block:'nearest'});
      });
    } catch { tell('Could not save the plan. You can still download it.'); }
  };
  download.onclick = () => {
    const raw = serialize();
    if (!raw || !read().length) return;
    const link = document.createElement('a');
    link.href = URL.createObjectURL(new Blob([raw], {type:'application/json'}));
    link.download = 'mlsysbook-' + volume + '-plan.json';
    setTimeout(() => URL.revokeObjectURL(link.href), 60000);
    link.click();
    tell('Check your downloads for the plan file.');
  };

  let pending, request = 0;
  choose.onclick = () => file.click();
  file.onchange = async () => {
    const current = ++request;
    const picked = file.files[0];
    file.value = '';
    if (!picked) return;
    preview.hidden = true;
    try {
      if (picked.size > maxPlanBytes) throw new Error();
      const data = parseCourse(await picked.text(), volume);
      if (request !== current) return;
      pending = data;
      preview.querySelector('strong').textContent = data.title || name + ' reading plan';
      const list = preview.querySelector('ul');
      list.replaceChildren();
      for (const {path, title} of chapters) {
        if (!data.paths.includes(path)) continue;
        const item = document.createElement('li');
        item.textContent = title;
        if (data.due[path]) {
          const date = document.createElement('time');
          date.dateTime = data.due[path];
          date.textContent = 'Due ' + data.due[path];
          item.append(' · ', date);
        }
        list.append(item);
      }
      preview.hidden = false;
      list.tabIndex = list.scrollHeight > list.clientHeight ? 0 : -1;
      preview.scrollIntoView({block: 'start'});
      (list.tabIndex === 0 ? list : use).focus({preventScroll:true});
    } catch {
      if (request === current) tell('Cannot import this plan. Choose a valid ' + name + ' JSON plan file.');
    }
  };
  cancel.onclick = () => {
    preview.hidden = true;
    choose.focus();
  };
  use.onclick = () => {
    preview.hidden = true;
    select(pending);
    changed();
    title.focus();
  };
  update();
  refresh();
  return {refresh, save, get dirty() { return edited; }};
}
