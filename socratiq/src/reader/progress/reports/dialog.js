import {activityChanged} from '../storage-keys.mjs';
import {chapterAt} from '../collection.mjs';
import {buildReport} from './model.mjs';
import {mountProfile} from './profile.js';
import {mountPlan} from './plan.js';
import {planChanged, savedCourse} from './plan-store.mjs';
import {preview, previewStyles, printReport} from './preview.js';

const styles = `
.sq-report .sq-report-filter:not([hidden]) {display:block;font:600 14px system-ui;margin:0 0 12px;cursor:pointer}
.sq-report .sq-report-filter input {width:18px;height:18px;vertical-align:middle;accent-color:var(--accent)}
.sq-report .sq-report-scope {display:block;font:600 14px system-ui}
.sq-report select {display:block;font:inherit;color:var(--ink);background:white;border:1px solid #aab5c5;
  border-radius:8px;width:100%;height:44px;margin:6px 0 14px;padding:4px 10px}
.sq-report .sq-report-actions {display:flex;gap:10px;flex-wrap:wrap;margin:12px 0 6px}
.sq-report .sq-report-actions button {min-height:44px}
.sq-report .sq-report-actions button:first-child:enabled {background:var(--accent);color:white;border-color:transparent}
.sq-report .sq-report-caption {font-size:13px;color:var(--muted);margin:6px 0}
.sq-report .sq-report-status:not(:empty) {padding:10px 0}
.sq-report .sq-preview {margin-top:14px;padding-top:8px;border-top:1px solid var(--line)}
`;

// A plan edits the course syllabus. A report reads only the saved selection
// and never writes to it or opens the plan editor behind the learner's back.
export function mountReports(options) {
  const {panel, ui, volume, updateOverview} = options;
  const row = ui('div', 'sq-course-actions');
  row.append(ui('style', '', `
    .sq-panel .sq-course-actions {display:grid;grid-template-columns:1fr 1fr;gap:8px;margin:10px 0 16px}
    .sq-panel .sq-course-actions button {padding:7px 4px;min-height:44px}
    .sq-panel .sq-course-actions .sq-report-open:enabled {background:var(--accent);color:white;border-color:transparent}
  `));
  for (const kind of ['plan', 'report']) {
    const title = kind === 'plan' ? 'Reading plan' : 'Reading report';
    const trigger = ui('button', 'sq-dash-btn sq-' + kind + '-open', title);
    trigger.setAttribute('aria-haspopup', 'dialog');
    row.append(trigger);
    trigger.onclick = () => {
      const dialog = ui('dialog', 'sq-panel sq-' + kind);
      dialog.setAttribute('aria-label', title);
      const head = ui('div', 'sq-dash-head sq-dash-row');
      const close = ui('button', 'sq-dash-btn', 'Close');
      close.onclick = () => dialog.close();
      head.append(ui('strong', '', title), close);
      dialog.append(head);
      document.body.append(dialog);
      const host = ui('div', '');
      dialog.append(host);
      const controller = new AbortController();
      const {signal} = controller;
      dialog.onclose = () => {
        controller.abort();
        dialog.remove();
        if (kind === 'plan') updateOverview();
        if (trigger.isConnected) trigger.focus({preventScroll:true});
      };
      if (kind === 'plan') {
        const editor = mountPlan(host, volume);
        host.prepend(head);
        head.insertBefore(editor.save, close);
        const discard = () => !editor.dirty || confirm('Discard unsaved changes to this reading plan?');
        close.onclick = () => { if (discard()) dialog.close(); };
        dialog.oncancel = event => { if (!discard()) event.preventDefault(); };
        window.addEventListener('storage', event => {
          if (planChanged(event.key, volume)) editor.refresh();
        }, {signal});
      } else {
        mountReport({...options, dialog, signal});
      }
      dialog.showModal();
    };
  }
  panel.append(row);
  const changed = event => { if (planChanged(event.key, volume)) updateOverview(); };
  window.addEventListener('storage', changed);
  panel.addEventListener('close', () => window.removeEventListener('storage', changed), {once:true});
}

function mountReport({volume, ledger, entries, reportPDF, ui, dialog, signal}) {
  const label = ui('label', 'sq-report-scope', 'Report scope');
  const scope = ui('select', '');
  scope.setAttribute('aria-label', 'Report scope');
  if (entries.length && chapterAt(volume, location.pathname)) scope.add(new Option('This chapter', 'chapter'));
  scope.add(new Option('This volume', 'volume'));
  label.append(scope);
  const selection = ui('label', 'sq-report-filter');
  const assigned = ui('input', '');
  assigned.type = 'checkbox';
  const initial = savedCourse(volume);
  assigned.checked = !!initial.unavailable || initial.paths.length > 0;
  let explicitAll = false;
  const hint = ui('span', 'sq-report-caption');
  selection.append(assigned, ' Assigned chapters only', hint);
  const fields = ui('div', '');
  const actions = ui('div', 'sq-report-actions');
  const download = ui('button', 'sq-dash-btn', 'Download PDF');
  const print = ui('button', 'sq-dash-btn', 'Print');
  actions.append(download, print);
  const status = ui('div', 'sq-report-status');
  status.setAttribute('role', 'status');
  const contents = ui('div', '');
  dialog.append(ui('style', '', styles + previewStyles), label, selection, fields,
    actions, ui('div', 'sq-report-caption', 'Self-reported activity. Your entries appear in this report only. Submit the file yourself.'),
    status, contents);
  document.body.append(dialog);
  let busy = false, revision = 0;
  const profile = mountProfile(fields, invalidate, volume);
  function invalidate() { revision++; status.textContent = ''; }
  function snapshot(course = savedCourse(volume)) {
    const chapter = scope.value === 'chapter';
    const plan = chapter || assigned.checked ? course.paths : [];
    // An externally cleared plan must never silently expose the full book.
    if (!chapter && assigned.checked && !plan.length) return null;
    return buildReport({volume, ledger, entries, scope: scope.value, plan,
      course: plan.length ? course : undefined});
  }
  let displayed;
  // Storage events can be queued behind a click. Export only the report the
  // learner saw, and require another click if its content changed.
  function reviewedReport() {
    if (JSON.stringify(displayed) === JSON.stringify(snapshot())) return displayed;
    refresh();
    status.textContent = 'Report changed. Review the updated preview and try again.';
    return null;
  }
  function refresh() {
    invalidate();
    selection.hidden = scope.value !== 'volume';
    const course = savedCourse(volume);
    const count = course.paths.length;
    if (!explicitAll && (course.unavailable || count)) assigned.checked = true;
    hint.textContent = course.unavailable ? ' · Saved plan unavailable.' : count ? ' · ' + count + ' selected' : ' · Choose chapters in Reading plan.';
    displayed = snapshot(course);
    contents.replaceChildren(displayed ? preview(displayed, ui) : ui('p', '',
      (course.unavailable ? 'Saved plan unavailable. ' : 'No assigned chapters. ') + 'Close this report and open Reading plan, or uncheck Assigned chapters only to include the whole book.'));
    download.disabled = busy || !displayed;
    print.disabled = !displayed;
  }
  scope.onchange = refresh;
  assigned.onchange = () => {
    explicitAll = !assigned.checked;
    refresh();
  };
  print.onclick = () => {
    const report = reviewedReport();
    if (!report) return;
    try { printReport(report, profile.read(), ui); }
    catch { status.textContent = 'Printing unavailable. Try Download PDF.'; }
  };
  download.onclick = async () => {
    const report = reviewedReport();
    if (!report || busy) return;
    const requested = revision;
    busy = download.disabled = true;
    status.textContent = 'Preparing PDF…';
    try {
      const blob = await reportPDF(report, profile.read());
      if (!dialog.open) return;
      if (requested !== revision || !reviewedReport()) {
        status.textContent = 'Report changed. Review your details and download again.';
        return;
      }
      const link = ui('a', '');
      link.download = 'mlsysbook-' + report.scope + '-' + Date.now() + '.pdf';
      link.href = URL.createObjectURL(blob);
      setTimeout(() => URL.revokeObjectURL(link.href), 60000);
      link.click();
      status.textContent = 'Download requested. Check your downloads before submitting.';
    } catch (error) {
      status.textContent = error?.cause === 'study-version'
        ? 'Study tools were updated since this tab opened. Reload the page to download a PDF, or use Print.'
        : 'PDF unavailable. Try Print and choose Save as PDF, or reconnect and try again.';
    } finally {
      busy = false;
      download.disabled = !displayed;
    }
  };
  window.addEventListener('storage', ({key}) => {
    if (planChanged(key, volume) || activityChanged(key, volume)) refresh();
  }, {signal});
  refresh();
}
