import {chapterAt} from '../collection.mjs';
import {buildReport} from './model.mjs';
import {mountProfile} from './profile.js';
import {mountPlan, planKey, savedPlan} from './plan.js';
import {preview, previewStyles, printReport} from './preview.js';

const styles = `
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

// Keep the semester summary on the dashboard, separate from public awards.
export function mountReports(options) {
  const {panel, ui} = options;
  const row = ui('div', 'sq-dash-row sq-dash-note');
  const report = ui('button', 'sq-dash-btn sq-report-open', 'Reading report');
  const plan = ui('button', 'sq-dash-btn sq-plan-open');
  plan.style.cssText = 'text-align:left;flex:1;border:none;padding:4px;font-size:13px';
  const help = ui('span', '', 'Profile, reading plan and PDF');
  row.append(report, help, plan);
  panel.append(row);
  for (const trigger of [report, plan]) {
    trigger.setAttribute('aria-haspopup', 'dialog');
    trigger.onclick = () => openReport({...options, trigger, showPlan: trigger === plan, update});
  }
  function update() {
    const paths = savedPlan();
    const saved = paths.length && buildReport({...options, scope:'plan', plan:paths});
    plan.hidden = !saved;
    help.hidden = Boolean(saved);
    if (!saved) return;
    const label = saved.complete === null ? 'Plan unavailable' : saved.complete + ' of ' + saved.total + (saved.total === 1 ? ' badge' : ' badges');
    plan.textContent = 'Reading plan · ' + label;
    if (saved.complete !== null) {
      const bar = ui('progress', '');
      bar.setAttribute('aria-hidden','true');
      bar.style.cssText = 'display:block;width:100%;height:8px;accent-color:var(--accent);margin-top:4px';
      bar.max = saved.total;
      bar.value = saved.complete;
      plan.append(bar);
    }
  }
  const changed = event => { if (event.key === planKey) update(); };
  window.addEventListener('storage', changed);
  panel.addEventListener('close', () => window.removeEventListener('storage', changed), {once:true});
  update();
  return update;
}

function openReport({volume, ledger, entries, reportPDF, ui, trigger, showPlan, update}) {
  const dialog = ui('dialog', 'sq-panel sq-report');
  dialog.setAttribute('aria-label', 'Reading report');
  const head = ui('div', 'sq-dash-head sq-dash-row');
  const close = ui('button', 'sq-dash-btn', 'Close');
  close.onclick = () => dialog.close();
  head.append(ui('strong', '', 'Reading report'), close);
  const label = ui('label', 'sq-report-scope', 'Report scope');
  const scope = ui('select', '');
  scope.setAttribute('aria-label', 'Report scope');
  if (entries.length && chapterAt(volume, location.pathname)) scope.add(new Option('This chapter', 'chapter'));
  scope.add(new Option('This volume', 'volume'));
  scope.add(new Option('Reading plan · selected chapters', 'plan'));
  scope.add(new Option('All volumes', 'series'));
  if (showPlan) scope.value = 'plan';
  label.append(scope);
  const selection = ui('div', 'sq-reading-plan');
  const fields = ui('div', '');
  const actions = ui('div', 'sq-report-actions');
  const download = ui('button', 'sq-dash-btn', 'Download PDF');
  const print = ui('button', 'sq-dash-btn', 'Print');
  actions.append(download, print);
  const status = ui('div', 'sq-report-status');
  status.setAttribute('role', 'status');
  const contents = ui('div', '');
  dialog.append(ui('style', '', styles + previewStyles), head, label, selection, fields,
    actions, ui('div', 'sq-report-caption', 'Self-reported activity. Your entries appear in this report only. Submit the file yourself.'),
    status, contents);
  document.body.append(dialog);
  let busy = false, revision = 0;
  const profile = mountProfile(fields, invalidate);
  const plan = mountPlan(selection, refresh);
  function invalidate() { revision++; status.textContent = ''; }
  function snapshot() {
    return buildReport({volume, ledger, entries, scope: scope.value, plan: plan.read()});
  }
  function refresh() {
    invalidate();
    selection.hidden = scope.value !== 'plan';
    const current = snapshot();
    contents.replaceChildren(preview(current, ui));
    download.disabled = busy || !current;
    print.disabled = !current;
  }
  scope.onchange = refresh;
  print.onclick = () => {
    try { printReport(snapshot(), profile.read(), ui); }
    catch { status.textContent = 'Printing unavailable. Try Download PDF.'; }
  };
  download.onclick = async () => {
    const report = snapshot();
    if (!report || busy) return;
    const requested = revision;
    busy = download.disabled = true;
    status.textContent = 'Preparing PDF…';
    try {
      const blob = await reportPDF(report, profile.read());
      if (!dialog.open) return;
      if (requested !== revision) {
        status.textContent = 'Report changed. Review your details and download again.';
        return;
      }
      const link = ui('a', '');
      link.download = 'mlsysbook-' + report.scope + '-' + Date.now() + '.pdf';
      link.href = URL.createObjectURL(blob);
      setTimeout(() => URL.revokeObjectURL(link.href), 60000);
      link.click();
      status.textContent = 'Download requested. Check your downloads before submitting.';
    } catch {
      status.textContent = 'PDF unavailable. Try Print and choose Save as PDF, or reconnect and try again.';
    } finally {
      busy = false;
      download.disabled = !snapshot();
    }
  };
  function changed(event) {
    if (!event.key || event.key === planKey) {
      plan.refresh();
      refresh();
    } else if (/^socratiq_(ledger|awards)_v1:/.test(event.key)) refresh();
  }
  window.addEventListener('storage', changed);
  dialog.onclose = () => {
    window.removeEventListener('storage', changed);
    dialog.remove();
    update();
    if (trigger.isConnected) trigger.focus({preventScroll:true});
  };
  refresh();
  dialog.showModal();
}
