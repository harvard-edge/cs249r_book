// The preview and the print fallback share the same text and ordering.
// All content, including imported book headings, stays in text nodes.
export const previewStyles = `
.sq-preview {font:14px/1.45 system-ui;color:#19283f;overflow-wrap:anywhere}
.sq-preview h3 {font:700 20px/1.2 system-ui;color:inherit;margin:6px 0}
.sq-preview p {font:inherit;color:#526074;margin:6px 0}
.sq-preview progress {display:block;width:100%;height:12px;accent-color:var(--book);margin:6px 0}
.sq-preview .sq-report-group {margin-top:16px;padding-left:9px;border-left:4px solid var(--book);break-after:avoid}
.sq-preview ul {padding:0;margin:6px 0 14px}
.sq-preview li {display:grid;grid-template-columns:minmax(0,1fr) auto;gap:1px 10px;border-bottom:1px solid #dfe5ed;padding:8px 0;break-inside:avoid}
.sq-preview li small {font-size:13px;color:#526074;grid-column:1/-1}
.sq-preview li span {font-size:13px;font-weight:600}
.sq-preview li span[data-done] {color:var(--book)}
`;

export function preview(report, ui) {
  const panel = ui('section', 'sq-preview');
  if (!report) {
    panel.textContent = 'Select chapters to preview your report.';
    return panel;
  }
  panel.style.setProperty('--book', report.color);
  const unit = report.scope === 'chapter' ? 'sections read' : 'chapter badges';
  panel.append(ui('p', '', report.subtitle), ui('h3', '', report.title));
  if (report.complete !== null) {
    const bar = ui('progress', '');
    bar.max = report.total;
    bar.value = report.complete;
    bar.setAttribute('aria-label', unit);
    panel.append(bar, ui('strong', '', report.complete + ' of ' + report.total + ' ' + unit));
    const counts = report.scope === 'chapter' ? [] : [report.read + ' sections read'];
    counts.push(report.attempted + ' practiced', report.review + ' to review');
    panel.append(ui('p', '', counts.join(' · ')));
  }
  for (const group of report.groups) {
    const count = group.complete === null ? 'Unavailable' : group.complete + ' / ' + group.total;
    const header = ui('div', 'sq-report-group', group.title + ' · ' + count);
    const list = ui('ul', '');
    for (const el of [header, list]) el.style.setProperty('--book', group.color);
    for (const row of group.rows) {
      const item = ui('li', '');
      const status = ui('span', '', (row.complete ? '✓ ' : '') + row.status);
      if (row.complete) status.dataset.done = '';
      item.append(ui('b', '', row.title), status);
      if (row.detail) item.append(ui('small', '', row.detail));
      list.append(item);
    }
    panel.append(header, list);
  }
  for (const note of report.notes) panel.append(ui('p', '', note));
  return panel;
}

// Print only the approved snapshot, never the book, a hidden form or other tabs.
export function printReport(report, identity, ui) {
  const frame = ui('iframe', '');
  frame.title = 'Reading report print view';
  frame.style.cssText = 'position:fixed;left:-10000px;top:0;border:0;width:800px;height:1px';
  document.body.append(frame);
  try {
    const doc = frame.contentDocument;
    doc.title = 'Reading report';
    doc.head.append(ui('style', '', previewStyles));
    doc.body.append(ui('strong', '', 'Machine Learning Systems · Self-reported reading'));
    for (const [label, value] of [['Name',identity.name],['Course',identity.course],['Student ID',identity.studentId]]) {
      if (value) doc.body.append(ui('div', '', label + ' · ' + value));
    }
    doc.body.append(ui('div', '', 'Generated ' + new Date().toLocaleDateString()), preview(report, ui));
    frame.contentWindow.addEventListener('afterprint', () => frame.remove(), {once:true});
    frame.contentWindow.print();
  } finally {
    // Some viewers omit afterprint even when the user cancels.
    setTimeout(() => frame.remove(), 60000);
  }
}
