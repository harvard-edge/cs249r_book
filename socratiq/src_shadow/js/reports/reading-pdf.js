// Builds the chapter or volume progress report as a PDF, from the report data prepared
// in src_reader/progress/reports. The reader loads it through index.js.

import {jsPDF} from 'jspdf';

const ink = '#16263c', muted = '#495e73', border = '#d6dfe8';
const clean = value => String(value ?? '').normalize().replace(/\s+/g, ' ').trim();
const number = n => n == null ? '—' : n.toLocaleString('en-US');
const ratio = (n, total) => number(n) + ' / ' + number(total);
// Characters that the built-in PDF fonts can show.
const winAnsi = /^[\x20-\x7e\xa0-\xff€‚ƒ„…†‡ˆ‰Š‹ŒŽ‘’“”•–—˜™š›œžŸ]*$/;

// Keep ordinary PDF text selectable. For scripts outside the built-in fonts,
// let the browser shape a whole line using the device's fallback fonts.
function typography(doc) {
  let canvas;
  function context(size, bold) {
    canvas ??= document.createElement('canvas');
    const ctx = canvas.getContext('2d');
    ctx.font = (bold ? 'bold ' : '') + size + 'px system-ui, sans-serif';
    return ctx;
  }
  function font(size, bold) {
    doc.setFont('helvetica', bold ? 'bold' : 'normal').setFontSize(size);
  }
  function measure(text, size, bold) {
    if (!winAnsi.test(text)) return context(size, bold).measureText(text).width;
    font(size, bold);
    return doc.getTextWidth(text);
  }
  function wrap(value, width, size, bold = false) {
    const lines = [];
    let line = '';
    const fits = text => measure(text, size, bold) <= width - 4;
    for (const word of clean(value).split(' ')) {
      const next = line ? line + ' ' + word : word;
      if (fits(next)) { line = next; continue; }
      if (line) lines.push(line);
      line = word;
      if (!fits(line)) {
        line = '';
        const parts = new Intl.Segmenter().segment(word);
        for (const {segment} of parts) {
          if (line && !fits(line + segment)) { lines.push(line); line = ''; }
          line += segment;
        }
      }
    }
    if (line) lines.push(line);
    return lines;
  }
  function text(value, x, baseline, size, color = ink, bold = false, right = false) {
    if (!value) return;
    if (winAnsi.test(value)) {
      font(size, bold);
      doc.setTextColor(color).text(value, x, baseline, {align: right ? 'right' : 'left'});
      return;
    }
    const width = measure(value, size, bold);
    const scale = 4;
    canvas.width = Math.ceil((width + size) * scale);
    canvas.height = Math.ceil(size * 2 * scale);
    const ctx = context(size, bold);
    ctx.scale(scale, scale);
    ctx.fillStyle = color;
    ctx.fillText(value, size / 2, size * 1.4);
    doc.addImage(canvas.toDataURL('image/png'), 'PNG', x - size / 2 - (right ? width : 0),
      baseline - size * 1.4, canvas.width / scale, canvas.height / scale);
  }
  return {wrap, text};
}

// Returns the PDF as a Blob. profile holds the optional name, course and student ID.
export function reportPDF(report, profile = {}) {
  const doc = new jsPDF({unit: 'pt', format: 'a4', compress: true, putOnlyUsedFonts: true});
  const {wrap, text} = typography(doc);
  const {width, height} = doc.internal.pageSize;
  const left = 40, right = width - left, span = right - left, bottom = height - 63;
  const accent = report.color;
  const date = new Date().toLocaleDateString('en-US', {month: 'long', day: 'numeric', year: 'numeric'});
  const scope = {chapter: 'Chapter', volume: 'Volume'}[report.scope];
  const unit = report.scope === 'chapter' ? 'Sections complete' : 'Chapter badges';
  doc.setProperties({title: 'Machine Learning Systems | ' + scope + ' progress'});
  const rule = y => doc.setDrawColor(border).setLineWidth(.65).line(left, y, right, y);
  let y = 0;
  function startPage() {
    if (y) doc.addPage();
    doc.setFillColor(accent).rect(0, 0, width, 6, 'F');
    text('Machine Learning Systems', left, 36, 13, ink, true);
    text('Generated ' + date, right, 36, 9.5, muted, false, true);
    rule(48);
    y = 68;
    text('SOCRATIQ    /    ' + scope.toUpperCase() + ' PROGRESS', left, y, 9, accent, true);
    text('SELF-REPORTED', right, y, 9, muted, true, true);
    y += 12;
  }
  function block(lines, x, top, size, step, color, bold, rightAlign = false) {
    lines.forEach((line, i) => text(line, x, top + size + i * step, size, color, bold, rightAlign));
    return top + lines.length * step;
  }
  startPage();
  y = block(wrap(report.title, span, 24, true), left, y, 24, 29, ink, true);
  const summary = [report.subtitle, report.completedOn && 'First completed ' + report.completedOn,
    report.due && 'Due ' + report.due].filter(Boolean).join('   ·   ');
  y = block(wrap(summary, span, 11), left, y + 3, 11, 15, muted, false);
  if (report.courseTitle) {
    y = block(wrap('Course · ' + report.courseTitle, span, 11, true), left, y + 2, 11, 14, accent, true);
  }
  y += 12;

  const fields = [['Name', profile.name], [report.courseTitle ? 'Profile course' : 'Course', profile.course], ['Student ID', profile.studentId]]
    .filter(([, value]) => clean(value));
  if (fields.length) {
    const column = span / fields.length;
    const ends = fields.map(([label, value], index) => {
      const x = left + index * column;
      text(label.toUpperCase(), x, y + 8, 8, muted, true);
      return block(wrap(value, column - 10, 10.5, true), x, y + 12, 10.5, 14, ink, true);
    });
    y = Math.max(...ends) + 13;
  }

  const metrics = [[unit, ratio(report.complete, report.total)], ...(report.scope === 'chapter' ? [] : [['Sections read', number(report.read)]]),
    ['Prompts tried', number(report.attempted)], ['To review', number(report.review)]];
  doc.setFillColor('#f1f5f9').roundedRect(left, y, span, 69, 6, 6, 'F');
  metrics.forEach(([label, value], i) => {
    const x = left + 14 + (span - 12) * i / metrics.length;
    text(value, x, y + 26, 17, i ? ink : accent, true);
    text(label, x, y + 42, 9.5, muted);
  });
  const track = span - 28;
  doc.setFillColor('#d8e1ea').rect(left + 14, y + 53, track, 4, 'F');
  if (report.total > 0 && report.complete > 0) {
    doc.setFillColor(accent).rect(left + 14, y + 53, track * Math.min(1, report.complete / report.total), 4, 'F');
  }
  y += 80;

  const notes = report.notes.flatMap(note => wrap(note, span, 9.5));
  for (const group of report.groups) {
    const color = group.color || accent;
    const heading = wrap(group.title, span - 105, 12.5, true);
    const headHeight = Math.max(1, heading.length) * 16 + 14;
    function groupHeader(continued) {
      doc.setFillColor(color).rect(left, y + 3, 3, headHeight - 10, 'F');
      block(heading, left + 11, y + 3, 12.5, 16, color, true);
      text((continued ? 'cont.   ' : '') + ratio(group.complete, group.total), right, y + 15, 10, color, true, true);
      y += headHeight;
      rule(y);
    }
    function marker(done, offset = 12) {
      const cx = left + 7, cy = y + offset;
      if (done == null) { text('—', left + 2, cy + 3, 10, muted); return; }
      doc.setDrawColor(done ? color : '#91a1b1').setFillColor(color).setLineWidth(1);
      doc.circle(cx, cy, 5.8, done ? 'F' : 'S');
      if (done) doc.setDrawColor('#ffffff').setLineWidth(1.3)
        .line(cx - 3, cy, cx - .7, cy + 2.3).line(cx - .7, cy + 2.3, cx + 3.2, cy - 2.2);
    }
    if (report.scope === 'volume') {
      // Aligned counts and dates keep even a full volume on a single sheet
      // for ordinary profile lengths. A missing date is never a missed deadline.
      const due = group.rows.some(row => row.due);
      const completed = right - (due ? 68 : 0);
      const status = completed - 68;
      const review = status - 65;
      const tried = review - 41;
      const read = tried - 35;
      const titleWidth = read - left - 57;
      const positions = [read, tried, review, status, completed, right];
      function table(continued) {
        groupHeader(continued);
        text('Chapter', left + 22, y + 13, 9, muted, true);
        const labels = ['Read', 'Tried', 'Review', 'Status', 'Completed', due ? 'Due' : ''];
        labels.forEach((label, i) => text(label, positions[i], y + 13, 9, muted, true, true));
        y += 19;
        rule(y);
      }
      if (group.rows.some(row => row.practiced && row.revisited)) {
        notes.push('“Both” means the chapter badge earned the Practiced and Revisited upgrades.');
      }
      table(false);
      group.rows.forEach((row, index) => {
        const title = wrap(row.title, titleWidth, 10, true);
        const reserve = index === group.rows.length - 1 ? 32 + notes.length * 13 : 0;
        const rowHeight = 6 + title.length * 12;
        if (y + rowHeight + reserve > bottom) { startPage(); table(true); }
        marker(row.complete, 9.5);
        block(title, left + 22, y + 3, 10, 12, ink, true);
        const label = row.practiced && row.revisited ? 'Both' : row.practiced ? 'Practiced'
          : row.revisited ? 'Revisited' : row.complete ? 'Earned' : row.status;
        const values = [number(row.counts?.read), number(row.counts?.attempted), number(row.counts?.review),
          label, row.completedOn || '—', due ? row.due || '—' : ''];
        values.forEach((value, i) => text(value, positions[i], y + 13, 9, i === 3 && row.complete ? color : muted,
          i === 3 && row.complete, true));
        y += rowHeight;
        rule(y);
      });
      y += 10;
      continue;
    }
    if (!group.rows.length) {
      if (y + headHeight > bottom) startPage();
      groupHeader(false);
    }
    group.rows.forEach((row, index) => {
      // Keep the common chapter checklist on one sheet. Long practice
      // descriptions and non-chapter summaries get their own line.
      const inline = row.detail &&
        wrap(row.detail, 134, 9.5).length === 1 && wrap(row.status, 56, 9.5, true).length === 1;
      const title = wrap(row.title, span - (inline ? 238 : 154), 11, true);
      const status = wrap(row.status, 120, 9.5, true);
      const detail = inline ? [] : wrap(row.detail, span - 23, 9.5);
      const topLines = Math.max(1, title.length, status.length);
      const rowHeight = 9 + topLines * 14 + detail.length * 12;
      // Keep the last row with the explanatory notes where they fit.
      const last = group === report.groups.at(-1) && index === group.rows.length - 1;
      const reserve = last && notes.length ? 38 + Math.min(notes.length, 4) * 13 : 0;
      if (y + (index ? 0 : headHeight) + rowHeight + reserve > bottom) {
        startPage();
        groupHeader(index > 0);
      } else if (!index) groupHeader(false);
      marker(row.complete);
      // A long heading in the live book may exceed even an empty page.
      y += 5;
      if (inline) text(row.detail, right - 66, y + 10.5, 9.5, muted, false, true);
      for (let i = 0; i < topLines; i++) {
        if (y + 21 > bottom) { startPage(); groupHeader(true); y += 8; }
        text(title[i], left + 22, y + 11, 11, ink, true);
        text(status[i], right, y + 10.5, 9.5, row.complete ? color : muted, true, true);
        y += 14;
      }
      for (const line of detail) {
        if (y + 19 > bottom) { startPage(); groupHeader(true); y += 8; }
        text(line, left + 22, y + 9.5, 9.5, muted);
        y += 12;
      }
      y += 4;
      rule(y);
    });
    y += 10;
  }
  if (notes.length) {
    if (y + 22 + Math.min(notes.length, 4) * 13 > bottom) startPage();
    text('ABOUT THIS REPORT', left, y + 9, 9, accent, true);
    y += 16;
    for (const line of notes) {
      if (y + 13 > bottom) startPage();
      text(line, left, y + 10, 9.5, muted);
      y += 13;
    }
  }
  const pages = doc.getNumberOfPages();
  for (let page = 1; page <= pages; page++) {
    doc.setPage(page);
    rule(height - 46);
    text('SocratiQ   /   Self-reported learning activity', left, height - 28, 9, muted);
    text('Page ' + page + ' of ' + pages, right, height - 28, 9, ink, true, true);
  }
  return doc.output('blob');
}
