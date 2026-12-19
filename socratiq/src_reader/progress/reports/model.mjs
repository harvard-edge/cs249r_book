import {catalog, volumes} from '../catalog.mjs';
import {chapterAt} from '../collection.mjs';
import {createLedger, needsReview} from '../ledger.mjs';

const seriesColor = '#19283f';
const practiceNote = 'Practice counts distinct prompts, including self-assessed recall and incorrect attempts.';
const badgeNote = 'Chapter badges stay earned if sections are later marked unread. Section counts reflect current marks.';

// Use only the live, public heading. Never substitute a saved or imported
// title, chapter key, link or the contents of a learner's answer.
function heading(title, index) {
  const label = typeof title === 'string' && title.replace(/\s+/g, ' ').trim();
  if (!label || /\/\/|www\.|\b(?:mailto|javascript|data):\S|\/vol\d+\/|\?\S|[&#]\S+=|#sec-|<[^>]+>/i.test(label)) {
    return 'Section ' + (index + 1);
  }
  return label;
}

function chapterReport(book, ledger, entries, path) {
  const pathname = path.split(/[?#]/, 1)[0];
  const chapter = chapterAt(book, pathname);
  if (!chapter || !entries.length) return null;
  const {numeral, color} = volumes.get(book);
  const number = catalog(book).indexOf(chapter) + 1;
  const rows = [];
  const seen = new Set();
  let read = 0, attempted = 0, review = 0;
  for (const {key, title, items} of entries) {
    // Reject a mixed or ambiguous list instead of publishing a partial chapter.
    if (seen.has(key) || !key.startsWith(pathname + '#sec-')) return null;
    seen.add(key);
    const {read: complete, answers} = ledger.get(key);
    const prompts = [...new Set(items)];
    const tried = prompts.filter(id => ledger.attempted(key, id)).length;
    const pending = prompts.filter(id => needsReview(answers[id])).length;
    if (complete) read++;
    attempted += tried;
    review += pending;
    const detail = prompts.length ? tried + ' of ' + prompts.length + ' practiced' : '';
    rows.push({title: heading(title, rows.length), status: complete ? 'Read' : 'Unread',
      detail: detail + (pending ? ' · ' + pending + ' to review' : ''), complete});
  }
  const notes = [practiceNote];
  if (!ledger.persistent) notes.unshift('Saved history unavailable. This chapter shows only the activity available on this page.');
  return {
    scope: 'chapter', title: chapter.title, subtitle: 'Volume ' + numeral + ' · Chapter ' + number, color,
    complete: read, total: rows.length, read, attempted, review, notes,
    groups: [{title: 'Sections', color, complete: read, total: rows.length, rows}],
  };
}

function chapterRow(title, badge, activity) {
  const {read, attempted, review} = activity;
  const detail = [];
  if (read || badge) detail.push(read + (read === 1 ? ' section read' : ' sections read'));
  if (attempted) detail.push(attempted + (attempted === 1 ? ' prompt tried' : ' prompts tried'));
  if (review) detail.push(review + ' to review');
  if (badge?.practiced) detail.push('Practiced');
  if (badge?.revisited) detail.push('Revisited');
  const status = badge ? 'Badge earned' : detail.length ? 'In progress' : 'No badge';
  return {title, status, detail: detail.join(' · '), complete: Boolean(badge)};
}

// The catalog fixes the scope before other ledgers are opened. Only a chapter
// page knows its full section list, so broader reports count recorded badges.
export function buildReport({volume, ledger, entries = [], scope, path = globalThis.location?.pathname ?? '',
  plan = [], open = createLedger}) {
  const book = volumes.get(volume);
  if (!book) return null;
  if (scope === 'chapter') return chapterReport(volume, ledger, entries, path);
  if (!['volume', 'series', 'plan'].includes(scope)) return null;
  const selected = scope === 'plan' ? new Set(Array.isArray(plan) ? plan : []) : null;
  const groups = [];
  let total = 0, complete = 0, read = 0, attempted = 0, review = 0;
  for (const [key, {title, numeral, color}] of volumes) {
    if (scope === 'volume' && key !== volume) continue;
    const chapters = catalog(key).filter(chapter => !selected || selected.has(chapter.path));
    if (!chapters.length) continue;
    const reader = key === volume ? ledger : open(key);
    const activity = reader.chapterActivity();
    const awards = new Map(reader.chapterAwards().map(stamp => [chapterAt(key, stamp.path), stamp]));
    const rows = chapters.map(chapter => {
      if (!reader.persistent) return {title: chapter.title, status: 'Unavailable', detail: '', complete: null};
      const counts = activity.get(chapter.path) ?? {read: 0, attempted: 0, review: 0};
      read += counts.read;
      attempted += counts.attempted;
      review += counts.review;
      return chapterRow(chapter.title, awards.get(chapter), counts);
    });
    const earned = rows.filter(row => row.complete).length;
    total += rows.length;
    complete += earned;
    groups.push({title: scope === 'volume' ? 'Chapter badges' : 'Volume ' + numeral + ' · ' + title,
      color, complete: reader.persistent ? earned : null, total: rows.length, rows});
  }
  if (!groups.length) return null;
  const notes = [badgeNote, practiceNote];
  if (groups.some(group => group.complete === null)) {
    complete = read = attempted = review = null;
    notes.unshift('Some saved activity is unavailable. Overall activity counts are omitted.');
  }
  const title = selected ? 'Reading plan' : scope === 'volume' ? book.title : 'Machine Learning Systems';
  const subtitle = selected ? 'Selected chapters · All saved activity'
    : scope === 'volume' ? 'Volume ' + book.numeral : 'All volumes · Chapter badges';
  return {scope, title, subtitle, color: scope === 'volume' ? book.color : seriesColor,
    complete, total, read, attempted, review, groups, notes};
}
