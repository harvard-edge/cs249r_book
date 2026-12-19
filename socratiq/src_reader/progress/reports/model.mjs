import {catalog, volumes} from '../catalog.mjs';
import {chapterAt} from '../collection.mjs';
import {needsReview} from '../ledger.mjs';

const practiceNote = 'Practice counts distinct prompts, including self-assessed recall and incorrect attempts.';
const badgeNote = 'Chapter badges stay earned if sections are later marked unread. Section counts reflect current marks.';

// Use only the live, public heading. Never substitute a saved or imported
// title, chapter key, link or the contents of a learner's answer.
function heading(title, fallback) {
  const label = typeof title === 'string' && title.replace(/\s+/g, ' ').trim();
  if (!label || /\/\/|www\.|\b(?:mailto|javascript|data):\S|\/vol\d+\/|\?\S|[&#]\S+=|#sec-|<[^>]+>/i.test(label)) {
    return fallback;
  }
  return label;
}

// Preserve the recorded calendar date across time zones. Older awards have no date.
function date(value) {
  if (typeof value !== 'string' || !/^(?!0000)\d{4}-\d{2}-\d{2}$/.test(value)) return;
  const parsed = new Date(value + 'T00:00:00Z');
  if (Number.isFinite(+parsed) && parsed.toISOString().slice(0, 10) === value) return value;
}

function dates(stamp, deadline) {
  const completedOn = date(stamp?.completedOn), due = date(deadline);
  return {...(completedOn && {completedOn}), ...(due && {due})};
}

function courseLabel(course) {
  const courseTitle = heading(course?.title, '');
  return courseTitle ? {courseTitle} : {};
}

function chapterReport(book, ledger, entries, path, selected, course) {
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
    rows.push({title: heading(title, 'Section ' + (rows.length + 1)), status: complete ? 'Read' : 'Unread',
      detail: detail + (pending ? ' · ' + pending + ' to review' : ''), complete});
  }
  const stamp = ledger.chapterAwards().find(award => chapterAt(book, award.path) === chapter);
  const assigned = selected?.has(chapter.path) ? course : null;
  const notes = stamp ? [badgeNote, practiceNote] : [practiceNote];
  if (!ledger.persistent) notes.unshift('Saved history unavailable. This chapter shows only the activity available on this page.');
  return {
    scope: 'chapter', title: chapter.title, subtitle: 'Volume ' + numeral + ' · Chapter ' + number, color,
    ...courseLabel(assigned), ...dates(stamp, assigned?.due?.[chapter.path]),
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
  return {title, status, detail: detail.join(' · '), complete: Boolean(badge),
    counts: {read, attempted, review}, practiced: !!badge?.practiced, revisited: !!badge?.revisited};
}

// A plan filters this volume's catalog. Never broaden an unrecognized
// selection or inspect activity in another volume to fill a report.
export function buildReport({volume, ledger, entries = [], scope, path = globalThis.location?.pathname ?? '',
  plan = [], course}) {
  const book = volumes.get(volume);
  if (!book || !Array.isArray(plan)) return null;
  const selected = plan.length ? new Set(plan) : null;
  if (scope === 'chapter') return chapterReport(volume, ledger, entries, path, selected, course);
  if (scope !== 'volume') return null;
  const chapters = catalog(volume).filter(chapter => !selected || selected.has(chapter.path));
  if (!chapters.length) return null;

  const activity = ledger.chapterActivity();
  const awards = new Map(ledger.chapterAwards().map(stamp => [chapterAt(volume, stamp.path), stamp]));
  const assigned = selected ? course : null;
  let read = 0, attempted = 0, review = 0;
  const rows = chapters.map(chapter => {
    const deadline = assigned?.due?.[chapter.path];
    if (!ledger.persistent) return {title: chapter.title, status: 'Unavailable', detail: '',
      complete: null, ...dates(null, deadline)};
    const counts = activity.get(chapter.path) ?? {read: 0, attempted: 0, review: 0};
    read += counts.read;
    attempted += counts.attempted;
    review += counts.review;
    const badge = awards.get(chapter);
    return {...chapterRow(chapter.title, badge, counts), ...dates(badge, deadline)};
  });
  const notes = [badgeNote, practiceNote];
  const total = rows.length, complete = ledger.persistent ? rows.filter(row => row.complete).length : null;
  if (!ledger.persistent) {
    read = attempted = review = null;
    notes.unshift('Saved activity is unavailable. Activity counts are omitted.');
  }
  const subtitle = 'Volume ' + book.numeral + (selected ? ' · Selected chapters' : '');
  const color = book.color;
  return {scope, title: book.title, subtitle, color, ...courseLabel(assigned),
    complete, total, read, attempted, review, notes,
    groups: [{title: 'Chapter badges', color, complete, total, rows}]};
}
