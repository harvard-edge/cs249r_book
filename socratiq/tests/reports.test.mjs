import test from 'node:test';
import assert from 'node:assert/strict';
import {buildReport} from '../src_reader/progress/reports/model.mjs';
import {catalog, volumes} from '../src_reader/progress/catalog.mjs';
import {createLedger} from '../src_reader/progress/ledger.mjs';

const serving = catalog('vol1').find(c => c.title === 'Model Serving');
const fabric = catalog('vol2').find(c => c.title === 'Network Fabrics');

function fixture() {
  const saved = new Map(), opened = [];
  let day = 1;
  const storage = {
    getItem: key => saved.get(key) ?? null,
    setItem: (key, value) => saved.set(key, value),
    removeItem: key => saved.delete(key),
  };
  const reader = volume => createLedger(volume, {storage, now: () => new Date(2026, 11, day)});
  const ledger = reader('vol1');
  function report(scope, options = {}) {
    return buildReport({volume: 'vol1', ledger, scope, path: serving.path,
      open: key => { opened.push(key); return reader(key); }, ...options});
  }
  return {ledger, reader, report, saved, opened, tomorrow: () => { day++; }};
}

function earn(ledger, chapter) {
  const key = chapter.path + '#sec-intro';
  ledger.mark(key, true);
  ledger.recordChapter([{key, items: ['recall']}]);
  return key;
}

test('chapter shows current sections and prompts, excludes retired work, and never copies learner data', () => {
  const {ledger, report, opened} = fixture();
  const path = '/preview' + serving.path;
  const entries = [
    {key: path + '#sec-first', title: 'Queueing', items: ['q-a', 'q-b', 'q-b', 'q-c'], read: false},
    {key: path + '#sec-last', title: 'https://example.org/?private=value', items: ['recall'], read: true},
  ];
  const [first, last] = entries;
  ledger.mark(first.key, true);
  ledger.answer(first.key, 'q-a', 'reviewed', 'PRIVATE');
  ledger.answer(first.key, 'q-b', 'missed');
  ledger.answer(first.key, 'q-b', 'correct');
  ledger.answer(first.key, 'q-c', 'missed');
  ledger.answer(first.key, 'q-retired', 'missed');
  ledger.reconcileQuestions(first.key, first.items);
  ledger.answer(last.key, 'recall', 'deferred');
  earn(ledger, catalog('vol1')[0]);
  const chapter = report('chapter', {entries, path: path + '?private=value#sec-last'});
  assert.equal(chapter.title, serving.title);
  assert.equal(chapter.subtitle, 'Volume I · Chapter ' + (catalog('vol1').indexOf(serving) + 1));
  assert.equal(chapter.total, entries.length);
  assert.equal(chapter.read, 1);
  assert.equal(chapter.complete, chapter.read);
  assert.equal(chapter.attempted, 2);
  assert.equal(chapter.review, 2);
  assert.deepEqual(chapter.groups[0].rows, [
    {title: 'Queueing', status: 'Read', detail: '2 of 3 practiced · 1 to review', complete: true},
    {title: 'Section 2', status: 'Unread', detail: '0 of 1 practiced · 1 to review', complete: false},
  ]);
  assert.doesNotMatch(JSON.stringify(chapter), /private|https:|preview|sec-last|q-b|vol1\//i);
  assert.deepEqual(opened, []);
});

test('volume badges survive reversed marks while section totals follow current marks', () => {
  const {ledger, report, tomorrow, opened, saved} = fixture();
  const key = earn(ledger, serving);
  ledger.answer(key, 'recall', 'practice', 'PRIVATE');
  tomorrow();
  ledger.answer(key, 'recall', 'practice');
  ledger.recordChapter([{key, items: ['recall']}]);
  ledger.mark(key, false);
  ledger.mark('/vol1/removed.html#sec-old', true);
  const entries = [{key, title: 'Summary', items: ['recall']}];
  assert.equal(report('chapter', {entries}).complete, 0);
  const before = new Map(saved);
  const volume = report('volume');
  assert.equal(volume.title, volumes.get('vol1').title);
  assert.equal(volume.total, catalog('vol1').length);
  assert.equal(volume.complete, 1);
  assert.equal(volume.read, 0);
  assert.equal(volume.attempted, 1);
  assert.equal(volume.review, 0);
  const row = volume.groups[0].rows.find(row => row.title === serving.title);
  assert.equal(row.status, 'Badge earned');
  assert.match(row.detail, /0 sections read.*Practiced.*Revisited/);
  assert.match(volume.notes.join(' '), /stay earned.*unread/);
  assert.doesNotMatch(JSON.stringify(volume), /PRIVATE|removed\.html|sec-intro/);
  assert.deepEqual(opened, []);
  assert.deepEqual(saved, before);
});

test('a nonempty selection filters only the current volume, retaining catalog order', () => {
  const {ledger, report, opened, reader} = fixture();
  const other = catalog('vol1')[0];
  earn(reader('vol2'), fabric);
  const excluded = earn(ledger, catalog('vol1')[1]);
  ledger.answer(excluded, 'q-a', 'missed');
  const key = earn(ledger, serving);
  ledger.answer(key, 'q-old', 'missed');
  ledger.reconcileQuestions(key, ['q-current']);
  ledger.answer(key, 'q-current', 'missed');
  ledger.answer(key, 'recall', 'practice');
  ledger.answer(key, 'recall', 'deferred');
  const plan = [fabric.path, serving.path, serving.path, other.path, 'PRIVATE'];
  const result = report('volume', {plan});
  assert.deepEqual(opened, []);
  assert.equal(result.groups.length, 1);
  assert.deepEqual(result.groups[0].rows.map(row => row.title), [other.title, serving.title]);
  assert.equal(result.total, 2);
  assert.equal(result.complete, 1);
  assert.equal(result.read, 1);
  assert.equal(result.attempted, 3);
  assert.equal(result.review, 2);
  assert.doesNotMatch(JSON.stringify(result), /PRIVATE|Network Fabrics|System Paradigms|\/vol/);
  assert.equal(report('volume', {plan: []}).total, catalog('vol1').length);
  assert.equal(report('volume', {plan: [fabric.path]}), null);
  assert.equal(report('volume', {plan: [serving.path + '?private']}), null);
  assert.equal(report('volume', {plan: 'malformed'}), null);
});

test('only observed completions and matching assignments supply report dates', () => {
  const {ledger, report, tomorrow} = fixture();
  const older = catalog('vol1')[0];
  earn(ledger, older);
  const key = serving.path + '#sec-first';
  const entries = [{key, title: 'Queues', items: ['recall']}];
  const course = {title: 'CS 280', due: {
    [older.path]: '2026-11-27', [serving.path]: '2026-12-02', [fabric.path]: '2030-09-24',
  }};
  const plan = [older.path, serving.path];
  const before = report('chapter', {entries, plan, course});
  assert.equal(before.due, course.due[serving.path]);
  assert.equal(before.completedOn, undefined);
  ledger.mark(key, true, entries);
  tomorrow();
  ledger.mark(key, false);
  const chapter = report('chapter', {entries, plan, course});
  assert.equal(chapter.completedOn, '2026-12-01');
  assert.equal(chapter.read, 0);
  assert.equal(chapter.courseTitle, course.title);
  assert.match(chapter.notes.join(' '), /stay earned/);
  const volume = report('volume', {plan, course});
  const [old, current] = volume.groups[0].rows;
  assert.equal(volume.courseTitle, course.title);
  assert.equal(current.completedOn, chapter.completedOn);
  assert.equal(current.due, chapter.due);
  assert.equal(old.complete, true);
  assert.equal(old.completedOn, undefined);
  assert.equal(old.due, course.due[older.path]);
  assert.doesNotMatch(JSON.stringify(volume), /on time|overdue|2030-09-24|\/vol/i);
  assert.equal(report('chapter', {entries, plan: [older.path], course}).courseTitle, undefined);
  assert.equal(report('chapter', {entries, plan: [older.path], course}).due, undefined);
  assert.equal(report('volume', {course}).courseTitle, undefined);
  assert.equal(report('volume', {course}).groups[0].rows[0].due, undefined);
  const invalid = {title: 'https://example.org/private', due: {[serving.path]: '2026-02-31'}};
  const safe = report('chapter', {entries, plan, course: invalid});
  assert.equal(safe.courseTitle, undefined);
  assert.equal(safe.due, undefined);
});

test('unavailable data stays unknown without erasing due dates or current page activity', () => {
  const {report} = fixture();
  const session = createLedger('vol1', {storage: null});
  const key = earn(session, serving);
  const live = report('chapter', {ledger: session, entries: [{key, title: 'Summary', items: []}]});
  assert.equal(live.read, 1);
  assert.match(live.notes.join(' '), /this page/);
  const course = {title:'CS 280', due:{[serving.path]:'2026-12-09'}};
  const volume = report('volume', {ledger: session, plan:[serving.path], course});
  for (const metric of ['read', 'attempted', 'review', 'complete']) assert.equal(volume[metric], null);
  const [row] = volume.groups[0].rows;
  assert.equal(row.due, course.due[serving.path]);
  assert.equal(row.status, 'Unavailable');
  assert.equal(row.complete, null);
  assert.equal(row.completedOn, undefined);
});

test('invalid scopes, unpublished books, unknown paths and mixed chapters fail closed', () => {
  const {report, opened} = fixture();
  assert.equal(report('unknown'), null);
  assert.equal(report('series'), null);
  assert.equal(report('plan', {plan: [serving.path]}), null);
  assert.equal(report('volume', {volume: 'vol99'}), null);
  assert.equal(report('chapter', {entries: []}), null);
  const entries = [{key: fabric.path + '#sec-start', title: 'PRIVATE', items: []}];
  assert.equal(report('chapter', {entries}), null);
  assert.equal(report('chapter', {path: '/vol1/', entries}), null);
  assert.deepEqual(opened, []);
});
