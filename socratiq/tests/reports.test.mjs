import test from 'node:test';
import assert from 'node:assert/strict';
import {buildReport} from '../src_reader/progress/reports/model.mjs';
import {catalog, volumes} from '../src_reader/progress/catalog.mjs';
import {createLedger} from '../src_reader/progress/ledger.mjs';

const serving = catalog('vol1').find(c => c.title === 'Model Serving');
const fabric = catalog('vol2').find(c => c.title === 'Network Fabrics');
const boundary = catalog('vol4')[0];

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

test('series counts each catalog chapter and prompt once, excluding retired reminders', () => {
  const {ledger, reader, report, opened} = fixture();
  earn(ledger, serving);
  const other = reader('vol2');
  const key = earn(other, fabric);
  other.answer(key, 'q-old', 'missed');
  other.reconcileQuestions(key, ['q-current']);
  other.answer(key, 'q-current', 'missed');
  other.answer(key, 'recall', 'practice');
  other.answer(key, 'recall', 'deferred');
  reader('vol4').mark('/preview' + boundary.path + '#sec-first', true);
  const series = report('series');
  assert.deepEqual(opened, [...volumes.keys()].filter(key => key !== 'vol1'));
  assert.equal(series.groups.length, volumes.size);
  assert.equal(series.total, [...volumes.keys()].reduce((n, key) => n + catalog(key).length, 0));
  assert.equal(series.complete, 2);
  assert.equal(series.read, 3);
  assert.equal(series.attempted, 3);
  assert.equal(series.review, 2);
  assert.deepEqual(series.groups.map(group => group.complete), [1, 1, 0, 0]);
});

test('a plan reads only selected books, deduplicates exact catalog paths and excludes unselected work', () => {
  const {ledger, reader, report, opened} = fixture();
  earn(ledger, serving);
  const second = reader('vol2');
  const excluded = earn(second, catalog('vol2')[0]);
  second.answer(excluded, 'q-a', 'missed');
  earn(second, fabric);
  reader('vol4').answer(boundary.path + '#sec-last', 'recall', 'deferred');
  const plan = [boundary.path, fabric.path, fabric.path, '/old' + serving.path, 'PRIVATE'];
  const result = report('plan', {plan});
  assert.equal(result.title, 'Reading plan');
  assert.equal(result.subtitle, 'Selected chapters · All saved activity');
  assert.deepEqual(opened, ['vol2', 'vol4']);
  assert.deepEqual(result.groups.map(group => group.rows.map(row => row.title)), [[fabric.title], [boundary.title]]);
  assert.equal(result.total, 2);
  assert.equal(result.complete, 1);
  assert.equal(result.read, 1);
  assert.equal(result.attempted, 0);
  assert.equal(result.review, 1);
  assert.doesNotMatch(JSON.stringify(result), /PRIVATE|Model Serving|Introduction|\/vol/);
  assert.equal(report('plan', {plan: [serving.path]}).total, 1);
  assert.equal(report('plan', {plan: []}), null);
  assert.equal(report('plan', {plan: [serving.path + '?private']}), null);
  assert.equal(report('plan'), null);
});

test('unavailable data stays unknown without erasing catalog totals or current page activity', () => {
  const {ledger, report, saved} = fixture();
  earn(ledger, serving);
  saved.set('socratiq_ledger_v1:vol2', 'broken');
  const series = report('series');
  for (const key of ['read', 'attempted', 'review', 'complete']) assert.equal(series[key], null);
  assert.equal(series.groups[0].complete, 1);
  assert.equal(series.groups[1].complete, null);
  assert.equal(series.groups[1].total, catalog('vol2').length);
  assert.ok(series.groups[1].rows.every(row => row.status === 'Unavailable' && row.complete === null));
  assert.match(series.notes.join(' '), /unavailable/);
  const selected = report('plan', {plan: [serving.path]});
  assert.equal(selected.read, 1);
  assert.doesNotMatch(selected.notes.join(' '), /unavailable/);
  const session = createLedger('vol1', {storage: null});
  const key = earn(session, serving);
  const live = report('chapter', {ledger: session, entries: [{key, title: 'Summary', items: []}]});
  assert.equal(live.read, 1);
  assert.match(live.notes.join(' '), /this page/);
  assert.equal(report('volume', {ledger: session}).read, null);
});

test('invalid scopes, unpublished books, unknown paths and mixed chapters fail closed', () => {
  const {report, opened} = fixture();
  assert.equal(report('unknown'), null);
  assert.equal(report('series', {volume: 'vol99'}), null);
  assert.equal(report('chapter', {entries: []}), null);
  const entries = [{key: fabric.path + '#sec-start', title: 'PRIVATE', items: []}];
  assert.equal(report('chapter', {entries}), null);
  assert.equal(report('chapter', {path: '/vol1/', entries}), null);
  assert.deepEqual(opened, []);
});
