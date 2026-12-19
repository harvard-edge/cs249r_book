import test from 'node:test';
import assert from 'node:assert/strict';
import {inflateSync} from 'node:zlib';
import {catalog} from '../src_reader/progress/catalog.mjs';
import {createLedger} from '../src_reader/progress/ledger.mjs';
import {buildReport} from '../src_reader/progress/reports/model.mjs';
import {reportPDF} from '../src_shadow/js/reports/reading-pdf.js';

function fixture(scope, rows) {
  const color = '#1F407A';
  return {
    scope, color, title: 'Machine Learning Systems', subtitle: 'Reading and practice',
    complete: null, total: rows.length, read: null, attempted: null, review: null,
    groups: [{title: 'Systems Design', color, complete: null, total: rows.length, rows}],
    notes: ['Activity includes self-assessed recall.'],
  };
}

// Inspect selectable text in Latin-only fixtures without a system PDF reader.
async function content(blob) {
  assert.equal(blob.type, 'application/pdf');
  const raw = Buffer.from(await blob.arrayBuffer()).toString('latin1');
  assert.match(raw, /^%PDF-/);
  assert.doesNotMatch(raw, /\/URI\b|\/JavaScript\b/);
  return [...raw.matchAll(/\bstream\n([\s\S]*?)\nendstream/g)]
    .map(([, bytes]) => inflateSync(Buffer.from(bytes, 'latin1')).toString('latin1'));
}

test('each report scope creates a self-reported PDF and omits absent profile fields', async () => {
  for (const scope of ['chapter', 'volume']) {
    const report = fixture(scope, [{title: 'Capacity', status: 'Unavailable', detail: '', complete: null}]);
    const pages = await content(reportPDF(report));
    assert.equal(pages.length, 1);
    assert.match(pages[0], /SELF-REPORTED/);
    assert.match(pages[0], /Generated /);
    assert.match(pages[0], /Capacity/);
    assert.match(pages[0], /Unavailable/);
    assert.match(pages[0], scope === 'chapter' ? /Sections complete/ : /Chapter badges/);
    assert.doesNotMatch(pages[0], /STUDENT ID|undefined|null/);
  }
});

test('long names and page breaks preserve identity, row order and notes', async () => {
  const rows = Array.from({length: 45}, (_, i) => ({
    title: 'Topic-' + i, status: 'Badge earned', detail: 'Practiced', complete: true,
  }));
  const report = fixture('volume', rows);
  const pages = await content(reportPDF(report, {
    name: 'Renée Chen', course: 'M'.repeat(100), studentId: 'W'.repeat(64),
  }));
  assert.ok(pages.length > 1);
  assert.match(pages[0], /Renée Chen/);
  for (const [i, page] of pages.entries()) {
    assert.ok(page.includes('Page ' + (i + 1) + ' of ' + pages.length));
    assert.match(page, /Systems Design/);
    assert.match(page, /Topic-/);
  }
  assert.deepEqual(pages.join('').match(/Topic-\d+/g), rows.map(row => row.title));
  assert.match(pages.at(-1), /self-assessed recall/);
});

test('a full assigned volume fits a page with dates and keeps older awards undated', async () => {
  const volume = 'vol3';
  const data = new Map();
  const storage = {getItem: key => data.get(key) ?? null, setItem: (key, value) => data.set(key, value)};
  const ledger = createLedger(volume, {storage, now: () => new Date(2026, 11, 1)});
  const plan = catalog(volume).map(chapter => chapter.path);
  const course = {title: 'CS 280', due: Object.fromEntries(plan.map(path => [path, '2026-12-08']))};
  for (const path of plan) {
    const key = path + '#sec-first', entries = [{key, title: 'Summary', items: ['recall']}];
    ledger.answer(key, 'recall', 'practice');
    ledger.mark(key, true, path === plan[0] ? undefined : entries);
    ledger.recordChapter(entries);
  }
  const report = buildReport({volume, ledger, plan, course, scope: 'volume'});
  const pages = await content(reportPDF(report, {name:'Alex Chen', studentId:'A100', course:'Engineering'}));
  assert.equal(pages.length, 1);
  assert.match(pages[0], /CS 280/);
  assert.equal(pages[0].match(/2026-12-08/g).length, plan.length);
  assert.equal(pages[0].match(/2026-12-01/g).length, plan.length - 1);
  assert.doesNotMatch(pages[0], /on time|late submission|overdue/i);
});

test('chapter reports label recorded completion separately from due and generation dates', async () => {
  const report = {...fixture('chapter', [{title:'Capacity', status:'Read', complete:true}]),
    completedOn:'2026-11-30', due:'2026-12-08', courseTitle:'CS 280'};
  const [page] = await content(reportPDF(report));
  assert.match(page, /First completed 2026-11-30/);
  assert.match(page, /Due 2026-12-08/);
  assert.match(page, /CS 280/);
});
