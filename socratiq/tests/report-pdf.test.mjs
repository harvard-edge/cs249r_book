import test from 'node:test';
import assert from 'node:assert/strict';
import {inflateSync} from 'node:zlib';
import {reportPDF} from '../src_reader/progress/reports/pdf.js';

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
  for (const scope of ['chapter', 'volume', 'series', 'plan']) {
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
  const report = fixture('series', rows);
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

test('series starts a fresh sheet for each book while a short reading plan stays together', async () => {
  const report = fixture('series', [{title:'Introduction', status:'Unread', detail:'', complete:false}]);
  report.groups = ['Book Alpha', 'Book Beta'].map(title => ({...report.groups[0], title}));
  const pages = await content(reportPDF(report));
  assert.equal(pages.length, 2);
  assert.match(pages[0], /Book Alpha/);
  assert.doesNotMatch(pages[0], /Book Beta/);
  assert.match(pages[1], /Book Beta/);
  assert.equal((await content(reportPDF({...report, scope:'plan'}))).length, 1);
});
