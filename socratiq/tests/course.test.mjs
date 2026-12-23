import {test} from 'node:test';
import assert from 'node:assert/strict';
import {catalog, volumes} from '../src_reader/progress/catalog.mjs';
import {encodeCourse, legacyCourse, parseCourse, maxPlanBytes} from '../src_reader/progress/reports/course.mjs';

test('plans round trip calendar days and catalog order without unrelated data', () => {
  for (const volume of volumes.keys()) {
    const [a,b] = catalog(volume).map(chapter => chapter.path);
    const title = 'Systems · Spring';
    const due = {[a]:'2028-02-29'};
    const raw = encodeCourse(volume, [b,a], {title, due, name:'private', read:8});
    assert.doesNotMatch(raw, /private|studentId|progress/);
    assert.deepEqual(parseCourse(raw, volume), {title, paths:[a,b], due});
    assert.deepEqual(legacyCourse(JSON.stringify([a,a,b,'unknown']), volume), {title:'', paths:[a,b], due:{}});
  }
});

test('reject unknown assignments, wrong books, duplicates, invalid dates, and extra fields', () => {
  const path = catalog('vol1')[0].path;
  const data = JSON.parse(encodeCourse('vol1', [path], {title:'ML',due:{}}));
  for (const patch of [{volume:'vol2'}, {format:'wrong'}, {version:2}, {student:'private'},
    {title:'a\nextra'}, {title:'a'.repeat(101)}, {title:null}, {chapters:[]},
    {chapters:[{path},{path}]}, {chapters:[{path:catalog('vol2')[0].path}]},
    {chapters:[{path:path+'?secret'}]}, {chapters:[{path, read:true}]},
    ...['2027-02-29','2026-12-32','2026-11-30T12:00Z','2026-2-3','0000-01-01',null].map(due=>({chapters:[{path,due}]}))]) {
    assert.throws(() => parseCourse(JSON.stringify({...data,...patch}), 'vol1'));
  }
  assert.throws(() => parseCourse(' '.repeat(maxPlanBytes) + JSON.stringify(data), 'vol1'));
  const clear = encodeCourse('vol1', [], {title:'',due:{}}, true);
  assert.throws(() => parseCourse(clear, 'vol1'));
  assert.deepEqual(parseCourse(clear, 'vol1', true).paths, []);
});

test('legacy plans distinguish unrelated volumes from unreadable selections', () => {
  const other = catalog('vol2')[0].path;
  assert.deepEqual(legacyCourse(JSON.stringify([other]), 'vol1').paths, []);
  for (const raw of ['[123]', '["unknown"]', JSON.stringify([other, null]), JSON.stringify([other, "/vol1/removed"])]) {
    assert.throws(() => legacyCourse(raw, 'vol1'));
  }
});
