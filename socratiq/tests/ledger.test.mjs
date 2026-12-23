import test from 'node:test';
import assert from 'node:assert/strict';
import {createLedger, parseLedger} from '../src_reader/progress/ledger.mjs';

function fixture() {
  const data = new Map();
  const storage = {
    getItem: key => data.get(key) ?? null,
    setItem: (key, value) => data.set(key, value),
    removeItem: key => data.delete(key),
  };
  let date = new Date(2026, 2, 7, 23, 55);
  return {
    data, storage,
    open: (volume = 'vol1') => createLedger(volume, {storage, now: () => date}),
    at: (...parts) => { date = new Date(...parts); },
  };
}

test('reveals do not award points or replace attempts, retries do not farm XP', () => {
  const f = fixture();
  const ledger = f.open();
  ledger.answer('s', 'a', 'reviewed');
  assert.equal(ledger.stats().xp, 0);
  assert.equal(ledger.stats().streak, 0);
  assert.deepEqual(ledger.get('s'), {read: false, answers: {a: 'reviewed'}});
  ledger.answer('s', 'a', 'missed');
  ledger.answer('s', 'a', 'reviewed');
  assert.equal(f.open().get('s').answers.a, 'missed');
  assert.equal(ledger.stats().xp, 5);
  ledger.answer('s', 'a', 'correct');
  ledger.mark('s', true);
  ledger.mark('s', false);
  assert.equal(ledger.stats().read, 0);
  assert.equal(ledger.stats().badges[0].earned, true);
  f.at(2026, 2, 9);
  ledger.mark('s', true);
  ledger.answer('s', 'a', 'missed');
  assert.equal(ledger.stats().weeklyXP, 0);
  assert.equal(ledger.stats().streak, 0);
  assert.equal(ledger.stats().xp, 15);
  ledger.answer('s', 'b', 'practice');
  ledger.answer('s', 'c', 'unknown');
  assert.equal(ledger.stats().attempted, 2);
  assert.equal(ledger.stats().weeklyXP, 5);
});

test('local days survive DST, midnight, week rollover and a skipped day', () => {
  const f = fixture();
  const ledger = f.open();
  ledger.mark('a', true);
  f.at(2026, 2, 8, 0, 5);
  ledger.mark('b', true);
  assert.equal(ledger.stats().week, '2026-03-02');
  assert.equal(ledger.stats().weeklyXP, 20);
  f.at(2026, 2, 9);
  assert.equal(ledger.stats().week, '2026-03-09');
  assert.equal(ledger.stats().streak, 2);
  ledger.answer('b', 'a', 'correct');
  assert.equal(ledger.stats().streak, 3);
  assert.equal(ledger.stats().weeklyXP, 5);
  f.at(2026, 2, 11);
  assert.equal(ledger.stats().streak, 0);
  ledger.mark('c', true);
  assert.equal(ledger.stats().streak, 1);
  assert.equal(ledger.stats().best, 3);
  assert.equal(ledger.stats().badges[2].earned, true);
  f.at(2027, 0, 1);
  assert.equal(ledger.stats().week, '2026-12-28');
});

test('tabs refresh changes, volume resets stay scoped, key names and output are safe', () => {
  const f = fixture();
  const a = f.open(), b = f.open(), other = f.open('vol2');
  a.mark('__proto__', true);
  b.answer('__proto__', '__proto__', 'correct');
  const result = a.get('__proto__');
  assert.equal(result.read, true);
  assert.equal(result.answers.__proto__, 'correct');
  result.answers.__proto__ = 'missed';
  assert.equal(a.get('__proto__').answers.__proto__, 'correct');
  assert.equal(other.stats().xp, 0);
  other.mark('x', true);
  a.reset();
  assert.equal(b.stats().xp, 0);
  assert.equal(other.stats().xp, 10);
});

test('corrupted, blocked and full storage allow in-page progress', () => {
  const f = fixture();
  const ledger = f.open();
  ledger.mark('a', true);
  const key = [...f.data.keys()][0];
  f.data.set(key, '{');
  assert.equal(ledger.stats().xp, 0);
  f.data.set(key, '[null,{"key":"s","read":true,"items":[null,{"key":"a","result":"correct"}]}]');
  assert.equal(ledger.stats().xp, 0);
  f.storage.setItem = () => { throw Error('quota'); };
  ledger.mark('s', true);
  assert.equal(ledger.persistent, false);
  assert.equal(ledger.get('s').read, true);
  assert.equal(ledger.reset(), true);
  assert.equal(f.data.size, 0);
  const blocked = createLedger('vol1', {storage: null});
  blocked.mark('s', true);
  assert.equal(blocked.persistent, false);
  assert.equal(blocked.stats().xp, 10);
  assert.equal(blocked.reset(), false);
  assert.equal(blocked.stats().xp, 0);
});

test('delayed recovery earns XP on the recovery date once per question', () => {
  for (const outcome of ['correct', 'practice']) {
    const f = fixture();
    f.at(2026, 2, 8, 23, 55);
    f.open().answer('s', 'a', 'missed');
    f.at(2026, 2, 9, 0, 5);
    f.open().answer('s', 'a', 'reviewed');
    assert.equal(f.open().stats().weeklyXP, 0);
    f.open().answer('s', 'a', outcome);
    const stats = f.open().stats();
    assert.equal(stats.weeklyXP, 5);
    assert.equal(stats.xp, 10);
    assert.equal(stats.streak, 2);
    assert.equal(stats.attempted, 1);
    assert.equal(stats.badges.find(b => b.name === 'Second look').earned, true);
    f.open().answer('s', 'a', 'missed');
    f.at(2026, 2, 10);
    f.open().answer('s', 'a', outcome);
    assert.equal(f.open().stats().xp, 10);
    assert.equal(f.open().stats().streak, 2);
  }
});

test('a repeated miss restarts the wait and a same-day solve closes the miss', () => {
  const f = fixture();
  f.open().answer('s', 'a', 'missed');
  f.at(2026, 2, 8);
  f.open().answer('s', 'a', 'missed');
  f.open().answer('s', 'a', 'correct');
  f.open().answer('s', 'a', 'correct');
  assert.equal(f.open().stats().xp, 5);
  assert.deepEqual(f.open().rechecks(), []);
  f.at(2026, 2, 9);
  f.open().answer('s', 'a', 'correct');
  assert.equal(f.open().stats().xp, 10);
  assert.equal(f.open().stats().badges.find(b => b.name === 'Second look').earned, true);
});

function progress(ledger, name) {
  const {current, target, earned} = ledger.stats().badges.find(b => b.name === name);
  return [current, target, earned];
}

test('milestones count distinct questions, ignore reveals and retries, and cap displayed progress', () => {
  const f = fixture();
  const book = f.open();
  const names = book.stats().badges.map(b => b.name);
  assert.equal(new Set(names).size, names.length);
  assert.deepEqual(names.slice(0, 5), ['First page', 'Curious', 'On a roll', 'In practice', 'Second look']);
  for (const badge of book.stats().badges) assert.equal(badge.current, 0);
  book.answer('s', 'reveal', 'reviewed');
  for (let i = 0; i < 24; i++) {
    book.answer('s', String(i), 'missed');
    book.answer('s', String(i), 'correct');
  }
  assert.deepEqual(progress(book, 'In practice'), [10, 10, true]);
  assert.deepEqual(progress(book, 'Deep practice'), [24, 25, false]);
  book.answer('s', 'reveal', 'practice');
  assert.deepEqual(progress(f.open(), 'Deep practice'), [25, 25, true]);
  assert.deepEqual(progress(book, 'Comeback'), [0, 3, false]);
});

test('chapter breadth uses chapter paths, scoped by volume, and requires practice', () => {
  const f = fixture();
  const book = f.open();
  book.mark('/vol1/a.html#sec-a', true);
  book.answer('/vol1/b.html#sec-a', '1', 'reviewed');
  assert.deepEqual(progress(book, 'Connections'), [0, 3, false]);
  book.answer('/vol1/a.html#sec-a', '1', 'correct');
  book.answer('/vol1/a.html#sec-b', '2', 'practice');
  book.answer('/vol1/b.html#sec-a', '1', 'practice');
  assert.deepEqual(progress(book, 'Connections'), [2, 3, false]);
  book.answer('/vol1/c.html#sec-a', '1', 'practice');
  assert.deepEqual(progress(f.open(), 'Connections'), [3, 3, true]);
  assert.deepEqual(progress(f.open('vol2'), 'Connections'), [0, 3, false]);
  book.reset();
  assert.deepEqual(progress(book, 'Connections'), [0, 3, false]);
});

test('spaced practice survives gaps and counts first recoveries on distinct local days', () => {
  const f = fixture();
  const book = f.open();
  for (const id of ['a', 'b', 'c', 'd']) book.answer('s', id, 'missed');
  f.at(2026, 2, 8);
  book.mark('s', true);
  book.answer('s', 'e', 'reviewed');
  assert.deepEqual(progress(book, 'Spaced out'), [1, 4, false]);
  f.at(2026, 2, 14);
  book.answer('s', 'a', 'correct');
  book.answer('s', 'b', 'practice');
  assert.deepEqual(progress(book, 'Comeback'), [1, 3, false]);
  f.at(2026, 2, 21);
  book.answer('s', 'c', 'correct');
  assert.deepEqual(progress(book, 'Spaced out'), [3, 4, false]);
  f.at(2026, 2, 28);
  book.answer('s', 'd', 'practice');
  assert.deepEqual(progress(f.open(), 'Spaced out'), [4, 4, true]);
  assert.deepEqual(progress(f.open(), 'Comeback'), [3, 3, true]);
  assert.deepEqual(progress(book, 'On a roll'), [2, 3, false]);
  assert.equal(book.stats().xp, 4 * 5 + 10 + 4 * 5);
});

test('damaged activity stays available for recovery after a new mark', () => {
  const key = 'socratiq_ledger_v1:vol1';
  const valid = {key: 'kept', read: true, firstRead: 10, items: []};
  for (const raw of ['{', '{}', JSON.stringify([valid, null]), JSON.stringify([valid, valid]),
    JSON.stringify([{...valid, items: [{key: 'q', result: 'unknown'}]}])]) {
    const f = fixture();
    f.data.set(key, raw);
    const ledger = f.open();
    ledger.mark('new', true);
    assert.equal(f.data.get(key), raw);
    assert.equal(ledger.persistent, false);
    assert.equal(ledger.get('new').read, true);
    if (raw.startsWith('[')) assert.equal(ledger.get('kept').read, true);
  }
});

test('only mounted question sets can retire misses and recall remains separately available', () => {
  const f = fixture();
  const ledger = f.open();
  ledger.answer('chapter#s', 'q-old', 'missed', 'Original');
  ledger.reconcileQuestions('chapter#s', []);
  assert.equal(f.open().pending().length, 1);
  ledger.reconcileQuestions('chapter#s', ['q-current']);
  assert.equal(f.open().pending().length, 0);
  assert.equal(f.open().stats().xp, 5);
  ledger.answer('chapter#s', 'recall', 'missed', 'Original');
  ledger.reconcileQuestions('chapter#s', ['q-current']);
  assert.equal(f.open().pending()[0].recall, true);
});

test('a section that left its chapter keeps its credit but stops asking for review', () => {
  const f = fixture();
  const ledger = f.open();
  const [kept, gone, elsewhere] = ['/vol1/a/a.html#sec-kept', '/vol1/a/a.html#sec-gone', '/vol1/b/b.html#sec-other'];
  ledger.mark(gone, true);
  ledger.answer(gone, 'recall', 'deferred', 'Gone');
  ledger.answer(gone, 'q-1', 'missed', 'Gone');
  ledger.answer(gone, 'q-2', 'reviewed', 'Gone');
  ledger.answer(kept, 'recall', 'deferred', 'Kept');
  ledger.answer(elsewhere, 'recall', 'deferred', 'Other');
  const {xp} = f.open().stats();
  const titles = () => f.open().pending().map(s => s.title).sort();
  // A page without sections proves nothing.
  ledger.reconcileSections([]);
  assert.deepEqual(titles(), ['Gone', 'Kept', 'Other']);
  ledger.reconcileSections([kept]);
  assert.deepEqual(titles(), ['Kept', 'Other']);
  assert.equal(f.open().stats().xp, xp);
  assert.equal(f.open().get(gone).read, true);
  assert.equal(f.open().chapterActivity().get('/vol1/a/a.html').review, 1);
  // Another visit writes nothing.
  const {setItem} = f.storage;
  f.storage.setItem = () => assert.fail('wrote again');
  ledger.reconcileSections([kept]);
  f.storage.setItem = setItem;
  // Both kinds of practice return with the section.
  ledger.reconcileSections([kept, gone]);
  assert.equal(f.open().pending().find(s => s.title === 'Gone').recall, true);
  ledger.reconcileQuestions(gone, ['q-1']);
  ledger.answer(gone, 'recall', 'practice', 'Gone');
  assert.deepEqual(f.open().pending().find(s => s.title === 'Gone'), {key: gone, title: 'Gone', recall: false});
});

test('a removed section keeps its chapter award and date and offers no later practice', () => {
  const f = fixture();
  const keys = ['/vol1/a/a.html#sec-1', '/vol1/a/a.html#sec-2'];
  const entries = keys.map(key => ({key, items: ['recall']}));
  for (const key of keys) {
    f.open().answer(key, 'recall', 'practice', 'Section');
    f.open().mark(key, true, entries);
  }
  const awards = f.open().chapterAwards();
  assert.ok(awards[0].completedOn);
  const {xp} = f.open().stats();
  f.at(2026, 2, 9);
  assert.equal(f.open().rechecks().length, 2);
  f.open().reconcileSections(keys.slice(0, 1));
  assert.deepEqual(f.open().rechecks().map(task => task.key), keys.slice(0, 1));
  assert.deepEqual(f.open().chapterAwards(), awards);
  assert.equal(f.open().stats().xp, xp);
});

test('other tabs can answer or rewrite practice that this tab set aside', () => {
  const [kept, gone] = ['/vol1/a/a.html#sec-kept', '/vol1/a/a.html#sec-gone'];
  for (const [before, after] of [['deferred', 'deferred'], ['practice', 'deferred'], ['missed', 'missed']]) {
    const f = fixture();
    f.open().answer(gone, 'recall', before, 'Gone');
    f.open().reconcileSections([kept]);
    assert.equal(f.open().pending().length, 0);
    f.open().answer(gone, 'recall', after, 'Gone');
    assert.equal(f.open().pending()[0]?.recall, true, `${before} then ${after}`);
  }
  // An older build drops the reminder field but keeps the rest of the row.
  const f = fixture();
  f.open().answer(gone, 'recall', 'deferred', 'Gone');
  f.open().reconcileSections([kept]);
  const name = 'socratiq_ledger_v1:vol1';
  f.data.set(name, f.data.get(name).replace(',"reviewLater":true', ''));
  assert.match(f.data.get(name), /"result":"reviewed".*"inactive":true/);
  // Backups read the stored record without opening the ledger.
  assert.deepEqual(parseLedger(f.data.get(name))[0].items.map(item => [item.result, item.inactive]), [['reviewed', undefined]]);
});

test('immediate correction and first success both allow one later recheck without farming', () => {
  for (const result of ['correct', 'practice']) {
    for (const miss of [true, false]) {
      const f = fixture();
      if (miss) f.open().answer('s', 'a', 'missed');
      f.open().answer('s', 'a', result, 'Capacity');
      assert.deepEqual(f.open().rechecks(), []);
      f.at(2026, 2, 8);
      assert.deepEqual(f.open().rechecks(), [{key: 's', itemKey: 'a', title: 'Capacity'}]);
      f.open().reconcileQuestions('s', ['b']);
      assert.deepEqual(f.open().rechecks(), []);
      f.open().reconcileQuestions('s', ['a']);
      f.open().answer('s', 'a', result);
      assert.equal(f.open().stats().xp, 10);
      f.at(2026, 2, 10);
      assert.deepEqual(f.open().rechecks(), []);
      f.open().answer('s', 'a', result);
      assert.equal(f.open().stats().xp, 10);
    }
  }
});

const path = '/vol1/13_model_serving/13_model_serving.html';
const first = path + '#sec-first';
const last = path + '#sec-last';
const entries = [{key: first, items: ['q-a', 'q-b']}, {key: last, items: ['recall']}];

test('deferrals are pending reminders, never attempts, rechecks or study days', () => {
  for (const id of ['q-a', 'recall']) {
    const f = fixture(), ledger = f.open();
    if (id !== 'recall') ledger.answer(first, id, 'reviewed');
    ledger.answer(first, id, 'deferred', 'Capacity');
    f.at(2026, 2, 9);
    ledger.answer(first, id, 'deferred');
    ledger.answer(first, id, 'reviewed');
    const restored = f.open();
    assert.equal(restored.persistent, true);
    assert.equal(restored.get(first).answers[id], 'deferred');
    assert.equal(restored.attempted(first, id), false);
    assert.deepEqual(restored.startedChapters(), []);
    assert.deepEqual(restored.pending(), [{key: first, title: 'Capacity', recall: id === 'recall'}]);
    assert.deepEqual(restored.rechecks(), []);
    assert.deepEqual(restored.stats(), f.open('vol2').stats());
    restored.mark(first, true);
    restored.recordChapter([{key: first, items: [id]}]);
    assert.deepEqual(ledger.chapterAwards(), [{path, practiced: false, revisited: false}]);
    assert.deepEqual(ledger.startedChapters(), [path]);
    f.at(2026, 2, 10);
    restored.answer(first, id, 'practice');
    restored.recordChapter([{key: first, items: [id]}]);
    assert.deepEqual(ledger.pending(), []);
    assert.equal(ledger.attempted(first, id), true);
    assert.equal(ledger.stats().xp, 10 + 5);
    assert.deepEqual(progress(ledger, 'Curious'), [1, 1, true]);
    assert.deepEqual(progress(ledger, 'Second look'), [0, 1, false]);
    assert.deepEqual(ledger.chapterAwards(), [{path, practiced: true, revisited: false}]);
  }
});

test('deferring again preserves old misses, practice dates and later credit', () => {
  const f = fixture(), ledger = f.open();
  ledger.answer(first, 'q-a', 'missed', 'Capacity');
  ledger.answer(last, 'recall', 'practice', 'Queues');
  f.at(2026, 2, 8);
  const before = ledger.stats();
  ledger.answer(first, 'q-a', 'deferred');
  ledger.answer(last, 'recall', 'deferred');
  const restored = f.open();
  assert.deepEqual(restored.stats(), before);
  assert.equal(restored.get(first).answers['q-a'], 'missed');
  assert.equal(restored.attempted(last, 'recall'), true);
  assert.equal(restored.pending().length, 2);
  assert.deepEqual(restored.rechecks(), []);
  assert.deepEqual(restored.startedChapters(), [path]);
  restored.answer(last, 'recall', 'practice');
  assert.equal(ledger.stats().xp, before.xp + 5);
  const after = ledger.stats();
  ledger.answer(last, 'recall', 'deferred');
  assert.deepEqual(f.open().stats(), after);
  assert.equal(f.open().pending().length, 2);
  assert.equal(f.open().habits().debugged, false);
  ledger.answer(first, 'q-a', 'correct');
  ledger.answer(first, 'q-a', 'deferred');
  assert.equal(f.open().persistent, true);
  assert.equal(f.open().habits().debugged, true);
  assert.equal(f.open().get(first).answers['q-a'], 'correct');
});

test('deferred prompts survive deployment aliases and retire with revised wording', () => {
  for (const reverse of [true, false]) {
    const f = fixture();
    const row = {key: first, firstRead: null, read: false,
      items: [{key: 'q-a', result: 'deferred', firstAttempt: null}]};
    const alias = {...row, key: '/preview' + first, items: [{key: 'q-a', result: 'practice', firstAttempt: 1}]};
    f.data.set('socratiq_ledger_v1:vol1', JSON.stringify(reverse ? [alias, row] : [row, alias]));
    const ledger = f.open();
    assert.equal(ledger.pending().length, 1);
    assert.equal(ledger.stats().attempted, 1);
    ledger.reconcileQuestions(first, ['q-b']);
    assert.deepEqual(f.open().pending(), []);
    ledger.reconcileQuestions(first, ['q-a']);
    assert.equal(f.open().pending().length, 1);
    assert.equal(f.open().stats().attempted, 1);

    // An ungraded alias must never attach its state to a graded correction.
    alias.items = [{key: 'q-a', result: 'correct', firstAttempt: 1, recovery: 5, corrected: true}];
    f.data.set('socratiq_ledger_v1:vol1', JSON.stringify(reverse ? [alias, row] : [row, alias]));
    assert.equal(f.open().persistent, true);
    assert.equal(f.open().habits().debugged, true);
    assert.equal(f.open().get(first).answers['q-a'], 'correct');
  }
});

test('only an entire marked chapter earns a badge, even when practice happens first', () => {
  const f = fixture();
  const ledger = f.open();
  ledger.recordChapter([]);
  ledger.mark(first, true);
  ledger.answer(first, 'q-a', 'missed');
  ledger.answer(first, 'q-b', 'reviewed');
  f.at(2026, 2, 8);
  ledger.answer(first, 'q-a', 'correct');
  ledger.recordChapter(entries);
  assert.deepEqual(ledger.chapterAwards(), []);
  ledger.mark(last, true);
  ledger.recordChapter(entries);
  assert.deepEqual(f.open().chapterAwards(), [{path, practiced: false, revisited: true}]);
  ledger.mark(first, false);
  ledger.answer(first, 'q-b', 'missed');
  ledger.recordChapter(entries);
  ledger.recordChapter([...entries].reverse());
  ledger.recordChapter([{key: path + '#sec-updated', items: ['q-new']}]);
  assert.deepEqual(f.open().chapterAwards(), [{path, practiced: true, revisited: true}]);
  assert.deepEqual(f.open('vol2').chapterAwards(), []);
  ledger.reset();
  assert.deepEqual(f.open().chapterAwards(), []);
});

test('chapters without structured checks use each recall prompt and never auto-credit practice', () => {
  const f = fixture();
  const ledger = f.open();
  const recall = entries.map(({key}) => ({key, items: ['recall']}));
  for (const entry of entries) ledger.mark(entry.key, true);
  ledger.recordChapter(entries.map(({key}) => ({key, items: []})));
  assert.deepEqual(ledger.chapterAwards(), [{path, practiced: false, revisited: false}]);
  ledger.answer(first, 'recall', 'missed');
  ledger.recordChapter(recall);
  assert.equal(ledger.chapterAwards()[0].practiced, false);
  ledger.answer(last, 'recall', 'practice');
  f.at(2026, 2, 8);
  ledger.answer(first, 'recall', 'practice');
  ledger.recordChapter(recall);
  assert.deepEqual(f.open().chapterAwards(), [{path, practiced: true, revisited: true}]);
  assert.equal(f.open().habits().debugged, false);
});

test('later graded corrections and XP gaps unlock distinct habits without changing points', () => {
  const f = fixture();
  const ledger = f.open();
  ledger.answer(first, 'q-a', 'missed');
  ledger.answer(first, 'q-a', 'correct');
  f.at(2026, 2, 13);
  ledger.answer(first, 'q-a', 'correct');
  ledger.answer(first, 'q-a', 'missed');
  assert.deepEqual(ledger.habits(), {welcome: false, debugged: false});
  f.at(2026, 2, 14);
  ledger.answer(first, 'q-a', 'correct');
  assert.deepEqual(f.open().habits(), {welcome: false, debugged: true});
  f.at(2026, 2, 20);
  ledger.mark(last, true);
  assert.deepEqual(f.open().habits(), {welcome: true, debugged: true});
  ledger.answer(first, 'q-a', 'missed');
  assert.deepEqual(f.open().habits(), {welcome: true, debugged: true});
  assert.equal(ledger.stats().xp, 5 + 5 + 10);
});

test('rebase combines chapter upgrades from mirrors, preserves habits and rejects damaged records', () => {
  const f = fixture();
  const key = 'socratiq_ledger_v1:vol1';
  const row = {key: first, read: true, firstRead: 1, items: [{
    key: 'q-a', result: 'correct', firstAttempt: 1, recovery: 5, corrected: true,
  }], chapter: {practiced: false, revisited: true}};
  const mirror = {...row, key: '/preview' + first, chapter: {practiced: true, revisited: false},
    items: [{key: 'q-a', result: 'missed', firstAttempt: 1, lastMiss: 3}]};
  f.data.set(key, JSON.stringify([row, mirror]));
  assert.deepEqual(f.open().chapterAwards(), [{path, practiced: true, revisited: true}]);
  assert.equal(f.open().habits().debugged, true);
  for (const chapter of [1, null, {}, {practiced: 1, revisited: false}, {...row.chapter, extra: 'private'}]) {
    f.data.set(key, JSON.stringify([{...row, chapter}]));
    const ledger = f.open();
    assert.equal(ledger.persistent, false);
    assert.deepEqual(ledger.chapterAwards(), []);
  }
});

test('an undated alias miss cannot invalidate a graded correction in either order', () => {
  const key = 'socratiq_ledger_v1:vol1';
  const corrected = {key: first, firstRead: null, read: false, items: [
    {key: 'q-a', result: 'correct', firstAttempt: 1, recovery: 5, corrected: true},
  ]};
  for (const lastMiss of [null, undefined, 6]) {
    const alias = {...corrected, key: '/preview' + first, items: [
      {key: 'q-a', result: 'missed', firstAttempt: 3, lastMiss},
    ]};
    for (const rows of [[corrected, alias], [alias, corrected]]) {
      const f = fixture();
      f.data.set(key, JSON.stringify(rows));
      const ledger = f.open();
      assert.equal(ledger.persistent, true);
      ledger.mark(last, true);
      const restored = f.open();
      assert.equal(restored.persistent, true);
      assert.equal(restored.habits().debugged, true);
      assert.equal(restored.get(first).answers['q-a'], lastMiss == null ? 'correct' : 'missed');
      assert.equal(restored.pending().length, lastMiss == null ? 0 : 1);
    }
  }
});

test('chapter upgrades need matching history and self-assessed practice cannot certify a correction', () => {
  const f = fixture();
  const row = {key: first, read: true, firstRead: 1, items: []};
  const activity = {key: 'q-a', result: 'practice', firstAttempt: 1, recovery: 5};
  const other = {...row, key: '/vol1/elsewhere.html#sec-x', items: [activity]};
  for (const chapter of [{practiced: true, revisited: false}, {practiced: false, revisited: true}]) {
    f.data.set('socratiq_ledger_v1:vol1', JSON.stringify([{...row, chapter}, other]));
    const ledger = f.open();
    assert.equal(ledger.persistent, false);
    assert.deepEqual(ledger.chapterAwards(), []);
  }
  f.data.set('socratiq_ledger_v1:vol1', JSON.stringify([{...row, items: [{...activity, corrected: true}]}]));
  const ledger = f.open();
  assert.equal(ledger.persistent, false);
  assert.equal(ledger.habits().debugged, false);
});

test('legacy rewrites preserve matching stamps, never create activity, and fresh reads do not migrate', () => {
  const f = fixture();
  const key = 'socratiq_ledger_v1:vol1', hints = 'socratiq_awards_v1:vol1';
  const ledger = f.open();
  ledger.mark(first, true);
  ledger.answer(first, 'q-a', 'missed');
  assert.equal(f.data.has(hints), false);
  f.at(2026, 2, 8);
  ledger.answer(first, 'q-a', 'correct');
  ledger.recordChapter([{key: first, items: ['q-a']}]);
  const [row] = JSON.parse(f.data.get(key));
  delete row.chapter;
  delete row.items[0].corrected;
  row.key = '/preview' + row.key;
  const old = JSON.stringify([row]);
  f.data.set(key, old);
  assert.deepEqual(ledger.chapterAwards(), [{path, practiced: true, revisited: true}]);
  assert.equal(f.open().habits().debugged, true);
  assert.equal(f.data.get(key), old);
  f.data.set(key, JSON.stringify([{...row, items: [{...row.items[0], firstAttempt: 1}]}]));
  assert.equal(ledger.habits().debugged, false);
  f.data.set(key, JSON.stringify([{...row, firstRead: 1}]));
  assert.deepEqual(ledger.chapterAwards(), []);
  f.data.delete(key);
  assert.deepEqual(ledger.chapterAwards(), []);
  assert.equal(ledger.habits().debugged, false);
  ledger.reset();
  assert.equal(f.data.has(hints), false);
});

test('optional award mirror failures do not block activity', () => {
  const f = fixture();
  const set = f.storage.setItem;
  f.storage.setItem = (key, value) => {
    if (key.startsWith('socratiq_awards')) throw new DOMException('full', 'QuotaExceededError');
    set(key, value);
  };
  const ledger = f.open();
  ledger.mark(first, true);
  ledger.recordChapter([{key: first, items: []}]);
  assert.equal(ledger.persistent, true);
  assert.deepEqual(f.open().chapterAwards(), [{path, practiced: false, revisited: false}]);
});

test('a malformed alias cannot promote an unsupported correction or chapter', () => {
  const f = fixture();
  const item = {key: 'q-a', firstAttempt: 3, recovery: 5, result: 'correct'};
  const row = {key: first, firstRead: 2, read: true, items: [item]};
  for (const patch of [
    {items: [{...item, result: 'practice', corrected: 'yes'}]},
    {firstRead: null, read: false, chapter: {practiced: true, revisited: true}},
  ]) {
    const mirror = {...row, ...patch, key: '/preview' + first};
    f.data.set('socratiq_ledger_v1:vol1', JSON.stringify([mirror, row]));
    const ledger = f.open();
    assert.equal(ledger.persistent, false);
    assert.equal(ledger.habits().debugged, false);
    assert.deepEqual(ledger.chapterAwards(), []);
  }
});

test('an old reset followed by a partial same-day reread cannot recreate a chapter badge', () => {
  const f = fixture(), book = f.open(), key = 'socratiq_ledger_v1:vol1';
  for (const entry of entries) book.mark(entry.key, true);
  book.recordChapter(entries);
  const [only] = JSON.parse(f.data.get(key));
  delete only.chapter;
  f.data.set(key, JSON.stringify([only]));
  assert.deepEqual(f.open().chapterAwards(), []);
});

test('a legacy reading mark after a correction does not remove the habit', () => {
  const f = fixture(), book = f.open(), key = 'socratiq_ledger_v1:vol1';
  book.answer(first, 'q-a', 'missed');
  f.at(2026, 2, 8);
  book.answer(first, 'q-a', 'correct');
  const [row] = JSON.parse(f.data.get(key));
  delete row.items[0].corrected;
  row.read = true;
  row.firstRead = row.items[0].recovery;
  f.data.set(key, JSON.stringify([row]));
  assert.equal(f.open().habits().debugged, true);
});

test('older readers see familiar outcomes for reminders before and after practice', () => {
  const f = fixture(), ledger = f.open();
  for (const expected of ['reviewed', 'practice']) {
    if (expected === 'practice') ledger.answer(first, 'recall', 'practice');
    ledger.answer(first, 'recall', 'deferred');
    const [row] = JSON.parse(f.data.get('socratiq_ledger_v1:vol1'));
    assert.equal(row.items[0].result, expected);
    assert.equal(f.open().get(first).answers.recall, 'deferred');
    assert.equal(f.open().persistent, true);
  }
});

test('a final deliberate mark dates a badge once, including out-of-order marks, retries and reloads', () => {
  const f = fixture(), book = f.open();
  book.mark(last, true, entries);
  book.mark(last, false, entries);
  book.mark(first, true, entries);
  assert.deepEqual(book.chapterAwards(), []);
  f.at(2026, 2, 8, 0, 5);
  book.mark(last, true, entries);
  assert.deepEqual(f.open().chapterAwards(), [{path, practiced: false, revisited: false, completedOn: '2026-03-08'}]);
  f.at(2026, 2, 10);
  book.mark(first, false, entries);
  book.mark(first, true, entries);
  book.answer(first, 'q-a', 'correct');
  book.answer(first, 'q-b', 'practice');
  book.recordChapter(entries);
  assert.deepEqual(f.open().chapterAwards(), [{path, practiced: true, revisited: false, completedOn: '2026-03-08'}]);
  book.reset();
  assert.deepEqual(f.open().chapterAwards(), []);
  assert.equal(f.data.has('socratiq_completions_v1:vol1'), false);
});

test('reconciling an old chapter never fabricates a completion date', () => {
  const f = fixture();
  for (const entry of entries) f.open().mark(entry.key, true);
  f.at(2026, 2, 8);
  f.open().recordChapter(entries);
  f.open().mark(first, false, entries);
  f.open().mark(first, true, entries);
  assert.deepEqual(f.open().chapterAwards(), [{path, practiced: false, revisited: false}]);
  assert.equal(f.data.has('socratiq_completions_v1:vol1'), false);
});

test('dated awards survive legacy rewrites only with matching badge evidence', () => {
  const f = fixture(), book = f.open(), key = 'socratiq_ledger_v1:vol1';
  for (const entry of [...entries].reverse()) book.mark(entry.key, true, entries);
  const rows = JSON.parse(f.data.get(key));
  const stamp = rows.find(row => row.chapter);
  assert.deepEqual(stamp.chapter, {practiced: false, revisited: false});
  delete stamp.completedOn;
  stamp.key = '/preview' + stamp.key;
  rows.reverse();
  f.data.set(key, JSON.stringify(rows));
  assert.equal(f.open().chapterAwards()[0].completedOn, '2026-03-07');
  stamp.firstRead--;
  f.data.set(key, JSON.stringify(rows));
  assert.equal(f.open().chapterAwards()[0].completedOn, undefined);
  f.data.delete('socratiq_awards_v1:vol1');
  delete stamp.chapter;
  f.data.set(key, JSON.stringify(rows));
  assert.deepEqual(f.open().chapterAwards(), []);
});

test('alias order cannot move the first observed completion or promote a malformed date', () => {
  const f = fixture(), key = 'socratiq_ledger_v1:vol1';
  const row = {key: first, firstRead: 1, read: true, items: [],
    chapter: {practiced: false, revisited: false}, completedOn: '2026-03-07'};
  const alias = {...row, key: '/preview' + first, completedOn: '2026-03-08'};
  for (const rows of [[row, alias], [alias, row]]) {
    f.data.set(key, JSON.stringify(rows));
    assert.equal(f.open().chapterAwards()[0].completedOn, '2026-03-07');
  }
  f.data.set(key, JSON.stringify([{...row, completedOn: '2026-02-30'}]));
  assert.equal(f.open().chapterAwards()[0].completedOn, undefined);
});

test('optional date storage can fail without losing completion or blocking the next mark', () => {
  const f = fixture(), set = f.storage.setItem;
  f.storage.setItem = (key, value) => {
    if (key.startsWith('socratiq_completions')) throw new DOMException('full', 'QuotaExceededError');
    set(key, value);
  };
  const book = f.open();
  for (const entry of entries) book.mark(entry.key, true, entries);
  book.mark(first, false, entries);
  assert.equal(book.persistent, true);
  assert.equal(f.open().chapterAwards()[0].completedOn, '2026-03-07');
});

test('the last mark and prior practice use one primary write, and quota retries protect both mirrors', () => {
  const f = fixture(), book = f.open(), set = f.storage.setItem;
  const key = 'socratiq_ledger_v1:vol1';
  book.mark(first, true, entries);
  book.answer(first, 'q-a', 'correct');
  book.answer(first, 'q-b', 'practice');
  let writes = 0;
  f.storage.setItem = (id, raw) => {
    if (id === key) writes++;
    set(id, raw);
  };
  book.mark(last, true, entries);
  book.recordChapter(entries);
  assert.equal(writes, 1);
  assert.deepEqual(f.open().chapterAwards(), [{path, practiced: true, revisited: false, completedOn: '2026-03-07'}]);
  const before = new Map(f.data);
  f.storage.setItem = (id, raw) => {
    if (id === key) throw new DOMException('full', 'QuotaExceededError');
    set(id, raw);
  };
  book.mark(first, false, entries);
  assert.equal(book.persistent, false);
  assert.deepEqual(f.data, before);
});

test('an older tab resetting and completing later cannot reuse a stale date from the first section', () => {
  const f = fixture(), book = f.open();
  book.mark(last, true, entries);
  book.mark(first, true, entries);
  assert.equal(book.chapterAwards()[0].completedOn, '2026-03-07');

  // Recreate only the keys an older reader knows how to reset and write.
  // Its badge lands on the same section with the same first-read day.
  const old = fixture();
  old.open().mark(first, true);
  old.at(2026, 2, 10);
  old.open().mark(last, true);
  old.open().recordChapter(entries);
  for (const key of ['socratiq_ledger_v1:vol1', 'socratiq_awards_v1:vol1']) {
    f.data.set(key, old.data.get(key));
  }
  assert.deepEqual(book.chapterAwards(), [{path, practiced: false, revisited: false}]);
  assert.equal(f.open().chapterAwards()[0].completedOn, undefined);
  // Earlier date mirrors had no evidence for the other sections.
  const [anchor] = JSON.parse(old.data.get('socratiq_ledger_v1:vol1'));
  f.data.set('socratiq_completions_v1:vol1', JSON.stringify([
    {key: first, firstRead: anchor.firstRead, completedOn: '2026-03-07'},
  ]));
  assert.equal(f.open().chapterAwards()[0].completedOn, undefined);
});
