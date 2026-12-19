import test from 'node:test';
import assert from 'node:assert/strict';
import {createLedger} from '../src_reader/progress/ledger.mjs';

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
