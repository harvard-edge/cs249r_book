import test from 'node:test';
import assert from 'node:assert/strict';
import {createLedger} from '../src_reader/ledger.mjs';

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
  f.at(2026, 2, 9);
  f.open().answer('s', 'a', 'practice');
  assert.equal(f.open().stats().xp, 5);
  assert.equal(f.open().stats().badges.find(b => b.name === 'Second look').earned, false);
});
