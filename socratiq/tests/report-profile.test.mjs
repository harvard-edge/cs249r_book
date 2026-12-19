// Constructed learner details exercise the same draft used by the report dialog.
import test from 'node:test';
import assert from 'node:assert/strict';
import {profileDraft} from '../src_reader/progress/reports/profile.js';

const empty = {name: '', course: '', studentId: ''};
const learner = {name: 'Ada García', course: 'Systems · Fall', studentId: '00123'};
const key = 'socratiq_report_profile_v1';

function storage() {
  const records = new Map();
  return {
    records,
    getItem: id => records.get(id) ?? null,
    setItem: (id, value) => records.set(id, value),
    removeItem: id => records.delete(id),
  };
}

test('a one-off report can use edited fields without changing browser records', () => {
  const store = storage();
  const draft = profileDraft(store);
  assert.deepEqual(draft.read(), empty);
  draft.edit({...learner, name: ' Ada García ', email: 'omit@example.test', extra: 'omit'});
  assert.deepEqual(draft.read(), learner);
  draft.read().name = 'Changed outside the form';
  assert.deepEqual(draft.read(), learner);
  assert.equal(store.records.size, 0);
  draft.save();
  assert.deepEqual([...store.records], [[key, JSON.stringify(learner)]]);
  draft.edit({...learner, studentId: ''});
  draft.refresh();
  assert.equal(draft.read().studentId, '');
  assert.deepEqual(profileDraft(store).read(), learner);
  draft.clear();
  assert.deepEqual(draft.read(), empty);
  assert.equal(store.records.size, 0);
});

test('malformed or oversized saved profiles stay out of reports, and control characters are removed', () => {
  const store = storage();
  for (const raw of ['{', 'null', '[]', JSON.stringify({name: 'A'.repeat(5000)})]) {
    store.setItem(key, raw);
    const draft = profileDraft(store);
    assert.deepEqual(draft.read(), empty);
    assert.match(draft.message, /Could not read/);
    assert.equal(store.getItem(key), raw);
  }
  store.setItem(key, JSON.stringify({name: '葉\n\u202e晨', course: 123, studentId: '0'.repeat(100), extra: 'private'}));
  assert.deepEqual(profileDraft(store).read(), {name: '葉晨', course: '', studentId: '0'.repeat(64)});
});

test('blocked storage and write failures leave one-off exports usable and report the failure', () => {
  const store = storage();
  const fail = () => { throw new Error('Storage unavailable'); };
  for (const blocked of [undefined, {...store, getItem: fail}, {...store, setItem: fail, removeItem: fail}]) {
    const draft = profileDraft(blocked);
    draft.edit(learner);
    draft.save();
    assert.match(draft.message, /Could not save/);
    assert.deepEqual(draft.read(), learner);
    draft.clear();
    assert.match(draft.message, /Could not clear/);
    assert.deepEqual(draft.read(), empty);
  }
  assert.equal(store.records.size, 0);
});

test('a stale draft cannot replace or clear an update even before the storage event arrives', () => {
  const store = storage();
  const a = profileDraft(store);
  const b = profileDraft(store);
  a.edit({...learner, name: 'Draft'});
  b.edit(learner);
  b.save();
  a.save();
  assert.equal(a.conflict, true);
  assert.equal(a.read().name, 'Draft');
  a.clear();
  assert.deepEqual(profileDraft(store).read(), learner);
  a.refresh(true);
  assert.deepEqual(a.read(), learner);
  assert.equal(a.conflict, false);
  a.edit({...learner, course: 'New course'});
  b.clear();
  a.refresh();
  assert.equal(a.read().course, 'New course');
  a.save();
  assert.equal(store.records.size, 0);
  a.refresh(true);
  assert.deepEqual(a.read(), empty);
});

test('an untouched dialog follows another tab and a delayed clear cannot erase a new profile', () => {
  const store = storage();
  const a = profileDraft(store);
  const b = profileDraft(store);
  b.edit(learner);
  b.save();
  a.clear();
  assert.deepEqual(a.read(), learner);
  assert.deepEqual(profileDraft(store).read(), learner);
  b.clear();
  a.refresh();
  assert.deepEqual(a.read(), empty);
});
