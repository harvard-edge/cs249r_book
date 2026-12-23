import assert from 'node:assert/strict';
import test from 'node:test';
import {DAY_MS, isCalendarDate, localMidnightUTC} from '../src_shared/calendar.mjs';
import {activityChanged, otherActivityChanged, backupVolume, ledgerKey, resumeKey, awardsKey, completionsKey} from '../src_reader/progress/storage-keys.mjs';

test('calendar labels reject rollover and retain local days across month boundaries', () => {
  for (const invalid of ['2026-02-29', '2028-04-31', '0000-01-01', null, 20260301]) {
    assert.equal(isCalendarDate(invalid), false);
  }
  assert.equal(isCalendarDate('2028-02-29'), true);
  assert.equal(localMidnightUTC(new Date(2028, 2, 1, 1)) - localMidnightUTC(new Date(2028, 1, 29, 22)), DAY_MS);
});

test('storage events and backup discovery honor existing v1 records', () => {
  const volume = 'vol2';
  assert.equal(ledgerKey(volume), 'socratiq_ledger_v1:vol2');
  assert.equal(resumeKey(volume), 'socratiq_resume_v1:vol2');
  assert.equal(awardsKey(volume), 'socratiq_awards_v1:vol2');
  assert.equal(completionsKey(volume), 'socratiq_completions_v1:vol2');
  for (const key of [ledgerKey(volume), resumeKey(volume)]) assert.equal(backupVolume(key), volume);
  for (const key of [awardsKey(volume), completionsKey(volume), null]) assert.equal(backupVolume(key), undefined);
  for (const key of [ledgerKey(volume), awardsKey(volume), null]) assert.ok(activityChanged(key, volume));
  assert.equal(otherActivityChanged(ledgerKey('vol21')), true);
  assert.equal(otherActivityChanged(ledgerKey('vol21-extra')), false);
  assert.equal(activityChanged(ledgerKey('vol21'), volume), false);
  assert.equal(activityChanged(resumeKey(volume), volume), false);
});
