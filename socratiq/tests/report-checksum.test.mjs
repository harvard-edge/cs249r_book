// Progress-report checksums: the current salt does not depend on the date, and
// reports made with the old year-based salt still verify, including around New
// Year when the browser's local year and the UTC timestamp's year differ.
import test from 'node:test';
import assert from 'node:assert/strict';
import { generateContentHash, acceptedContentHashes } from '../src_shadow/js/libs/utils/hashUtils.js';
import { APP_SECRET, LEGACY_APP_SECRET_PREFIX } from '../src_shadow/configs/env_configs.js';

const content = 'eyJyZXBvcnQiOiJjb25zdHJ1Y3RlZCJ9';

test('the current checksum salt does not contain a year', () => {
  assert.doesNotMatch(APP_SECRET, /\d{4}/);
  assert.equal(acceptedContentHashes(content, '2027-03-01T10:00:00.000Z')[0], generateContentHash(content, '2027-03-01T10:00:00.000Z'));
});

test('legacy reports verify with their own year and across a New Year boundary', () => {
  // Generated on Dec 31 local time (salt 2026); the UTC timestamp already reads 2027.
  const timestamp = '2027-01-01T03:00:00.000Z';
  const legacy = generateContentHash(content, timestamp, `${LEGACY_APP_SECRET_PREFIX}2026`);
  assert.ok(acceptedContentHashes(content, timestamp).includes(legacy));
  const sameYear = generateContentHash(content, '2026-06-01T00:00:00.000Z', `${LEGACY_APP_SECRET_PREFIX}2026`);
  assert.ok(acceptedContentHashes(content, '2026-06-01T00:00:00.000Z').includes(sameYear));
});

test('edited content or a distant year does not verify', () => {
  const timestamp = '2026-06-01T00:00:00.000Z';
  const hash = generateContentHash(content, timestamp);
  assert.ok(!acceptedContentHashes(`${content}x`, timestamp).includes(hash));
  const farYear = generateContentHash(content, timestamp, `${LEGACY_APP_SECRET_PREFIX}2020`);
  assert.ok(!acceptedContentHashes(content, timestamp).includes(farYear));
});
