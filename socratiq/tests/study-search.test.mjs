import test from 'node:test';
import assert from 'node:assert/strict';
import {generateStableId} from '../src_shadow/js/utils/paragraph-id.mjs';

test('quiz references and fuzzy matches retain earlier paragraph identifiers', () => {
    assert.equal(generateStableId('   ML Systems  '), 'p-1okku7');
    assert.equal(generateStableId('ML SYSTEMS', new Set(['p-1okku7'])), 'p-1okku7');
    const passage = 'Memory bandwidth and latency';
    assert.equal(generateStableId(passage), 'p-cgs2xs');
    assert.equal(generateStableId(passage, new Set(['p-cgs2xs', 'p-cgs2xs-1'])), 'p-cgs2xs-2');
    assert.equal(generateStableId('Attention is all you need. '.repeat(6)), 'p-z9oen4');
});
