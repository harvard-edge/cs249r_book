import test from 'node:test';
import assert from 'node:assert/strict';
import {generateStableId} from '../src_shadow/js/utils/paragraph-id.mjs';
import {CustomTextSplitter} from '../src_shadow/js/libs/utils/split_text.js';
import {CustomTextSplitter as IndexSplitter} from '../src_shadow/js/libs/vector_db/vectordb/splitters/text_splitter.js';
import {createEmbedder} from '../src_shadow/js/libs/vector_db/vectordb/embeddings/xenova_embeddings.js';
import * as queries from '../src_shadow/js/libs/agents/retrieve_indexed_data.js';
import {BASEURL} from '../src_shadow/configs/env_configs.js';

test('quiz references and fuzzy matches retain earlier paragraph identifiers', () => {
    assert.equal(generateStableId('   ML Systems  '), 'p-1okku7');
    assert.equal(generateStableId('ML SYSTEMS', new Set(['p-1okku7'])), 'p-1okku7');
    const passage = 'Memory bandwidth and latency';
    assert.equal(generateStableId(passage), 'p-cgs2xs');
    assert.equal(generateStableId(passage, new Set(['p-cgs2xs', 'p-cgs2xs-1'])), 'p-cgs2xs-2');
    assert.equal(generateStableId('Attention is all you need. '.repeat(6)), 'p-z9oen4');
});

test('index and utility imports use the same overlapping tokens', () => {
    assert.equal(IndexSplitter, CustomTextSplitter);
    assert.deepEqual(new IndexSplitter(10, 1).split('a b c\n\nword too long.'),
        ['a b c', 'c word', 'word too', 'too long', 'long .']);
});

test('embedding initialization retries after failure and concurrent requests share the retry', async () => {
    const calls = [];
    const embed = createEmbedder('sample', async name => {
        calls.push(name);
        if (calls.length === 1) throw new Error('offline');
        return async (text, options) => {
            assert.deepEqual(options, {pooling:'mean', normalize:true, quantize:true, precision:'binary'});
            return {data:text};
        };
    });
    await assert.rejects(embed('a'), /offline/);
    assert.deepEqual(await Promise.all([embed('b'), embed('c')]), ['b', 'c']);
    assert.deepEqual(calls, ['sample', 'sample']);
});

test('index clients preserve endpoint paths and authenticated JSON POST requests', async t => {
    t.mock.method(globalThis, 'fetch', async (url, options) => ({ok:true, json:async () => ({url, options})}));
    for (const [query, path] of [
        [queries.retrieve_indexed_data, '/api/query-pinecone'],
        [queries.retrieve_indexed_data_azure, 'api/query-lance_azure'],
        [queries.retrieve_indexed_data_azure_index, 'api/query_index-lance_azure'],
    ]) {
        const {url, options} = await query('passage', 'token');
        assert.equal(url, BASEURL + path);
        assert.equal(options.method, 'POST');
        assert.equal(options.headers.Authorization, 'Bearer token');
        assert.deepEqual(JSON.parse(options.body), {text:'passage'});
    }
});
