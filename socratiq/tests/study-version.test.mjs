import assert from 'node:assert/strict';
import test from 'node:test';
import {createStudyTools} from '../src_reader/study.js';
import {version} from '../src_reader/version.js';

const production = 'https://mlsysbook.ai/vol2/shared/assets/scripts/socratiq/';
const archive = 'https://mlsysbook.ai/socratiq/releases/' + version + '/study.js';

function fixture(scriptUrl, respond) {
  const requests = [];
  const window = {setTimeout, clearTimeout};
  const document = {
    createElement() { return {dataset: {}, remove() {}}; },
    head: {
      appendChild(script) {
        requests.push(script.src);
        queueMicrotask(() => respond(script, window));
      },
    },
  };
  return {requests, window, tools: createStudyTools({scriptUrl, document, window})};
}

test('an open production tab uses its own archived Study after promotion or rollback', async () => {
  let opened = 0;
  const {requests, tools, window} = fixture(production + 'reader.js?revision=old', (script, win) => {
    win.SocratiqStudy = {version, open() { opened++; }};
    script.onload();
  });
  await Promise.all([tools.open(), tools.open()]);
  assert.deepEqual(requests, [archive]);
  assert.equal(opened, 2);
  window.SocratiqStudy = {version: '0.0.0', open() { opened++; }};
  await assert.rejects(tools.open(), {cause: 'study-version'});
  assert.equal(opened, 2);
});

test('unversioned cached Study is rejected without opening a second module', async () => {
  const {requests, tools, window} = fixture(production + 'reader.js', () => assert.fail());
  window.SocratiqStudy = {open() { assert.fail(); }};
  await assert.rejects(tools.open(), {cause: 'study-version'});
  assert.deepEqual(requests, []);
});

test('a missing archive falls back only to a compatible sibling', async () => {
  const {requests, tools} = fixture(production + 'reader.js', (script, win) => {
    if (script.src === archive) return script.onerror();
    win.SocratiqStudy = {version: '0.0.0', open() { assert.fail(); }};
    script.onload();
  });
  await assert.rejects(tools.open(), {cause: 'study-version'});
  assert.deepEqual(requests, [archive, production + 'study.js']);
});

test('portable embeds resolve beside the reader and refuse mixed builds', async () => {
  const root = 'https://book.example/preview/vol8/shared/assets/scripts/socratiq/';
  const {requests, tools} = fixture(root + 'reader.js', (script, win) => {
    win.SocratiqStudy = {version: '0.0.0', open() { assert.fail(); }};
    script.onload();
  });
  await assert.rejects(tools.open(), {cause: 'study-version'});
  assert.deepEqual(requests, [root + 'study.js']);
});
