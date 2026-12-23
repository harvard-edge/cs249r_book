import test from 'node:test';
import assert from 'node:assert/strict';
import {bookVolume, guidePath, normalizeVolume, themeVolume} from '../src_shared/volume.mjs';

function page(pathname, script, color) {
  const doc = {
    documentElement: {dataset: {}}, body: {dataset: {}},
    querySelector(selector) {
      if (selector === 'script[data-volume]') return {dataset: {volume: script}};
      if (selector === 'meta[name="theme-color"]') return {content: color};
    },
  };
  return [doc, {location: {pathname}}];
}

test('volume IDs are canonical and match the progress backup format', () => {
  assert.equal(normalizeVolume('  VOL5 '), 'vol5');
  assert.equal(normalizeVolume('vol123'), 'vol123');
  for (const value of [null, ['vol1'], 'vol0', 'vol01', 'vol1000', 'vol1/', 'vol1?private']) {
    assert.equal(normalizeVolume(value), '');
  }
});

test('volume paths respect site prefixes and exact segments in an unpublished book', () => {
  for (const path of ['/preview/v2/vol5', '/preview/v2/vol5/', '/preview/v2/vol5/lesson.html']) {
    const args = page(path, '', '#1f407a');
    assert.equal(bookVolume(...args), 'vol5');
    assert.equal(themeVolume(...args), 'vol5');
    assert.equal(guidePath(...args), '/preview/v2/vol5/shared/frontmatter/socratiq/socratiq.html');
  }
  for (const path of ['/myvol5/', '/vol5-old/', '/page?next=/vol5/', '/page#/vol5/']) {
    assert.equal(bookVolume(...page(path)), '');
  }
  assert.equal(guidePath(...page('//mirror/vol5/lesson')), '/mirror/vol5/shared/frontmatter/socratiq/socratiq.html');
});

test('host overrides, document metadata and script beat paths, colors stay cosmetic', () => {
  const [doc, win] = page('/vol1/intro', 'VOL2', '#581c87');
  assert.equal(bookVolume(doc, win), 'vol2');
  doc.body.dataset.socratiqVolume = 'vol3';
  assert.equal(bookVolume(doc, win), 'vol3');
  doc.documentElement.dataset.socratiqVolume = 'vol4';
  assert.equal(bookVolume(doc, win), 'vol4');
  win.SocratiqWidgetVolume = 'VOL5';
  assert.equal(bookVolume(doc, win), 'vol5');
  const standalone = page('/index.html', '', '#581c87');
  assert.equal(themeVolume(...standalone), 'vol3');
  assert.equal(bookVolume(...standalone), '');
  assert.equal(themeVolume(...page('/')), 'vol1');
});
