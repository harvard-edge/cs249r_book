import assert from 'node:assert/strict';
import {readFileSync, readdirSync} from 'node:fs';
import test from 'node:test';
import {parse} from 'yaml';
import {catalog, parts, volumes as published} from '../src_reader/progress/catalog.mjs';
import {motifs1} from '../src_reader/progress/motifs1.js';
import {motifs2} from '../src_reader/progress/motifs2.js';
import {motifs3} from '../src_reader/progress/motifs3.js';
import {motifs4} from '../src_reader/progress/motifs4.js';

const books = new URL('../../books/', import.meta.url);
const motifs = {vol1: motifs1, vol2: motifs2, vol3: motifs3, vol4: motifs4};
const read = file => readFileSync(new URL(file, books), 'utf8');
const pathFor = file => '/' + file.replace(/\.qmd$/, '.html');

test('every HTML volume has artwork and unknown volumes have no catalog', () => {
  const volumes = readdirSync(new URL('config/', books)).flatMap(file =>
    file.match(/^_quarto-html-(vol\d+)\.yml$/)?.slice(1) ?? []);
  assert.deepEqual(volumes.sort(), Object.keys(motifs).sort());
  assert.deepEqual(volumes, [...published.keys()]);
  for (const value of ['__proto__', 'vol1/', 'vol1?private', 'vol999']) {
    assert.deepEqual(catalog(value), []);
    assert.deepEqual(parts(value), []);
  }
});

for (const [volume, artwork] of Object.entries(motifs)) {
  test(`${volume} badges match the rendered chapters, sidebar groups and illustrations`, () => {
    const {project, website} = parse(read(`config/_quarto-html-${volume}.yml`));
    const chapters = catalog(volume);
    const groups = parts(volume);
    const rendered = project.render.filter(file => /^vol\d+\/\d+_/.test(file));
    assert.deepEqual(chapters.map(c => c.path), rendered.map(pathFor));
    const dividers = project.render.filter(file => file.startsWith(volume + '/parts/'));
    assert.deepEqual(groups.map(g => g.path), dividers.map(pathFor));

    // Intro and closing chapters can be outside a part. The sidebar, not the
    // sequence of rendered files, decides which chapters count for each shield.
    const contents = website.sidebar.find(s => s.id === volume + '-content').contents;
    const sidebar = contents.filter(item => dividers.includes(item.href));
    assert.deepEqual(groups.map(g => g.id), sidebar.map(item => item.id));
    for (const group of groups) {
      const entry = sidebar.find(item => item.id === group.id);
      assert.equal(group.path, pathFor(entry.href));
      assert.equal(group.title, entry.section);
      const members = chapters.filter(c => c.part === group.id);
      assert.ok(members.length);
      assert.deepEqual(members.map(c => c.path), entry.contents.map(item => pathFor(item.href)));
    }

    const names = [...groups, ...chapters].map(item => item.name);
    assert.equal(new Set(names).size, names.length);
    assert.deepEqual(Object.keys(artwork).sort(), chapters.map(c => c.id).sort());
    for (const [index, chapter] of chapters.entries()) {
      assert.equal(typeof artwork[chapter.id], 'function');
      assert.match(chapter.id, /^\d+_[a-z0-9_]+$/);
      assert.ok(!chapter.part || groups.some(g => g.id === chapter.part));
      const source = read(rendered[index]);
      assert.equal(chapter.title, source.match(/^# (.+?) \{#sec-/m)?.[1], chapter.id);
      assert.match(source, /^## .*\{#sec-/m, 'Chapter needs a trackable section');
    }
  });
}
