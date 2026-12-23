// Run the generator only against constructed files outside the working tree.
import assert from 'node:assert/strict';
import {spawnSync} from 'node:child_process';
import {copyFile, mkdir, mkdtemp, readFile, rm, writeFile} from 'node:fs/promises';
import {tmpdir} from 'node:os';
import {join} from 'node:path';
import test from 'node:test';

test('taxonomy sync preserves the checked-in mapping when chapter data is missing', async t => {
  const dir = await mkdtemp(join(tmpdir(), 'socratiq-taxonomy-'));
  t.after(() => rm(dir, {recursive: true, force: true}));
  for (const folder of ['taxonomy', 'socratiq/scripts', 'socratiq/src_shared']) {
    await mkdir(join(dir, folder), {recursive: true});
  }
  const script = join(dir, 'socratiq/scripts/sync-taxonomy.mjs');
  const source = join(dir, 'taxonomy/framework-data.json');
  const output = join(dir, 'socratiq/src_shared/taxonomy-map.js');
  await copyFile(new URL('../scripts/sync-taxonomy.mjs', import.meta.url), script);
  await writeFile(output, 'previous');
  const run = () => spawnSync(process.execPath, [script], {encoding: 'utf8'});
  assert.match(run().stderr, /taxonomy\/taxonomy build/);
  const chapters = ['vol1', 'vol2', 'vol3'].map(volume => ({chapter: volume + '/01_intro', volume}));
  const groups = [...'FSPQT'].map(code => ({code, label: code}));
  const areas = [{code:'F1', rows:[{code:'F1.1', label:'Example', book_chapters:chapters}]}];
  const stage = () => writeFile(source, JSON.stringify({framework:{groups, areas}}));
  await stage();
  assert.match(run().stderr, /Incomplete taxonomy/);
  assert.equal(await readFile(output, 'utf8'), 'previous');
  chapters.push({chapter:'vol4/01_intro', volume:'vol4'});
  await stage();
  const result = run();
  assert.equal(result.status, 0, result.stderr);
  assert.match(await readFile(output, 'utf8'), /vol4\/01_intro/);
});
