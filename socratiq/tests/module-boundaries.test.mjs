import assert from 'node:assert/strict';
import {existsSync, readdirSync, readFileSync} from 'node:fs';
import {dirname, relative, resolve, sep} from 'node:path';
import test from 'node:test';
import {fileURLToPath} from 'node:url';
import {parseAst} from 'vite';

const root = fileURLToPath(new URL('../', import.meta.url));
const srcRoot = resolve(root, 'src');
const layers = ['reader', 'study', 'shared'];

// Follow import declarations, re-exports and literal dynamic imports. Ignore
// comments and string examples. Entry points communicate through the loader.
function* dependencies(node) {
  if (!node || typeof node !== 'object') return;
  if (node.source?.type === 'Literal' && /^(Import|Export)/.test(node.type)) {
    yield node.source.value;
  }
  for (const child of Object.values(node)) yield* dependencies(child);
}

test('reader and Study live under src/ and share code through src/shared without importing each other', () => {
  for (const legacy of ['src_reader', 'src_shadow', 'src_shared']) {
    assert.equal(existsSync(resolve(root, legacy)), false, `legacy ${legacy}/ directory retired`);
  }
  const conflicts = [];
  for (const layer of layers) {
    const folder = resolve(srcRoot, layer);
    for (const file of readdirSync(folder, {recursive:true})) {
      if (!/\.m?js$/.test(file)) continue;
      const path = resolve(folder, file);
      for (const specifier of dependencies(parseAst(readFileSync(path, 'utf8')))) {
        const target = specifier.startsWith('@/') ? 'study' :
          relative(srcRoot, resolve(dirname(path), specifier)).split(sep)[0];
        if (layers.includes(target) && target !== layer && target !== 'shared') {
          conflicts.push(relative(root, path) + ' imports ' + specifier);
        }
      }
    }
  }
  assert.deepEqual(conflicts, []);
});
