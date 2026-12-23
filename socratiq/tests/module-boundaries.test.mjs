import assert from 'node:assert/strict';
import {readdirSync, readFileSync} from 'node:fs';
import {dirname, relative, resolve, sep} from 'node:path';
import test from 'node:test';
import {fileURLToPath} from 'node:url';
import {parseAst} from 'vite';

const root = fileURLToPath(new URL('../', import.meta.url));
const layers = ['src_reader', 'src_shadow', 'src_shared'];

// Follow import declarations, re-exports and literal dynamic imports. Ignore
// comments and string examples. Entry points communicate through the loader.
function* dependencies(node) {
  if (!node || typeof node !== 'object') return;
  if (node.source?.type === 'Literal' && /^(Import|Export)/.test(node.type)) {
    yield node.source.value;
  }
  for (const child of Object.values(node)) yield* dependencies(child);
}

test('reader and Study share code through src_shared without importing each other', () => {
  const conflicts = [];
  for (const layer of layers) {
    const folder = resolve(root, layer);
    for (const file of readdirSync(folder, {recursive:true})) {
      if (!/\.m?js$/.test(file)) continue;
      const path = resolve(folder, file);
      for (const specifier of dependencies(parseAst(readFileSync(path, 'utf8')))) {
        const target = specifier.startsWith('@/') ? 'src_shadow' :
          relative(root, resolve(dirname(path), specifier)).split(sep)[0];
        if (layers.includes(target) && target !== layer && target !== 'src_shared') {
          conflicts.push(relative(root, path) + ' imports ' + specifier);
        }
      }
    }
  }
  assert.deepEqual(conflicts, []);
});
