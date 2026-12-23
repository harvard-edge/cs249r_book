// Publish exactly two cooperating bundles. The manifest is written last so an
// interrupted update can never verify as a complete new release.
import {createHash, randomUUID} from 'node:crypto';
import {lstat, mkdir, readFile, readdir, rename, unlink, writeFile} from 'node:fs/promises';
import {join, resolve} from 'node:path';
import {fileURLToPath} from 'node:url';

const root = fileURLToPath(new URL('../', import.meta.url));
const built = resolve(root, '../books/shared/assets/scripts/socratiq');
const destination = join(root, 'dist/component');
const bundles = ['reader.js', 'study.js'];
const files = [...bundles, 'release.json'];
const versionPattern = /^(?:0|[1-9]\d*)\.(?:0|[1-9]\d*)\.(?:0|[1-9]\d*)$/;

async function inspectDirectory(path, {allowMissing = false} = {}) {
  if (!(await lstat(path)).isDirectory()) throw new Error('Expected a component directory at ' + path);
  const entries = await readdir(path, {withFileTypes: true});
  if (entries.some(entry => !files.includes(entry.name) || !entry.isFile())) {
    throw new Error('Unexpected file, directory or link in ' + path);
  }
  if (!allowMissing && entries.length !== files.length) throw new Error('Incomplete component in ' + path);
}

async function describe(source, version) {
  if (typeof version !== 'string' || !versionPattern.test(version)) throw new Error('Expected a stable component version (X.Y.Z)');
  const release = {schemaVersion: 1, component: 'socratiq', version, files: {}};
  const contents = new Map();
  for (const name of bundles) {
    const file = join(source, name);
    if (!(await lstat(file)).isFile()) throw new Error('Expected a regular file at ' + file);
    const data = await readFile(file);
    const banner = Buffer.from('/*! SocratiQ ' + version + ' */');
    if (!data.subarray(0, banner.length).equals(banner) || data.length <= banner.length) {
      throw new Error('Rebuild ' + name + ' for SocratiQ ' + version);
    }
    release.files[name] = {sha256: createHash('sha256').update(data).digest('hex'), bytes: data.length};
    contents.set(name, data);
  }
  contents.set('release.json', JSON.stringify(release, null, 2) + '\n');
  return contents;
}

export async function verifyComponent(folder = destination, expectedVersion) {
  await inspectDirectory(folder);
  const raw = await readFile(join(folder, 'release.json'), 'utf8');
  const release = JSON.parse(raw);
  const expected = await describe(folder, expectedVersion ?? release.version);
  if (expected.get('release.json') !== raw) throw new Error('Manifest or bundle mismatch in ' + folder);
  return release;
}

export async function packageComponent({source = built, output = destination} = {}) {
  const {version} = JSON.parse(await readFile(join(root, 'package.json'), 'utf8'));
  const contents = await describe(source, version);
  await mkdir(output, {recursive: true});
  await inspectDirectory(output, {allowMissing: true});
  for (const [name, data] of contents) {
    const temporary = join(output, '.' + randomUUID());
    await writeFile(temporary, data, {flag: 'wx'});
    try {
      await rename(temporary, join(output, name));
    } catch (error) {
      await unlink(temporary);
      throw error;
    }
  }
  return verifyComponent(output, version);
}

if (process.argv[1] && resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  const [, , action, folder, extra] = process.argv;
  if ((action && action !== '--verify') || extra) {
    throw new Error('Usage: node scripts/package-component.mjs [--verify [folder]]');
  }
  const release = action ? await verifyComponent(folder) : await packageComponent();
  console.log('Verified SocratiQ ' + release.version + ' in ' + (folder || destination));
}
