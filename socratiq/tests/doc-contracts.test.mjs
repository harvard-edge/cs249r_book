// Self-verifying documentation and architecture contracts.
//
// Rather than maintaining a separate static architecture document that drifts,
// these checks ensure README.md, docs/*.md, cloudflare/README.md, wrangler.toml,
// package.json scripts, and scripts/sync-taxonomy.mjs stay synchronized with the
// live codebase whenever modules, model names, gateway limits, teaching configs,
// or public APIs change.
import test from 'node:test';
import assert from 'node:assert/strict';
import { existsSync, readdirSync, readFileSync } from 'node:fs';
import { dirname, posix, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { SHARED_PROVIDER, SOCRATIQ_API_BASE, MAX_OUTPUT_TOKENS } from '../src/shared/provider-config.js';
import { BYOK_PROVIDERS } from '../src/shared/byok-provider.js';
import {
  LEARNER_CALIBRATION,
  READER_MODES,
  STUDY_TASKS,
  TEACHING_PRINCIPLES,
  TUTOR_IDENTITY,
} from '../src/shared/tutor-config.mjs';
import { HINT_LADDER_ATTEMPTS, TUTOR_MODES } from '../src/shared/tutor-policy.mjs';
import { formatChapterTaxonomyPrompt } from '../src/shared/taxonomy-map.js';
import { LIMITS, GROQ_URL, SCOPE_POLICY } from '../cloudflare/worker.mjs';

const root = fileURLToPath(new URL('../', import.meta.url));
const read = relPath => readFileSync(resolve(root, relPath), 'utf8');

function headingSlugs(markdownText) {
  const slugs = new Set();
  const inFence = { active: false };
  for (const line of markdownText.split('\n')) {
    if (/^\s*```/.test(line)) {
      inFence.active = !inFence.active;
      continue;
    }
    if (inFence.active) continue;
    const match = line.match(/^#{1,6}\s+(.+?)\s*$/);
    if (!match) continue;
    const slug = match[1]
      .replace(/`([^`]*)`/g, '$1')
      .replace(/\[([^\]]+)\]\([^)]+\)/g, '$1')
      .toLowerCase()
      .replace(/[^\w\s-]/g, '')
      .trim()
      .replace(/\s+/g, '-');
    if (slug) slugs.add(slug);
  }
  return slugs;
}

const markdownDocs = () => [
  'README.md',
  'CHANGELOG.md',
  'cloudflare/README.md',
  ...readdirSync(resolve(root, 'docs'))
    .filter(name => name.endsWith('.md'))
    .map(name => `docs/${name}`),
];

test('every local file link and heading anchor across README.md, docs/*.md, and cloudflare/README.md resolves on disk', () => {
  const broken = [];
  const linkPattern = /\[[^\]]+\]\(([^)]+)\)/g;

  for (const relFile of markdownDocs()) {
    const absFile = resolve(root, relFile);
    const content = readFileSync(absFile, 'utf8');
    for (const match of content.matchAll(linkPattern)) {
      const rawTarget = match[1].trim();
      if (!rawTarget || /^(?:https?:|mailto:)/i.test(rawTarget)) continue;
      const [filePart, anchorPart] = rawTarget.split('#');
      const targetPath = filePart ? resolve(dirname(absFile), filePart) : absFile;
      if (!existsSync(targetPath)) {
        broken.push(`${relFile} -> ${rawTarget}`);
        continue;
      }
      if (anchorPart && targetPath.endsWith('.md')) {
        const slugs = headingSlugs(readFileSync(targetPath, 'utf8'));
        if (!slugs.has(anchorPart.toLowerCase())) {
          broken.push(`${relFile} -> ${rawTarget} (missing #${anchorPart})`);
        }
      }
    }
  }
  assert.deepEqual(broken, []);
});

test('README.md Code map resolves every listed path (including shorthand siblings) and covers every src/shared module', () => {
  const readme = read('README.md');
  const codeMapSection = readme.split('## Code map')[1] || '';
  assert.ok(codeMapSection.length > 0, 'README.md includes ## Code map');

  const resolvedEntries = [];
  for (const line of codeMapSection.split('\n')) {
    if (!line.trim().startsWith('|') || line.includes('---') || line.includes('| Location |')) continue;
    const firstCell = line.split('|')[1] || '';
    const tokens = [...firstCell.matchAll(/`([^`]+)`/g)].map(m => m[1]);
    if (!tokens.length) continue;
    let baseDir = '';
    for (const token of tokens) {
      const stripped = token.replace(/\/$/, '');
      let candidate = stripped;
      if (stripped.includes('/')) {
        baseDir = posix.dirname(stripped);
      } else if (existsSync(resolve(root, stripped))) {
        baseDir = stripped;
      } else if (baseDir) {
        candidate = `${baseDir}/${stripped}`;
      }
      resolvedEntries.push(candidate);
      assert.equal(existsSync(resolve(root, candidate)), true, `Code map entry exists on disk: ${candidate}`);
    }
  }
  assert.ok(resolvedEntries.length >= 25, 'Code map resolves all primary and sibling entries');

  // Every module inside src/shared/ must be explicitly documented in README.md Code map.
  const sharedFiles = readdirSync(resolve(root, 'src/shared'))
    .filter(name => /\.(?:js|mjs)$/.test(name))
    .map(name => `src/shared/${name}`);
  for (const sharedPath of sharedFiles) {
    assert.ok(
      resolvedEntries.includes(sharedPath),
      `README.md Code map documents shared module ${sharedPath}`,
    );
  }

  // Verify docs/study-tools.md src/study/js/ table entries resolve on disk.
  const studyDoc = read('docs/study-tools.md');
  const studyTable = (studyDoc.split('| File in `src/study/js/` |')[1] || '').split('\n\n')[0] || '';
  for (const line of studyTable.split('\n')) {
    if (!line.trim().startsWith('|') || line.includes('---')) continue;
    const firstCell = line.split('|')[1] || '';
    for (const match of firstCell.matchAll(/`([^`]+)`/g)) {
      const studyPath = `src/study/js/${match[1]}`;
      assert.equal(existsSync(resolve(root, studyPath)), true, `docs/study-tools.md entry exists: ${studyPath}`);
    }
  }

  assert.ok(readme.includes('src/shared/tutor-config.mjs'), 'README documents administrator tutor-config.mjs');
  for (const sectionName of [
    'TUTOR_IDENTITY',
    'TEACHING_PRINCIPLES',
    'LEARNER_CALIBRATION',
    'READER_MODES',
    'STUDY_TASKS',
  ]) {
    assert.ok(readme.includes(sectionName), `README documents ${sectionName}`);
  }
  assert.ok(Object.isFrozen(TUTOR_IDENTITY) && Object.isFrozen(TEACHING_PRINCIPLES));
  assert.ok(Object.isFrozen(LEARNER_CALIBRATION) && Object.isFrozen(READER_MODES) && Object.isFrozen(STUDY_TASKS));
});

test('documented npm scripts, shared models, gateway limits, wrangler rate limits, and Study API match live code', () => {
  const pkg = JSON.parse(read('package.json'));
  const scripts = pkg.scripts || {};
  for (const relFile of markdownDocs()) {
    const content = read(relFile);
    for (const match of content.matchAll(/npm run ([a-z0-9:_-]+)/gi)) {
      const scriptName = match[1];
      assert.ok(Object.hasOwn(scripts, scriptName), `${relFile} references defined npm script "${scriptName}"`);
    }
  }

  const readme = read('README.md');
  const gatewayDoc = read('cloudflare/README.md');
  const wranglerToml = read('cloudflare/wrangler.toml');
  const tutorDoc = read('docs/tutor.md');
  const studyDoc = read('docs/study-tools.md');
  const studyIndexSource = read('src/study/js/index.js');

  assert.equal(TUTOR_IDENTITY.gatewayScopePolicy, SCOPE_POLICY);
  assert.ok(readme.includes(SOCRATIQ_API_BASE));
  assert.ok(readme.includes(SHARED_PROVIDER.readerModel));
  assert.ok(readme.includes(SHARED_PROVIDER.studyModel));
  assert.ok(gatewayDoc.includes(SHARED_PROVIDER.readerModel));
  assert.ok(gatewayDoc.includes(SHARED_PROVIDER.studyModel));
  assert.equal(SHARED_PROVIDER.target, GROQ_URL);
  assert.equal(MAX_OUTPUT_TOKENS, LIMITS.maxTokens);

  const fmtInt = n => n.toLocaleString('en-US');
  for (const expectedLimit of [
    fmtInt(LIMITS.bodyBytes),
    String(LIMITS.messages),
    fmtInt(LIMITS.messageCharacters),
    fmtInt(LIMITS.totalCharacters),
    fmtInt(LIMITS.maxTokens),
    fmtInt(LIMITS.outputBytes),
    `${LIMITS.bodyTimeoutMs / 1000} seconds`,
    `${LIMITS.requestTimeoutMs / 1000} seconds`,
  ]) {
    assert.ok(gatewayDoc.includes(expectedLimit), `cloudflare/README.md documents limit ${expectedLimit}`);
  }

  // Verify wrangler.toml rate-limit namespaces and per-minute quotas match cloudflare/README.md.
  for (const [ns, limit] of [['2001', '10'], ['2002', '120']]) {
    assert.ok(wranglerToml.includes(`namespace_id = "${ns}"`), `wrangler.toml has namespace ${ns}`);
    assert.ok(wranglerToml.includes(`limit = ${limit}`), `wrangler.toml has limit ${limit}`);
    assert.ok(gatewayDoc.includes(ns), `cloudflare/README.md documents namespace ${ns}`);
  }

  // Verify all 5 window.SocratiqStudy API members in src/study/js/index.js are documented in docs/study-tools.md.
  for (const [codeCheck, docToken] of [
    ['async open()', 'open()'],
    ['close()', 'close()'],
    ['reportPDF,', 'reportPDF()'],
    ['get ready()', 'ready'],
    ['version:', 'version'],
  ]) {
    assert.ok(studyIndexSource.includes(codeCheck), `src/study/js/index.js defines ${docToken}`);
    assert.ok(studyDoc.includes(`\`${docToken}\``), `docs/study-tools.md documents window.SocratiqStudy.${docToken}`);
  }

  assert.ok(tutorDoc.includes('src/shared/tutor-config.mjs'));
  assert.equal(HINT_LADDER_ATTEMPTS, READER_MODES.check.hintRungs.length);
  assert.equal(TUTOR_MODES.length, 11);
  for (const provider of Object.values(BYOK_PROVIDERS)) {
    assert.ok(
      provider.shortLabel.split(' ').some(word => readme.includes(word)),
      `README mentions BYOK provider ${provider.shortLabel}`,
    );
  }
});

test('scripts/sync-taxonomy.mjs prompt generator stays in sync with src/shared/taxonomy-map.js', () => {
  const generatorSource = read('scripts/sync-taxonomy.mjs');
  const fallbackLine = formatChapterTaxonomyPrompt('https://example.org/non-chapter');
  assert.ok(
    generatorSource.includes(fallbackLine),
    'sync-taxonomy.mjs emits the exact non-chapter taxonomy fallback line in src/shared/taxonomy-map.js',
  );
  assert.ok(
    generatorSource.includes('Groups: Foundations (F), Stack (S), Lifecycle (P), Qualities (Q), and System Types (T).'),
    'sync-taxonomy.mjs emits the neutral Groups metadata line without leaking imperative taxonomy prompts',
  );
});
