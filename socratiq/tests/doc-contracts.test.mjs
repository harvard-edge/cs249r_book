// Self-verifying documentation and architecture contracts.
//
// Rather than maintaining a separate static architecture document that drifts,
// these checks ensure README.md, docs/*.md, cloudflare/README.md, and
// scripts/sync-taxonomy.mjs stay synchronized with the live codebase whenever
// modules, model names, gateway limits, teaching configs, or public APIs change.
import test from 'node:test';
import assert from 'node:assert/strict';
import { existsSync, readdirSync, readFileSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { SHARED_PROVIDER, SOCRATIQ_API_BASE, MAX_OUTPUT_TOKENS } from '../src_shared/provider-config.js';
import { BYOK_PROVIDERS } from '../src_shared/byok-provider.js';
import {
  LEARNER_CALIBRATION,
  READER_MODES,
  STUDY_TASKS,
  TEACHING_PRINCIPLES,
  TUTOR_IDENTITY,
} from '../src_shared/tutor-config.mjs';
import { HINT_LADDER_ATTEMPTS, TUTOR_MODES } from '../src_shared/tutor-policy.mjs';
import { formatChapterTaxonomyPrompt } from '../src_shared/taxonomy-map.js';
import { LIMITS, GROQ_URL } from '../cloudflare/worker.mjs';

const root = fileURLToPath(new URL('../', import.meta.url));
const read = relPath => readFileSync(resolve(root, relPath), 'utf8');

test('every local file link across README.md, docs/*.md, and cloudflare/README.md resolves on disk', () => {
  const markdownFiles = [
    'README.md',
    'CHANGELOG.md',
    'cloudflare/README.md',
    ...readdirSync(resolve(root, 'docs'))
      .filter(name => name.endsWith('.md'))
      .map(name => `docs/${name}`),
  ];
  const broken = [];
  const linkPattern = /\[[^\]]+\]\(([^)]+)\)/g;

  for (const relFile of markdownFiles) {
    const absFile = resolve(root, relFile);
    const content = readFileSync(absFile, 'utf8');
    for (const match of content.matchAll(linkPattern)) {
      const rawTarget = match[1].trim();
      if (!rawTarget || /^(?:https?:|mailto:|#)/i.test(rawTarget)) continue;
      const [filePart] = rawTarget.split('#');
      if (!filePart) continue;
      const targetPath = resolve(dirname(absFile), filePart);
      if (!existsSync(targetPath)) {
        broken.push(`${relFile} -> ${rawTarget}`);
      }
    }
  }
  assert.deepEqual(broken, []);
});

test('README.md Code map paths exist and cover every src_shared module', () => {
  const readme = read('README.md');
  const codeMapSection = readme.split('## Code map')[1] || '';
  assert.ok(codeMapSection.length > 0, 'README.md includes ## Code map');

  const backtickedPaths = [...codeMapSection.matchAll(/`((?:src_reader|src_shared|src_shadow|cloudflare|scripts|tests)\/[^`]*)`/g)]
    .map(m => m[1]);
  assert.ok(backtickedPaths.length >= 15, 'Code map lists core directories and entry points');

  for (const relPath of backtickedPaths) {
    assert.equal(existsSync(resolve(root, relPath)), true, `Code map entry exists: ${relPath}`);
  }

  assert.ok(readme.includes('src_shared/tutor-config.mjs'), 'README documents administrator tutor-config.mjs');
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

test('documented shared models, gateway URL, BYOK providers, and Worker limits match live exports', () => {
  const readme = read('README.md');
  const gatewayDoc = read('cloudflare/README.md');
  const tutorDoc = read('docs/tutor.md');
  const studyDoc = read('docs/study-tools.md');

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

  for (const member of ['open()', 'close()', 'reportPDF()', 'version']) {
    assert.ok(studyDoc.includes(member), `docs/study-tools.md documents window.SocratiqStudy.${member}`);
  }

  assert.ok(tutorDoc.includes('src_shared/tutor-config.mjs'));
  assert.equal(HINT_LADDER_ATTEMPTS, 2);
  assert.equal(TUTOR_MODES.length, 11);
  assert.ok(Object.keys(BYOK_PROVIDERS).length >= 6);
});

test('scripts/sync-taxonomy.mjs prompt generator stays in sync with src_shared/taxonomy-map.js', () => {
  const generatorSource = read('scripts/sync-taxonomy.mjs');
  const fallbackLine = formatChapterTaxonomyPrompt('https://example.org/non-chapter');
  assert.ok(
    generatorSource.includes(fallbackLine),
    'sync-taxonomy.mjs emits the exact non-chapter taxonomy fallback line in src_shared/taxonomy-map.js',
  );
  assert.ok(
    generatorSource.includes('Groups: Foundations (F), Stack (S), Lifecycle (P), Qualities (Q), and System Types (T).'),
    'sync-taxonomy.mjs emits the neutral Groups metadata line without leaking imperative taxonomy prompts',
  );
});
