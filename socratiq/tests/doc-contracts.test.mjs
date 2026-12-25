// Self-verifying documentation and architecture contracts.
//
// Rather than scattering design docs across separate files that drift out of
// sync, SocratiQ uses socratiq/README.md as its single source of architecture,
// tutor governance, storage, testing, embedding, and release documentation
// (with cloudflare/README.md beside the Worker and CHANGELOG.md for history).
//
// These checks verify:
// 1. No separate socratiq/docs/ directory reappears, and every local Markdown
//    link and GitHub-style #heading-anchor across README.md, CHANGELOG.md, and
//    cloudflare/README.md resolves on disk.
// 2. Every Mermaid diagram in README.md carries accTitle + accDescr metadata,
//    avoids raw HTML tags or unquoted parenthetical labels, and renders cleanly
//    in headless Chromium at GitHub's 880px README column width.
// 3. Every `-` context/removal line in README.md's worked tutor-config.mjs diff
//    exists verbatim in src/shared/tutor-config.mjs so the example cannot drift.
// 4. README.md's Code Map resolves every linked path on disk and covers every
//    file in src/shared/, top-level src/reader/, and scripts/.
// 5. Documented npm scripts, Node engine requirement, prompt assembly outputs,
//    Reader input limits, gateway LIMITS, wrangler.toml quotas, BYOK providers,
//    and window.SocratiqStudy members match live code.
// 6. scripts/sync-taxonomy.mjs matches src/shared/taxonomy-map.js.
import test from 'node:test';
import assert from 'node:assert/strict';
import { existsSync, readdirSync, readFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { chromium } from '@playwright/test';
import { SHARED_PROVIDER, SOCRATIQ_API_BASE, MAX_OUTPUT_TOKENS } from '../src/shared/provider-config.js';
import { BYOK_PROVIDERS } from '../src/shared/byok-provider.js';
import {
  LEARNER_CALIBRATION,
  READER_MODES,
  STUDY_TASKS,
  TEACHING_PRINCIPLES,
  TUTOR_IDENTITY,
} from '../src/shared/tutor-config.mjs';
import {
  HINT_LADDER_ATTEMPTS,
  TUTOR_MODES,
  buildStudySystemPrompt,
  buildTutorSystemPrompt,
} from '../src/shared/tutor-policy.mjs';
import { formatChapterTaxonomyPrompt } from '../src/shared/taxonomy-map.js';
import { LIMITS, GROQ_URL, SCOPE_POLICY } from '../cloudflare/worker.mjs';

const require = createRequire(import.meta.url);
const root = fileURLToPath(new URL('../', import.meta.url));
const read = relPath => readFileSync(resolve(root, relPath), 'utf8');

// Matches GitHub's heading-anchor slugifier (preserving double hyphens when
// punctuation like `&` is stripped between spaces).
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
      .trim()
      .toLowerCase()
      .replace(/[^\w -]/g, '')
      .replace(/ /g, '-');
    if (slug) slugs.add(slug);
  }
  return slugs;
}

const markdownDocs = () => ['README.md', 'CHANGELOG.md', 'cloudflare/README.md'];

test('documentation stays consolidated (no separate socratiq/docs/ directory) and every link + heading anchor resolves', () => {
  assert.equal(
    existsSync(resolve(root, 'docs')),
    false,
    'socratiq/docs/ is retired so socratiq/README.md remains the single source of documentation',
  );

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

test('README.md Mermaid diagrams carry accTitle/accDescr and render cleanly in Chromium at 880px width', { timeout: 30000 }, async t => {
  const readme = read('README.md');
  const mermaidBlocks = [...readme.matchAll(/```mermaid\n([\s\S]+?)\n```/g)].map(m => m[1]);
  assert.ok(mermaidBlocks.length >= 4, 'README.md includes at least 4 Mermaid architecture, routing, pedagogy, and release diagrams');

  for (const [idx, block] of mermaidBlocks.entries()) {
    assert.match(
      block.trim(),
      /^(?:flowchart|graph|sequenceDiagram|stateDiagram(?:-v2)?)\b/,
      `Mermaid diagram #${idx + 1} uses a GitHub-supported diagram header`,
    );
    assert.match(block, /^\s*accTitle:\s*\S+/m, `Mermaid diagram #${idx + 1} includes accTitle`);
    assert.match(block, /^\s*accDescr:\s*\S+/m, `Mermaid diagram #${idx + 1} includes accDescr`);
    assert.equal(
      /<\/?[a-z][^>]*>/i.test(block),
      false,
      `Mermaid diagram #${idx + 1} avoids raw HTML tags inside labels`,
    );
    for (const line of block.split('\n')) {
      if (/^\s*acc(?:Title|Descr):/.test(line)) continue;
      const strippedQuotes = line.replace(/"[^"]*"/g, '""');
      assert.equal(
        /\[[^\]]*[()][^\]]*\]|\{[^}]*[()][^}]*\}/.test(strippedQuotes),
        false,
        `Mermaid diagram #${idx + 1} quotes labels with parentheses: ${line.trim()}`,
      );
    }
  }

  const mermaidBundle = readFileSync(require.resolve('mermaid/dist/mermaid.min.js'), 'utf8');
  const browser = await chromium.launch();
  t.after(() => browser.close());
  const page = await browser.newPage({ viewport: { width: 880, height: 1000 } });
  await page.setContent(
    '<!doctype html><html><body style="margin:0;width:880px;background:#fff;"><div id="root" style="width:880px;"></div></body></html>',
  );
  await page.addScriptTag({ content: mermaidBundle });
  await page.evaluate(() =>
    window.mermaid.initialize({ startOnLoad: false, securityLevel: 'strict', theme: 'default' }),
  );

  for (let i = 0; i < mermaidBlocks.length; i += 1) {
    const metrics = await page.evaluate(
      async ({ code, idx }) => {
        const { svg } = await window.mermaid.render(`readme_m_${idx}`, code);
        const rootEl = document.getElementById('root');
        rootEl.innerHTML = svg;
        const svgEl = rootEl.querySelector('svg');
        const rect = svgEl.getBoundingClientRect();
        const titleText = svgEl.querySelector('title')?.textContent?.trim() || '';
        return { width: rect.width, height: rect.height, titleText };
      },
      { code: mermaidBlocks[i], idx: i + 1 },
    );
    assert.ok(metrics.width > 100 && metrics.width <= 880, `Diagram #${i + 1} fits 880px column (${metrics.width}px)`);
    assert.ok(metrics.height > 80, `Diagram #${i + 1} has non-empty height (${metrics.height}px)`);
    assert.ok(metrics.titleText.length > 0, `Diagram #${i + 1} renders accessible <title>`);
  }
});

test('README.md worked tutor-config.mjs diff applies cleanly against live tutor-config.mjs lines', () => {
  const readme = read('README.md');
  const tutorConfigSource = read('src/shared/tutor-config.mjs');
  const diffBlock = readme.match(/```diff\n([\s\S]+?)\n```/)?.[1] || '';
  assert.ok(diffBlock.includes('tutor-config.mjs'), 'README.md includes worked diff for tutor-config.mjs');

  const sourceLines = new Set(tutorConfigSource.split('\n'));
  const removedLines = diffBlock
    .split('\n')
    .filter(line => line.startsWith('-') && !line.startsWith('---'))
    .map(line => line.slice(1));
  assert.ok(removedLines.length >= 3, 'Worked diff checks at least 3 live source lines');
  for (const line of removedLines) {
    assert.ok(
      sourceLines.has(line),
      `Worked diff "-" line matches src/shared/tutor-config.mjs verbatim: ${line}`,
    );
  }
});

test('README.md Code Map resolves every listed path and covers all src/shared, top-level src/reader, and scripts files', () => {
  const readme = read('README.md');
  const codeMapSection = (readme.split('## 6. Code Map')[1] || '').split('\n## 7.')[0] || '';
  assert.ok(codeMapSection.length > 0, 'README.md includes ## 6. Code Map section');

  const linkedPaths = [...codeMapSection.matchAll(/\[`([^`]+)`\]\(([^)]+)\)/g)].map(([_, label, target]) => ({
    label: label.replace(/\/$/, ''),
    target: target.replace(/\/$/, ''),
  }));
  assert.ok(linkedPaths.length >= 45, 'Code Map links all task and module inventory entries');

  const resolvedSet = new Set();
  for (const { label, target } of linkedPaths) {
    assert.equal(label, target, `Code Map link label matches relative path: ${label}`);
    assert.equal(existsSync(resolve(root, target)), true, `Code Map target exists on disk: ${target}`);
    resolvedSet.add(target);
  }

  for (const dir of ['src/shared', 'src/reader', 'scripts']) {
    const files = readdirSync(resolve(root, dir), { withFileTypes: true })
      .filter(entry => entry.isFile() && /\.(?:js|mjs|py|sh)$/.test(entry.name))
      .map(entry => `${dir}/${entry.name}`);
    for (const relPath of files) {
      assert.ok(resolvedSet.has(relPath), `README.md Code Map links ${relPath}`);
    }
  }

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

test('documented npm scripts, Node engine, prompt outputs, Reader caps, gateway limits, wrangler quotas, and Study API match live code', () => {
  const pkg = JSON.parse(read('package.json'));
  assert.ok(pkg.engines?.node?.includes('22'), 'package.json declares Node 22+ engine requirement');
  const scripts = pkg.scripts || {};
  for (const relFile of markdownDocs()) {
    const content = read(relFile);
    for (const match of content.matchAll(/npm run ([a-z0-9:_-]+)/gi)) {
      const scriptName = match[1];
      assert.ok(Object.hasOwn(scripts, scriptName), `${relFile} references defined npm script "${scriptName}"`);
    }
  }

  const readerPreview = buildTutorSystemPrompt({ mode: 'explain', level: 'advanced', volume: 'vol2' });
  const studyPreview = buildStudySystemPrompt({ task: 'sectionQuiz', level: 'advanced', volume: 'vol2' });
  assert.ok(
    readerPreview.includes(`at most ${READER_MODES.wordLimits.explain} words`),
    'buildTutorSystemPrompt reflects READER_MODES.wordLimits.explain',
  );
  assert.ok(
    studyPreview.includes(`Write ${STUDY_TASKS.sectionQuiz.questionCount} multiple-choice questions`),
    'buildStudySystemPrompt reflects STUDY_TASKS.sectionQuiz.questionCount',
  );
  assert.ok(
    STUDY_TASKS.noQuizzesMessage.includes(`(${STUDY_TASKS.sectionQuiz.questionCount} questions`),
    'STUDY_TASKS.noQuizzesMessage dynamically reflects sectionQuiz.questionCount',
  );

  const readme = read('README.md');
  const readerTransportSource = read('src/reader/transport.mjs');
  const readerUiSource = read('src/reader/ui.js');
  const gatewayDoc = read('cloudflare/README.md');
  const wranglerToml = read('cloudflare/wrangler.toml');
  const studyIndexSource = read('src/study/js/index.js');

  // Verify Reader input limits & auto-retry constants match README tables.
  assert.ok(readerTransportSource.includes('INPUT_CHARACTER_BUDGET = 18_000') && readme.includes('18,000 characters'));
  assert.ok(readerTransportSource.includes('question: 2_000') && readme.includes('2,000 characters'));
  assert.ok(readerTransportSource.includes('quote: 8_000') && readme.includes('8,000 characters'));
  assert.ok(readerTransportSource.includes('context: 12_000') && readme.includes('12,000 characters'));
  assert.ok(readerTransportSource.includes('timeoutMs = 45_000') && readme.includes('45 seconds'));
  assert.ok(readerUiSource.includes('MAX_AUTO_RETRY_SECONDS = 120') && readme.includes('120 seconds'));

  assert.equal(TUTOR_IDENTITY.gatewayScopePolicy, SCOPE_POLICY);
  assert.ok(readme.includes(SOCRATIQ_API_BASE));
  assert.ok(readme.includes(SHARED_PROVIDER.readerModel));
  assert.ok(readme.includes(SHARED_PROVIDER.studyModel));
  assert.ok(gatewayDoc.includes(SHARED_PROVIDER.readerModel));
  assert.ok(gatewayDoc.includes(SHARED_PROVIDER.studyModel));
  assert.equal(SHARED_PROVIDER.target, GROQ_URL);
  assert.equal(MAX_OUTPUT_TOKENS, LIMITS.maxTokens);

  const escapeRegExp = s => s.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
  const fmtInt = n => n.toLocaleString('en-US');
  for (const [rowLabel, expectedVal] of [
    ['Request size', `${fmtInt(LIMITS.bodyBytes)} bytes`],
    ['Messages', String(LIMITS.messages)],
    ['Characters in one message', fmtInt(LIMITS.messageCharacters)],
    ['Characters in all messages', fmtInt(LIMITS.totalCharacters)],
    ['Output tokens', fmtInt(LIMITS.maxTokens)],
    ['Response size', `${fmtInt(LIMITS.outputBytes)} bytes`],
    ['Time to read the request', `${LIMITS.bodyTimeoutMs / 1000} seconds`],
    ['Time for the whole request', `${LIMITS.requestTimeoutMs / 1000} seconds`],
  ]) {
    assert.match(
      gatewayDoc,
      new RegExp(`\\|\\s*${escapeRegExp(rowLabel)}\\s*\\|\\s*${escapeRegExp(expectedVal)}\\s*\\|`),
      `cloudflare/README.md table row "${rowLabel}" matches LIMITS (${expectedVal})`,
    );
  }

  for (const [limiterName, ns, limit] of [
    ['AI_RATE_LIMITER', '2001', '10'],
    ['GLOBAL_RATE_LIMITER', '2002', '120'],
  ]) {
    assert.ok(wranglerToml.includes(`namespace_id = "${ns}"`), `wrangler.toml has namespace ${ns}`);
    assert.ok(wranglerToml.includes(`limit = ${limit}`), `wrangler.toml has limit ${limit}`);
    assert.match(
      gatewayDoc,
      new RegExp(`\\|\\s*\`${limiterName}\`\\s*\\|\\s*${limit}\\s*\\|[^|]+\\|\\s*\`${ns}\`\\s*\\|`),
      `cloudflare/README.md row for ${limiterName} matches limit=${limit} and namespace=${ns}`,
    );
  }

  for (const [codeCheck, docToken] of [
    ['async open()', 'open()'],
    ['close()', 'close()'],
    ['reportPDF,', 'reportPDF()'],
    ['get ready()', 'ready'],
    ['version:', 'version'],
  ]) {
    assert.ok(studyIndexSource.includes(codeCheck), `src/study/js/index.js defines ${docToken}`);
    assert.ok(readme.includes(`\`${docToken}\``), `README.md documents window.SocratiqStudy.${docToken}`);
  }

  assert.equal(HINT_LADDER_ATTEMPTS, READER_MODES.check.hintRungs.length);
  assert.equal(TUTOR_MODES.length, 11);
  for (const provider of Object.values(BYOK_PROVIDERS)) {
    const labelToMatch = provider.id === 'anthropic' ? 'Anthropic Claude' : provider.shortLabel;
    assert.ok(readme.includes(labelToMatch), `README mentions BYOK provider ${labelToMatch}`);
  }

  // Verify SocratiQ paper arXiv + ACM DOI links and BibTeX citation stay documented.
  assert.ok(readme.includes('https://arxiv.org/abs/2502.00341'), 'README links to arXiv:2502.00341');
  assert.ok(readme.includes('https://doi.org/10.1145/3743646.3750010'), 'README links to ACM WCAE 25 DOI');
  assert.ok(readme.includes('@inproceedings{jabbour2025socratiq,'), 'README includes BibTeX citation');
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
