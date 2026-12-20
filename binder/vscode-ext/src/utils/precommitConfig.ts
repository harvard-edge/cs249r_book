import * as fs from 'fs';
import * as path from 'path';
import type { PrecommitFileFixer, PrecommitHook } from '../types';

export interface ParsedPrecommitConfig {
  checkHooks: PrecommitHook[];
  fixerHooks: PrecommitHook[];
  qmdFileFixers: PrecommitFileFixer[];
}

interface RawHookEntry {
  id: string;
  alias?: string;
  name?: string;
  files?: string;
  passFilenames?: boolean;
  stages: string[];
}

const FIXER_HOOK_IDS = new Set([
  'trailing-whitespace',
  'end-of-file-fixer',
  'mdformat',
  'bibtex-tidy',
  'bib-apply-mechanical',
  'book-cleanup-artifacts',
]);

const REPO_CHECK_HOOK_IDS = new Set([
  'codespell',
  'check-json',
  'check-yaml',
  'check-shared-mirrors',
  'check-stray-files',
  'check-internal-links',
  'taxonomy-check',
  'mlsysim-check-registry-gates',
]);

function unquoteYamlScalar(raw: string): string {
  const trimmed = raw.trim();
  if (!trimmed) {
    return '';
  }
  if (trimmed.startsWith('"')) {
    let out = '';
    for (let i = 1; i < trimmed.length; i += 1) {
      const ch = trimmed[i];
      if (ch === '\\' && i + 1 < trimmed.length) {
        out += trimmed[i + 1];
        i += 1;
        continue;
      }
      if (ch === '"') {
        break;
      }
      out += ch;
    }
    return out;
  }
  if (trimmed.startsWith("'")) {
    let out = '';
    for (let i = 1; i < trimmed.length; i += 1) {
      const ch = trimmed[i];
      if (ch === "'" && trimmed[i + 1] === "'") {
        out += "'";
        i += 1;
        continue;
      }
      if (ch === "'") {
        break;
      }
      out += ch;
    }
    return out;
  }
  const commentIdx = trimmed.search(/\s+#/);
  return (commentIdx === -1 ? trimmed : trimmed.slice(0, commentIdx)).trim();
}

function parseInlineStageList(raw: string): string[] {
  const value = unquoteYamlScalar(raw);
  if (!value.startsWith('[') || !value.endsWith(']')) {
    return value ? [value] : [];
  }
  return value
    .slice(1, -1)
    .split(',')
    .map(part => unquoteYamlScalar(part))
    .filter(Boolean);
}

/**
 * Parse hook definitions from `.pre-commit-config.yaml` without external YAML dependencies.
 */
export function parsePrecommitConfigYaml(yamlText: string): ParsedPrecommitConfig {
  const rawHooks: RawHookEntry[] = [];
  const lines = yamlText.replace(/\r\n/g, '\n').split('\n');

  let current: RawHookEntry | null = null;
  let hookIndent = -1;
  let inStagesList = false;
  let stagesIndent = -1;
  let blockScalarIndent = -1;
  let blockScalarKey: string | null = null;
  let blockScalarFolded = false;
  let blockScalarLines: string[] = [];

  const flushBlockScalar = () => {
    if (blockScalarIndent === -1) {
      return;
    }
    if (current && blockScalarKey === 'files') {
      const sep = blockScalarFolded ? ' ' : '\n';
      current.files = blockScalarLines.join(sep).trim();
    }
    blockScalarIndent = -1;
    blockScalarKey = null;
    blockScalarFolded = false;
    blockScalarLines = [];
  };

  for (const line of lines) {
    const trimmed = line.trim();
    if (!trimmed) {
      continue;
    }

    const indent = line.length - line.trimStart().length;

    if (blockScalarIndent !== -1) {
      if (indent > blockScalarIndent) {
        if (blockScalarKey === 'files') {
          blockScalarLines.push(trimmed);
        }
        continue;
      }
      flushBlockScalar();
    }

    if (trimmed.startsWith('#')) {
      continue;
    }

    const idMatch = line.match(/^(\s*)-\s+id:\s*(.+)$/);
    if (idMatch) {
      if (current) {
        rawHooks.push(current);
      }
      hookIndent = idMatch[1].length;
      current = {
        id: unquoteYamlScalar(idMatch[2]),
        stages: [],
      };
      inStagesList = false;
      stagesIndent = -1;
      continue;
    }

    if (!current) {
      continue;
    }

    if (indent <= hookIndent) {
      rawHooks.push(current);
      current = null;
      hookIndent = -1;
      inStagesList = false;
      stagesIndent = -1;
      continue;
    }

    if (inStagesList) {
      if (indent >= stagesIndent && trimmed.startsWith('- ')) {
        const stage = unquoteYamlScalar(trimmed.slice(2));
        if (stage) {
          current.stages.push(stage);
        }
        continue;
      }
      inStagesList = false;
      stagesIndent = -1;
    }

    const kvMatch = trimmed.match(/^([a-zA-Z0-9_-]+):\s*(.*)$/);
    if (!kvMatch) {
      continue;
    }
    const key = kvMatch[1];
    const value = kvMatch[2];
    const valueNoComment = value.trim().startsWith('#')
      ? ''
      : value.replace(/\s+#.*$/, '').trim();
    if (/^[>|](?:[+-]\d*|\d+[+-]?)$/.test(valueNoComment)) {
      blockScalarIndent = indent;
      blockScalarKey = key;
      blockScalarFolded = valueNoComment.startsWith('>');
      blockScalarLines = [];
      continue;
    }

    if (key === 'alias') {
      current.alias = unquoteYamlScalar(value);
    } else if (key === 'name') {
      current.name = unquoteYamlScalar(value);
    } else if (key === 'files') {
      current.files = unquoteYamlScalar(value);
    } else if (key === 'pass_filenames') {
      current.passFilenames = unquoteYamlScalar(value).toLowerCase() !== 'false';
    } else if (key === 'stages') {
      if (valueNoComment) {
        current.stages.push(...parseInlineStageList(value));
      } else {
        inStagesList = true;
        stagesIndent = indent;
      }
    }
  }

  flushBlockScalar();
  if (current) {
    rawHooks.push(current);
  }

  const checkHooks: PrecommitHook[] = [];
  const fixerHooks: PrecommitHook[] = [];
  const qmdFileFixers: PrecommitFileFixer[] = [];
  const seenIds = new Set<string>();

  for (const entry of rawHooks) {
    if (!entry.id) {
      continue;
    }
    const runId = entry.alias || entry.id;
    if (seenIds.has(runId)) {
      continue;
    }
    seenIds.add(runId);

    const isManualOnly = entry.stages.length > 0 && entry.stages.every(stage => stage === 'manual');
    const command = isManualOnly
      ? `pre-commit run --hook-stage manual ${runId} --all-files`
      : `pre-commit run ${runId} --all-files`;
    const label = entry.name || runId;

    const isFixer =
      FIXER_HOOK_IDS.has(entry.id) ||
      FIXER_HOOK_IDS.has(runId) ||
      entry.id.startsWith('book-format-') ||
      runId.startsWith('book-format-');
    if (isFixer) {
      fixerHooks.push({ id: runId, label, command });
      const targetsQmd =
        entry.id === 'mdformat' ||
        runId === 'mdformat' ||
        entry.id.startsWith('book-format-') ||
        runId.startsWith('book-format-');
      if (targetsQmd && entry.passFilenames !== false && !isManualOnly) {
        qmdFileFixers.push({
          id: `${runId}-current-file`,
          label: label.replace(/^Book:\s*/i, ''),
          hookId: runId,
        });
      }
      continue;
    }

    const isCheck =
      REPO_CHECK_HOOK_IDS.has(entry.id) ||
      REPO_CHECK_HOOK_IDS.has(runId) ||
      entry.id.startsWith('book-check-') ||
      runId.startsWith('book-check-');
    if (isCheck) {
      checkHooks.push({ id: runId, label, command });
    }
  }

  return { checkHooks, fixerHooks, qmdFileFixers };
}

/**
 * Load and classify hooks dynamically from `<repoRoot>/.pre-commit-config.yaml`.
 * Returns `null` if the file cannot be read or contains no recognized hooks.
 */
export function loadPrecommitConfig(repoRoot: string): ParsedPrecommitConfig | null {
  try {
    const configPath = path.join(repoRoot, '.pre-commit-config.yaml');
    if (!fs.existsSync(configPath)) {
      return null;
    }
    const text = fs.readFileSync(configPath, 'utf8');
    const parsed = parsePrecommitConfigYaml(text);
    if (parsed.checkHooks.length === 0 && parsed.fixerHooks.length === 0) {
      return null;
    }
    return parsed;
  } catch {
    return null;
  }
}
