import { readFile } from 'node:fs/promises';
import { resolve } from 'node:path';
import { callMlsysimJson, readPython } from './mlsysimCli';

export interface ZooEntry {
  key: string;
  name: string;
  category: string;
  flops?: string;
  bandwidth?: string;
  architecture?: string;
  parameters?: string;
}

export type Zoo = Record<'hardware' | 'models', ZooEntry[]>;

interface ContextEntry {
  name: string;
  detail: string;
}

async function readRegistryApi<T>(root: string, group: string): Promise<T> {
  const program = await readFile(resolve(__dirname, '../../resources/registries.py'), 'utf8');
  // Use the same Python import path as "python -m mlsysim" in a source checkout.
  return JSON.parse(await readPython(root, ['-c', program, group]));
}

export async function readZoo(root: string): Promise<Zoo> {
  try {
    const zoo = await callMlsysimJson<Zoo>(root, ['zoo']);
    const groups = [zoo.hardware, zoo.models];
    if (groups.every(rows => Array.isArray(rows) && rows.every(row => row.key && row.name && row.category))) {
      return zoo;
    }
  } catch (error) {
    // Older CLI releases print one JSON document per registry.
    if (!(error instanceof SyntaxError)) { throw error; }
  }
  return readRegistryApi<Zoo>(root, 'zoo');
}

export function readContextRegistries(root: string) {
  return readRegistryApi<Record<'systems' | 'infra', ContextEntry[]>>(root, 'context');
}
