import * as vscode from 'vscode';
import { execFile } from 'node:child_process';
import { promisify } from 'node:util';
import { runInTerminal } from './terminal';

const exec = promisify(execFile);

function pythonPath(): string {
  return vscode.workspace.getConfiguration('mlsysim').get<string>('pythonPath', 'python3');
}

export async function readPython(cwd: string, args: string[]): Promise<string> {
  const { stdout } = await exec(pythonPath(), args, { cwd, timeout: 30_000, encoding: 'utf8' });
  return stdout.trim();
}

export async function callMlsysimJson<T>(cwd: string, args: string[]): Promise<T> {
  return JSON.parse(await readPython(cwd, ['-m', 'mlsysim', '-o', 'json', ...args])) as T;
}

export function runPython(args: string[], cwd: string, label: string): Thenable<void> {
  return runInTerminal([pythonPath(), ...args], cwd, label);
}

export function runMlsysim(args: string[], cwd: string, label: string): Thenable<void> {
  return runPython(['-m', 'mlsysim', ...args], cwd, label);
}
