import * as vscode from 'vscode';
import * as fs from 'node:fs';
import * as os from 'node:os';
import * as path from 'node:path';

export function isSourceProject(dir: string): boolean {
  return fs.existsSync(path.join(dir, 'pyproject.toml'))
    && fs.existsSync(path.join(dir, 'mlsysim', '__main__.py'));
}

/** Use the importable checkout when present, otherwise use the installed CLI in the workspace. */
export function getProjectRoot(): string {
  const folders = vscode.workspace.workspaceFolders ?? [];
  for (const folder of folders) {
    const dir = folder.uri.fsPath;
    for (const candidate of [dir, path.join(dir, 'mlsysim'), path.dirname(dir)]) {
      if (isSourceProject(candidate)) { return candidate; }
    }
  }
  return folders[0]?.uri.fsPath ?? os.homedir();
}

export function getScenarioDirectory(root: string): string | undefined {
  if (isSourceProject(root)) { return path.join(root, 'examples', 'yaml'); }
  return vscode.workspace.workspaceFolders?.[0]?.uri.fsPath;
}
