import * as vscode from 'vscode';
import * as path from 'path';
import { PRECOMMIT_QMD_FILE_FIXERS } from '../constants';
import { loadPrecommitConfig } from '../utils/precommitConfig';
import { getRepoRoot } from '../utils/workspace';
import { runBookCommand } from '../utils/terminal';
import type { PrecommitStatusManager } from '../validation/precommitStatusManager';

function shellQuote(value: string): string {
  return `'${value.replace(/'/g, `'\\''`)}'`;
}

/** Extract hook id from pre-commit command, including optional ``--hook-stage <stage>``. */
function parseHookIdFromCommand(command: string): string | null {
  const match = command.match(/pre-commit run (?:--hook-stage \S+\s+)?([a-zA-Z0-9_-]+)/);
  return match?.[1] ?? null;
}

export function registerPrecommitCommands(
  context: vscode.ExtensionContext,
  statusManager: PrecommitStatusManager,
): void {
  const root = getRepoRoot();
  if (!root) { return; }

  const runHookCurrentFile = async (hookId: string, label: string): Promise<void> => {
    const editor = vscode.window.activeTextEditor;
    if (!editor) {
      vscode.window.showWarningMessage('MLSysBook: open a .qmd file to run current-file fixers.');
      return;
    }

    const filePath = editor.document.uri.fsPath;
    if (!filePath.endsWith('.qmd')) {
      vscode.window.showWarningMessage('MLSysBook: current-file fixers only support .qmd files.');
      return;
    }
    if (editor.document.isDirty) {
      const saved = await editor.document.save();
      if (!saved) {
        vscode.window.showWarningMessage('MLSysBook: save the file before running current-file fixers.');
        return;
      }
    }

    const relativePath = path.relative(root, filePath);
    if (!relativePath || relativePath.startsWith('..') || path.isAbsolute(relativePath)) {
      vscode.window.showWarningMessage('MLSysBook: active file must be inside this repository.');
      return;
    }
    const normalizedRelativePath = relativePath.split(path.sep).join('/');
    const command = `pre-commit run ${hookId} --files ${shellQuote(normalizedRelativePath)}`;
    await runBookCommand(command, root, { label });
  };

  context.subscriptions.push(
    vscode.commands.registerCommand('mlsysbook.precommitRunAll', () => {
      statusManager.setRunAllPending();
      void vscode.workspace.saveAll(false).then(() => runBookCommand('pre-commit run --all-files', root, {
        label: 'Pre-commit (all hooks)',
        onComplete: (success) => statusManager.setRunAllResult(success),
      }));
    }),

    vscode.commands.registerCommand('mlsysbook.precommitRunHook', (command: string) => {
      const hookId = parseHookIdFromCommand(command);
      if (hookId) {
        statusManager.setHookPending(hookId);
      }
      void vscode.workspace.saveAll(false).then(() => runBookCommand(command, root, {
        label: 'Pre-commit (selected hook)',
        onComplete: (success) => {
          if (hookId) {
            statusManager.setHookResult(hookId, success);
          }
        },
      }));
    }),

    vscode.commands.registerCommand('mlsysbook.precommitRunHookCurrentFile', (hookId: string, label: string) => {
      void runHookCurrentFile(hookId, label);
    }),

    vscode.commands.registerCommand('mlsysbook.precommitRunFixersCurrentFile', async () => {
      const dynamicFixers = loadPrecommitConfig(root)?.qmdFileFixers;
      const fixers = dynamicFixers && dynamicFixers.length > 0
        ? dynamicFixers
        : PRECOMMIT_QMD_FILE_FIXERS;
      for (const fixer of fixers) {
        await runHookCurrentFile(fixer.hookId, `Current-file fixer: ${fixer.label}`);
      }
    }),

    vscode.commands.registerCommand('mlsysbook.validateRunAction', (command: string) => {
      void runBookCommand(command, root, {
        label: 'Binder validate (selected action)',
      });
    }),
  );
}
