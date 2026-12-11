import * as vscode from 'vscode';
import { randomUUID } from 'node:crypto';
import { CommandRunRecord } from '../types';

const HISTORY_KEY = 'mlsysim.commandHistory';
const MAX_HISTORY = 30;

let extensionContext: vscode.ExtensionContext | undefined;
const commandRuns: CommandRunRecord[] = [];
const commandRunsEmitter = new vscode.EventEmitter<void>();
export const onCommandRunsChanged = commandRunsEmitter.event;

export function log(message: string): void {
  console.log(`[MLSysim] ${message}`);
}

function save(): void {
  void extensionContext?.workspaceState.update(HISTORY_KEY, commandRuns);
  commandRunsEmitter.fire();
}

export function initializeRunManager(context: vscode.ExtensionContext): void {
  extensionContext = context;
  const saved = context.workspaceState.get<CommandRunRecord[]>(HISTORY_KEY, []);
  if (Array.isArray(saved)) { commandRuns.splice(0, commandRuns.length, ...saved.slice(0, MAX_HISTORY)); }
  context.subscriptions.push(commandRunsEmitter, vscode.tasks.onDidEndTaskProcess(event => {
    const task = event.execution.task.definition;
    if (task.type !== 'mlsysim') { return; }
    const record = commandRuns.find(run => run.id === task.runId);
    if (record) {
      record.status = event.exitCode === 0 ? 'succeeded' : 'failed';
      save();
    }
  }));
}

/** Keep filenames, registry keys and interpreter paths as individual process arguments. */
export async function runInTerminal(command: string[] | string, cwd: string, label: string): Promise<void> {
  const record: CommandRunRecord = {
    id: randomUUID(), label, cwd, timestamp: new Date().toISOString(), status: 'started',
    command: typeof command === 'string' ? command : command.join(' '),
    argv: Array.isArray(command) ? command : undefined,
  };
  // Command history persisted by earlier releases contains shell strings.
  const execution = typeof command === 'string'
    ? new vscode.ShellExecution(command, { cwd })
    : new vscode.ProcessExecution(command[0], command.slice(1), { cwd });
  const task = new vscode.Task({ type: 'mlsysim', runId: record.id }, vscode.workspace.workspaceFolders?.length ? vscode.TaskScope.Workspace : vscode.TaskScope.Global,
    label, 'MLSysim', execution);
  task.presentationOptions = { reveal: vscode.TaskRevealKind.Always, panel: vscode.TaskPanelKind.Shared };
  commandRuns.unshift(record);
  if (commandRuns.length > MAX_HISTORY) { commandRuns.length = MAX_HISTORY; }
  save();
  try {
    await vscode.tasks.executeTask(task);
  } catch (error) {
    record.status = 'failed';
    save();
    void vscode.window.showErrorMessage(`MLSysim: could not start ${label}: ${error}`);
  }
}

export function getRecentRuns(limit = 20): CommandRunRecord[] {
  return commandRuns.slice(0, limit);
}

export function rerunCommand(record: CommandRunRecord): Thenable<void> {
  return runInTerminal(record.argv ?? record.command, record.cwd, `${record.label} (rerun)`);
}

export function rerunLastCommand(): Thenable<unknown> {
  const last = commandRuns[0];
  return last ? rerunCommand(last) : vscode.window.showInformationMessage('MLSysim: no previous command to rerun.');
}

export function revealTerminal(): void {
  const terminals = [...vscode.window.terminals].reverse();
  for (const record of commandRuns) {
    const terminal = terminals.find(t => t.name === record.label);
    if (terminal) { terminal.show(); return; }
  }
  // Earlier releases used a single named terminal for every action.
  const terminal = terminals.find(t => t.name === 'MLSysim');
  if (terminal) { terminal.show(); }
  else { void vscode.window.showInformationMessage('Run an MLSysim command to open its terminal.'); }
}
