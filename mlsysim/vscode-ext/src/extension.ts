import * as vscode from 'vscode';
import { getProjectRoot, getScenarioDirectory } from './utils/workspace';
import { initializeRunManager, runInTerminal, rerunLastCommand, rerunCommand, revealTerminal, log } from './utils/terminal';
import { ZooTreeProvider } from './providers/zooTreeProvider';
import { ScenarioTreeProvider } from './providers/scenarioTreeProvider';
import { TestTreeProvider } from './providers/testTreeProvider';
import { RunHistoryProvider } from './providers/runHistoryProvider';
import { InfoTreeProvider } from './providers/infoTreeProvider';
import { registerEvalCommands } from './commands/evalCommands';
import { registerTestCommands } from './commands/testCommands';
import { registerZooCommands } from './commands/zooCommands';
import { CommandRunRecord } from './types';

export function activate(context: vscode.ExtensionContext): void {
  const root = getProjectRoot();
  log(`Activated with project root: ${root}`);

  initializeRunManager(context);

  // --- Tree view providers ---
  const zooProvider = new ZooTreeProvider(root);
  const scenarioProvider = new ScenarioTreeProvider(root);
  const testProvider = new TestTreeProvider(root);
  const runHistoryProvider = new RunHistoryProvider();
  const infoProvider = new InfoTreeProvider(root);

  context.subscriptions.push(
    vscode.window.createTreeView('mlsysim.zoo', { treeDataProvider: zooProvider, showCollapseAll: true }),
    vscode.window.createTreeView('mlsysim.scenarios', { treeDataProvider: scenarioProvider }),
    vscode.window.createTreeView('mlsysim.tests', { treeDataProvider: testProvider }),
    vscode.window.createTreeView('mlsysim.runs', { treeDataProvider: runHistoryProvider }),
    vscode.window.createTreeView('mlsysim.info', { treeDataProvider: infoProvider }),
    runHistoryProvider,
  );

  // --- Generic action command ---
  context.subscriptions.push(
    vscode.commands.registerCommand('mlsysim.runAction', (command?: string | string[], label = 'MLSysim') => {
      if (command?.length) { return runInTerminal(command, root, label); }
      return vscode.window.showInformationMessage('Choose an action in the MLSysim sidebar.');
    }),
  );

  // --- Refresh commands ---
  context.subscriptions.push(
    vscode.commands.registerCommand('mlsysim.refreshZoo', () => zooProvider.refresh()),
    vscode.commands.registerCommand('mlsysim.refreshScenarios', () => scenarioProvider.refresh()),
    vscode.commands.registerCommand('mlsysim.refreshTests', () => testProvider.refresh()),
    vscode.commands.registerCommand('mlsysim.refreshRuns', () => runHistoryProvider.refresh()),
  );

  // --- Terminal commands ---
  context.subscriptions.push(
    vscode.commands.registerCommand('mlsysim.rerunLastCommand', () => rerunLastCommand()),
    vscode.commands.registerCommand('mlsysim.rerunCommand', (record?: CommandRunRecord) => record ? rerunCommand(record) : rerunLastCommand()),
    vscode.commands.registerCommand('mlsysim.revealTerminal', () => revealTerminal()),
  );

  // --- Register command groups ---
  registerEvalCommands(context, root);
  registerTestCommands(context, root);
  registerZooCommands(context, root);

  // --- Watch for scenario file changes ---
  const scenarioDirectory = getScenarioDirectory(root);
  if (scenarioDirectory) {
    const watcher = vscode.workspace.createFileSystemWatcher(new vscode.RelativePattern(scenarioDirectory, '*.{yaml,yml}'));
    watcher.onDidChange(() => scenarioProvider.refresh());
    watcher.onDidCreate(() => scenarioProvider.refresh());
    watcher.onDidDelete(() => scenarioProvider.refresh());
    context.subscriptions.push(watcher);
  }
  context.subscriptions.push(vscode.workspace.onDidChangeConfiguration(event => {
    if (event.affectsConfiguration('mlsysim.pythonPath')) {
      zooProvider.refresh();
      infoProvider.refresh();
    }
  }));

  log('Extension fully activated.');
}

export function deactivate(): void {
  // nothing to clean up
}
