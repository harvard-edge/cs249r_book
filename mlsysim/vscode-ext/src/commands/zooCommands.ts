import * as vscode from 'vscode';
import { runMlsysim } from '../utils/mlsysimCli';

export function registerZooCommands(context: vscode.ExtensionContext, root: string): void {
  context.subscriptions.push(
    vscode.commands.registerCommand('mlsysim.zooHardware', () => runMlsysim(['zoo', 'hardware'], root, 'Zoo: Hardware')),
    vscode.commands.registerCommand('mlsysim.zooModels', () => runMlsysim(['zoo', 'models'], root, 'Zoo: Models')),
  );
}
