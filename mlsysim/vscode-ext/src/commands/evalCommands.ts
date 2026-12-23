import * as vscode from 'vscode';
import { basename } from 'path';
import { runMlsysim } from '../utils/mlsysimCli';
import { readZoo, ZooEntry } from '../utils/zoo';

function selectEntry(rows: ZooEntry[], title: string) {
  const choices = rows.map(row => ({ label: row.name, description: row.key, detail: row.category, key: row.key }));
  return vscode.window.showQuickPick(choices, { title, matchOnDescription: true });
}

async function selectYaml(title: string): Promise<string | undefined> {
  const files = await vscode.window.showOpenDialog({
    canSelectMany: false,
    filters: { YAML: ['yaml', 'yml'] },
    title,
  });
  return files?.[0]?.fsPath;
}

async function positiveInput(prompt: string): Promise<string | undefined> {
  const value = await vscode.window.showInputBox({
    prompt,
    validateInput(input) {
      const number = Number(input);
      return Number.isFinite(number) && number > 0 ? undefined : 'Enter a positive number.';
    },
  });
  return value === undefined ? undefined : String(Number(value));
}

export function registerEvalCommands(context: vscode.ExtensionContext, root: string): void {
  context.subscriptions.push(
    vscode.commands.registerCommand('mlsysim.evalQuick', async () => {
      let zoo;
      try {
        zoo = await readZoo(root);
      } catch (error) {
        vscode.window.showErrorMessage(`Cannot read the MLSysIM registries. Check mlsysim.pythonPath. ${error}`);
        return;
      }
      const model = await selectEntry(zoo.models, 'Select a model workload');
      if (!model) { return; }
      const hardware = await selectEntry(zoo.hardware, 'Select target hardware');
      if (!hardware) { return; }

      const config = vscode.workspace.getConfiguration('mlsysim');
      return runMlsysim([
        'eval', model.key, hardware.key,
        '--batch-size', String(config.get<number>('defaultBatchSize', 1)),
        '--precision', config.get<string>('defaultPrecision', 'fp16'),
        '--efficiency', String(config.get<number>('defaultEfficiency', 0.5)),
      ], root, `Eval: ${model.label} on ${hardware.label}`);
    }),
    vscode.commands.registerCommand('mlsysim.evalYaml', async () => {
      const file = await selectYaml('Select scenario YAML');
      if (file) { return runMlsysim(['eval', file], root, `Eval: ${basename(file)}`); }
    }),
    vscode.commands.registerCommand('mlsysim.evalCurrentFile', (resource?: vscode.Uri) => {
      const file = resource?.fsPath ?? vscode.window.activeTextEditor?.document.uri.fsPath;
      if (!file || !/\.ya?ml$/i.test(file)) {
        vscode.window.showWarningMessage('MLSysim: open a YAML scenario file first.');
        return;
      }
      return runMlsysim(['eval', file], root, `Eval: ${basename(file)}`);
    }),
    vscode.commands.registerCommand('mlsysim.exportSchema', () => runMlsysim(['schema'], root, 'Export Schema')),
  );

  for (const [command, subcommand, label] of [
    ['mlsysim.optimizeParallelism', 'parallelism', 'Optimize Parallelism'],
    ['mlsysim.optimizeBatching', 'batching', 'Optimize Batching'],
    ['mlsysim.optimizePlacement', 'placement', 'Optimize Placement'],
  ]) {
    context.subscriptions.push(vscode.commands.registerCommand(command, async () => {
      const file = await selectYaml(`Select scenario YAML for ${label}`);
      if (!file) { return; }
      const args = ['optimize', subcommand, file];
      if (subcommand === 'batching') {
        const latency = await positiveInput('P99 latency limit in milliseconds');
        if (latency === undefined) { return; }
        const rate = await positiveInput('Arrival rate in queries per second');
        if (rate === undefined) { return; }
        args.push('--sla-ms', latency, '--qps', rate);
      }
      return runMlsysim(args, root, `${label}: ${basename(file)}`);
    }));
  }
}
