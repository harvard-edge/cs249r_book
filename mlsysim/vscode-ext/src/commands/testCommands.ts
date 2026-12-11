import * as vscode from 'vscode';
import { runPython, runMlsysim } from '../utils/mlsysimCli';
import { isSourceProject } from '../utils/workspace';

export const testSuites = [
  { label: 'Quick (Engine + Hardware)', category: 'all', args: ['-m', 'pytest', 'tests/solvers/test_engine.py', 'tests/registry/test_hardware.py', '-v'] },
  { label: 'Engine Tests', category: 'categories', args: ['-m', 'pytest', 'tests/solvers/test_engine.py', '-v'] },
  { label: 'Hardware Tests', category: 'categories', args: ['-m', 'pytest', 'tests/registry/test_hardware.py', '-v'] },
  { label: 'Solver Suite', category: 'categories', args: ['-m', 'pytest', 'tests/solvers/test_solver_suite.py', '-v'] },
  { label: 'Empirical Validation', category: 'categories', args: ['-m', 'pytest', 'tests/validation/test_empirical.py', '-v'] },
  { label: 'SOTA Paradigm', category: 'categories', args: ['-m', 'pytest', 'tests/solvers/test_sota.py', '-v'] },
  { label: 'Registry Contract', category: 'validation', args: ['-m', 'pytest', 'tests/registry/test_registry_loader_contract.py', '-v'] },
  { label: 'Provenance Audit', category: 'validation', args: ['-m', 'mlsysim.tools.audit_provenance', '--scope', 'all', '--strict'] },
];

export function registerTestCommands(context: vscode.ExtensionContext, root: string): void {
  function sourceAction(args: string[], label: string): Thenable<unknown> {
    if (!isSourceProject(root)) {
      return vscode.window.showInformationMessage('Open an MLSysim source checkout to run its development checks.');
    }
    return runPython(args, root, label);
  }

  context.subscriptions.push(
    vscode.commands.registerCommand('mlsysim.runAllTests', () => sourceAction(['-m', 'pytest', 'tests/', '-v'], 'All Tests')),
    vscode.commands.registerCommand('mlsysim.runTestSuite', async (label?: string) => {
      const suite = label ? testSuites.find(s => s.label === label)
        : await vscode.window.showQuickPick(testSuites, { placeHolder: 'Select a test suite' });
      if (suite) { await sourceAction(suite.args, suite.label); }
    }),
    vscode.commands.registerCommand('mlsysim.validateAnchors',
      () => sourceAction(['-m', 'paper.scripts.validate_anchors'], 'Validate Paper Anchors')),
    vscode.commands.registerCommand('mlsysim.healthCheck', () => runMlsysim(['zoo', 'hardware'], root, 'Health Check')),
  );
}
