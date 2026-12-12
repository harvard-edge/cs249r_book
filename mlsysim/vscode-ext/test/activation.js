const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const { setTimeout: delay } = require('node:timers/promises');
const vscode = require('vscode');

async function waitFor(predicate, message) {
  const deadline = Date.now() + 10000;
  while (!predicate() && Date.now() < deadline) { await delay(50); }
  assert.ok(predicate(), message);
}

exports.run = async function () {
  const extension = vscode.extensions.getExtension('mlsysbook.mlsysim-workbench');
  assert.ok(extension, 'workbench extension missing');
  assert.equal(fs.realpathSync(path.dirname(extension.extensionPath)),
    fs.realpathSync(process.env.MLSYSIM_TEST_EXTENSIONS), 'expected the installed VSIX');
  await vscode.commands.executeCommand('mlsysim.refreshZoo');
  assert.ok(extension.isActive, 'refreshZoo must activate the workbench');

  const { commands, views } = extension.packageJSON.contributes;
  const registered = await vscode.commands.getCommands();
  for (const { command } of commands) {
    assert.ok(registered.includes(command), `missing command: ${command}`);
  }
  for (const { id } of views.mlsysim) {
    await vscode.commands.executeCommand(`${id}.focus`);
  }
  // Exercise the installed provider and its item command inside the extension host.
  // Driving list.select would depend on which workbench widget currently has keyboard focus.
  const { ScenarioTreeProvider } = require(path.join(extension.extensionPath, 'out/providers/scenarioTreeProvider'));
  const provider = new ScenarioTreeProvider(process.env.MLSYSIM_TEST_CWD);
  const item = (await provider.getChildren())[0];
  assert.equal(item?.command?.command, 'vscode.open', 'expected a scenario in the tree');
  await vscode.commands.executeCommand(item.command.command, ...item.command.arguments);
  const scenario = item.command.arguments[0].fsPath;
  await waitFor(() => vscode.window.activeTextEditor?.document.uri.fsPath === scenario,
    'scenario item must open its YAML file');
  const command = process.env.MLSYSIM_TEST_COMMAND;
  const task = await new Promise((resolve, reject) => {
    const timer = setTimeout(() => {
      listener.dispose();
      reject(new Error(`${command} did not finish`));
    }, 30000);
    const listener = vscode.tasks.onDidEndTaskProcess(({ execution, exitCode }) => {
      if (execution.task.source !== 'MLSysim') { return; }
      clearTimeout(timer);
      listener.dispose();
      const program = execution.task.execution;
      resolve({
        name: execution.task.name, interpreter: program?.process, args: program?.args, cwd: program?.options?.cwd,
        terminalNames: vscode.window.terminals.map(terminal => terminal.name), exitCode,
      });
    });
    vscode.commands.executeCommand(command).then(undefined, reject);
  });
  assert.equal(task.interpreter, vscode.workspace.getConfiguration('mlsysim').get('pythonPath'));
  assert.equal(fs.realpathSync(task.cwd), fs.realpathSync(process.env.MLSYSIM_TEST_CWD));
  if (command === 'mlsysim.evalCurrentFile') {
    assert.deepEqual(task.args, ['-m', 'mlsysim', 'eval', scenario]);
  }
  assert.equal(task.exitCode, 0, `${command} must run the configured CLI`);
  const taskTerminal = vscode.window.terminals.find(terminal => terminal.name === task.name);
  assert.ok(taskTerminal, 'expected the completed task terminal');
  const emitter = new vscode.EventEmitter();
  const other = vscode.window.createTerminal({ name: 'Workbench test terminal', pty: {
    onDidWrite: emitter.event, open() {}, close() {},
  } });
  try {
    other.show();
    await waitFor(() => vscode.window.activeTerminal === other, 'could not select the second terminal');
    await vscode.commands.executeCommand('mlsysim.revealTerminal');
    await waitFor(() => vscode.window.activeTerminal === taskTerminal, 'reveal must reselect the completed task terminal');
  } finally {
    other.dispose();
    emitter.dispose();
  }
  fs.writeFileSync(process.env.MLSYSIM_TEST_RESULT, JSON.stringify({
    vscode: vscode.version, installedExtension: extension.extensionPath,
    commands: commands.length, views: views.mlsysim.map(view => view.id), scenario, task, revealed: taskTerminal.name,
  }));
};
