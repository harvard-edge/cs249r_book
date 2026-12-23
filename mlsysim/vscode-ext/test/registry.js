// Exercise the compiled workbench with scripted dialog responses and the package's CLI.
const assert = require('node:assert/strict');
const { execFileSync } = require('node:child_process');
const fs = require('node:fs');
const Module = require('node:module');
const os = require('node:os');
const path = require('node:path');

const root = path.resolve(__dirname, '../..');
const python = process.env.MLSYSIM_PYTHON || 'python3';
const commands = new Map();
const window = {};
const vscode = {
  window,
  workspace: { getConfiguration: () => ({ get: (key, fallback) => key === 'pythonPath' ? python : fallback }) },
  commands: { registerCommand: (key, handler) => commands.set(key, handler) },
  EventEmitter: class { fire() {} },
  TreeItem: class { constructor(label) { this.label = label; } },
  TreeItemCollapsibleState: { None: 0, Expanded: 2 },
  ThemeIcon: class {},
};

const load = Module._load;
Module._load = function (id, ...args) {
  return id === 'vscode' ? vscode : load.call(this, id, ...args);
};
const { registerEvalCommands } = require('../out/commands/evalCommands');
const { ZooTreeProvider } = require('../out/providers/zooTreeProvider');
const terminal = require('../out/utils/terminal');
const cliBridge = require('../out/utils/mlsysimCli');
const { readZoo } = require('../out/utils/zoo');
Module._load = load;

function cli(args) {
  return JSON.parse(execFileSync(python, ['-m', 'mlsysim', '-o', 'json', ...args], { cwd: root, encoding: 'utf8' }));
}

async function run() {
  const scenarios = fs.mkdtempSync(path.join(os.tmpdir(), 'mlsysim editor '));
  try {
    const recipes = JSON.parse(fs.readFileSync(path.join(__dirname, '../snippets/mlsys-yaml.code-snippets'), 'utf8'));
    for (const { body, prefix } of Object.values(recipes)) {
      const file = path.join(scenarios, prefix + '.yaml');
      const yaml = body.join('\n').replace(/\$\{\d+:([^}]+)\}/g, '$1')
        .replace(/\$\{\d+\|([^}]+)\|\}/g, (_, choices) => choices.split(',')[0]);
      fs.writeFileSync(file, yaml);
      assert.equal(cli(['eval', file]).p_status, 'PASS', prefix);
    }

    const registry = cli(['zoo']);
    // Previous CLI releases emit separate JSON documents or omit registry keys.
    const callMlsysimJson = cliBridge.callMlsysimJson;
    try {
      for (const oldResponse of [
        () => { throw new SyntaxError('multiple JSON documents'); },
        () => ({ hardware: [{ name: 'GPU' }], models: [{ name: 'Model' }] }),
      ]) {
        cliBridge.callMlsysimJson = oldResponse;
        const previous = await readZoo(root);
        for (const kind of ['hardware', 'models']) {
          const keys = rows => rows.map(entry => entry.key).sort();
          assert.deepEqual(keys(previous[kind]), keys(registry[kind]));
        }
      }
    } finally {
      cliBridge.callMlsysimJson = callMlsysimJson;
    }
    const tree = new ZooTreeProvider(root);
    const categories = await tree.getChildren();
    const groups = await tree.getChildren(categories.find(node => node.categoryId === 'hardware'));
    const coral = registry.hardware.find(row => row.key === 'Coral');
    assert.ok(coral, 'Coral registry entry');
    const devices = await tree.getChildren(groups.find(node => node.label === coral.category));
    assert.ok(devices.find(node => node.label === coral.name).description.includes(coral.bandwidth));
    for (const category of ['systems', 'infra']) {
      const entries = await tree.getChildren(categories.find(node => node.categoryId === category));
      assert.ok(entries.length && entries.every(entry => entry.label !== 'Registry unavailable'), category);
    }

    registerEvalCommands({ subscriptions: [] }, root);
    let args;
    terminal.runInTerminal = argv => {
      assert.deepEqual(argv.slice(0, 3), [python, '-m', 'mlsysim']);
      args = argv.slice(3);
    };
    const selections = [['models', 'GPT2'], ['hardware', 'H100']];
    window.showQuickPick = choices => {
      const [kind, key] = selections.shift();
      assert.deepEqual(choices.map(choice => choice.key), registry[kind].map(row => row.key));
      return choices.find(choice => choice.key === key);
    };
    await commands.get('mlsysim.evalQuick')();
    assert.deepEqual(args.slice(0, 3), ['eval', 'GPT2', 'H100']);
    assert.equal(cli(args).p_status, 'PASS');

    const file = path.join(scenarios, 'one token.yaml');
    fs.writeFileSync(file, fs.readFileSync(path.join(scenarios, 'mlsys-scenario.yaml'), 'utf8')
      .replace(/seq_len: \d+/, 'seq_len: 1'));
    window.showOpenDialog = () => [{ fsPath: file }];
    const bounds = ['1000', '0.01'];
    window.showInputBox = options => {
      assert.ok(options.validateInput('0'));
      assert.ok(options.validateInput('NaN'));
      const value = bounds.shift();
      assert.equal(options.validateInput(value), undefined);
      return value;
    };
    await commands.get('mlsysim.optimizeBatching')();
    assert.deepEqual(args, ['optimize', 'batching', file, '--sla-ms', '1000', '--qps', '0.01']);
    assert.equal(cli(args).is_feasible, true);
    args = undefined;
    window.showInputBox = () => undefined;
    await commands.get('mlsysim.optimizeBatching')();
    assert.equal(args, undefined);
    console.log('Editor CLI checks passed for snippets, registry choices, Coral bandwidth, and batching.');
  } finally {
    fs.rmSync(scenarios, { recursive: true, force: true });
  }
}

run().catch(error => { console.error(error); process.exitCode = 1; });
