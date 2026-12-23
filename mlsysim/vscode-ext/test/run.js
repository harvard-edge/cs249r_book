// Package once, then load the installed VSIX in an isolated profile for each layout.
const { execFileSync } = require('node:child_process');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');
const { engines } = require('../package.json');
const { createVSIX } = require('@vscode/vsce');
const { downloadAndUnzipVSCode, resolveCliArgsFromVSCodeExecutablePath, runTests } = require('@vscode/test-electron');

async function main() {
  const extensionRoot = path.resolve(__dirname, '..');
  const packageRoot = path.dirname(extensionRoot);
  const temp = fs.mkdtempSync(path.join(os.tmpdir(), 'mlsysim-vsix-'));
  try {
    const archive = path.join(temp, 'workbench.vsix');
    await createVSIX({ cwd: extensionRoot, packagePath: archive, dependencies: false });
    execFileSync(process.execPath, [path.join(__dirname, 'registry.js')], { stdio: 'inherit' });
    const executable = process.env.VSCODE_EXECUTABLE_PATH || await downloadAndUnzipVSCode(engines.vscode.slice(1));
    const [cli, ...args] = resolveCliArgsFromVSCodeExecutablePath(executable, { reuseMachineInstall: true });
    const extensions = path.join(temp, 'extensions');
    execFileSync(cli, [...args, '--user-data-dir', path.join(temp, 'install-profile'),
      '--extensions-dir', extensions, '--install-extension', archive], {
      stdio: 'inherit', shell: process.platform === 'win32',
    });

    const external = path.join(temp, 'external workspace');
    fs.mkdirSync(external);
    fs.copyFileSync(path.join(packageRoot, 'examples', 'yaml', 'test_plan.yaml'), path.join(external, 'installed scenario.yaml'));
    const python = process.env.MLSYSIM_PYTHON || 'python3';
    execFileSync(python, ['-m', 'mlsysim', '--help'], { cwd: external });
    for (const [layout, workspace] of Object.entries({
      repository: path.dirname(packageRoot), package: packageRoot, installed: external,
    })) {
      const profile = path.join(temp, layout);
      fs.mkdirSync(path.join(profile, 'User'), { recursive: true });
      fs.writeFileSync(path.join(profile, 'User', 'settings.json'), JSON.stringify({
        'mlsysim.pythonPath': python,
        'telemetry.telemetryLevel': 'off',
        'extensions.autoCheckUpdates': false,
        'extensions.autoUpdate': false,
      }));
      console.log(`Testing ${layout} workspace: ${workspace}`);
      const receipt = path.join(profile, 'result.json');
      await runTests({
        vscodeExecutablePath: executable,
        extensionDevelopmentPath: path.join(__dirname, 'host'),
        extensionTestsPath: path.join(__dirname, 'activation.js'),
        launchArgs: [workspace, '--user-data-dir', profile, '--extensions-dir', extensions],
        extensionTestsEnv: {
          MLSYSIM_TEST_EXTENSIONS: extensions,
          MLSYSIM_TEST_RESULT: receipt,
          MLSYSIM_TEST_CWD: layout === 'installed' ? external : packageRoot,
          MLSYSIM_TEST_COMMAND: layout === 'installed' ? 'mlsysim.evalCurrentFile' : 'mlsysim.zooHardware',
        },
      });
      console.log(fs.readFileSync(receipt, 'utf8'));
    }
  } finally {
    fs.rmSync(temp, { recursive: true, force: true });
  }
}

main().catch(error => { console.error(error); process.exitCode = 1; });
