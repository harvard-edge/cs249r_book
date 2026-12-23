# MLSysim Workbench for VS Code

Open the MLSysim view in the Activity Bar to browse the hardware and model registries, inspect their specifications, and evaluate a YAML scenario. Quick Eval lets you choose a model and accelerator by name. The workbench passes their registry keys to the CLI.

## Getting started

Use VS Code 1.120 or later. Install the MLSysim Python package in the environment that will run evaluations. Check that the interpreter can load the hardware registry from your terminal.

```bash
python3 -m pip install mlsysim
python3 -m mlsysim -o json zoo hardware
```

Set `mlsysim.pythonPath` to the interpreter used for installation, such as the absolute path to a virtual environment's Python executable. The default is `python3`. The Info & Health view shows whether that interpreter can start the CLI.

Open a folder with scenario files, the MLSysBook repository, or its `mlsysim` package directory. In an external folder, the Scenarios view lists YAML files in the folder root. In a source checkout, it lists the shipped examples under `examples/yaml`. Development test suites and paper validation are available in a source checkout.

## Running an evaluation

- Choose **MLSysim: Quick Eval (Model + Hardware)** in the Command Palette to evaluate a registry workload. The `mlsysim.defaultBatchSize`, `mlsysim.defaultPrecision`, and `mlsysim.defaultEfficiency` settings supply the defaults.
- Create a YAML plan using the `mlsys-scenario`, `mlsys-fleet`, or `mlsys-serving` snippet. Right-click the file in Explorer and choose **MLSysim: Evaluate Current File**.
- Choose **MLSysim: Optimize Batching** and select a plan. Enter the P99 latency budget in milliseconds and the arrival rate in queries per second when prompted.
- Open **Recent Runs** to inspect the commands and rerun an evaluation.

## Packaging and testing

Run the following commands in `mlsysim/vscode-ext` with Node.js 22 or later.

```bash
npm ci
npm run package
MLSYSIM_PYTHON=/absolute/path/to/python npm test
```

Install the generated VSIX through **Extensions: Install from VSIX…**. The test installs a separate copy into temporary VS Code profiles and opens repository, package, and external workspaces. Set `VSCODE_EXECUTABLE_PATH` to a desktop VS Code executable to use an existing host.
