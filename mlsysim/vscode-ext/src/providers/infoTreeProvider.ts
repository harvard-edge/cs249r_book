import * as vscode from 'vscode';
import { readPython } from '../utils/mlsysimCli';
import { isSourceProject } from '../utils/workspace';
import { InfoTreeItem, ActionTreeItem } from '../models/treeItems';

type TreeNode = InfoTreeItem | ActionTreeItem;

export class InfoTreeProvider implements vscode.TreeDataProvider<TreeNode> {
  private _onDidChange = new vscode.EventEmitter<TreeNode | undefined>();
  readonly onDidChangeTreeData = this._onDidChange.event;

  constructor(private projectRoot: string) {}

  refresh(): void { this._onDidChange.fire(undefined); }

  getTreeItem(element: TreeNode): vscode.TreeItem { return element; }

  async getChildren(element?: TreeNode): Promise<TreeNode[]> {
    if (element) { return []; }
    const [available, version] = await Promise.all([
      readPython(this.projectRoot, ['-m', 'mlsysim', '--help']).then(() => true, () => false),
      readPython(this.projectRoot, ['--version']).catch(() => 'unavailable'),
    ]);
    const items: TreeNode[] = [
      new InfoTreeItem('MLSysim CLI', available ? 'available' : 'check mlsysim.pythonPath', available ? 'pass' : 'error'),
      new InfoTreeItem('Python', version.replace(/^Python /, ''), 'symbol-misc'),
      new ActionTreeItem('Run Health Check', 'mlsysim.healthCheck', [], 'heart'),
      new ActionTreeItem('Export Schema', 'mlsysim.exportSchema', [], 'json'),
    ];
    if (isSourceProject(this.projectRoot)) {
      items.push(new ActionTreeItem('Run All Tests', 'mlsysim.runAllTests', [], 'checklist'));
    }
    return items;
  }
}
