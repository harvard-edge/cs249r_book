import * as vscode from 'vscode';
import { CategoryTreeItem, InfoTreeItem, ZooEntryTreeItem } from '../models/treeItems';
import { readContextRegistries, readZoo } from '../utils/zoo';

type TreeNode = CategoryTreeItem | InfoTreeItem | ZooEntryTreeItem;

export class ZooTreeProvider implements vscode.TreeDataProvider<TreeNode> {
  private readonly changes = new vscode.EventEmitter<TreeNode | undefined>();
  readonly onDidChangeTreeData = this.changes.event;
  private zoo?: ReturnType<typeof readZoo>;
  private contextRegistries?: ReturnType<typeof readContextRegistries>;

  constructor(private readonly root: string) {}

  refresh(): void {
    this.zoo = undefined;
    this.contextRegistries = undefined;
    this.changes.fire(undefined);
  }

  getTreeItem(element: TreeNode): vscode.TreeItem {
    return element;
  }

  async getChildren(element?: TreeNode): Promise<TreeNode[]> {
    if (!element) {
      return [
        new CategoryTreeItem('Hardware', 'hardware', 'server'),
        new CategoryTreeItem('Models', 'models', 'symbol-class'),
        new CategoryTreeItem('Systems', 'systems', 'server-process'),
        new CategoryTreeItem('Infrastructure', 'infra', 'globe'),
      ];
    }
    if (!(element instanceof CategoryTreeItem)) { return []; }

    const [kind, category] = element.categoryId.split('/');
    try {
      if (kind === 'systems' || kind === 'infra') {
        this.contextRegistries ??= readContextRegistries(this.root);
        const rows = (await this.contextRegistries)[kind];
        return rows.map(row => new InfoTreeItem(row.name, row.detail, kind === 'systems' ? 'server-process' : 'globe'));
      }
      if (kind !== 'hardware' && kind !== 'models') { return []; }

      this.zoo ??= readZoo(this.root);
      const rows = (await this.zoo)[kind];
      if (!category) {
        return [...new Set(rows.map(row => row.category))].sort()
          .map(name => new CategoryTreeItem(name, `${kind}/${name}`));
      }
      return rows.filter(row => row.category === category).map(row => {
        const details = [row.flops, row.bandwidth, row.architecture, row.parameters].filter(Boolean).join(', ');
        const item = new ZooEntryTreeItem(row.name, details, kind === 'hardware' ? 'hardware' : 'model');
        item.tooltip = `${row.key}\n${details}`;
        return item;
      });
    } catch (error) {
      const item = new InfoTreeItem('Registry unavailable', 'Check mlsysim.pythonPath, then refresh', 'warning');
      item.tooltip = String(error);
      return [item];
    }
  }
}
