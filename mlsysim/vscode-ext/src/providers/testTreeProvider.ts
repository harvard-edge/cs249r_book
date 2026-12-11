import * as vscode from 'vscode';
import { testSuites } from '../commands/testCommands';
import { CategoryTreeItem, ActionTreeItem, InfoTreeItem } from '../models/treeItems';
import { isSourceProject } from '../utils/workspace';

type TreeNode = CategoryTreeItem | ActionTreeItem | InfoTreeItem;

export class TestTreeProvider implements vscode.TreeDataProvider<TreeNode> {
  private _onDidChange = new vscode.EventEmitter<TreeNode | undefined>();
  readonly onDidChangeTreeData = this._onDidChange.event;

  constructor(private projectRoot: string) {}

  refresh(): void { this._onDidChange.fire(undefined); }

  getTreeItem(element: TreeNode): vscode.TreeItem { return element; }

  getChildren(element?: TreeNode): TreeNode[] {
    if (!element) {
      if (!isSourceProject(this.projectRoot)) {
        return [new InfoTreeItem('Open an MLSysim source checkout to run its tests.')];
      }
      return [
        new CategoryTreeItem('Run All', 'all', 'run-all'),
        new CategoryTreeItem('By Category', 'categories', 'layers'),
        new CategoryTreeItem('Validation', 'validation', 'verified'),
      ];
    }
    if (!(element instanceof CategoryTreeItem)) { return []; }
    const items = testSuites.filter(suite => suite.category === element.categoryId)
      .map(suite => new ActionTreeItem(suite.label, 'mlsysim.runTestSuite', [suite.label], 'beaker'));
    if (element.categoryId === 'all') {
      items.unshift(new ActionTreeItem('All Tests', 'mlsysim.runAllTests', [], 'checklist'));
    }
    if (element.categoryId === 'validation') {
      items.push(new ActionTreeItem('Validate Paper Anchors', 'mlsysim.validateAnchors', [], 'file-text'));
    }
    return items;
  }
}
