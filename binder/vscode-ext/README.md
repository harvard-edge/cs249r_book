# MLSysBook VS Code Extension

The MLSysBook extension provides editor-first workflows for building, debugging, and validating the book without leaving VS Code or Cursor.

## Loading the Extension

The editor runs **one** copy of the extension. Reload only reloads that copy. To run the version from this repository:

**Option A — Run from repo (recommended when developing)**
1. Open the **repository root** (the folder containing `binder/` and `books/`) in VS Code or Cursor.
2. Run **`npm run compile`** inside `binder/vscode-ext` (from the repo root: `cd binder/vscode-ext && npm run compile`).
3. Press **F5** (or Run → Start Debugging → "Run MLSysBook Extension").
4. A **new window** opens running the extension from `binder/vscode-ext`.
5. After code changes: re-run `npm run compile` in `binder/vscode-ext`, then run **Developer: Reload Window** in the extension host window.

**Option B — Install from this folder**
1. Command Palette → **Developer: Install Extension from Location…**
2. Select **`binder/vscode-ext`** inside your local clone.
3. Reload the window when prompted.
4. After code changes: run **`npm run compile`** in `binder/vscode-ext`, then **Developer: Reload Window**.

## Binder-First Integration

This extension treats `./binder/binder` as the operational backend:

- Build and debug commands execute Binder subcommands.
- Validation actions execute `./binder/binder check <group> [--scope …]`.
- Maintenance actions execute `./binder/binder fix <topic> <action>` (`maintain` is an alias).

See [`binder/docs/BINDER.md`](../docs/BINDER.md) for the CLI reference and [`binder/docs/ARCHITECTURE.md`](../docs/ARCHITECTURE.md) for Binder's architecture.

## Work vs. Configuration

The extension separates daily work from configuration:

- Work views: Build, Debug, Recent Runs, Navigator, Validate, Publish/Maintenance
- Configuration view: execution mode, navigator preset, visual preset, and extension settings

This keeps daily actions focused while preserving access to tuning controls.

## Core Workflows

- Build chapter: `./binder/binder build html <chapter> --vol1` / `./binder/binder build pdf <chapter> --vol1` (Volumes I–IV use `--vol1` through `--vol4`)
- Debug failures: `./binder/binder debug <pdf|html|epub> --vol1` (or `--vol2`–`--vol4`)
- Validate content: `./binder/binder check all --vol1` or `./binder/binder check refs`
- Maintenance: `./binder/binder fix repo-health`

## Parallel Builds (Test All Chapters)

**Build All Chapters (Parallel)** in the Debug view runs each chapter in a separate git worktree so multiple builds run concurrently. You can also run native parallel builds directly from the terminal with `./binder/binder build pdf --vol1 --each-chapter --parallel 4` (supported across `--vol1`–`--vol4`).

**Requirements:**

1. **Open the repository root** — Open the folder that contains `binder/` and `books/`, not a subfolder. The extension checks for `binder/binder` to register commands and run parallel jobs.
2. **Git in PATH** — Parallel mode uses `git worktree add --detach`; ensure `git` is available in the environment where the extension runs.
3. **Optional settings** (VS Code/Cursor → Settings → MLSysBook):
   - `mlsysbook.parallelDebugWorkers` — number of concurrent builds (default: 4).
   - `mlsysbook.parallelDebugRoot` — directory for worktrees under repo root (default: `.mlsysbook/worktrees`).
   - `mlsysbook.keepFailedWorktrees` — keep worktrees for failed chapters for inspection (default: true).

If worktree creation fails, check the **MLSysBook Parallel Debug** output channel.

## Quarto Visual Customization

The extension includes QMD-focused visual highlighting to improve scanability in long Quarto documents.

Recommended baseline:

- `mlsysbook.enableQmdChunkHighlight = true`
- `mlsysbook.qmdVisualPreset = balanced`
- `mlsysbook.highlightInlineReferences = true`
- `mlsysbook.highlightLabelDefinitions = true`
- `mlsysbook.highlightDivFenceMarkers = true`

What gets emphasized:

- Inline references such as `@fig-...`, `@tbl-...`, `@sec-...`
- Label definitions such as `{#fig-...}` and `#| label: ...`
- Quarto div fence markers (`:::` / `::::`) and region blocks (callouts, divs, and code fences)
