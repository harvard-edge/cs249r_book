# Utility Scripts (`scripts/`)

Standalone cross-workflow utilities for release versioning, CI/container cleanup, and published-site smoke testing that sit outside the Binder book CLI. For routine book builds, checks, fixes, or formatting, use [`./binder/binder`](../binder/README.md) instead.

## Quick Start & Common Commands

| Task | Command | Notes |
|---|---|---|
| Release versioning CLI | `python3 scripts/version/release.py --help` | Exposes `compute-id`, `compute-hash`, `emit-release`, and `emit-manifest` (validated against `scripts/version/schema.json`) |
| Run published-site smoke tests | `cd scripts/release-smoke && npm ci && node smoke.mjs <site>` | Checks HTTP status, headings, navbar, and errors via Playwright (`<site>` key from `sites.json`, or `all`) |
| Dry-run GitHub workflow cleanup | `python3 scripts/infra/cleanup_workflow_runs_gh.py --dry-run` | Uses `gh` CLI; supports `--keep <N>` and `--workflow <name>` |
| List or clean GHCR containers | `python3 scripts/infra/list_containers.py` / `cleanup_containers.py` | Inspects and prunes old GitHub Container Registry packages via `gh` |

## Directory Map

| Path | Purpose |
|---|---|
| [`infra/`](infra/README.md) | GitHub Actions workflow-run and GHCR container cleanup utilities (`cleanup_workflow_runs_gh.py`, `list_containers.py`, `cleanup_containers.py`) |
| `release-smoke/` | Playwright smoke checks for published `mlsysbook.ai` subsites (`smoke.mjs`, `sites.json`, `package.json`; writes gitignored outputs to `reports/` and `screenshots/`) |
| `version/` | Shared release hash/manifest CLI (`release.py`) and JSON Schema (`schema.json`) used across project publish workflows; see [`../docs/VERSIONING.md`](../docs/VERSIONING.md) |
