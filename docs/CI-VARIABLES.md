# CI variables, secrets, environments, and rulesets

Repository-level configuration that the GitHub Actions deploy and refresh
workflows read. Variables and secrets are configured under:

> Settings → Secrets and variables → Actions

A variable change takes effect on the next run of every workflow that reads it;
no code changes are required.

Variables hold **external deployment configuration** shared across branches:
the production domain, deploy subpaths on `gh-pages` and `cs249r_book_dev`, the
preview mirror repository, and hosted service URLs. **Repository directory
paths and toolchain versions (`Python`, `Node`) are not variables.** Workflows
write them literally in Git for two reasons:

1. **Branch versioning & PR testability:** Repository layout and toolchain
   versions (`'3.12'`, `'22'`) must be versioned per branch so an upgrade can
   be tested in a pull request before merging without mutating `main` or other
   open branches.
2. **Fork pull-request isolation:** Workflows triggered by `pull_request` from
   external forks receive no repository variables at all. Keeping `pull_request`
   workflows completely free of `vars.*` prevents split-brain CI between fork
   PRs and `dev` (enforced by `.github/scripts/check_workflow_fork_safety.py`).

## Fail-fast contract (no `|| 'default'` fallbacks)

Workflows **never** attach `|| 'default'` fallbacks to `vars.*` expressions. A
fallback creates two sources of truth and silently masks typos or deleted
configuration. Because GitHub Actions expands an unset `${{ vars.NAME }}` to an
empty string `""` rather than raising an error, every job that reads required
`vars.*` begins with a `🔒 Verify required GitHub variables` step that asserts
`: "${NAME:?Missing GitHub Actions variable: NAME}"` (and rejects root or `..`
traversal values on `*_PATH` variables) before checkout or deployment runs.
`binder/tests/repo/test_workflow_headers.py` enforces both rules in CI.

## Deploy paths (`gh-pages` and preview subpaths)

Where each project deploys on `gh-pages` and the dev preview mirror. The live
URL becomes `${PRODUCTION_DOMAIN}/<deploy-path>/`.

| Variable | Value | Used by |
|---|---|---|
| `DEV_STAFFML_PATH` | `staffml` | `staffml-publish-live`, `staffml-preview-dev` |
| `DEV_TINYTORCH_PATH` | `tinytorch` | `tinytorch-publish-live`, `tinytorch-preview-dev` |
| `DEV_KITS_PATH` | `kits` | `kits-publish-live`, `kits-preview-dev` |
| `DEV_LABS_PATH` | `labs` | `labs-publish-live`, `labs-preview-dev` |
| `DEV_MLSYSIM_PATH` | `mlsysim` | `mlsysim-publish-live`, `mlsysim-preview-dev`, `mlsysim-update-pdfs` |
| `DEV_INSTRUCTORS_PATH` | `instructors` | `instructors-publish-live`, `instructors-preview-dev` |
| `DEV_SLIDES_PATH` | `slides` | `slides-publish-live`, `slides-preview-dev` |
| `DEV_STUDYSHEETS_PATH` | `studysheets` | `studysheets-publish-live` |
| `VOL1_DEPLOY_PATH` | `vol1` | `book-publish-live`, `book-preview-dev` |
| `VOL2_DEPLOY_PATH` | `vol2` | `book-publish-live`, `book-preview-dev` |
| `VOL3_DEPLOY_PATH` | `vol3` | `book-preview-dev` |
| `VOL4_DEPLOY_PATH` | `vol4` | `book-preview-dev` |

## Production domain and hosted services

| Variable | Value | Used by | Why centralize |
|---|---|---|---|
| `PRODUCTION_DOMAIN` | `https://mlsysbook.ai` | `*-publish-live` environment URLs, `site-publish-live`, `site-refresh-stats`, `staffml-publish-live`, `staffml-preview-dev` | Domain renames and canonical deployment links stay in one place |
| `STAFFML_VAULT_WORKER_URL` | `https://staffml-vault.mlsysbook-ai-account.workers.dev` | `staffml-publish-live`, `staffml-preview-dev` | Worker rename or migration |

## Preview mirror repository

| Variable | Value | Used by |
|---|---|---|
| `DEV_REPO` | `harvard-edge/cs249r_book_dev` | 8 `*-preview-dev` workflows (`book`, `instructors`, `kits`, `labs`, `mlsysim`, `slides`, `socratiq`, `tinytorch`) |
| `DEV_REPO_URL` | `git@github.com:harvard-edge/cs249r_book_dev.git` | All 11 mirror-cloning `*-preview-dev` workflows (`studysheets-preview-dev` publishes to GitHub Releases instead) |

## Cloudflare zone ID (optional)

`infra-cloudflare-purge` and `infra-cloudflare-redirects` read
`${{ vars.CLOUDFLARE_ZONE_ID }}` and fall back to the `CLOUDFLARE_ZONE_ID`
secret. The purge workflow also looks the ID up through the Cloudflare API when
neither is set, and both workflows fail loudly with `::error::` if no zone ID
can be resolved. Its value is on the `mlsysbook.ai` overview page in the
Cloudflare dashboard.

## Secrets the workflows expect

Secrets hold credentials, so this list names them without values. Set one with
`gh secret set NAME -R harvard-edge/cs249r_book`, and list what is set with
`gh secret list -R harvard-edge/cs249r_book`.

| Secret | Used by |
|---|---|
| `SSH_DEPLOY_KEY` | All 11 `*-preview-dev` workflows that push previews to `cs249r_book_dev` (`studysheets-preview-dev` publishes PDFs to GitHub Releases via `GITHUB_TOKEN`) |
| `BUTTONDOWN_API_KEY` | `site-preview-dev`, `site-publish-live`, `site-refresh-stats`, `sync-newsletter` |
| `GA4_SERVICE_ACCOUNT_JSON` | `site-publish-live`, `site-refresh-stats` |
| `CLOUDFLARE_ACCOUNT_ID`, `CLOUDFLARE_API_TOKEN` | `staffml-publish-live` (vault Worker deploy), `socratiq-gateway-publish-live` (gateway Worker deploy) |
| `CLOUDFLARE_CACHE_PURGE_TOKEN` | `infra-cloudflare-purge` |
| `CLOUDFLARE_REDIRECTS_TOKEN` | `infra-cloudflare-redirects` (`Zone > Zone > Read` and `Zone > Config Rules > Edit` on `mlsysbook.ai`) |
| `CLOUDFLARE_ZONE_ID` | `infra-cloudflare-purge`, `infra-cloudflare-redirects` (fallback when `vars.CLOUDFLARE_ZONE_ID` is unset) |
| `ANTHROPIC_API_KEY`, `DISCOVERY_TOKEN` | `site-find-courses` (automated global course adoption discovery) |

## GitHub Environments, artifact retention, and branch rulesets

- **GitHub Environments (`Settings → Environments`):**
  - `production`: bound to the live deploy job of all 13 `*-publish-live.yml`
    workflows so GitHub records live deployment history and `mlsysbook.ai` URLs.
    Custom deployment branch policy restricts deployments to `main` and `dev`.
  - `pypi-mlsysim`: OIDC Trusted Publishing environment for
    `mlsysim-pypi-publish.yml`. Custom deployment branch/tag policy restricts
    deployments to branch `main` and tags matching `mlsysim-v*`.
  - `github-pages`: GitHub Pages build environment (`dev`, `main`, `gh-pages`).
- **Artifact retention:** repository Actions artifact retention is set to `30`
  days, and `binder/tests/repo/test_workflow_headers.py` enforces
  `retention-days <= 30` on every `actions/upload-artifact` step so runs emit no
  retention-cap warnings.
- **Branch protection ruleset (`Settings → Rules → Rulesets`):** an active
  repository ruleset (`Protect core branches from deletion and force-push`)
  blocks branch deletion and non-fast-forward (`--force`) pushes on `main`,
  `dev`, and `gh-pages` while allowing fast-forward pushes and automated
  `gh-pages` deployments.

## Retired variables: toolchain versions and directory paths

These variables were retired into Git so branch upgrades and fork PRs stay
deterministic and testable before merging (`PYTHON_VERSION` and `NODE_VERSION`
retired 2026-12-25; directory paths retired 2026-12-24).
`binder/tests/repo/test_workflow_headers.py` enforces the canonical Git pins
(`'3.12'` for Python, `'22'` for Node LTS, with documented exceptions `'3.11'`
for `mlsysim` PyPI / `tinytorch` and `'24'` for Node 24 checks).

| Variable | Former value | Where it lives now |
|---|---|---|
| `PYTHON_VERSION` | `3.12` | Literal `'3.12'` in workflows (enforced by `test_workflow_headers.py`) |
| `NODE_VERSION` | `22` | Literal `'22'` in workflows (enforced by `test_workflow_headers.py`) |
| `BOOK_ROOT` | `book` | `binder` |
| `BOOK_QUARTO` | `book/quarto` | `books` |
| `BOOK_TOOLS` | `book/tools` | `binder/tools` |
| `BOOK_DOCKER` | `book/docker` | `binder/docker` |
| `BOOK_DEPS` | `book/tools/dependencies` | `binder/tools/dependencies` |
| `STAFFML_ROOT` | `interviews/staffml` | `staffml/app` |
| `VAULT_DIR` | `interviews/vault` | `staffml/vault` |
| `VAULT_CLI_DIR` | `interviews/vault-cli` | `staffml/vault-cli` |
| `TINYTORCH_ROOT`, `TINYTORCH_SITE`, `TINYTORCH_SRC`, `TINYTORCH_TESTS` | `tinytorch`, `tinytorch/guide`, `tinytorch/src`, `tinytorch/tests` | same |
| `MLSYSIM_ROOT`, `MLSYSIM_DOCS` | `mlsysim`, `mlsysim/docs` | same |
| `SLIDES_ROOT`, `INSTRUCTORS_ROOT` | `slides`, `instructors` | same |
| `KITS_ROOT`, `KITS_DOCS`, `LABS_ROOT`, `LABS_DOCS` | `kits`, `kits`, `labs`, `labs` | same |

## What is not a variable, and why

- **Toolchain versions (`Python`, `Node`) and directory paths**, for the
  branch-versioning and fork-PR reasons above.
- **`paths:` trigger filters** (the lists like `'staffml/app/**'` at the top of
  `*-validate-dev.yml`). GitHub Actions evaluates these when it loads the
  workflow, before variables resolve.
- **Comments and log strings** (for example `echo "Site: https://..."` in step
  summaries). Literal values are easier to grep and read in CI logs.

## How to add a new variable

1. Confirm the value represents external deployment/environment state (never a
   repo directory path or toolchain version) and is never needed by a
   `pull_request` workflow.
2. Pick a name in `UPPER_SNAKE_CASE`, with a project prefix for project-specific
   values (`STAFFML_VAULT_WORKER_URL`, not `WORKER_URL`).
3. Set it:

   ```bash
   gh variable set MY_NEW_VAR -R harvard-edge/cs249r_book --body "the value"
   ```

4. Read it in deploy workflows as `${{ vars.MY_NEW_VAR }}` (with **no**
   `|| 'fallback'`), assert `: "${MY_NEW_VAR:?Missing GitHub Actions variable: MY_NEW_VAR}"`
   in the job's opening `🔒 Verify required GitHub variables` step, and list
   `MY_NEW_VAR` under `# Requires: -> - Vars:` in each workflow's top header
   card.
5. Add an entry to this document.

## Auditing

To see all variables currently set:

```bash
gh variable list -R harvard-edge/cs249r_book
```

To see where a variable is referenced:

```bash
git grep "vars\.PRODUCTION_DOMAIN" .github/
```
