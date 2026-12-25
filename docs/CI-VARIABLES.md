# CI variables, secrets, environments, and rulesets

Repository-level configuration that the GitHub Actions workflows read. Variables
and secrets are configured under:

> Settings → Secrets and variables → Actions

A variable change takes effect on the next run of every workflow that reads it;
no code changes are required.

Variables hold values that are the same for every branch: tool versions, the
production domain, deploy paths on `gh-pages`, and service URLs. **Directory
paths inside the repository are not variables.** Workflows write them
literally for two reasons. The repository layout is versioned per branch while
a repository variable is shared by all branches, so a path stored in a
variable breaks whichever branch it does not match. And workflows triggered by
pull requests from forks receive no repository variables at all.

Every workflow expression that reads a variable MUST provide an explicit literal
fallback (`${{ vars.NAME || 'fallback' }}`), with the fallback equal to the
stored value, so fork PRs and standalone clones run without silent empty-string
expansions. Both `.github/scripts/check_workflow_fork_safety.py` and
`binder/tests/repo/test_workflow_headers.py` enforce this rule in CI.

## Deploy paths (`gh-pages` subpaths)

Where each project deploys on the `gh-pages` branch. The live URL becomes
`${PRODUCTION_DOMAIN}/<deploy-path>/`.

| Variable | Value | Used by |
|---|---|---|
| `DEV_STAFFML_PATH` | `staffml` | `staffml-publish-live`, `staffml-preview-dev`, `staffml-validate-dev` |
| `DEV_TINYTORCH_PATH` | `tinytorch` | `tinytorch-publish-live`, `tinytorch-preview-dev` |
| `DEV_KITS_PATH` | `kits` | `kits-publish-live`, `kits-preview-dev` |
| `DEV_LABS_PATH` | `labs` | `labs-publish-live`, `labs-preview-dev` |
| `DEV_MLSYSIM_PATH` | `mlsysim` | `mlsysim-publish-live`, `mlsysim-preview-dev`, `mlsysim-update-pdfs` |
| `DEV_INSTRUCTORS_PATH` | `instructors` | `instructors-publish-live`, `instructors-preview-dev` |
| `DEV_SLIDES_PATH` | `slides` | `slides-publish-live`, `slides-preview-dev` |
| `DEV_STUDYSHEETS_PATH` | `studysheets` | `studysheets-publish-live` |
| `VOL1_DEPLOY_PATH` | `vol1` | `book-publish-live`, `book-preview-dev`, `publish-all-live` |
| `VOL2_DEPLOY_PATH` | `vol2` | `book-publish-live`, `book-preview-dev`, `publish-all-live` |
| `VOL3_DEPLOY_PATH` | `vol3` | `book-preview-dev`, `publish-all-live` |
| `VOL4_DEPLOY_PATH` | `vol4` | `book-preview-dev`, `publish-all-live` |

## Cross-cutting versions and URLs

| Variable | Value | Used by | Why centralize |
|---|---|---|---|
| `NODE_VERSION` | `22` | Node LTS workflows (`labs`, `tinytorch` PDFs, `staffml`, `socratiq`) | Coordinated Node LTS upgrades (workflows requiring Node 24 pin `'24'` explicitly) |
| `PYTHON_VERSION` | `3.12` | Book, binder, site, slides, labs, kits, instructors, staffml, socratiq, taxonomy, and infra workflows | Coordinated Python upgrades. **Note:** `mlsysim` build/release (`'3.11'` for Merkle hash stability) and `tinytorch` student test jobs (`'3.11'`) pin separately on purpose. |
| `PRODUCTION_DOMAIN` | `https://mlsysbook.ai` | `*-publish-live` environment URLs, `site-publish-live`, `site-refresh-stats`, `staffml-*` | Domain renames and canonical deployment links stay in one place |
| `STAFFML_VAULT_WORKER_URL` | `https://staffml-vault.mlsysbook-ai-account.workers.dev` | `staffml-publish-live`, `staffml-preview-dev` | Worker rename or migration |

## Preview mirror repository

| Variable | Value | Used by |
|---|---|---|
| `DEV_REPO` | `harvard-edge/cs249r_book_dev` | `*-preview-dev` workflows |
| `DEV_REPO_URL` | `git@github.com:harvard-edge/cs249r_book_dev.git` | `*-preview-dev` workflows |

## Cloudflare zone ID

`infra-cloudflare-purge` and `infra-cloudflare-redirects` read
`${{ vars.CLOUDFLARE_ZONE_ID || '' }}` and fall back to the `CLOUDFLARE_ZONE_ID`
secret. The purge workflow also looks the ID up through the Cloudflare API when
neither is set. A zone ID is not sensitive, so the variable is optional; its
value is on the `mlsysbook.ai` overview page in the Cloudflare dashboard.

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

## Retired: directory path variables

These variables named repository directories. No workflow reads them anymore;
each path is written in the workflow instead. They were deleted on 2026-12-24.
The table keeps their last values for anyone reading an old workflow.

| Variable | Stored value | Path the workflows now use |
|---|---|---|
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

- **Directory paths**, for the reasons above. Moving a project means editing its
  workflows, which the `paths:` trigger filters already required.
- **`paths:` trigger filters** (the lists like `'staffml/app/**'` at the top of
  `*-validate-dev.yml`). GitHub Actions evaluates these when it loads the
  workflow, before variables resolve.
- **Comments and log strings** (for example `echo "Site: https://..."` in step
  summaries). Literal values are easier to grep and read in CI logs.
- **`mlsysim` and `tinytorch` `'3.11'` Python pins**. The `mlsysim` Merkle hash
  is sensitive to the Python version, and `tinytorch` validates student modules
  against its 3.11 baseline; a generic `vars.PYTHON_VERSION` bump must not
  silently shift either baseline.

## How to add a new variable

1. Confirm the value is the same on every branch and is duplicated across 3+
   workflow files. A repository path never qualifies.
2. Pick a name in `UPPER_SNAKE_CASE`, with a project prefix for project-specific
   values (`STAFFML_VAULT_WORKER_URL`, not `WORKER_URL`).
3. Set it:

   ```bash
   gh variable set MY_NEW_VAR -R harvard-edge/cs249r_book --body "the value"
   ```

4. Read it in workflows as `${{ vars.MY_NEW_VAR || 'the value' }}`, and list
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
git grep "vars\.NODE_VERSION" .github/
```
