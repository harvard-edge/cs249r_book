# GitHub workflows

The [Actions tab](https://github.com/harvard-edge/cs249r_book/actions) lists every automatic job in the
repository. Ours follow one naming pattern, so each project's jobs sit together:

> `<emoji> <Project> · <emoji> <What it does>`, for example `📦 Kits · 🚀 Publish (Live)`

`binder/tests/repo/test_workflow_names.py` checks the pattern.

## What the common names mean

| Name | What it does |
|---|---|
| ✅ Validate (Dev) | Checks a change when it reaches `dev` or a pull request |
| 👁️ Preview (Dev) | Puts the current `dev` version on the preview site |
| 🚀 Publish (Live) | Updates mlsysbook.ai. A person starts it |
| 🔨 Build | Makes PDFs, containers, or other files that another job uses |

## Names that need a little more

| Name | What it does |
|---|---|
| 📚 Book · 🔢 Check Numbers Match Source | Some numbers are typed by hand in image descriptions, study sheets, and app code. This checks that they still match the calculation they came from |
| 📚 Book · 🖼️ Check Figures and Quizzes | Checks that interactive figures and self-check quizzes still match their chapters |
| 🔧 Infra · 🧪 Check Workflows | Checks the workflow files themselves |
| 🔧 Infra · 🔒 Check Dependencies Resolve | Checks that the Python packages we list can be installed together |
| 💬 SocratiQ · 🔒 Check Bundle Is Current | Checks that the built SocratiQ files were rebuilt after a code change |

## Entries GitHub adds

These have no file in this repository, so we cannot rename them. They come from features turned on in the
repository settings.

| Name | What it does |
|---|---|
| CodeQL | Looks for security problems in code |
| CodeQL - Code Quality | Looks for code that is likely to be wrong or hard to maintain |
| Copilot | GitHub's own AI code review |
| Dependabot Updates | Opens pull requests that update outside packages |
| Dependency Graph | Keeps GitHub's list of the packages we use |
| pages-build-deployment | Puts the published site online |

## Adding a workflow

Start from the closest workflow in the same project. Give every job a name and an explicit
`timeout-minutes:`, declare explicit least-privilege top-level `permissions:`, cap `upload-artifact`
`retention-days` at `30` or less, and let a new push to a pull request cancel the older check. Keep
`.github/workflows/` strictly for `.yml` workflow definitions: place helper scripts and config data under
`.github/scripts/` (enforced by `binder/tests/repo/test_workflow_paths.py`), and read `${{ github.repository }}`
rather than spelling out the repository slug (`binder/tests/repo/test_workflow_names.py`). Pin
toolchain versions directly in Git (`'3.12'` for Python, `'22'` for Node LTS), keep `pull_request`
workflows free of `vars.*` (`.github/scripts/check_workflow_fork_safety.py`), never attach
`|| 'default'` fallbacks to `vars.*` in deploy workflows (validate them at job start with
`🔒 Verify required GitHub variables` and `: "${VAR:?...}"`), and attach
`environment: { name: production, url: ... }` to live deploy jobs in `*-publish-live.yml`; see
[CI variables, secrets, environments, and rulesets](CI-VARIABLES.md).

## Workflow comment header & stage banners

Every `.github/workflows/*.yml` file begins with `name:` on line 1 followed by an identical `# ===...===`
specification card (`binder/tests/repo/test_workflow_headers.py`) so a reader can tell in ten seconds what
the workflow does, when it runs, whether it mutates external state, and which credentials it requires:

```yaml
name: '📊 Slides · ✅ Validate (Dev)'

# =============================================================================
# Slides — Content & Build Validation
# =============================================================================
#
# Plain-English summary (1-4 lines): what this workflow does and why it exists.
#
# Flow:
#   1. STAGE_ONE — What the first job or step group checks/builds
#   2. STAGE_TWO — Next stage (note parallel vs. gated dependencies)
#
# Triggers:
#   - pull_request: watched paths or branches
#   - push (dev): watched paths or branches
#   - workflow_dispatch: manual inputs (if any)
#
# Writes to:
#   - None (read-only check)   # or artifact, preview repo, gh-pages, PR/issue
#
# Requires:
#   - Secrets: GITHUB_TOKEN only (fork-PR safe)   # list every custom secret
#   - Vars: none                                  # list every vars.<NAME>
#   - Container: ubuntu-latest (or custom GHCR image)
#
# Related:
#   - neighbor-workflow.yml — How upstream/downstream workflows connect
# =============================================================================
```

In multi-job workflows (`2+` jobs), precede each job under `jobs:` with a 2-space-indented `# ===...===`
stage banner (`# Stage N: <STAGE_NAME> — ...`) matching `Flow:`, and use inline `#` comments only to explain
non-obvious *why* invariants (such as concurrency group keys, path-filter contracts, or elevated permissions).
