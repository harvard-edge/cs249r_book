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

Start from the closest workflow in the same project. Give every job a name and a time limit, ask for the
fewest permissions that work, and let a new push to a pull request cancel the older check. Keep
`.github/workflows/` strictly for `.yml` workflow definitions: place helper scripts and config data under
`.github/scripts/` (enforced by `binder/tests/repo/test_workflow_paths.py`), and read `${{ github.repository }}`
rather than spelling out the repository slug (`binder/tests/repo/test_workflow_names.py`). For values shared
by several workflows, see [CI variables](CI-VARIABLES.md).
