# Binder Test Suite (`binder/tests/`)

Tests for the `./binder/binder` command, its checks, and the parts of the book it builds.

## Where a Test Goes

| Folder | What it tests |
|---|---|
| `topics/<topic>/` | One folder for each folder in `binder/topics/`: the checks and formatters |
| `topics/` itself | Rules that every check follows, and the code that runs them |
| `cli/` | Commands in `binder/cli/commands/` and `binder/cli/layout/`: arguments, help, output, and the commit runner |
| `core/` | Modules in `binder/cli/core/` |
| `tools/` | Audit and maintenance scripts in `binder/tools/` |
| `book/` | What the book itself brings to a build: Quarto filters, configuration, study sheets, shared scripts |
| `book/figures/` | Interactive figures and reviewed artwork |
| `repo/` | Rules for the whole repository: workflows, package boundaries, the VS Code extension |

Name the file after what it tests, such as `core/test_pdf.py` for `binder/cli/core/pdf.py`.
File names must be unique across all folders, because pytest imports them by name.
`repo/test_test_folders.py` checks these rules.

Tests of the `mlsysim` package are in `mlsysim/tests/`, and tests of the taxonomy are in
`taxonomy/tests/`.

## Running Tests

Run pytest from the **repository root** with `env -u PYTHONPATH` so stale
shell environment variables cannot shadow the current checkout or worktree:

```bash
# Everything
env -u PYTHONPATH python3 -m pytest binder/tests

# Everything but the run of every chapter's Python cells
env -u PYTHONPATH python3 -m pytest binder/tests -m "not slow"

# Target a single suite or chapter
env -u PYTHONPATH python3 -m pytest binder/tests/cli/test_precommit_runner.py
env -u PYTHONPATH python3 -m pytest binder/tests/book/test_all_qmd_execution.py -k 01_introduction
```

## Import Path Setup (`conftest.py`)

`pyproject.toml` configures `pythonpath = ["mlsysim", ".", "taxonomy"]` and
markers (`slow`, `integration`, `unit`, `ai`). `binder/tests/conftest.py`
mirrors that `sys.path` insertion (`mlsysim/`, repo root, `taxonomy/`) so tests
also run reliably when invoked from a subdirectory, and provides shared
fixtures:

- `repo_root` (session-scoped `Path`) — absolute path to the repository root.
- `tmp_book_dir` (`Path`) — minimal isolated `books/` workspace (`books/config/` and `books/vol1/`) under `tmp_path`.

## Key Contract & Boundary Suites

| Test Module | What It Guards |
|---|---|
| `topics/selfcheck/test_commands.py` | Public `./binder/binder` command surface, `--help`/`-h`/`help` output, exit codes, and retirement of legacy `binder concepts` in favor of `./taxonomy/taxonomy`. |
| `cli/test_precommit_runner.py` | Which checks a commit runs, and on which pages (`SCOPE_SPECS`, `Locality`, `CorpusCache`, `StagedPartition`). |
| `cli/test_commit_check_findings.py` | What those checks find, also in pages that the commit did not touch. |
| `repo/test_precommit_config.py` | The hooks in `.pre-commit-config.yaml` and the files that start them. |
| `repo/test_cross_surface_consistency.py` | Volume theme-color parity (`shared/config/volume-themes.yml`), standalone Beamer safety, and canonical chapter ordering across `books/`, `studysheets/`, `slides/`, and `instructors/`. |
| `repo/test_monorepo_boundaries.py` | Cross-subsystem coupling invariants: Binder stays scoped to `books/` + `bibs/`, retired taxonomy shims stay deleted, no shadow CLI imports, and `GRANDFATHERED_CLI_TO_TOOLS` may only shrink. |
| `topics/selfcheck/test_boundary.py` | Compiler vs. book-data invariants (`BINDER-BOUND-001` through `BINDER-BOUND-006`): `binder.yaml` schema/path validation, `repo2docker` coexistence, scratch-file tracking, and public privacy guard. |
| `book/test_all_qmd_execution.py` | Full-corpus execution sweep running every `{python}` cell across `books/vol1`–`books/vol4` via `binder/cli/core/cell_runner.py` (marked `slow`; run it before pushing changes to chapters or MLSysIM). |

## Optional External Tools

Core unit and contract tests run with Python dependencies alone
(`binder/tools/dependencies/requirements.txt`). Several specialized tests or
opt-in checks use external tools. Their tests are skipped when a program is
missing on your computer; GitHub installs them all and fails if any test is skipped:

- **Node.js + KaTeX** (`cd binder/tools/notation && npm ci`) — required for KaTeX MathML equivalence tests in `cli/test_notation_command.py` and VS Code extension contract checks in `repo/test_vscode_ext_contract.py` (see [`binder/tools/notation/README.md`](../tools/notation/README.md)).
- **Pandoc / Quarto** — used by Pandoc math-extraction and Quarto filter/render tests (`topics/notation/test_math_extraction.py`, `book/figures/test_mechanism_lessons.py`, filter tests).
- **`aspell`** — required locally for opt-in `./binder/binder check spelling` scopes (`prose`, `tikz`).
- **Java (JRE 8+) + `epubcheck`** — required for full W3C `./binder/binder check epub --scope epubcheck` validation (`hygiene` and `smoke` layers run without Java).

## Related Documentation

- [`binder/docs/ARCHITECTURE.md`](../docs/ARCHITECTURE.md) — Module layout, check lifecycle, and adding a new check scope
- [`binder/cli/README.md`](../cli/README.md) — Check implementation conventions
- [`binder/docs/BINDER.md`](../docs/BINDER.md) — User-facing CLI command reference
