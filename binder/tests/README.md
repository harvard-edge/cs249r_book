# Binder Test Suite (`binder/tests/`)

Unified pytest suite for the `./binder/binder` compiler, validation checks,
batched pre-commit runner, build mechanics, layout scanners, and monorepo
boundaries.

Pure `mlsysim` package tests live in `mlsysim/tests/`, and standalone taxonomy
tests live in `taxonomy/tests/`.

## Running Tests

Run pytest from the **repository root** with `env -u PYTHONPATH` so stale
shell environment variables cannot shadow the current checkout or worktree:

```bash
# Full Binder suite (fast + corpus tests)
env -u PYTHONPATH python3 -m pytest binder/tests

# Fast iteration sweep (skip full-corpus QMD execution across Volumes I–IV)
env -u PYTHONPATH python3 -m pytest binder/tests --ignore=binder/tests/test_all_qmd_execution.py

# Exclude tests marked @pytest.mark.slow
env -u PYTHONPATH python3 -m pytest binder/tests -m "not slow"

# Target a single suite or chapter
env -u PYTHONPATH python3 -m pytest binder/tests/test_precommit_runner.py
env -u PYTHONPATH python3 -m pytest binder/tests/test_all_qmd_execution.py -k 01_introduction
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
| `test_precommit_runner.py` | Single-process batched `book-check-all` runner (`SCOPE_SPECS`, `Locality` tiers, `CorpusCache`, `StagedPartition` escalations, formatters, and taxonomy fast path). |
| `test_monorepo_boundaries.py` | Cross-subsystem coupling invariants: Binder stays scoped to `books/` + `bibs/`, retired taxonomy shims stay deleted, no shadow CLI imports, and `GRANDFATHERED_CLI_TO_TOOLS` may only shrink. |
| `topics/selfcheck/test_boundary.py` | Compiler vs. book-data invariants (`BINDER-BOUND-001` through `BINDER-BOUND-006`): `binder.yaml` schema/path validation, `repo2docker` coexistence, scratch-file tracking, and public privacy guard. |
| `test_all_qmd_execution.py` | Full-corpus execution sweep running every `{python}` cell across `books/vol1`–`books/vol4` via `binder/cli/core/cell_runner.py` (slow; skip during quick CLI edits and run before pushing chapter/simulator changes). |

## Optional External Tools

Core unit and contract tests run with Python dependencies alone
(`binder/tools/dependencies/requirements.txt`). Several specialized tests or
opt-in checks use external tools (tests skip cleanly when optional binaries are
absent):

- **Node.js + KaTeX** (`cd binder/tools/notation && npm ci`) — required for KaTeX MathML equivalence tests in `test_notation_command.py` and VS Code extension contract checks in `test_vscode_ext_contract.py` (see [`binder/tools/notation/README.md`](../tools/notation/README.md)).
- **Pandoc / Quarto** — used by Pandoc math-extraction and Quarto filter/render tests (`topics/notation/test_math_extraction.py`, `test_mechanism_lessons.py`, filter tests).
- **`aspell`** — required locally for opt-in `./binder/binder check spelling` scopes (`prose`, `tikz`).
- **Java (JRE 8+) + `epubcheck`** — required for full W3C `./binder/binder check epub --scope epubcheck` validation (`hygiene` and `smoke` layers run without Java).

## Related Documentation

- [`binder/docs/ARCHITECTURE.md`](../docs/ARCHITECTURE.md) — Module layout, check lifecycle, and adding a new check scope
- [`binder/cli/README.md`](../cli/README.md) — Check implementation conventions and three-layer EPUB defense
- [`binder/docs/BINDER.md`](../docs/BINDER.md) — User-facing CLI command reference
