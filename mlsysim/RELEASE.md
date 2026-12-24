# MLSys·im Release Runbook

Releases are **automated** via the `mlsysim-pypi-publish.yml` GitHub Actions
workflow. Publishing happens when a tag matching `mlsysim-v*` is pushed to
origin. The workflow authenticates to PyPI via **Trusted Publishing (OIDC)** —
no PyPI API token is stored in the repo or in GitHub Secrets.

## Prepare and validate the candidate

Run every command in this guide from the root of a full MLSysBook checkout. The
tests and the site read files outside `mlsysim/`. Prepare release changes in an
isolated worktree. Align `pyproject.toml`,
`mlsysim/__init__.py`, `CITATION.cff`, and the top `CHANGELOG.md` entry. This
environment covers the tests, the paper and the site:

```bash
python3 -m venv mlsysim/.venv && source mlsysim/.venv/bin/activate
python -m pip install -e 'mlsysim[dev,viz,labs,opt,docs]' pandas ipython
make -C mlsysim check
make -C mlsysim publication-check
make -C mlsysim build
python -m twine check mlsysim/dist/*
```

Install the built wheel in a fresh environment outside the repository and run
an import, registry lookup, solver call, and `mlsysim --help`. This catches
missing packaged data and imports hidden by editable installation. Test the
source distribution too when changing packaging rules.

The source distribution includes the runnable Python examples and package tests.
Extract the archive, install `.[dev,viz,labs,opt]`, and run `python -m pytest tests`
from the extracted project. Tests that read the book, slides, or browser lab
sources report a repository requirement. Run the full suite from the MLSysBook
checkout to exercise those integrations.

Before tagging, run the downstream checks in CONTRIBUTING.md. Examine changed
scenario outputs and identify affected textbook or paper claims. Prose and
figure corrections require their own review; a passing package suite does not
clear that gate. The paper's generated-value freshness check must be resolved
before a coordinated package/documentation release.

## Compare downstream numerical outputs

Use the same trusted consumer checkout and interpreter for both snapshots. Only
change the selected MLSysIM package directory. This isolates implementation
changes from edited chapter examples. The package directory must contain the
`mlsysim/` import package; it may come from a baseline checkout or a Git archive.
Never use a snapshot captured against different chapter sources as a baseline.

From the repository root, with the baseline package at `/path/to/baseline/mlsysim`:

```bash
mlsysim/.venv/bin/python mlsysim/scripts/downstream_impact.py snapshot \
  --package /path/to/baseline/mlsysim --output /tmp/impact-before.json
mlsysim/.venv/bin/python mlsysim/scripts/downstream_impact.py snapshot \
  --package mlsysim --output /tmp/impact-after.json
mlsysim/.venv/bin/python mlsysim/scripts/downstream_impact.py compare \
  /tmp/impact-before.json /tmp/impact-after.json --output /tmp/impact-review.json
```

The default scope discovers Python consumers in all textbook volumes and runs
the paper's deterministic scenario sections. Each consumer runs in a separate
process with a fresh snapshot bytecode cache; the tool checks the imported package path and captures source hashes,
raw accessible numerical exports, formatted inline values, and nearby prose.
A raw change remains visible even when rounding leaves the printed text unchanged.
No prose is rewritten. The JSON report names outputs and explanatory passages
that need a separate editorial decision.

Exit status `0` means the declared numerical comparison is unchanged, `1` means
changed outputs or skipped cells require review, and `2` means the comparison is
incomplete (for example, source drift, missing coverage, or execution errors).
Snapshot commands also fail on execution errors. Do not treat an incomplete run
as an unchanged result, and do not suppress a changed number by repinning a test.
Freeze package and consumer edits while collecting snapshots; concurrent source
changes invalidate the run. Retain both snapshots with the report.

For a narrow iteration, repeat `--glob 'books/vol1/13_model_serving/*.qmd'` and use
`--no-paper` when appropriate; record that limited scope explicitly. The final
release review must include every affected consumer. This tool does not execute
browser labs or slides, does not render publications, suppresses Matplotlib save/show calls,
and records `eval:false` cells as unexecuted. Its output cannot approve plots,
layout, changed bottleneck explanations, or material outside the declared scope.
Run the existing lab/Binder checks and inspect affected rendered publications
separately before publication. Local timings have their own publication receipt
gate and are excluded from the numerical scenario comparison.

## Pre-release checklist (before tagging)

Run this locally to catch the easy failures before the workflow does:

- [ ] `make -C mlsysim check` → all package checks pass
- [ ] `make -C mlsysim publication-check` → displayed paper values and timing receipts pass
- [ ] Baseline/candidate downstream report reviewed; every changed claim or incomplete check has an explicit disposition
- [ ] Versions aligned: all four places read the same `X.Y.Z`
  ```bash
  rg '^version = ' mlsysim/pyproject.toml
  rg '^__version__ = ' mlsysim/mlsysim/__init__.py
  rg '^version:' mlsysim/CITATION.cff
  rg -m 1 '^## v[0-9]' mlsysim/CHANGELOG.md
  ```
- [ ] Version named in prose: `rg -F "<previous version>" mlsysim --glob '!mlsysim/paper/data/**' --glob '!CHANGELOG.md'`
  finds only sentences about that older version (check `README.md`, `docs/api-stability.md` and this file)
- [ ] Browser-lab wheel rebuilt: `python -m build --wheel mlsysim --outdir labs/wheels`, with the
  previous version's wheel removed from `labs/wheels/`. The root `.gitignore` and each lab notebook name
  the wheel file: `git grep -l 'mlsysim-<previous version>-py3'` lists them
- [ ] CHANGELOG top entry is the version about to ship
- [ ] Optional: `mlsysim/RELEASE_NOTES_<version>.md` written for the GH Release body
- [ ] CLI smoke: `mlsysim eval Llama3_8B H100 --batch-size 32` returns a scorecard
- [ ] Docs render cleanly: `quarto render mlsysim/docs` — no
  `Unable to resolve link target` warnings

If anything fails, fix on a PR to dev and merge before tagging. The workflow
repeats the package tests, the paper checks, and the version checks. It does not
repeat the comparison with the previous release, the site render, or the lab
wheel check, so those rest on this list.

## Publish the reviewed release

After the reviewed changes have been merged to `dev` and release approval has
been given, tag the reviewed commit and push only that tag. For example, for
the candidate prepared here:

```bash
git tag -a mlsysim-v0.4.0 <reviewed-dev-commit> -m "MLSys·im 0.4.0"
git push origin mlsysim-v0.4.0
```

Pushing the tag publishes externally. Do not use it as a packaging test.

From there, the workflow does everything:

1. **Verify** — tag format, version coherence across `pyproject.toml` /
   `__init__.py` / `CITATION.cff`, CHANGELOG entry present, tag reachable
   from dev.
2. **Test** — full pytest suite in parallel across every supported Python
   version (3.10, 3.11, 3.12, 3.13). Catches cross-version issues
   *before* the wheel ships.
3. **Build** — `python -m build` → wheel + sdist; `twine check` on both.
4. **Publish to PyPI** — via `pypa/gh-action-pypi-publish` + OIDC, with
   PEP 740 attestations (cryptographic provenance).
5. **Verify from PyPI** — post-publish smoke test: `pip install` from the
   public PyPI (with CDN propagation retry), import check, CLI smoke.
   Closes the gap between "upload accepted" and "user install works."
6. **GitHub Release** — after step 5 passes, creates the release, attaches wheel + sdist, uses
   `RELEASE_NOTES_<version>.md` as the body if present, or the changelog section.
7. **Docs redeploy** — dispatches `mlsysim-publish-live.yml` on `dev` so the
   docs site reflects the new version. The site always builds from the current
   `dev`, so hold other MLSys·im merges from the moment you tag until it finishes.

If a step after the upload fails, what to do depends on the step:

- **Verify from PyPI.** Install the published version yourself and find out why it
  failed. If the package is broken, follow Rollback. If PyPI was slow, rerun the job.
- **GitHub Release.** Rerun the failed jobs of the same run. They attach the files that
  went to PyPI. Starting a new run with `skip_pypi` builds new files, so use it only when
  the old run can no longer be rerun, and compare the hashes with those on PyPI.
- **Docs redeploy.** Start `mlsysim-publish-live.yml` alone, with `site_only` enabled.

Monitor the run: <https://github.com/harvard-edge/cs249r_book/actions/workflows/mlsysim-pypi-publish.yml>

## Trusted Publishing — one-time setup

If the workflow fails with an OIDC error, Trusted Publishing has not been
configured on pypi.org. Do this once:

1. Sign in to <https://pypi.org/> as a maintainer of the `mlsysim` project.
2. Go to <https://pypi.org/manage/account/publishing/>.
3. Click **Add a new pending publisher** (or **Manage** for existing ones).
4. Fill in:

   | Field       | Value                      |
   |-------------|----------------------------|
   | PyPI Project name | `mlsysim`            |
   | Owner       | `harvard-edge`             |
   | Repository name  | the name in `harvard-edge/cs249r_book` |
   | Workflow name    | `mlsysim-pypi-publish.yml` |
   | Environment name | `pypi-mlsysim`        |

5. Save. No token is ever generated; GitHub's OIDC provider attests the
   workflow identity at publish time and PyPI trusts that attestation.

This setup is per-project and per-workflow. It stays in place across workflow
runs indefinitely; only re-do it if the workflow filename or environment name
changes.

## Post-release verification

From a clean venv (CI already ran this, but a human spot-check catches UX bugs):

```bash
python -m venv /tmp/release-verify && source /tmp/release-verify/bin/activate
pip install mlsysim==<just-released-version>
python -c "import mlsysim; print('OK', mlsysim.__version__)"
mlsysim eval Llama3_8B H100 --batch-size 32
deactivate
```

The release workflow starts the site build itself. To build the site alone, run
`mlsysim-publish-live.yml` with `site_only` enabled, which reuses the existing
release tag. Without `site_only` it creates a new version tag.

Open <https://mlsysbook.ai/mlsysim/> in an incognito window; confirm:

- Version number on the site matches
- Navbar shows `MLSys·im` (mixed case, not `MLSys·IM`)
- Footer shows `Code: Apache-2.0 · Docs: CC-BY-NC-SA 4.0`
- Getting Started and Tutorials still load

## Announce (optional)

- Bump `mlsysim/docs/config/announcement.yml` banner if the release is
  user-visible (major features, breaking changes).
- Cross-post to the textbook newsletter / course channels.

## Rollback

You cannot re-upload a PyPI version, even after deleting it. If a release
has a critical bug:

1. **Yank** the bad version on pypi.org (Manage → Versions → Yank).
   This hides it from `pip install mlsysim` but keeps existing pins working.
2. Fix the bug on a PR to `dev`, bump to the next patch version
   (0.4.0 becomes 0.4.1), merge.
3. Repeat the checklist, then tag the new version and push.

Never force-push or amend a tag that's been pushed. Tags on origin are
immutable release markers.

---

## Manual fallback — only if the workflow is broken

If the workflow itself has a bug that prevents automated release and you
*must* ship, the legacy manual steps still work (your `~/.pypirc` with a
PyPI token is the required credential path here). Fix the workflow in a
follow-up PR; don't normalize the manual path.

```bash
# From the root of a clean checkout of the tagged commit. Write
# mlsysim/RELEASE_NOTES_X.Y.Z.md first, or copy the version's changelog section into it.
cd mlsysim
make clean && make build
twine check dist/*                   # then repeat the wheel and source archive tests above
twine upload dist/*                  # requires ~/.pypirc with scoped token
gh release create mlsysim-vX.Y.Z \
  --repo harvard-edge/cs249r_book \
  --title "MLSys·im X.Y.Z" \
  --notes-file RELEASE_NOTES_X.Y.Z.md \
  dist/mlsysim-X.Y.Z-py3-none-any.whl \
  dist/mlsysim-X.Y.Z.tar.gz
gh workflow run mlsysim-publish-live.yml -R harvard-edge/cs249r_book --ref dev \
  -f confirm=PUBLISH -f site_only=true
```
