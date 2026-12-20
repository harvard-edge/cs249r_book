# Book-Owned Binder Configuration (`books/config/binder/`)

This directory holds all **book-owned** configuration, editorial rules, and
ratchet baselines read by the [Binder compiler](../../../binder/README.md).
Keeping these files under `books/config/binder/` keeps `binder/`
project-agnostic; `./binder/binder check cli --scope boundary` enforces this
separation and verifies every path declared in `binder.yaml`.

> [!NOTE]
> Never create a `.binder/` directory at the repository root—`mybinder.org`
> (`repo2docker`) forbids `.binder/` alongside `binder/`.

## Manifest

| File | Read by | How to edit or verify |
| --- | --- | --- |
| `binder.yaml` | `binder/cli/core/project_config.py` (all rule/baseline/manifest resolvers) and `./binder/binder check cli --scope boundary` | Edit directly when volume metadata or book-owned paths change; every path under `paths:` must exist on disk. |

## Editorial Rules (`rules/`)

| File | Binder check(s) that read it | How to edit or verify |
| --- | --- | --- |
| `rules/abbreviations.yaml` | `./binder/binder check prose --scope abbreviation-first-use` | Edit `exempt_baselines` or `canonical_expansions` directly; verify with `./binder/binder check prose --scope abbreviation-first-use`. |
| `rules/concept_terms.yaml` | `./binder/binder check prose --scope concept-caps` | Edit concept terms directly; verify with `./binder/binder check prose --scope concept-caps`. |
| `rules/footnote_caps_allowlist.txt` | `./binder/binder check footnotes --scope capitalization` | Add one footnote ID per line (without `[^` / `]`) for intentional lowercase starts; verify with `./binder/binder check footnotes --scope capitalization`. |
| `rules/heading_rules.yaml` | `./binder/binder check headers --scope case` and `./binder/binder headings` | Edit acronyms, proper nouns, or exemptions directly; preview changes with `./binder/binder headings dry-run`. |
| `rules/unit_token_allowlist.txt` | `./binder/binder check numbers --scope unit-spacing` | Add one case-sensitive whole-word token per line for non-unit alphanumeric identifiers (for example `2D`, `L1`); verify with `./binder/binder check numbers --scope unit-spacing`. |

## Ratchet Baselines and Accept-Lists (`baselines/`)

Baselines grandfather pre-existing debt so commits block only on **new**
regressions. Always shrink baselines as debt is fixed; never expand a baseline
without editorial review.

| File | Binder check(s) / tool that read it | How to edit or safely regenerate |
| --- | --- | --- |
| `baselines/accepted_fps.json` | `./binder/binder check prose` and `binder/tools/audit/scan.py` | Hand-edit JSON with editorial justification for reviewed false positives; prune stale entries as prose changes. |
| `baselines/accepted_fps_notation.json` | `./binder/binder check notation --scope consistency` | Hand-edit JSON only for reviewed notation exceptions; prune stale entries once resolved. |
| `baselines/bib_lint_baseline.json` | `./binder/binder check bib --scope hygiene` | Fix entries and shrink via `python3 binder/cli/checks/bib_lint.py --all --baseline`. |
| `baselines/bib_lint_style_baseline.json` | `./binder/binder check bib --scope style` | Fix metadata debt and shrink via `python3 binder/cli/checks/bib_lint.py --all --style-baseline`. |
| `baselines/captions_baseline.json` | `./binder/binder check tables --scope caption-required`, `figures --scope label-required`, `figures --scope margin-caption-required`, `listings --scope caption-required` | Preview counts first with `python3 binder/tools/scripts/maintenance/regen_captions_baseline.py --dry-run`; run without `--dry-run` to write. |
| `baselines/epubcheck-baseline.json` | `./binder/binder check epub --scope epubcheck --baseline ...` and `build epub` post-flight | Build EPUBs, then update ceiling with `./binder/binder check epub --scope epubcheck --baseline books/config/binder/baselines/epubcheck-baseline.json --update-baseline`. |
| `baselines/lego_units_baseline.json` | `./binder/binder check code --scope lego-units` | Shrink after fixing warnings via `python3 binder/cli/checks/lego_units.py --write-baseline books/config/binder/baselines/lego_units_baseline.json`. |
| `baselines/notation_strict_baseline.json` | `./binder/binder check notation --scope strict` | Currently zero debt (only `_description` metadata). Keep empty; register or apply macros (`./binder/binder notation report <file>`). |
| `baselines/registry_migration_manifest.json` | `./binder/binder check registry` (`tests`, `sources`) and `test_no_legacy_constant_refs.py` | Regenerate after `mlsysim` registry updates with `python3 binder/tools/audit/generate_registry_migration_manifest.py`. |
| `baselines/reviewed_art.json` | `binder/tools/scripts/margin_figures/generate_margin_figures.py` | Update SHA-256 digests only after visually inspecting regenerated margin figures. |
| `baselines/scaffold_citation_baseline.json` | `./binder/binder check refs --scope scaffold-citations` | Currently `"allowed": []` (zero debt). Keep empty; move citations out of Purpose, learning objectives, and takeaways. |

## Pre-Commit Escalation

Changes under `books/config/binder/` automatically trigger the matching
pre-commit hooks: `binder.yaml`, `rules/*`, and content baselines trigger
`book-check-all` (via `StagedPartition` escalation in
`binder/cli/commands/_precommit_runner.py`), and `bib_lint*_baseline.json`
triggers `book-check-bib`. (`epubcheck-baseline.json` is enforced in CI and
during `build epub` post-flight via
`./binder/binder check epub --scope epubcheck --baseline ...`.)
