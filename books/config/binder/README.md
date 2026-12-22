# Book-Owned Binder Configuration (`books/config/binder/`)

This directory holds all **book-owned** configuration, editorial rules, and
ratchet baselines read by the [Binder compiler](../../../binder/README.md).
Keeping these files under `books/config/binder/` cleanly separates book-owned
editorial data from MLSysBook's book compiler code under `binder/`;
`./binder/binder check cli --scope boundary` enforces this separation,
validates `schema_version` and every path declared in `binder.yaml`, and
guards against tracked scratch or private configuration leaks.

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
| `rules/bib_terms.yaml` | `./binder/binder check bib --scope key-content` and `--scope key-year` | Edit `corporate_author_tokens` or `standards_key_prefixes`; verify with `./binder/binder check bib --scope key-content --scope key-year`. |
| `rules/concept_terms.yaml` | `./binder/binder check prose --scope concept-caps` | Edit concept terms directly; verify with `./binder/binder check prose --scope concept-caps`. |
| `rules/footnote_caps_allowlist.txt` | `./binder/binder check footnotes --scope capitalization` | Add one footnote ID per line (without `[^` / `]`) for intentional lowercase starts; verify with `./binder/binder check footnotes --scope capitalization`. |
| `rules/heading_rules.yaml` | `./binder/binder check headers --scope case`, `markup --scope callout-title-case`, and `./binder/binder headings` | Edit acronyms, proper nouns, or exemptions directly; preview changes with `./binder/binder headings dry-run`. |
| `rules/index_allowlist.yaml` | `./binder/binder check index --scope anti-patterns` and `./binder/binder check prose --scope sentence-start` | Edit `index_lowercase_ok`, `index_generic_bare`, `index_parenthetical_ok`, or `prose_lowercase_ok`; verify with `./binder/binder check index --scope anti-patterns` and `./binder/binder check prose --scope sentence-start`. |
| `rules/mitpress_terms.yaml` | `./binder/binder check prose --scope spelling-dict` and `./binder/binder format mitpress-terms` | Edit `spelling_terms`, `case_terms`, or `exempt_patterns`; verify with `./binder/binder check prose --scope spelling-dict`. |
| `rules/spelling_prose_allowlist.txt` | `./binder/binder check spelling --scope prose` | Add one lowercase term per line (matched case-insensitively against `aspell`); verify with `./binder/binder check spelling --scope prose --path <file>`. |
| `rules/spelling_tikz_allowlist.txt` | `./binder/binder check spelling --scope tikz` | Add one lowercase TikZ macro or label term per line (matched case-insensitively against `aspell`); verify with `./binder/binder check spelling --scope tikz`. |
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
| `baselines/captions_baseline.json` | `./binder/binder check tables --scope caption-required`, `figures --scope label-required`, `figures --scope margin-caption-required`, `listings --scope caption-required` | Preview counts first with `python3 binder/tools/scripts/maintenance/regen_captions_baseline.py --dry-run`; run without `--dry-run` to write. Note: `regen_captions_baseline.py` snapshots the three keys `table_caption_required`, `figure_label_required`, and `listing_caption_required` (not `margin_caption_required`). |
| `baselines/epubcheck-baseline.json` | `./binder/binder check epub --scope epubcheck --baseline ...` and `build epub` post-flight | Build EPUBs, then update ceiling with `./binder/binder check epub --scope epubcheck --baseline books/config/binder/baselines/epubcheck-baseline.json --update-baseline`. |
| `baselines/lego_units_baseline.json` | `./binder/binder check code --scope lego-units` | Shrink after fixing warnings via `python3 binder/cli/checks/lego_units.py --write-baseline books/config/binder/baselines/lego_units_baseline.json`. |
| `baselines/notation_strict_baseline.json` | `./binder/binder check notation --scope strict` | Currently zero debt (only `_description` metadata). Keep empty; register or apply macros (`./binder/binder notation report <file>`). |
| `baselines/registry_migration_manifest.json` | `./binder/binder check registry` (`tests`, `sources`) and `test_no_legacy_constant_refs.py` | Frozen provenance artifact from the completed `mlsysim` registry migration; do not regenerate automatically. |
| `baselines/scaffold_citation_baseline.json` | `./binder/binder check refs --scope scaffold-citations` | Currently `"allowed": []` (zero debt). Keep empty; move citations out of Purpose, learning objectives, and takeaways. |

Margin-figure art review digests (`reviewed_art.json`) now live beside
[`books/shared/scripts/margin_figures/generate_margin_figures.py`](../../shared/scripts/margin_figures/generate_margin_figures.py).

## Pre-Commit Escalation

Changes under `books/config/binder/` automatically trigger the matching
pre-commit hooks: `binder.yaml`, `rules/*`, and content baselines trigger
`book-check-all` (via `StagedPartition` escalation in
`binder/cli/commands/_precommit_runner.py`), and `bib_lint*_baseline.json` or
`rules/bib_terms.yaml` triggers `book-check-bib`. Notes on scope routing:

- `rules/spelling_prose_allowlist.txt` and `rules/spelling_tikz_allowlist.txt`
  back opt-in (`default=False`) `./binder/binder check spelling` scopes, so
  editing them sets their `StagedPartition` flags without invoking `aspell`
  during default pre-commit (verify explicitly with
  `./binder/binder check spelling --scope prose` or `--scope tikz`).
- `books/config/shared/base/custom-numbered-blocks.yml` also triggers
  `book-check-all` and escalates `markup:callouts` and `refs:callout-ref-form`
  across all chapters whenever callout classes or reference prefixes change.
- `baselines/epubcheck-baseline.json` is enforced in CI and during `build epub`
  post-flight via `./binder/binder check epub --scope epubcheck --baseline ...`.
