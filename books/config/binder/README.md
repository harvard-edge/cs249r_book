# Book-Owned Binder Configuration (`books/config/binder/`)

This directory holds all **book-owned** configuration, editorial rules, and
ratchet baselines read by the [Binder compiler](../../../binder/README.md).
Keeping these files under `books/config/binder/` cleanly separates book-owned
editorial data from MLSysBook's book compiler code under `binder/`;
`./binder/binder check cli --scope boundary` enforces this separation,
validates `schema_version` on `binder.yaml` and every rule file under `rules/`,
verifies every path declared in `binder.yaml`, and guards against tracked
scratch or private configuration leaks.

> [!NOTE]
> Never create a `.binder/` directory at the repository root—`mybinder.org`
> (`repo2docker`) forbids `.binder/` alongside `binder/`.

## Manifest

| File | Read by | How to edit or verify |
| --- | --- | --- |
| `binder.yaml` | `binder/cli/core/project_config.py` (all rule/baseline/manifest/volume resolvers) and `./binder/binder check cli --scope boundary` | Edit directly when volume metadata (titles, PDF names, `transpose`), overrides, or book-owned paths change; every path under `paths:` must exist on disk. |

## Editorial Rules (`rules/` — all YAML with `schema_version: 1`)

| File | Binder check(s) that read it | How to edit or verify |
| --- | --- | --- |
| `rules/terms.yaml` | `prose --scope spelling-dict`, `headers --scope case`, `markup --scope callout-title-case`, `prose --scope sentence-start`, `spelling --scope prose`, and `./binder/binder headings` | Single source of truth for technical terms: `strict_case` (enforced everywhere), `strict_plural_roots`, `variant_groups` (valid cross-domain sibling forms such as `[LoRA, LoRa]`), and `heading_preserve_only` (English-homograph proper nouns/acronyms preserved in headings). |
| `rules/abbreviations.yaml` | `./binder/binder check prose --scope abbreviation-first-use` | Edit `canonical_expansions` directly; verify with `./binder/binder check prose --scope abbreviation-first-use`. |
| `rules/bib_terms.yaml` | `./binder/binder check bib` (`hygiene`, `style`, `key-content`, `key-year`) and `./binder/binder bib` | Edit `corporate_author_tokens`, `standards_key_prefixes`, `canonical_publishers`, `journal_abbrev_patterns`, `preprint_servers`, `volumeless_journals`, `required_fields`, `forbidden_fields`, or `title_small_words`. |
| `rules/concept_terms.yaml` | `./binder/binder check prose --scope concept-caps` and `figures --scope alt-text-style` | Edit `terms`, `exempt_principles`, or `named_works` directly; verify with `./binder/binder check prose --scope concept-caps`. |
| `rules/footnote_allowlist.yaml` | `./binder/binder check footnotes --scope capitalization` and `--scope slug-taxonomy` | Add footnote IDs (without `[^` / `]`) with an explicit reason under `lowercase_start_ok` or `legacy_slug_ok`. |
| `rules/heading_rules.yaml` | `./binder/binder check headers --scope case`, `markup --scope callout-title-case`, and `./binder/binder headings` | Structural heading rules (`compound_names`, `named_terms`, `dam_axes`, `legislation_acronyms`, `formal_rule_nouns`, `headline_lowercase_words`, `skip_*`). Proper nouns and acronyms come from `rules/terms.yaml`. |
| `rules/index_allowlist.yaml` | `./binder/binder check index --scope anti-patterns` and `./binder/binder check prose --scope sentence-start` | Edit `index_lowercase_ok` (curated main index headwords), `index_generic_bare`, `index_parenthetical_ok`, or `prose_lowercase_ok` (sentence-start additionally auto-includes leading-lowercase terms from `rules/terms.yaml`). |
| `rules/mitpress_terms.yaml` | `./binder/binder check prose --scope spelling-dict` and `./binder/binder format mitpress-terms` | Edit `spelling_terms` or `exempt_patterns` (`strict_case` terms live in `rules/terms.yaml`). |
| `rules/prose_rules.yaml` | `prose --scope coined-nouns`, `prose --scope compound-prefix`, `prose --scope duplicate-words`, `code --scope rendered-doubled-words`, `sources --scope case-studies`, `figures --scope data-provenance`, `footnotes --scope silence-rule` | Book-owned prose & provenance vocabulary rules externalized from checker code. |
| `rules/spelling_allowlist.yaml` | `./binder/binder check spelling --scope prose` and `--scope tikz` | Add lowercase domain words under `prose` or TikZ tokens under `tikz` (all tokens in `rules/terms.yaml` are auto-allowed in `prose`). |
| `rules/unit_allowlist.yaml` | `./binder/binder check numbers --scope unit-spacing` | Add case-sensitive SKU or model-size shorthand tokens with reasons under `tokens`. |

## Ratchet Baselines and Accept-Lists (`baselines/`)

Baselines grandfather pre-existing debt so commits block only on **new**
regressions. Always shrink baselines as debt is fixed; never expand a baseline
without editorial review.

| File | Binder check(s) / tool that read it | How to edit or safely regenerate |
| --- | --- | --- |
| `baselines/accepted_fps.json` | `binder/tools/audit/scan.py` | Hand-edit JSON with editorial justification for reviewed audit false positives; prune stale entries as prose changes. |
| `baselines/bib_lint_baseline.json` | `./binder/binder check bib --scope hygiene` | Fix entries and shrink via `python3 binder/tools/scripts/maintenance/bib_lint.py --all --baseline`. |
| `baselines/bib_lint_style_baseline.json` | `./binder/binder check bib --scope style` | Fix metadata debt and shrink via `python3 binder/tools/scripts/maintenance/bib_lint.py --all --style-baseline`. |
| `baselines/captions_baseline.json` | `./binder/binder check tables --scope caption-required`, `figures --scope label-required`, `figures --scope margin-caption-required`, `listings --scope caption-required` | Preview counts first with `python3 binder/tools/scripts/maintenance/regen_captions_baseline.py --dry-run`; run without `--dry-run` to write. |
| `baselines/registry_migration_manifest.json` | `./binder/binder check registry --scope tests`, through `test_no_legacy_constant_refs.py` | Frozen provenance artifact from the completed `mlsysim` registry migration; do not regenerate automatically. |

Margin-figure art review digests (`reviewed_art.json`) live beside
[`books/shared/scripts/margin_figures/generate_margin_figures.py`](../../shared/scripts/margin_figures/generate_margin_figures.py).

## Pre-Commit Escalation

Changes under `books/config/binder/` automatically trigger the matching
pre-commit hooks: `binder.yaml`, `rules/*.yaml`, and content baselines trigger
`book-check-all` (via `StagedPartition` escalation in
`binder/cli/commands/_precommit_runner.py`), and `bib_lint*_baseline.json` or
`rules/bib_terms.yaml` triggers `book-check-bib`.
