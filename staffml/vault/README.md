# StaffML Vault

The authoritative home of the StaffML question corpus: the per-question YAML
source, the taxonomy, release artifacts, and schema.

> **Corpus license**: [CC-BY-NC-4.0](questions/LICENSE) — non-commercial use
> only with attribution. Commercial licensing requires written permission.
> See [`../CONTRIBUTING.md`](../CONTRIBUTING.md) for details.

## What lives here

```
staffml/vault/
├── questions/<track>/<area>/<id>.yaml   the questions, and the source of truth
├── chains.json                          ordered question sequences
├── schema/                              question schema, topics, and zones
├── data/                                track and topic combinations to exclude
├── exemplars/                           curated example questions
├── visuals/                             question diagrams
├── releases/                            saved release records
├── release-policy.yaml                  which questions are published
├── id-registry.yaml                     every ID ever used; append only
├── docs/                                ID format notes
├── AUTHORING.md                         how to write a question
├── TESTING.md                           test plan
└── CHANGELOG.md
```

### Intermediate files: `_pipeline/` (gitignored)

Tooling writes intermediate outputs (proposed chain files, coverage
reports, run traces) to `_pipeline/`, which is gitignored as a unit.
Only durable corpus artifacts (chains.json, id-registry.yaml,
questions/) belong in git. When adding a tool, route default outputs
through the `PIPELINE_DIR` constant (`vault/_pipeline/`) and never commit
anything under it.

## Quick commands

```bash
# From repo root, with venv activated and `pip install -e staffml/vault-cli/[dev]`:
vault --help                      # subcommands, phase-aware
vault build                       # compile YAML → vault.db
vault check --strict              # fast + structural invariants (<60s)
vault check --tier slow           # nightly tier incl. LSH scenario dedup
vault stats                       # scorecard over latest vault.db
vault doctor                      # 8 diagnostic subchecks
vault api --port 8002             # local Worker-surface shim for dev
```

Full CLI reference in [`../vault-cli/README.md`](../vault-cli/README.md).

## Flow — YAML → paper, YAML → site

```
                      vault/questions/*.yaml
                              │
                              ▼
                     `vault build` ─────────────► vault.db
                              │                      │
                   `vault check --strict`            │
                              │               ┌──────┴───────┐
                              ▼               ▼              ▼
                       (CI green or fail)   paper         D1 + Worker
                                            macros.tex    edge API
                                            via `vault    via the publish
                                            export-paper` workflow
                                                           │
                                                           ▼
                                                   staffml site
                                                   (reads via vault-api.ts)
```

Every output is a function of the YAML source, versioned by `release_hash`
(SHA-256 Merkle over content_hashes + taxonomy + chains + zones + policy +
canon_version leaves). Paper and site agree by
construction — they read from the same `vault.db`.

## How to add a question

```bash
vault new --track cloud --level L4 --zone diagnosis \
          --topic kv-cache-management \
          --title "KV Cache Bandwidth Bottleneck on H100"
# Opens $EDITOR with a scaffolded YAML. Use `vault edit <id>` to revise and check it.

vault check --strict                    # make sure it passes invariants
git add staffml/vault/questions/...  # explicit add, not git add -A
git commit -m "question: KV cache bandwidth"
```

On `vault new`:
- The file goes in `questions/<track>/<area>/`, using the topic's area unless you
  pass `--area`.
- An ID is allocated (`<track>-<NNNN>`, the next free number).
- `id-registry.yaml` is appended with `{id, created_at, created_by}`.
- `authors:` is auto-populated from `git config user.email`.
- A `git pull --rebase` runs first to reduce collision rate. Skip it with
  `--skip-rebase`.

See [`../CONTRIBUTING.md`](../CONTRIBUTING.md) for the full contribution
workflow.

## Releases

The [publish workflow](../../.github/workflows/staffml-publish-live.yml) releases
the site and the question database together. See
[`../ARCHITECTURE.md`](../ARCHITECTURE.md#releasing).

## Invariants (26 total, tiered)

- **Fast** (pre-commit, <1s): schema validation, unique IDs, lowercase paths,
  enum-valid path components, filename format, URL scheme allowlist, no raw
  HTML in scenarios, YAML DoS hardening (256KB cap, depth 10, no aliases).
- **Structural** (CI, <30s parallelized): topic-in-taxonomy, chain-ref exists,
  contiguous chain positions, provenance metadata consistency, registry
  append-only, taxonomy DAG, applicability matrix, release-policy single-source.
- **LSH scenario-dedup** (CI, <10s, LSH-blocked): MinHash + 16-band LSH +
  Jaro-Winkler within-bucket candidate pairs at 0.95 threshold.
- **Nightly**: deep-dive URL reachability, napkin-math dimensional analysis
  (Pint).
- **Weekly**: secret-leak grep.

The checks are in [`validator.py`](../vault-cli/src/vault_cli/validator.py). See [`../ARCHITECTURE.md`](../ARCHITECTURE.md) for how the vault fits with the site.

## License

The corpus under this directory (`vault/questions/`, taxonomy, chains, zones,
release artifacts) is licensed **CC-BY-NC-4.0**. See
[`questions/LICENSE`](questions/LICENSE). The `vault-cli` Python tooling
under `../vault-cli/` is a separate artifact and is not covered by this
LICENSE.
