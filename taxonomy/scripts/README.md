# Taxonomy Maintenance & Audit Scripts (`taxonomy/scripts/`)

Thin review, inventory, snapshot-archiving, packet-generation, and historical
evidence recovery scripts supporting the ML Systems Taxonomy.

For everyday validation, concept-graph builds, coverage, and agreement checks,
use the standalone `./taxonomy/taxonomy` CLI from the repository root (see
[`../README.md`](../README.md) and [`../ARCHITECTURE.md`](../ARCHITECTURE.md)).

## Script Inventory

Run all CLI scripts from the **repository root**.

| Script | CLI Usage | Purpose | Side Effects |
|---|---|---|---|
| `archive_taxonomy.py` | `python3 taxonomy/scripts/archive_taxonomy.py OUTPUT_DIR [--compare PREVIOUS_JSON]` | Freezes an immutable local snapshot of a `-draft` taxonomy revision after running `./taxonomy/taxonomy build --check`, emitting `inventory.json`, expert review CSV packets (`expert/`), optional `changes.json`, and SHA-256 `manifest.json`. | Writes a new directory at `OUTPUT_DIR` (refuses to overwrite existing paths). Never mutates canonical files or deploys a release. |
| `inventory_taxonomy.py` | `python3 taxonomy/scripts/inventory_taxonomy.py OUTPUT.json` | Reconciles `taxonomy/taxonomy.yml` with `taxonomy/provenance.yml`, warrant evidence, lexical collisions, and historical boundary assignment decisions. | Read-only against canonical sources; writes JSON report to `OUTPUT.json` and prints counts to stdout. |
| `review_taxonomy.py` | `python3 taxonomy/scripts/review_taxonomy.py REVIEW.json OUTPUT_DIR [--apply]` | Previews or installs a reviewed draft correction validated against the LinkML schema, provenance replay, coverage, agreement, and full textbook concept graph. | Always writes `original-*` and candidate files to a fresh `OUTPUT_DIR`. Canonical `taxonomy/taxonomy.yml` and `taxonomy/provenance.yml` stay untouched unless `--apply` is passed (with rollback on error). |
| `migrate_taxonomy_ledger.py` | `python3 taxonomy/scripts/migrate_taxonomy_ledger.py OUTPUT` | Reproduces the v4 historical burned-clusters ledger from `taxonomy/method-study/legacy-burned-clusters-v3.json.gz` (pinned SHA-256) and `evaluation-reconstruction.json`. | Writes a candidate JSON file to `OUTPUT`; refuses to overwrite `taxonomy/method-study/burned-clusters.json` directly. |
| `reconstruct_taxonomy_evaluation.py` | `python3 taxonomy/scripts/reconstruct_taxonomy_evaluation.py EVIDENCE_DIR OUTPUT` | Recovers evaluated unit identities and SHA-256 receipts from stored historical phase-6 evaluator outputs without inventing an unseal event or recomputing metrics. | Read-only on `EVIDENCE_DIR`; writes retrospective inventory JSON to `OUTPUT`. |
| `taxonomy_packet.py` | *(importable library module; no CLI)* | Imported by `archive_taxonomy.py` (`chapter_rows`, `write_packet`) to build blank CSV expert-review sheets (`subjects.csv`, `concepts.csv`, `terms.csv`, `relationships.csv`, `readings.csv`, `chapters.csv`) without leaking editorial classifications. | Writes CSV sheets only into the caller-provided output directory. |

## Typical Workflows

```bash
# Preview a draft review without modifying canonical taxonomy files
python3 taxonomy/scripts/review_taxonomy.py /tmp/review.json /tmp/review-preview

# Apply a validated draft review (saves original-taxonomy.yml and original-provenance.yml first)
python3 taxonomy/scripts/review_taxonomy.py /tmp/review.json /tmp/review-applied --apply

# Generate a mechanical draft inventory
python3 taxonomy/scripts/inventory_taxonomy.py /tmp/taxonomy-inventory.json

# Freeze an immutable local draft snapshot (requires a fresh build)
./taxonomy/taxonomy build
python3 taxonomy/scripts/archive_taxonomy.py /tmp/taxonomy-snapshot
```

## Related Documentation

- [`../ARCHITECTURE.md`](../ARCHITECTURE.md) — Module ownership, dependency direction, and release checklist
- [`../README.md`](../README.md) — Standalone taxonomy overview and build commands
- [`../METHOD.md`](../METHOD.md) — Editorial method and review governance
