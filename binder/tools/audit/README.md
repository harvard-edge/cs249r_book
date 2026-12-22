# binder/tools/audit — Editorial and Registry Audits

Detection tooling that scans textbook content against the house style rules
and the MLSys·im registry, plus the verification scripts that back the book
checks.

**Fmt / notation audit** (inline `{python}` numbers, spurious `.0`): see
[`fmt/README.md`](fmt/README.md).

**Taxonomy scripts** (`archive_taxonomy.py`, `inventory_taxonomy.py`,
`migrate_taxonomy_ledger.py`, `reconstruct_taxonomy_evaluation.py`,
`review_taxonomy.py`, `taxonomy_packet.py`): moved to
[`taxonomy/scripts/`](../../../taxonomy/scripts/README.md) alongside the
standalone [`./taxonomy/taxonomy`](../../../taxonomy/taxonomy) CLI (see
[`taxonomy/ARCHITECTURE.md`](../../../taxonomy/ARCHITECTURE.md)).

## Top-Level Audit and Verification Scripts

End-to-end registry gate for the completed `mlsysim` migration:

```bash
./binder/binder check registry
```

Remaining top-level audit and verification entry points under `binder/tools/audit/`:

| Script | Purpose |
|--------|---------|
| `book_check_registry_sources.py` | Ban legacy flat constants and alias paths in QMD LEGO cells |
| `generate_appendix_constants.py` | Verify (`--verify`) or regenerate appendix assumption-table LEGO cells against live `mlsysim` registries |
| `appendix_lineage.py` | Book-side lineage gates for numbers appearing in assumption appendices |
| `book_check_lego_equations.py` | Verify prose `A / B = C` equations backed by `{python}` references |
| `book_check_lego_load_pint.py` | Static lint ensuring physical `*_value` assignments do not use bare floats |
| `book_check_lego_quantity_flow.py` | Advisory audit for LEGO quantity-flow and source discipline |
| `book_check_lego_scenario_inputs.py` | Advisory audit for LEGO scenario inputs that should move into `mlsysim` |
| `lego_focal_verify.py` | Verify LEGO focal-point coherence across QMD chapters |
| `chapter_html_verify.py` | Build chapter HTML, audit rendered output, and record pass/fail in a ledger |
| `chapter_pdf_verify.py` | Build chapter PDF, audit TeX/PDF output, and record pass/fail in a ledger |
| `check_rendered_html.py` | Scan a built HTML volume for reader-visible defects |
| `audit_mlsysim_drift.py` | Detect hand-coded constant drift; `--verify-table` backs `check registry --scope drift-table` |
| `registry_pins.py` | Check pinned static-text numbers (`*_pins.yml`) against their source; backs `check registry --scope pins` |
| `svg_glyph_outlines.py` | Maintain the trusted glyph-outline table that SVG pins read |

---

## Style scan

```
binder/tools/audit/
├── README.md                      — this file
├── __init__.py
├── _project_config.py             — bridge to binder/cli/core/project_config.py
├── protected_contexts.py          — LineWalker + inline span detection
├── ledger.py                      — Issue + Ledger JSON model
├── scan.py                        — scanner CLI
├── accept_list.py                 — persistent false-positive accept-list
├── fmt/                           — inline {python} fmt / precision audit suite (see fmt/README.md)
├── math_render/                   — rendered HTML/PDF math-leak audits (see math_render/README.md)
└── checks/                        — editorial, notation, and citation check modules
    ├── compound_prefix.py         — pre-/non- close-up (strict 6-term list)
    ├── concept_term_capitalization.py — §10.3 concept-term capitalization
    ├── abbreviation_first_use.py  — §10.6 first-use abbreviation expansion
    ├── latin_running_text.py      — Latin abbreviations in running text
    ├── alt_text_style.py          — figure alt-text editorial conventions
    ├── notation_consistency.py    — canonical notation consistency
    ├── index_placement.py         — runs `binder/topics/index/forbidden_contexts.py`
    └── source_citations.py        — source citation patterns
```

Book-owned editorial rules (`abbreviations.yaml`, `concept_terms.yaml`, `heading_rules.yaml`) and accept-lists (`accepted_fps.json`, `accepted_fps_notation.json`) live under [`books/config/binder/`](../../../books/config/binder/README.md).

The scanner is read-only. It reports issues; an editor decides each fix in
context.

### Persistent accept-list

`accept_list.py` + `books/config/binder/baselines/accepted_fps.json` together record editorial verdicts on
scanner false positives (proper-noun-heavy headings, named principles,
legislation, after-colon CMS 8.158 caps, D·A·M/C³ taxonomy axes). After every
scan, matching issues are flipped from `open` to `accepted` and tagged with the
sub-rule that justifies them. Match key is `(category, repo-relative file,
exact `before` line)` — if a heading is intentionally edited, its accept-list
entry stops matching and the issue correctly returns to `open` for re-review.

```bash
# Default: accept-list applied, summary shows matched + stale counts
python3 binder/tools/audit/scan.py --scope vol1 -v

# Report every issue, ignoring the accept-list
python3 binder/tools/audit/scan.py --scope vol1 --no-accept-list -v

# Use a different accept-list file (e.g. a draft to iterate on)
python3 binder/tools/audit/scan.py --scope vol1 --accept-list /tmp/draft.json
```

### Scan usage

All commands are from the repo root. `--scope` supports all four volumes
(`vol1`, `vol2`, `vol3`, `vol4`), `all` (Volumes I–IV), `both` (`vol1` +
`vol2`), or an explicit file or directory path:

```bash
python3 binder/tools/audit/scan.py --scope vol2 --verbose
python3 binder/tools/audit/scan.py --scope vol4 --verbose
python3 binder/tools/audit/scan.py --scope all --output all-ledger.json --verbose
python3 binder/tools/audit/scan.py --scope books/vol1/01_introduction --verbose
```

Produces `audit-ledger.json` (or the path given by `--output`).

---

## Check categories

Checks registered in `scan.py` (duplicate checks that moved natively into
`binder/cli/` are enforced directly via `./binder/binder check`):

| Category | Module | Notes |
|---|---|---|
| `compound-prefix-closeup` | `compound_prefix.py` | Strict 6-term list, no extrapolation (§10.8) |
| `concept-term-capitalization` | `concept_term_capitalization.py` | Concept-term capitalization (§10.3) |
| `abbreviation-first-use` | `abbreviation_first_use.py` | First-use abbreviation expansion (§10.6) |
| `latin-running-text` | `latin_running_text.py` | Latin abbreviations in running prose |
| `alt-text-style` | `alt_text_style.py` | Figure alt-text style |
| `notation-consistency` | `notation_consistency.py` | Canonical notation conventions |
| `index-placement` | `index_placement.py` | Index marker placement |

---

## Self-tests and unit tests

Reproduce a scan with `python3 binder/tools/audit/scan.py --scope vol1 -v`.
Check modules with built-in `__main__` self-tests (`concept_term_capitalization.py`,
`abbreviation_first_use.py`) can be run directly:

```bash
PYTHONPATH=binder/tools python3 binder/tools/audit/checks/concept_term_capitalization.py
PYTHONPATH=binder/tools python3 binder/tools/audit/checks/abbreviation_first_use.py
```

`protected_contexts.py`, `compound_prefix.py`, and the remaining audit modules
are tested through the pytest suite under [`binder/tests/`](../../tests/README.md).
