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
| `generate_appendix_constants.py` | Verify (`--verify`) or regenerate appendix assumption-table LEGO cells against live `mlsysim` registries |
| `appendix_lineage.py` | Book-side lineage gates for numbers appearing in assumption appendices |
| `book_check_lego_quantity_flow.py` | Advisory audit for LEGO quantity-flow and source discipline |
| `book_check_lego_scenario_inputs.py` | Advisory audit for LEGO scenario inputs that should move into `mlsysim` |
| `lego_focal_verify.py` | Verify LEGO focal-point coherence across QMD chapters |
| `chapter_html_verify.py` | Behind `binder audit chapter-html`: build a chapter's page, check it, and record pass/fail in a ledger |
| `chapter_pdf_verify.py` | Behind `binder audit chapter-pdf`: the same for a chapter's PDF and LaTeX |
| `chapter_verify.py` | What those two share: choosing chapters, checking the source, the ledger |
| `check_rendered_html.py` | Scan a built HTML volume for reader-visible defects |
| `audit_mlsysim_drift.py` | Detect hand-coded constant drift; `--verify-table` backs `check registry --scope drift-table` |
| `audit_dark_mode.py` | Open a built site in Safari's engine, switch to dark mode, and check contrast (needs Playwright) |
| `registry_pins.py` | Check pinned static-text numbers (`*_pins.yml`) against their source; backs `check registry --scope pins` |
| `svg_glyph_outlines.py` | Maintain the trusted glyph-outline table that SVG pins read |

---

## Style scan

```
binder/tools/audit/
├── README.md                      — this file
├── __init__.py
├── _project_config.py             — bridge to binder/cli/core/project_config.py
├── ledger.py                      — Issue + Ledger JSON model
├── scan.py                        — scanner CLI
├── accept_list.py                 — persistent false-positive accept-list
├── topic_checks.py                — runs checks from `binder/topics/` as scan categories
├── fmt/                           — inline {python} fmt / precision audit suite (see fmt/README.md)
├── citations/                     — packets for reading each citation beside its source (see citations/README.md)
└── math_render/                   — rendered HTML/PDF math-leak audits (see math_render/README.md)
```

Book-owned editorial rules (`abbreviations.yaml`, `concept_terms.yaml`, `heading_rules.yaml`) and the accept-list (`accepted_fps.json`) live under [`books/config/binder/`](../../../books/config/binder/README.md).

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

The scan runs these checks from [`binder/topics/`](../../topics/README.md), which
`./binder/binder check` also runs. `topic_checks.py` lists them:

| Category | Module | Notes |
|---|---|---|
| `compound-prefix-closeup` | `topics/prose/compound_prefix.py` | Strict 6-term list, no extrapolation (§10.8) |
| `concept-term-capitalization` | `topics/prose/concept_caps.py` | Concept-term capitalization (§10.3) |
| `abbreviation-first-use` | `topics/prose/abbreviation_first_use.py` | First-use abbreviation expansion (§10.6) |
| `latin-running-text` | `topics/prose/latin_abbrevs.py` | Latin abbreviations in running prose |
| `alt-text-style` | `topics/prose/alt_text_style.py` | Figure alt-text style |
| `index-placement` | `topics/index/forbidden_contexts.py` | Index marker placement |

---

## Self-tests and unit tests

Reproduce a scan with `python3 binder/tools/audit/scan.py --scope vol1 -v`.
The checks are tested through the pytest suite under
[`binder/tests/`](../../tests/README.md).
