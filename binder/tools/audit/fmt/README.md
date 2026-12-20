# Fmt / notation audit (`binder/tools/audit/fmt`)

Reusable pipeline for catching **spurious `.0`** in `{python}` narrative numbers
(e.g. `153.0 FLOP/byte`, `739,726.0 USD`) across MLSysBook QMD chapters.

This is separate from the MIT Press editorial audit loop documented in
[`../README.md`](../README.md). It pairs with runtime guards in `mlsysim.fmt` (`fmt()`,
`fmt_int()`).

## Three-layer defense

| Layer | What | Tool / code |
|-------|------|-------------|
| **Source** | Explicit author intent | `fmt(x, precision=N)`, `fmt_int(x)` in QMD cells |
| **Runtime** | Fail on bad precision at exec | `mlsysim/mlsysim/fmt/` (`core.py` precision guards) |
| **Static + preview + HTML** | Catch what still slips through | Scripts in this directory |

## When to use what in QMD

| Situation | Pattern |
|-----------|---------|
| Spec is already a whole number (312 TFLOP/s) | `fmt(x, precision=0)` |
| Meaningful fraction (8.5 µs, 13.1 percent) | `fmt(x, precision=1)` or higher |
| Computed value, display as integer | `fmt_int(x)` or `fmt_int(round(x))` |

## Per-chapter workflow

Run from **repo root**. Set `PYTHONPATH=mlsysim` for any script that execs
chapter cells.

```bash
CH=books/vol1/08_training/08_training.qmd   # example

# 1. Auto-fix fmt() guard failures (traceback line numbers)
PYTHONPATH=mlsysim python3 binder/tools/audit/fmt/fix_precision.py "$CH"

# 2. Fix assignments that still render as *.0 in prose preview
PYTHONPATH=mlsysim python3 binder/tools/audit/fmt/fix_spurious_prose.py "$CH"

# 3. Prose preview (fast; no Quarto build)
PYTHONPATH=mlsysim python3 binder/tools/audit/fmt/audit_prose.py "$CH" --flagged-only

# 4. Static fmt-family checks (suffix discipline, prefer_fmt_int, etc.)
python3 binder/tools/audit/audit_math_canonical.py "$CH"
# or: ./binder/binder check math --scope canonical --path "$CH"

# 5. HTML render + final scan
./binder/binder build html 08_training --vol1 --skip-hygiene --skip-validate
python3 binder/tools/audit/fmt/audit_html.py \
  books/_build/html-vol1/chapters/08_training/vol1/08_training/08_training.html
```

Exit code **0** = clean; **1** = findings (or exec failure for prose preview).

## Batch HTML render + audit

Fast single-chapter builds overwrite `_build/html-vol1/`; the render script
**archives** each chapter HTML before moving to the next:

```bash
./binder/tools/audit/fmt/render_html.sh vol1
./binder/tools/audit/fmt/render_html.sh vol2   # extend chapter list in script
```

Archived output: `books/_build/html-audit/<vol>/<chapter>.html`

The legacy wrapper `binder/tools/audit/render_html_audit.sh` forwards to
this script.

## Tool reference

| Script | Purpose |
|--------|---------|
| `fix_precision.py` | Apply fixes when `fmt()` raises `Formatting Precision Error` |
| `fix_spurious_prose.py` | Rewrite `*_str = fmt(...)` lines whose output ends in `.0` |
| `audit_prose.py` | Exec cells, substitute `{python}` refs, flag spurious `.0` |
| `audit_math_canonical.py` | Thin CLI wrapper → `binder/cli/checks/math_canonical.py` |
| `audit_html.py` | Scan rendered HTML narrative for spurious `.0` |
| `spurious_zero.py` | Shared false-positive filters (prose + HTML) |
| `render_html.sh` | Sequential build, archive, audit all chapters in a volume |

## Shared filters

`spurious_zero.py` centralizes false-positive rules (PCIe 4.0, NVLink 3.0,
LaTeX walkthrough literals, `1.0 KFLOPs`, DOI strings, etc.). Update filters
there when HTML audit and prose preview disagree.

## Dependencies

- **Python:** `mlsysim` on `PYTHONPATH` for cell exec
- **HTML audit:** `beautifulsoup4` (`pip install beautifulsoup4`)
- **Build:** `./binder/binder` from repo root

## Not part of this toolkit

Exploratory one-off scripts under `scripts/` (`debug_precision.py`,
`converge_precision.py`, …) were used during development and should **not** be
committed. Use the tools above for repeatable audits.

## Related

- `mlsysim/mlsysim/fmt/` — `fmt()`, `fmt_int()`, precision guards
- [`binder/docs/LEGO_CELLS.md`](../../../docs/LEGO_CELLS.md) — inline `{python}` cell placement and review contract
- Pre-commit: `book-check-all` (includes `math:canonical` and `code` LEGO scopes; run individually via `./binder/binder check math --scope canonical` or `./binder/binder check code`)

## Backward compatibility

Thin wrappers remain at the old top-level paths (`fix_fmt_precision.py`,
`audit_prose_preview.py`, etc.) and delegate here. Prefer the `fmt/` paths for
new scripts and docs.

## Scope of the numerical checks

`audit_prose.py` and `audit_prose_semantics.py` execute chapter cells and
substitute inline Python in document order, including figure captions, footnotes, tables,
and math. Fenced examples stay literal. JSON and text previews both return a
nonzero exit for unresolved references. The semantic scan also fails when a
requested source cannot be checked.

`audit_lego_html.py` discovers volume pages that contain inline Python,
including numbered chapters and front and back matter. It compares their
computed values with archived HTML, a full-volume build, or Binder's chapter
build. Missing HTML fails the run. The comparison preserves numeric boundaries,
unit case, and explicit divisors. Matching text establishes that the value
appears on the page. Repeated identical values still need a reader to confirm
their placement. Use `audit_lego_rendered_prose.py` to test each display
against the words immediately beside its source reference. The report
distinguishes an absent display, a display in the wrong context, and a
location the source wording cannot identify. Ambiguous passages and
specialized rendered math need inspection. Incomplete coverage exits nonzero.

`binder check code --scope lego-equations` checks direct division statements of
the form `A / B = C` where each operand is a separate inline reference. It
compares the displayed quantities, converts explicit units with MLSysIM, and
allows the existing relative tolerance for rounded displays. A dimensional quotient needs a compatible result unit in its formatter or
immediately after the inline reference. Surrounding verbal claims, compound
expressions, and equations written entirely in LaTeX require separate review.
