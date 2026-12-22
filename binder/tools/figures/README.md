# Figure Tools

Production figure import shim for MLSysBook chapter cells.

## Modules

- `style.py`: pure re-export shim of `mlsysim.viz.style`
  (`mlsysim/mlsysim/viz/style.py`), preserved so book chapter cells and tooling
  that import `binder.tools.figures.style` resolve to the single canonical
  matplotlib style (`COLORS`, `set_book_style()`, `setup_plot()`,
  `bar_compare()`, `BODY_FIGSIZE`, `MIN_FONT_PT`, etc.).

Define nothing style-related in `binder/`; edit `mlsysim/mlsysim/viz/style.py`
instead (see [`binder/tools/README.md`](../README.md#figure-tool-ownership)).
Verify rendered matplotlib body figures against the style limits with
`./binder/binder check figures --scope print-scale --volN`.

Script entrypoints that generate, compile, or QA figures live under
[`binder/tools/scripts/`](../scripts/README.md).
