# PDF

These checks read the PDF of a volume after `./binder/binder build pdf --vol1`. Quarto and
LaTeX can finish without an error and still leave `Figure ??` on a page.

| Run with | File | Rule |
|---|---|---|
| `check pdf --scope verify` | `verify.py` | A volume has no fault that a reader would notice (the four files below) |
| `check pdf --scope numbering` | `numbering.py` | Tables, figures, and boxes are numbered by chapter, without duplicates |
| `check pdf --scope table-spacing` | `table_spacing.py` | Text after a table does not touch its bottom line |
| `check pdf --scope purpose-overflow` | `purpose_overflow.py` | A chapter's Purpose fits on its first page (runs only on request) |
| `check pdf --scope pdf-warnings` | `warnings.py` | No Python warnings are printed (runs only on request) |
| `check pdf --scope figure-font-floor` | `figure_font_floor.py` | Text in a figure prints at 6 points or more (runs only on request) |
| `check pdf --scope compression-contract` | `compression.py` | Compressing a PDF changes neither its pages nor its links (runs only on request) |

`verify` puts together four parts and adds a fifth, that nothing crosses the trim edge:

| File | Part |
|---|---|
| `references.py` | Every reference prints as a number |
| `numbering.py` | Also a check of its own, for the PDF of a single chapter |
| `leaks.py` | No Python errors or layout instructions are printed |
| `build_log.py` | The build log has no warnings about lost or misplaced text |

`built.py` reads the text of a PDF. The geometry of margins is in
`binder/cli/core/margin_geometry.py`, which `binder layout overlaps` also uses.

Choose volumes with `--vol1` to `--vol4`. Without one, the checks read Volumes I and II.
A missing PDF is reported, not skipped.
