# Math-rendering audit tools

Two scripts for catching LaTeX leakage in rendered HTML and PDF output across
all four volumes (`vol1`–`vol4`). Built during the April 2026 math-rendering
audit (see the project prose style guide for the underlying conventions these
tools enforce).

All scripts are designed to run from the **repo root**.

## What each script does

| Script | Purpose |
| --- | --- |
| `audit_math_rendering.py` | Builds the HTML of all four volumes, or only the chapters named, and scans the text readers see for raw LaTeX. Algorithms are typeset in the browser, so their source is hidden from the scan. |
| `audit_math_pdf.py` | Builds per-chapter PDFs across `vol1`–`vol4`, extracts text via `pdftotext`, renders pages to PNG via `pdftoppm` for visual spot-checking, and applies the same leak detector to the extracted text. |

## Quick start

```bash
# HTML audit across the whole book (builds all four volumes, about 9 minutes each)
./binder/binder check math --scope render-audit

# Targeted script-level audit across any volume (vol1–vol4)
python3 binder/tools/audit/math_render/audit_math_rendering.py vol1/01_introduction vol2/10_inference

# Just re-scan an existing build without rebuilding
python3 binder/tools/audit/math_render/audit_math_rendering.py --skip-build

# PDF audit (slower; needs LaTeX toolchain + poppler-utils)
python3 binder/tools/audit/math_render/audit_math_pdf.py vol1/01_introduction
python3 binder/tools/audit/math_render/audit_math_pdf.py --all     # every chapter across vol1–vol4
```

## Outputs

Both audits write reports to the **repo root** by default:

- `audit-math-report.json` / `audit-math-report.md` — HTML audit results
- `audit-pdf-report.json` / `audit-pdf-report.md` — PDF audit results
- `audit-pdf-output/<vol>/<chap>/{chap.pdf,pages/page-NNN.png}` — saved PDFs and page images

These paths are **gitignored** (see top-level `.gitignore`); they are local
artifacts intended for inspection, not commits.

## Concurrency warning

Do **not** run multiple `binder build` invocations in parallel. They all
mutate the shared `books/_quarto.yml` and will corrupt each other's
state. The HTML and PDF auditors are both serial internally; just don't run
them in two terminals at once.

## Dependencies

- Standard `binder` build dependencies (Quarto + project venv)
- `pdftotext` and `pdftoppm` from `poppler-utils` (PDF audit only)

## Known false-positive: code blocks in PDFs

`pdftotext` extracts code blocks verbatim, so any chapter that contains
LaTeX-style pseudocode in a `code` block will produce "leaks" in the PDF
text scan that are not actual rendering bugs. Treat the PDF text scan as a
soft signal; the rendered PNGs are the source of truth for PDF output.
