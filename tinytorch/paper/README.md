# TinyTorch Research Paper

LaTeX source for *TinyTorch: Building Machine Learning Systems from First Principles* ([arXiv:2601.19107](https://arxiv.org/abs/2601.19107)).

## Files

- **[arxiv/paper.tex](arxiv/paper.tex)**: the paper. The website and arXiv both use this version.
- **[arxiv/references.bib](arxiv/references.bib)**: its bibliography.
- **[arxiv/measurements/](arxiv/measurements/)**: the scripts and raw results behind the measured numbers.
- **[Makefile](Makefile)**: build rules.
- **[paper.tex](paper.tex)**: an earlier 13-page version, kept for reference. It is no longer built and has not been updated.

## Build

```bash
make
```

This writes `arxiv/paper.pdf`. It needs a LaTeX installation, such as MacTeX or TeX Live, and uses pdfLaTeX and BibTeX.

On Overleaf, upload the contents of `arxiv/`, set `paper.tex` as the main document, and choose pdfLaTeX as the compiler.
