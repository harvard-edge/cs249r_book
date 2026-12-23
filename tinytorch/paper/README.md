# TinyTorch Research Paper

Complete LaTeX source for the TinyTorch research paper.

---

## Files

- **[paper.tex](paper.tex)** - Main paper (~26 pages, two-column format)
- **[references.bib](references.bib)** - Bibliography (57 references)
- **[Makefile](Makefile)** - Build rules (requires LaTeX installation)

---

## Quick Start: Get PDF

### Option 1: Overleaf (Recommended)

1. Go to [Overleaf.com](https://www.overleaf.com)
2. Create free account
3. Upload `paper.tex` and `references.bib`
4. Click "Recompile"
5. Download PDF

### Option 2: Local Compilation

```bash
make
```

Requires LaTeX installation (MacTeX or BasicTeX with LuaLaTeX).

---

## Paper Details

- **Format**: Two-column LaTeX (conference-standard)
- **Length**: ~26 pages
- **Sections**: 9 complete sections
- **Tables**: 5 (framework comparison, learning objectives, performance benchmarks, competency matrix, coverage)
- **Code listings**: 7 (syntax-highlighted Python examples)
- **References**: 57 citations

---

## Key Contributions

1. **Progressive disclosure** - Each operation gets its forward half in Module 01 and its backward half in Module 06
2. **Systems-first curriculum design** - Memory/FLOPs from Module 01
3. **Historical milestone validation** - 70 years of ML as learning modules
4. **Constructionist framework building** - Students build complete ML system

Framed as design contribution with empirical validation as future work.

---

## Submission Venues

- **ArXiv** - Immediate (establish priority)
- **SIGCSE 2026** - August deadline (may need 6-page condensed version)
- **ICER 2026** - After classroom data (full empirical study)

---

Ready for submission! Upload to Overleaf to get your PDF.
