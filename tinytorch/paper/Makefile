# Makefile for TinyTorch LaTeX paper
# Builds the full paper in arxiv/ with pdfLaTeX, as arXiv does

# Folder and main document name (without extension)
SRC = arxiv
DOC = paper

# LaTeX compiler
LATEX = pdflatex
LATEXFLAGS = -interaction=nonstopmode

# BibTeX compiler (for natbib)
BIBTEX = bibtex

# Output files
PDF = $(SRC)/$(DOC).pdf
AUX = $(SRC)/$(DOC).aux
BBL = $(SRC)/$(DOC).bbl
BLG = $(SRC)/$(DOC).blg
LOG = $(SRC)/$(DOC).log
OUT = $(SRC)/$(DOC).out

# Source files
TEX = $(wildcard $(SRC)/*.tex)
BIB = $(SRC)/references.bib

# Default target
all: $(PDF)

# Build PDF with full compilation cycle (3 passes for references)
$(PDF): $(TEX) $(BIB)
	@echo "Compiling $(SRC)/$(DOC).tex with pdfLaTeX..."
	cd $(SRC) && $(LATEX) $(LATEXFLAGS) $(DOC)
	cd $(SRC) && $(BIBTEX) $(DOC)
	cd $(SRC) && $(LATEX) $(LATEXFLAGS) $(DOC)
	cd $(SRC) && $(LATEX) $(LATEXFLAGS) $(DOC)
	@if [ -f $(PDF) ]; then \
		echo "✓ PDF created successfully: $(PDF)"; \
	else \
		echo "✗ PDF compilation failed"; \
		echo "Check $(LOG) for errors"; \
		exit 1; \
	fi

# Quick compile (single pass, no bibtex)
quick:
	@echo "Quick compile (single pass)..."
	cd $(SRC) && $(LATEX) $(LATEXFLAGS) $(DOC)

# Open the PDF
view: $(PDF)
	@echo "Opening $(PDF)..."
	open $(PDF)

# Build and view
paper: $(PDF) view

# Clean auxiliary files
clean:
	@echo "Cleaning auxiliary files..."
	rm -f $(AUX) $(LOG) $(BBL) $(BLG) $(OUT)
	rm -f $(SRC)/$(DOC).fls $(SRC)/$(DOC).fdb_latexmk $(SRC)/$(DOC).synctex.gz
	rm -f $(SRC)/$(DOC).bcf $(SRC)/$(DOC).run.xml
	@echo "✓ Auxiliary files cleaned"

# Clean everything including PDF
distclean: clean
	@echo "Removing PDF..."
	rm -f $(PDF)
	@echo "✓ All generated files removed"

# Check for required tools
check:
	@echo "Checking for required tools..."
	@command -v $(LATEX) >/dev/null 2>&1 || { \
		echo "Error: $(LATEX) not found"; \
		echo "Please install MacTeX: brew install --cask mactex"; \
		echo "Or install BasicTeX: brew install --cask basictex"; \
		exit 1; \
	}
	@command -v $(BIBTEX) >/dev/null 2>&1 || { \
		echo "Warning: $(BIBTEX) not found - bibliography may not compile"; \
	}
	@echo "✓ All required tools found"

# Help target
help:
	@echo "TinyTorch Paper Makefile"
	@echo ""
	@echo "Usage: make [target]"
	@echo ""
	@echo "Targets:"
	@echo "  all        Build the PDF (default)"
	@echo "  quick      Single-pass compile (fast, may have missing refs)"
	@echo "  view       Open the PDF"
	@echo "  paper      Build and view the PDF"
	@echo "  clean      Remove auxiliary files"
	@echo "  distclean  Remove all generated files including PDF"
	@echo "  check      Verify required tools are installed"
	@echo "  help       Show this help message"

.PHONY: all quick view paper clean distclean check help
