# =============================================================================
# slides/Makefile — Build ML Systems lecture slides
# =============================================================================
# Usage:
#   make ch01              Build Chapter 1 PDF
#   make v3-05_kv_cache    Build a Volume III or IV deck by directory name
#   make all               Build all chapters (PDF)
#   make pptx              Build all PPTX from PDFs
#   make pptx-vol1         Build Vol1 PPTX only
#   make pptx-ch01         Build Chapter 1 PPTX only
#   make svgs              Convert all SVGs to PDFs
#   make clean             Remove build artifacts from source dirs
#
# Build outputs go to _build/vol{1,2,3,4}/ (source dirs stay clean).
# PPTX outputs go to _build/vol{1,2,3,4}/ alongside PDFs.
# SVG→PDF conversion happens automatically before LaTeX compilation.
# =============================================================================

SHELL := /bin/bash

# Directories
BUILD_DIR := _build
VOL1_SRC  := vol1
VOL1_OUT  := $(BUILD_DIR)/vol1
VOL2_SRC  := vol2
VOL2_OUT  := $(BUILD_DIR)/vol2
VOL3_SRC  := vol3
VOL3_OUT  := $(BUILD_DIR)/vol3
VOL4_SRC  := vol4
VOL4_OUT  := $(BUILD_DIR)/vol4
SCRIPTS   := scripts

# All chapter directories (auto-detected)
VOL1_CHAPTERS := $(sort $(notdir $(wildcard $(VOL1_SRC)/*_*)))
VOL2_CHAPTERS := $(sort $(notdir $(wildcard $(VOL2_SRC)/*_*)))
VOL3_CHAPTERS := $(sort $(notdir $(wildcard $(VOL3_SRC)/*_*)))
VOL4_CHAPTERS := $(sort $(notdir $(wildcard $(VOL4_SRC)/*_*)))

# LaTeX engine
# pdflatex with helvet (Helvetica) + courier — same engine + font choice
# as mlsysim/paper, which has shipped without font issues for months.
# Was xelatex+fontspec+texgyreheros, which silently fell back to
# Liberation Sans on Ubuntu CI and produced blank-text PDFs (2026-05-12).
LATEX := pdflatex
LATEX_FLAGS := -interaction=nonstopmode -halt-on-error

# SVG converter
SVG2PDF := inkscape --export-type=pdf

# PPTX converter
PDF2PPTX := python3 $(SCRIPTS)/pdf2pptx.py
PPTX_DPI := 300

# =============================================================================
# TARGETS
# =============================================================================

.PHONY: all clean svgs help pptx vol1 vol2 vol3 vol4 pptx-vol1 pptx-vol2 pptx-vol3 pptx-vol4

help:
	@echo "Usage:"
	@echo "  make ch01        Build Vol1 Chapter 1 (PDF)"
	@echo "  make v2ch01      Build Vol2 Chapter 1 (PDF)"
	@echo "  make v3-05_kv_cache  Build one Vol3 deck (PDF)"
	@echo "  make v4-02_body      Build one Vol4 deck (PDF)"
	@echo "  make vol1        Build all Vol1 chapters (PDF)"
	@echo "  make vol2        Build all Vol2 chapters (PDF)"
	@echo "  make vol3        Build all Vol3 chapters (PDF)"
	@echo "  make vol4        Build all Vol4 chapters (PDF)"
	@echo "  make all         Build all chapters (PDF, Volumes I-IV)"
	@echo "  make pptx        Build all PPTX from PDFs (Volumes I-IV)"
	@echo "  make pptx-vol1   Build Vol1 PPTX only"
	@echo "  make pptx-vol2   Build Vol2 PPTX only"
	@echo "  make pptx-vol3   Build Vol3 PPTX only"
	@echo "  make pptx-vol4   Build Vol4 PPTX only"
	@echo "  make pptx-ch01   Build Chapter 1 PPTX only"
	@echo "  make check       Build all + fail if overflows > 10pt"
	@echo "  make svgs        Convert all SVGs to PDFs"
	@echo "  make clean       Remove build artifacts from source dirs"
	@echo ""
	@echo "Volume I chapters:"
	@for ch in $(VOL1_CHAPTERS); do echo "  $$ch"; done
	@echo ""
	@echo "Volume II chapters:"
	@for ch in $(VOL2_CHAPTERS); do echo "  $$ch"; done
	@echo ""
	@echo "Volume III chapters:"
	@for ch in $(VOL3_CHAPTERS); do echo "  $$ch"; done
	@echo ""
	@echo "Volume IV chapters:"
	@for ch in $(VOL4_CHAPTERS); do echo "  $$ch"; done

vol1: svgs $(addprefix v1-,$(VOL1_CHAPTERS))
vol2: svgs $(addprefix v2-,$(VOL2_CHAPTERS))
vol3: svgs $(addprefix v3-,$(VOL3_CHAPTERS))
vol4: svgs $(addprefix v4-,$(VOL4_CHAPTERS))
all: vol1 vol2 vol3 vol4

# =============================================================================
# SVG → PDF conversion (run before any LaTeX build)
# =============================================================================

svgs:
	@echo "Converting SVGs to PDFs..."
	@find assets/kit $(VOL1_SRC) $(VOL2_SRC) $(VOL3_SRC) $(VOL4_SRC) -name "*.svg" 2>/dev/null | while read svg; do \
		pdf="$${svg%.svg}.pdf"; \
		if [ ! -f "$$pdf" ] || [ "$$svg" -nt "$$pdf" ]; then \
			$(SVG2PDF) --export-filename="$$pdf" "$$svg" 2>/dev/null && echo "  ✓ $$pdf" || echo "  ✗ $$svg"; \
		fi; \
	done
	@echo "Done."

# =============================================================================
# Per-chapter build rules (unified across Volumes I–IV)
# =============================================================================

# Helper function for building any deck from any volume source dir
# Usage: $(call build-chapter-impl,SOURCE_DIR,OUTPUT_DIR,CHAPTER_DIR)
define build-chapter-impl
	@mkdir -p $(2)
	@ch_dir="$(1)/$(3)"; \
	tex_file="$$ch_dir/$(3).tex"; \
	if [ ! -f "$$tex_file" ]; then \
		tex_file=$$(ls $$ch_dir/*.tex 2>/dev/null | grep -v -- '-student-src\.tex$$' | head -1); \
	fi; \
	if [ -z "$$tex_file" ] || [ ! -f "$$tex_file" ]; then \
		echo "No .tex file found in $$ch_dir"; exit 1; \
	fi; \
	tex_name=$$(basename $$tex_file .tex); \
	echo "Building $$tex_name..."; \
	cd $$ch_dir && \
	$(LATEX) $(LATEX_FLAGS) $$tex_name.tex > /dev/null 2>&1 && \
	$(LATEX) $(LATEX_FLAGS) $$tex_name.tex > /dev/null 2>&1 && \
	echo "  ✓ $$tex_name.pdf (pass 2)" || \
	{ echo "  ✗ Build failed. Check $$ch_dir/$$tex_name.log"; exit 1; }; \
	cd - > /dev/null; \
	cp $$ch_dir/$$tex_name.pdf $(2)/$$tex_name.pdf; \
	echo "  → $(2)/$$tex_name.pdf"; \
	echo ""; \
	overfull=$$(grep -c "Overfull" $$ch_dir/$$tex_name.log 2>/dev/null || true); \
	underfull=$$(grep -c "Underfull" $$ch_dir/$$tex_name.log 2>/dev/null || true); \
	if [ "$$overfull" -gt 0 ]; then \
		echo "  ⚠ $$overfull overfull boxes:"; \
		grep "Overfull" $$ch_dir/$$tex_name.log | sed 's/^/    /' | head -10; \
		echo ""; \
	fi; \
	if [ "$$overfull" -eq 0 ] && [ "$$underfull" -eq 0 ]; then \
		echo "  ✓ No overflow warnings"; \
	fi; \
	cd $$ch_dir && rm -f *.aux *.nav *.out *.snm *.toc *.vrb *.fls *.fdb_latexmk *.synctex.gz $$tex_name.pdf && cd - > /dev/null; \
	if [ "$$overfull" -gt 5 ]; then \
		echo "  ⛔ Too many overflows ($$overfull) — review slide content"; \
	fi
endef

# Decks by directory name: make v1-01_introduction, make v2-00_course_overview, make v3-05_kv_cache, make v4-01_boundary
v1-%: svgs ; $(call build-chapter-impl,$(VOL1_SRC),$(VOL1_OUT),$*)
v2-%: svgs ; $(call build-chapter-impl,$(VOL2_SRC),$(VOL2_OUT),$*)
v3-%: svgs ; $(call build-chapter-impl,$(VOL3_SRC),$(VOL3_OUT),$*)
v4-%: svgs ; $(call build-chapter-impl,$(VOL4_SRC),$(VOL4_OUT),$*)
# Backward-compatible alias for Volume I
build-%: v1-% ; @:

# Auto-generated convenience aliases across all decks (ch00..ch16, ch04b..ch15b, v2ch00..v2ch17, v3ch00..v3ch20, v4ch00..v4ch18)
define make-vol1-alias
.PHONY: ch$(firstword $(subst _, ,$(1))) pptx-ch$(firstword $(subst _, ,$(1)))
ch$(firstword $(subst _, ,$(1))): v1-$(1)
pptx-ch$(firstword $(subst _, ,$(1))): ch$(firstword $(subst _, ,$(1))) ; @$$(PDF2PPTX) $$(VOL1_OUT)/$(1).pdf --output-dir $$(VOL1_OUT) --dpi $$(PPTX_DPI)
endef
$(foreach d,$(VOL1_CHAPTERS),$(eval $(call make-vol1-alias,$(d))))

define make-volN-alias
.PHONY: v$(1)ch$(firstword $(subst _, ,$(2))) pptx-v$(1)ch$(firstword $(subst _, ,$(2)))
v$(1)ch$(firstword $(subst _, ,$(2))): v$(1)-$(2)
pptx-v$(1)ch$(firstword $(subst _, ,$(2))): v$(1)ch$(firstword $(subst _, ,$(2))) ; @$$(PDF2PPTX) $$(VOL$(1)_OUT)/$(2).pdf --output-dir $$(VOL$(1)_OUT) --dpi $$(PPTX_DPI)
endef
$(foreach d,$(VOL2_CHAPTERS),$(eval $(call make-volN-alias,2,$(d))))
$(foreach d,$(VOL3_CHAPTERS),$(eval $(call make-volN-alias,3,$(d))))
$(foreach d,$(VOL4_CHAPTERS),$(eval $(call make-volN-alias,4,$(d))))

# =============================================================================
# PPTX conversion (PDF → PowerPoint, image-based)
# =============================================================================

pptx: pptx-vol1 pptx-vol2 pptx-vol3 pptx-vol4

pptx-vol1: vol1
	@echo "Converting Vol1 PDFs to PPTX..."
	@$(PDF2PPTX) $(VOL1_OUT)/*.pdf --output-dir $(VOL1_OUT) --dpi $(PPTX_DPI)

pptx-vol2: vol2
	@echo "Converting Vol2 PDFs to PPTX..."
	@$(PDF2PPTX) $(VOL2_OUT)/*.pdf --output-dir $(VOL2_OUT) --dpi $(PPTX_DPI)

pptx-vol3: vol3
	@echo "Converting Vol3 PDFs to PPTX..."
	@$(PDF2PPTX) $(VOL3_OUT)/*.pdf --output-dir $(VOL3_OUT) --dpi $(PPTX_DPI)

pptx-vol4: vol4
	@echo "Converting Vol4 PDFs to PPTX..."
	@$(PDF2PPTX) $(VOL4_OUT)/*.pdf --output-dir $(VOL4_OUT) --dpi $(PPTX_DPI)

# =============================================================================
# Clean build artifacts from source directories (keep them pristine)
# =============================================================================

clean:
	@echo "Cleaning build artifacts from source directories..."
	@find $(VOL1_SRC) $(VOL2_SRC) $(VOL3_SRC) $(VOL4_SRC) -type f \( \
		-name "*.aux" -o -name "*.log" -o -name "*.nav" -o \
		-name "*.out" -o -name "*.snm" -o -name "*.toc" -o \
		-name "*.vrb" -o -name "*.fls" -o -name "*.fdb_latexmk" -o \
		-name "*.synctex.gz" -o -name "*.bbl" -o -name "*.blg" \
	\) -delete 2>/dev/null
	@find $(VOL1_SRC) $(VOL2_SRC) $(VOL3_SRC) $(VOL4_SRC) -name "*.pdf" ! -path "*/images/*" -delete 2>/dev/null
	@rm -rf $(BUILD_DIR) assets/release.tex
	@echo "Done. Source directories and build output are clean."

# =============================================================================
# Quality check: build + fail on significant overflows (> 10pt)
# =============================================================================

MAX_OVERFLOW := 10

check: svgs
	@echo "Building with overflow check (max $(MAX_OVERFLOW)pt)..."
	@fail=0; \
	for ch_dir in $(VOL1_SRC)/*_*/ $(VOL2_SRC)/*_*/ $(VOL3_SRC)/*_*/ $(VOL4_SRC)/*_*/; do \
		[ -d "$$ch_dir" ] || continue; \
		ch_base=$$(basename "$$ch_dir"); \
		tex_file="$${ch_dir}$${ch_base}.tex"; \
		[ -f "$$tex_file" ] || tex_file=$$(ls $$ch_dir/*.tex 2>/dev/null | grep -v -- '-student-src\.tex$$' | head -1); \
		[ -z "$$tex_file" ] || [ ! -f "$$tex_file" ] && continue; \
		tex_name=$$(basename $$tex_file .tex); \
		cd $$ch_dir && \
		$(LATEX) $(LATEX_FLAGS) $$tex_name.tex > /dev/null 2>&1 && \
		$(LATEX) $(LATEX_FLAGS) $$tex_name.tex > /dev/null 2>&1; \
		bad=$$(grep "Overfull" $$tex_name.log 2>/dev/null | \
			sed 's/.*(\([0-9]*\)\..*/\1/' | \
			awk '{ if ($$1 > $(MAX_OVERFLOW)) print }' | wc -l | tr -d ' '); \
		if [ "$$bad" -gt 0 ]; then \
			echo "  ✗ $$tex_name: $$bad overflows > $(MAX_OVERFLOW)pt"; \
			grep "Overfull" $$tex_name.log | sed 's/^/    /'; \
			fail=1; \
		else \
			echo "  ✓ $$tex_name"; \
		fi; \
		rm -f *.aux *.log *.nav *.out *.snm *.toc *.vrb *.fls *.fdb_latexmk *.synctex.gz $$tex_name.pdf; \
		cd - > /dev/null; \
	done; \
	if [ "$$fail" -eq 1 ]; then \
		echo ""; echo "⛔ FAILED: Some slides have overflows > $(MAX_OVERFLOW)pt"; exit 1; \
	else \
		echo ""; echo "✓ All slides pass overflow check"; \
	fi

# =============================================================================
# Kit, fit check, handout, notes (any volume): make <target> V=1 D=00_course_overview
# =============================================================================
PY ?= python3

kit:
	@$(PY) assets/kit/make_kit.py --volume $(or $(V),1)

# One deck in any volume, safe to run for many decks at once: converts only
# this deck's SVGs (and its volume's kit), then builds the presenting PDF.
#   make deck V=2 D=06_distributed_training
# Record the release version that every deck stores in its file properties: make stamp VERSION=0.2.0. The publish workflow runs this; `make
# clean` removes the stamp, which goes back to development copies.
.PHONY: stamp
stamp:
	@echo "$(VERSION)" | grep -Eq '^[0-9]+\.[0-9]+\.[0-9]+(-[0-9A-Za-z.-]+)?$$' || { echo "Usage: make stamp VERSION=X.Y.Z"; exit 1; }
	@printf '\\def\\mlsysrelease{%s}\n\\def\\mlsysreleasedate{%s}\n' "$(VERSION)" "$$(LC_ALL=C date -u '+%B %Y')" > assets/release.tex
	@echo "  ✓ assets/release.tex: v$(VERSION)"

deck-svgs:
	@find vol$(V)/$(D) assets/kit/vol$(V) -name "*.svg" 2>/dev/null | while read svg; do \
		pdf="$${svg%.svg}.pdf"; \
		if [ ! -f "$$pdf" ] || [ "$$svg" -nt "$$pdf" ]; then \
			$(SVG2PDF) --export-filename="$$pdf" "$$svg" 2>/dev/null && echo "  ✓ $$pdf" || echo "  ✗ $$svg"; \
		fi; \
	done

deck: deck-svgs
	$(call build-chapter-impl,vol$(V),$(BUILD_DIR)/vol$(V),$(D))

# Fit check: LaTeX overflow mapped to frames, plus rendered bleed per page.
fit:
	@$(PY) tools/fitcheck.py vol$(V)/$(D)/$(D).tex --pdf $(BUILD_DIR)/vol$(V)/$(D).pdf --log vol$(V)/$(D)/$(D).log

# Student handout: the final state of every frame, no builds.
handout:
	@mkdir -p $(BUILD_DIR)/vol$(V)
	@cd vol$(V)/$(D) && \
	$(LATEX) $(LATEX_FLAGS) -jobname=$(D)-handout "\PassOptionsToClass{handout}{beamer}\input{$(D).tex}" > /dev/null 2>&1 && \
	$(LATEX) $(LATEX_FLAGS) -jobname=$(D)-handout "\PassOptionsToClass{handout}{beamer}\input{$(D).tex}" > /dev/null 2>&1 && \
	mv $(D)-handout.pdf ../../$(BUILD_DIR)/vol$(V)/ && echo "  ✓ $(BUILD_DIR)/vol$(V)/$(D)-handout.pdf" || \
	{ echo "  ✗ handout build failed"; exit 1; }
	@cd vol$(V)/$(D) && rm -f $(D)-handout.{aux,log,nav,out,snm,toc,vrb}

# Student notes: the same notes and layout, except that activity frames
# print their first step (before the answer): tools/student_source.py.
student-notes:
	@mkdir -p $(BUILD_DIR)/vol$(V)
	@$(PY) tools/student_source.py vol$(V)/$(D)/$(D).tex vol$(V)/$(D)/$(D)-student-src.tex > /dev/null
	@cd vol$(V)/$(D) && \
	$(LATEX) $(LATEX_FLAGS) -jobname=$(D)-student-notes "\PassOptionsToClass{handout}{beamer}\def\mlsysshownotes{}\def\mlsysstudentnotes{}\input{$(D)-student-src.tex}" > /dev/null 2>&1 && \
	$(LATEX) $(LATEX_FLAGS) -jobname=$(D)-student-notes "\PassOptionsToClass{handout}{beamer}\def\mlsysshownotes{}\def\mlsysstudentnotes{}\input{$(D)-student-src.tex}" > /dev/null 2>&1 && \
	mv $(D)-student-notes.pdf ../../$(BUILD_DIR)/vol$(V)/ && echo "  ✓ $(BUILD_DIR)/vol$(V)/$(D)-student-notes.pdf" || \
	{ echo "  ✗ student notes build failed"; rm -f vol$(V)/$(D)/$(D)-student-src.tex; exit 1; }
	@cd vol$(V)/$(D) && rm -f $(D)-student-notes.{aux,log,nav,out,snm,toc,vrb} $(D)-student-src.tex

# Study & presenter notes: Portrait US Letter (handout slide on top, notes below).
notes:
	@mkdir -p $(BUILD_DIR)/vol$(V)
	@cd vol$(V)/$(D) && \
	$(LATEX) $(LATEX_FLAGS) -jobname=$(D)-notes "\PassOptionsToClass{handout}{beamer}\def\mlsysshownotes{}\input{$(D).tex}" > /dev/null 2>&1 && \
	$(LATEX) $(LATEX_FLAGS) -jobname=$(D)-notes "\PassOptionsToClass{handout}{beamer}\def\mlsysshownotes{}\input{$(D).tex}" > /dev/null 2>&1 && \
	mv $(D)-notes.pdf ../../$(BUILD_DIR)/vol$(V)/ && echo "  ✓ $(BUILD_DIR)/vol$(V)/$(D)-notes.pdf" || \
	{ echo "  ✗ notes build failed"; exit 1; }
	@cd vol$(V)/$(D) && rm -f $(D)-notes.{aux,log,nav,out,snm,toc,vrb}
