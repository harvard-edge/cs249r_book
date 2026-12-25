# Shared Book Material (`books/shared/`)

Material shared across all four volumes (`books/vol1/`–`books/vol4/`). Paths inside `books/config/_quarto-*.yml` reference these files relative to `books/` (for example `shared/filters/dropcap.lua`, `shared/scripts/clean_svgs.py`, `shared/tex/header-includes.tex`). Deleting or renaming entries here breaks volume builds across the series.

## Directory Structure

| Path | Purpose |
| --- | --- |
| `_includes/` | Reusable Quarto markdown includes (`_ai_use_body.qmd`, `_living_textbook.qmd`, shared `tables/`) |
| `assets/` | Shared CSL styles, images, scripts (including SocratiQ bundles), and CSS/SCSS stylesheets |
| `backmatter/` | Shared backmatter templates (`glossary/`) |
| `calc/` | Shared visualization helper (`viz.py`) used by chapter code |
| `filters/` | Shared Quarto Lua filters (`dropcap.lua`, `sidenote.lua`, `inject_concept_maps.lua`, `inject_parts.lua`, `inject_quizzes.lua`, `inject_slides.lua`, `reviewed_figure_assets.lua`, etc.) |
| `frontmatter/` | Shared frontmatter components (`socratiq/`) |
| `media/` | Shared media metadata (`audio-overviews.json`) |
| `publish/` | Post-build EPUB compressor (`compress_epub.py`); PDF compression lives in [`shared/scripts/compress_pdf.py`](../../shared/scripts/compress_pdf.py) |
| [`scripts/`](scripts/README.md) | Quarto pre-render and post-render hooks, book figure/data generators, and MIT Press production helpers (`mit_press/`) |
| `tex/` | Shared LuaLaTeX preambles and hooks (`header-includes.tex`, `after-body-includes.tex`, `unnumbered-chapter-counters.tex`) |
| [`STRUCTURE.md`](STRUCTURE.md) | Generated canonical chapter reading order across Volumes I–IV (regenerate with `python3 binder/tools/scripts/structure/gen_structure.py`) |

## Related

- [`books/config/README.md`](../config/README.md) — per-volume Quarto configs, shared YAML fragments, and book-owned Binder configuration
- [`books/config/binder/README.md`](../config/binder/README.md) — `binder.yaml`, editorial rules, and ratchet baselines
- [`studysheets/README.md`](../../studysheets/README.md) — top-level chapter study sheets (`studysheet.cls`, `build.py`, and `vol1`–`vol4` sources)
- [`docs/REPO_LAYOUT.md`](../../docs/REPO_LAYOUT.md) — full repository map
