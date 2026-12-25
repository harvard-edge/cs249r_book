# Shared Assets & Tooling (`shared/`)

Cross-site styles, configurations, release snippets, scripts, and images shared by multiple sites in the repository (`books/`, `site/`, `tinytorch/`, `mlsysim/`, `labs/`, `kits/`, `slides/`, `instructors/`, `staffml/`, and `studysheets/`). Anything used by only one project belongs in that project's folder instead.

## Quick Start & Common Commands

| Task | Command | Notes |
|---|---|---|
| Sync mirrored assets | `bash shared/scripts/sync-mirrors.sh` | Copies canonical files (`subscribe-modal.js`, `logo-seas-shield.png`, `_brand.scss`, `_theme-*.scss`) into consumer subsites |
| Verify mirror parity | `bash shared/scripts/sync-mirrors.sh --check` | Exits non-zero if any subsite copy has drifted (also enforced by pre-commit) |
| Check internal links | `python3 shared/scripts/check-internal-links.py` | Offline Tier 1 Markdown/Quarto link and anchor check; supports `--staged` and file arguments |
| Check stray files | `python3 shared/scripts/check-stray-files.py <file>...` | Blocks OS junk (`._*`), misplaced root scripts, and machine-local paths |
| Find unintended duplicates | `python3 shared/scripts/find-duplicates.py` | Surfaces near-duplicate files across subsites outside the explicit mirror map |
| Compress a PDF | `python3 shared/scripts/compress_pdf.py --input <in.pdf> --output <out.pdf> --quality lossless` | Lossless stream optimization or Ghostscript presets |

## Directory Map

| Path | Contents |
|---|---|
| [`styles/`](styles/README.md) | Brand tokens (`_brand.scss`), shared SCSS partials (`partials/`), and per-project accent themes (`themes/`); see [`styles/BRAND.md`](styles/BRAND.md) |
| `config/` | Common navbar (`navbar-common.yml`), footers (`footer-common.yml`, `footer-site.yml`), `<head>` includes (`site-head.html`), ecosystem cards (`_ecosystem-cards.qmd`), canonical Vol I–IV palette registry (`config/volume-themes.yml`), redirect maps (`redirect-map.json`, `cloudflare-redirects.json`), and Lychee ignore lists (`.lycheeignore`, `.lycheeignore-nightly`) |
| [`release/`](release/README.md) | Shared release pill (`release-pill.html`) and release card (`release-card.html`) snippets |
| `scripts/` | Cross-site build and QA helpers: `sync-mirrors.sh`, `check-internal-links.py`, `check-stray-files.py`, `build-redirects.py`, `build-sitemap.py`, `compress_pdf.py`, `inject_stats.py`, `inject-build-stamp.sh`, `modify_dev_announcement.py`, `resolve-draft-links.py`, `find-duplicates.py`, `site-audit.mjs`, `subscribe-modal.js`, and `theme-persist.js` |
| `assets/` | Images shared across multiple sites (`img/logo-seas-shield.png`) |

Some shared files are mirrored as real copies into individual projects because Quarto's resource-copy step preserves symlinks rather than dereferencing them. After editing any mirrored source, run `bash shared/scripts/sync-mirrors.sh` before committing.
