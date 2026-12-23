# Shared Quarto Config

Single source of truth for reusable Quarto YAML fragments.

## Scope

This folder is only for Quarto YAML metadata fragments (filters, crossref, format settings).
It is not for CSS/SCSS, TeX templates, or other rendering assets.

## Active config: how `_quarto.yml` is selected

Quarto looks for `_quarto.yml` at the project root (`books/`). That file
is a **generated copy** the `binder` CLI writes every time you build, preview,
or switch volume/format:

    books/_quarto.yml   <-  config/_quarto-{html,pdf,epub}-{vol1,vol2,vol3,vol4}.yml

The first line of the copy names its source. Volume builds also generate
`books/index.qmd` from the entry-point sources below. Both copies are gitignored.

**Do not edit `books/_quarto.yml` directly.** Edit the canonical file
under `config/` instead. The next build overwrites the copy.

The copy is written by [`binder/cli/core/config.py`](../../../binder/cli/core/config.py)
(`ConfigManager.activate_config`). To switch manually, use the `binder` CLI
or copy by hand:

    cd books/
    cp config/_quarto-html-vol2.yml _quarto.yml

### Per-volume landing pages

Every volume keeps its entry-point content inside the volume:

| Format | Source copied to `books/index.qmd` |
|---|---|
| HTML | `books/volN/index.qmd`, the homepage |
| PDF / EPUB, when the config lists `volN/frontmatter/about.qmd` (Volumes I–III) | `books/volN/index.qmd`, which is HTML only and prints nothing |
| PDF / EPUB otherwise (Volume IV) | `books/volN/frontmatter/about.qmd`, the preface |

Either way the preface appears once. Volumes I–III print it after the dedication
or foreword; Volume IV opens with it.

Local Binder and Linux/Windows CI call the same generator,
`binder/cli/core/volume_index.py`. It creates a fresh copy rather than a symlink,
and removes legacy symlinks before copying so a build cannot overwrite their
targets. Root-relative asset paths keep each homepage valid when
rendered through the generated root entry point.

**Never commit or edit `books/index.qmd`** (symlink *or* regular file). The
canonical source is the only editing location; the next build replaces the
ignored root copy. The matching render list includes only the generated
homepage, avoiding a second render of the source to a competing index page.

## Layout

- `base/`: defaults shared by multiple formats.
- `html/`: HTML-only shared metadata.
- `pdf/`: PDF-only shared metadata.
- `epub/`: EPUB-only shared metadata.
- `vol1/`–`vol4/`: minimal volume-specific metadata overlays (filter metadata paths).

## Include Order

In each `_quarto-<format>-<vol>.yml`:

1. `base/*`
2. `<format>/*` (e.g., `html/*`, `pdf/*`, `epub/*`)
3. `vol1/*`–`vol4/*` only for unavoidable per-volume differences (e.g., content paths)

Later files override earlier files.

## Policy

- Prefer zero volume-specific overrides; keep them minimal when required.
- Add volume-specific fragments only when content cannot be shared safely.
- Keep chapter lists, nav/sidebar, bibliography, and book title local to top-level `_quarto-*` configs.

## Future direction: shrinking the 14-config matrix

There are currently **14 top-level book configs** across **4 volumes** (`_quarto-{html,pdf,epub}-vol{1..4}.yml` plus `_quarto-pdf-vol{1,2}-copyedit.yml`). Each one pulls shared fragments from `shared/` (32 YAML fragments total), while keeping per-volume chapter lists, navigation, and metadata explicit at the top level.

A future refactor could compress this further using `metadata-files:` composition along these lines:

```
config/
├── shared/
│   ├── base/                       # truly format-agnostic (already exists)
│   ├── html/                       # HTML-only (already exists)
│   ├── pdf/                        # PDF-only (already exists)
│   ├── epub/                       # EPUB-only (already exists)
│   └── vol1/ … vol4/               # vol-specific overlays (already exists)
└── _quarto-<format>-<vol>[-variant].yml   # metadata-files: + per-volume overrides
```

Effort/risk trade-off: the 14 explicit configs are easy to read and the
duplication is mostly metadata (titles, descriptions, chapter lists, sidebar entries) that
must remain per-volume anyway. Defer this refactor unless structural changes
must repeatedly land across all 14 files or cross-volume drift becomes a recurring bug source.

Until then: when editing one config, grep for the same key in its sibling
configs and confirm whether the change should propagate.

## Current Shared Files (32 fragments)

- `base/citation-style.yml`
- `base/crossref-labels.yml`
- `base/custom-numbered-blocks.yml`
- `base/diagram.yml`
- `base/execute-env.yml`
- `epub/filter-metadata.yml`
- `epub/filters.yml`
- `html/announcement-book.yml`
- `html/announcement-vol1.yml`
- `html/announcement-vol2.yml`
- `html/announcement-vol3.yml`
- `html/announcement-vol4.yml`
- `html/announcement.yml`
- `html/figure-explore.yml`
- `html/filter-metadata.yml`
- `html/filters.yml`
- `html/footer-common.yml`
- `pdf/build-copyedit-common.yml`
- `pdf/build-production-common.yml`
- `pdf/copyedit-watermark.yml`
- `pdf/custom-numbered-blocks-overrides.yml`
- `pdf/draft-watermark.yml`
- `pdf/filter-metadata.yml`
- `pdf/filters.yml`
- `pdf/preview-watermark.yml`
- `pdf/titlepage-pdf-common.yml`
- `pdf/titlepage-pdf-copyedit-common.yml`
- `pdf/titlepage-theme-common.yml`
- `vol1/filter-metadata-paths.yml`
- `vol2/filter-metadata-paths.yml`
- `vol3/filter-metadata-paths.yml`
- `vol4/filter-metadata-paths.yml`
