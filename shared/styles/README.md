# Shared SCSS architecture

This directory holds the cross-site SCSS layer for the MLSysBook ecosystem.
Subsites import from here so the look & feel stays coherent across the
landing page, the textbook, labs, kits, slides, instructors, MLSys·im, and
TinyTorch.

## File map

```
shared/styles/
├── _brand.scss               # raw brand colors (single source of truth)
├── _ecosystem-base.scss      # light-mode ecosystem defaults
├── _ecosystem-base-dark.scss # dark-mode ecosystem defaults (MLSys·im docs)
├── _site-dark.scss           # dark-mode rules used by the site (landing/about/etc.)
├── _dark-code.scss           # dark inline code, code blocks, syntax tokens (all sites)
├── _dark-captions.scss       # dark figure/table captions (all sites)
├── _book-only.scss           # textbook-only rules
├── style-site.scss           # entrypoint for site pages (landing/about/community/newsletter)
├── dark-mode-site.scss       # dark-mode entrypoint for site pages
├── BRAND.md                  # palette + non-SCSS hardcoded reference list
├── partials/
│   ├── _tokens.scss          # typography + callout palette (depends on theme $accent)
│   ├── _navbar.scss
│   ├── _sidebar.scss
│   ├── _buttons.scss
│   ├── _links.scss
│   ├── _headers.scss
│   ├── _toc.scss
│   ├── _tables.scss
│   ├── _blockquotes.scss
│   ├── _figures.scss
│   ├── _callouts.scss
│   └── _mobile.scss
└── themes/
    ├── _theme-harvard.scss   # Vol I + site (Harvard Crimson)
    ├── _theme-eth.scss       # Vol II (ETH Blue)
    ├── _theme-amethyst.scss  # Vol III (Royal Amethyst)
    ├── _theme-malachite.scss # Vol IV web/EPUB (Deep Malachite)
    ├── _theme-labs.scss
    ├── _theme-kits.scss
    ├── _theme-instructors.scss
    ├── _theme-mlsysim.scss   # MLSys·im (cyan)
    └── _theme-tinytorch.scss
```

## Layering contract

```mermaid
flowchart TD
    Brand[_brand.scss<br/>raw colors]
    Theme[themes/_theme-*.scss<br/>$accent, $accent-dark, $callout-*]
    Tokens[partials/_tokens.scss<br/>typography + derived callouts]
    Partials[partials/_navbar, _links, _buttons, ...]
    Entry[style-site.scss<br/>or per-subsite entrypoint]
    Dark[dark-mode-*.scss]

    Brand --> Theme
    Theme --> Tokens
    Tokens --> Entry
    Theme --> Entry
    Partials --> Entry
    Entry --> Output[compiled CSS]
    Theme --> Dark
    Dark --> Output
```

Concretely:

1. `_brand.scss` defines raw hex values once.
2. A theme file (`_theme-harvard.scss`, `_theme-eth.scss`, ...) imports
   `_brand.scss` and exposes semantic variables `$accent`, `$accent-dark`,
   `$callout-info`, `$callout-success`, `$callout-caution`, `$callout-secondary`.
3. `partials/_tokens.scss` and the rest of the partials assume those
   semantic variables already exist.
4. A site entrypoint (e.g. `style-site.scss` or
   [`books/vol1/styles/style.scss`](../../books/vol1/styles/style.scss))
   imports the theme first, then `_tokens`, then any partials it needs.
5. Dark-mode entrypoints (`dark-mode-*.scss`) re-import the theme so
   `$accent-dark` is in scope, then layer dark-only rules.

The `/*-- scss:defaults --*/` and `/*-- scss:rules --*/` markers are Quarto's
way of separating Sass variable defaults from CSS rules; keep them aligned
with this layering.

## Per-subsite entrypoints

| Subsite          | Light entry | Dark entry |
|------------------|-------------|------------|
| Site (landing/about/community/newsletter) | [`shared/styles/style-site.scss`](style-site.scss) | [`shared/styles/dark-mode-site.scss`](dark-mode-site.scss) |
| Book Vol I       | [`books/vol1/styles/style.scss`](../../books/vol1/styles/style.scss) | [`books/vol1/styles/dark-mode.scss`](../../books/vol1/styles/dark-mode.scss) |
| Book Vol II      | [`books/vol2/styles/style.scss`](../../books/vol2/styles/style.scss) | [`books/vol2/styles/dark-mode.scss`](../../books/vol2/styles/dark-mode.scss) |
| Book Vol III     | [`books/vol3/styles/style.scss`](../../books/vol3/styles/style.scss) | [`books/vol3/styles/dark-mode.scss`](../../books/vol3/styles/dark-mode.scss) |
| Book Vol IV      | [`books/vol4/styles/style.scss`](../../books/vol4/styles/style.scss) | [`books/vol4/styles/dark-mode.scss`](../../books/vol4/styles/dark-mode.scss) |
| Labs             | [`labs/assets/styles/style.scss`](../../labs/assets/styles/style.scss) | [`labs/assets/styles/dark-mode.scss`](../../labs/assets/styles/dark-mode.scss) |
| Kits             | [`kits/assets/styles/style.scss`](../../kits/assets/styles/style.scss) | [`kits/assets/styles/dark-mode.scss`](../../kits/assets/styles/dark-mode.scss) |
| Slides           | [`slides/assets/styles/style.scss`](../../slides/assets/styles/style.scss) | [`slides/assets/styles/dark-mode.scss`](../../slides/assets/styles/dark-mode.scss) |
| Instructors      | [`shared/styles/style-site.scss`](style-site.scss) | [`shared/styles/dark-mode-site.scss`](dark-mode-site.scss) |
| MLSys·im docs    | [`mlsysim/docs/styles/style.scss`](../../mlsysim/docs/styles/style.scss) | [`mlsysim/docs/styles/dark-mode.scss`](../../mlsysim/docs/styles/dark-mode.scss) |
| TinyTorch (Guide) | [`tinytorch/guide/assets/styles/style.scss`](../../tinytorch/guide/assets/styles/style.scss) | [`tinytorch/guide/assets/styles/dark-mode.scss`](../../tinytorch/guide/assets/styles/dark-mode.scss) |

The book Vol I–IV theme files in [`books/shared/assets/styles/themes/`](../../books/shared/assets/styles/themes/)
are **mirrored real files** kept identical to the canonical files in [`shared/styles/themes/`](themes/) by `bash shared/scripts/sync-mirrors.sh`.

## Brand palette

See [`BRAND.md`](BRAND.md) for the canonical palette and the list of
non-SCSS surfaces (HTML configs, plain CSS, SVG, JS, Python) that still
hardcode color values.

## Conventions

- Edit raw colors **only** in [`_brand.scss`](_brand.scss) (and [`../config/volume-themes.yml`](../config/volume-themes.yml)).
- New shared component → add to `partials/` and import explicitly from each
  entrypoint that needs it (do not auto-import everything; some subsites
  intentionally skip e.g. callouts).
- New ecosystem subsite → create a `themes/_theme-<subsite>.scss` that
  imports `_brand.scss` and defines `$accent` / `$accent-dark`, then point
  the subsite's `style.scss` at it.
- Light/dark are still separate files for now; merging them via
  `prefers-color-scheme` media queries is a future cleanup.
