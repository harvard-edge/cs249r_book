# Brand colours and where they live

Single sources of truth:
- [`shared/config/volume-themes.yml`](../config/volume-themes.yml) — declarative print/TeX and web/EPUB accent registry across Volumes I–IV (enforced by `binder/tests/repo/test_cross_surface_consistency.py`).
- [`shared/styles/_brand.scss`](_brand.scss) — raw SCSS brand tokens mirrored to `books/shared/assets/styles/_brand.scss` by `shared/scripts/sync-mirrors.sh`.

Theme files in [`themes/`](themes/) consume those tokens and expose semantic
variables (`$accent`, `$accent-dark`, `$callout-*`) that the rest of the SCSS
layer uses.

If you change the brand palette, update `shared/config/volume-themes.yml` and
`_brand.scss` first, run `bash shared/scripts/sync-mirrors.sh`, then verify the
non-SCSS sites listed below.

## Palette

| Token | Value | Used for |
|---|---|---|
| `$brand-crimson` | `#A51C30` | Volume I (print & web), Harvard SEAS, MLSys ecosystem accent |
| `$brand-crimson-dark` | `#E85D75` | Volume I dark-mode accent |
| `$brand-eth-blue` | `#1F407A` | Volume II (print & web) |
| `$brand-eth-blue-dark` | `#6B9FD4` | Volume II dark-mode accent |
| `$brand-amethyst` | `#581C87` | Volume III (print & web) |
| `$brand-amethyst-dark` | `#C084FC` | Volume III dark-mode accent |
| `$brand-malachite` | `#065F46` | Volume IV web & EPUB accent *(print/slides/study sheets use Emerald Pine `#1A4D3E`)* |
| `$brand-malachite-dark` | `#34D399` | Volume IV dark-mode accent |

## Hardcoded references the SCSS tokens cannot reach

These files cannot `@import` SCSS variables and so duplicate the colour values.
When rebranding, grep for the hex code and update each:

### HTML config (`<meta name="theme-color">`)

- [`books/config/_quarto-html-vol1.yml`](../../books/config/_quarto-html-vol1.yml) — `#A51C30`
- [`books/config/_quarto-html-vol2.yml`](../../books/config/_quarto-html-vol2.yml) — `#1F407A`
- [`books/config/_quarto-html-vol3.yml`](../../books/config/_quarto-html-vol3.yml) — `#581C87`
- [`books/config/_quarto-html-vol4.yml`](../../books/config/_quarto-html-vol4.yml) — `#065F46`
- [`site/_quarto.yml`](../../site/_quarto.yml) — `#A51C30`

### Hand-written CSS (not SCSS)

- [`books/vol1/styles/epub.css`](../../books/vol1/styles/epub.css), [`books/vol2/styles/epub.css`](../../books/vol2/styles/epub.css), [`books/vol3/styles/epub.css`](../../books/vol3/styles/epub.css), [`books/vol4/styles/epub.css`](../../books/vol4/styles/epub.css)
- [`site/landing.css`](../../site/landing.css), [`landing-v3.css`](../../site/landing-v3.css)
- [`site/about/about.css`](../../site/about/about.css), [`site/community/community.css`](../../site/community/community.css), [`site/newsletter/newsletter.css`](../../site/newsletter/newsletter.css)
- TinyTorch site: SCSS at [`tinytorch/guide/assets/styles/style.scss`](../../tinytorch/guide/assets/styles/style.scss) and [`dark-mode.scss`](../../tinytorch/guide/assets/styles/dark-mode.scss)

### Inline CSS in `.qmd`

- [`instructors/index.qmd`](../../instructors/index.qmd) — uses `#A51C30` extensively in inline styles.

### Subsite SCSS that still hardcodes colors

These are pre-existing hardcoded copies (kept verbatim to avoid breaking
independent subsite builds; future cleanup should refactor each to
`@import` from this brand layer):

- [`labs/assets/styles/style.scss`](../../labs/assets/styles/style.scss)
- [`kits/assets/styles/style.scss`](../../kits/assets/styles/style.scss)
- [`slides/assets/styles/style.scss`](../../slides/assets/styles/style.scss)
- [`mlsysim/docs/styles/style.scss`](../../mlsysim/docs/styles/style.scss)
- [`books/vol1/styles/style.scss`](../../books/vol1/styles/style.scss) · [`books/vol2/styles/style.scss`](../../books/vol2/styles/style.scss) · [`books/vol3/styles/style.scss`](../../books/vol3/styles/style.scss) · [`books/vol4/styles/style.scss`](../../books/vol4/styles/style.scss)

### Other surfaces

- SVG assets (`README/curriculum-map.svg`, `site/about/assets/images/ai-engineering-venn.svg`, `books/shared/assets/images/icons/callouts/icon_callout_chapter_forward.svg`) embed the hex value directly.
- JS: [`site/neural-bg.js`](../../site/neural-bg.js) hardcodes `#A51C30` in its colour list.
- Python: [`mlsysim/mlsysim/viz/plots.py`](../../mlsysim/mlsysim/viz/plots.py) defines `crimson = "#A51C30"`.
- TSX: [`staffml/app/src/components/EcosystemBar.tsx`](../../staffml/app/src/components/EcosystemBar.tsx) uses `#a51c30`.
