# Image Management Scripts

Scripts for compressing, analyzing, and generating images in MLSysBook. For routine validation (image formats, external links, SVG XML, missing images), prefer `./binder/binder check images`; for batch compression, prefer `./binder/binder fix images compress`.

## Image Processing

- `compress_images.py` — Compress images to reduce file size (also invoked by `./binder/binder fix images compress`).
- `remove_bg.py` — Remove backgrounds from raster images.

## Figure Generation

- `build_locator_stack.py` — Regenerate the Volume IV chapter locator stack figures (`fig_locator.svg`); requires `lualatex` and `pdftocairo`.

## Analysis

- `analyze_image_sizes.py` — Analyze image sizes across `books/` and flag oversized assets.
