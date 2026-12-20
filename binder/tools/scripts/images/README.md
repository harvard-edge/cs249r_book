# Image Management Scripts

Scripts for compressing, analyzing, and generating images in MLSysBook. For routine validation (image formats, external links, SVG XML, missing images), prefer `./binder/binder check images`; for batch compression, prefer `./binder/binder fix images compress`.

## Image Processing

- `remove_bg.py` — Remove backgrounds from raster images.

## Figure Generation

- Volume IV chapter locator stack generation moved to [`books/shared/scripts/images/build_locator_stack.py`](../../../../books/shared/scripts/images/build_locator_stack.py).

## Analysis

- `analyze_image_sizes.py` — Analyze image sizes across `books/` and flag oversized assets.
