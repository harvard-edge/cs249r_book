"""Make the rendered MLSysBook taxonomy deployable under its own URL prefix.

Purpose:
    Bundle ``site_libs/`` and referenced ``assets/`` locally inside
    ``<build>/taxonomy/`` and inject the standalone download notice on
    ``index.html`` so a taxonomy-only deploy cannot overwrite the landing
    site's CSS or scripts. Run after staging parity checks, before browser
    checks and artifact upload.

Called by:
    - .github/workflows/taxonomy-validate-dev.yml
    - .github/scripts/test_taxonomy_delivery.py

Inputs / Env:
    - ``build`` (positional CLI arg): Quarto site output directory containing
      ``taxonomy/index.html``, ``site_libs/``, and ``assets/``

Outputs / Exit codes:
    - Copies ``site_libs/`` and referenced ``assets/`` into
      ``<build>/taxonomy/`` and rewrites asset references in HTML pages
    - 0: Packaged cleanly
    - Non-zero: ``ValueError`` / ``argparse`` failure on missing files,
      symlinks, missing referenced assets, or missing download placeholder
"""

import argparse
import os
import re
from pathlib import Path
from shutil import copy2, copytree
from urllib.parse import unquote, urlsplit

EDITION_NOTE = "<!-- edition-note -->"
PORTABLE_DOWNLOAD = (
    '<p class="bok-cite-meta"><a href="standalone-site.zip" download>'
    "Download the standalone explorer</a> · "
    '<a href="standalone-site.zip.sha256" download>SHA-256 checksum</a><br>'
    "Unzip the folder and open index.html to browse offline.</p>"
)
RESOURCE = re.compile(r'(?P<attr>\b(?:href|src)=)(?P<q>["\'])(?P<url>[^"\']+)(?P=q)')


def package(build: Path) -> None:
    """Localize Quarto resources without altering book links or external URLs."""
    build = build.resolve()
    site = build / "taxonomy"
    if not (site / "index.html").is_file():
        raise ValueError(f"Missing taxonomy entry page in {build}")
    for folder in (site, build / "site_libs", build / "assets"):
        if folder.is_symlink() or any(item.is_symlink() for item in folder.rglob("*")):
            raise ValueError(f"Unexpected symbolic link in {folder}")
    # JavaScript imports modules and CSS loads fonts relative to its own URL.
    copytree(build / "site_libs", site / "site_libs")

    def localize(match: re.Match, page: Path) -> str:
        parsed = urlsplit(match["url"])
        if parsed.scheme or parsed.netloc or not parsed.path:
            return match[0]
        path = unquote(parsed.path)
        parent = build if path.startswith("/") else page.parent
        source = (parent / path.lstrip("/")).resolve()
        if source.is_relative_to(build / "assets"):
            target = site / source.relative_to(build)
            target.parent.mkdir(parents=True, exist_ok=True)
            copy2(source, target)
        elif source.is_relative_to(build / "site_libs"):
            target = site / source.relative_to(build)
        else:
            return match[0]
        if not target.is_file():
            raise ValueError(f"{page} references a missing asset {target}")
        relative = os.path.relpath(target, page.parent)
        url = parsed._replace(path=relative).geturl()
        return f"{match['attr']}{match['q']}{url}{match['q']}"

    for page in site.rglob("*.html"):
        source = page.read_text(encoding="utf-8")
        result = RESOURCE.sub(lambda match, page=page: localize(match, page), source)
        if page == site / "index.html":
            # Only the deployment bundle ships both editions. A local Quarto
            # render should never offer a ZIP that it did not build.
            if result.count(EDITION_NOTE) != 1:
                raise ValueError("Expected one taxonomy download placeholder")
            result = result.replace(EDITION_NOTE, PORTABLE_DOWNLOAD)
        if result != source:
            page.write_text(result, encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("build", type=Path, help="Quarto site output directory")
    package(parser.parse_args().build)
