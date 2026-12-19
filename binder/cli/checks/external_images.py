"""
External image URL detection for MLSysBook.

Scans QMD files for external HTTP/HTTPS image references that should be local assets.
"""
from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

try:
    from ..core.qmd import iter_qmd_files
except ImportError:  # pragma: no cover - alternate import layouts
    try:
        from core.qmd import iter_qmd_files
    except ImportError:
        from binder.cli.core.qmd import iter_qmd_files


def extract_figure_images(content: str) -> List[Tuple[str, str, str, str, str]]:
    r"""
    Extract markdown images with or without #fig references.
    Returns list of tuples: (full_match, caption, url, fig_id, attributes)
    """
    matches = []
    lines = content.split('\n')

    for line in lines:
        if '![' not in line:
            continue

        idx = 0
        while idx < len(line):
            start = line.find('![', idx)
            if start == -1:
                break

            end_brace = line.find('}', start)
            next_img = line.find('![', start + 2)

            if end_brace != -1 and (next_img == -1 or end_brace < next_img):
                end = end_brace + 1
            elif next_img != -1:
                end = next_img
            else:
                end = len(line)

            full_match = line[start:end]
            url_patterns = list(re.finditer(r'\]\(([^)]+)\)', full_match))

            if url_patterns:
                url = url_patterns[-1].group(1).strip()
                fig_id = None
                attributes = ""
                attrs_match = re.search(r'\{([^}]+)\}', full_match)
                if attrs_match:
                    attrs_block = attrs_match.group(1)
                    fig_match = re.search(r'#(fig-[^\s}]+)', attrs_block)
                    if fig_match:
                        fig_id = fig_match.group(1)
                    attributes = attrs_block.strip()

                caption_match = re.search(r'!\[([^\]]+)\]', full_match)
                caption = caption_match.group(1) if caption_match else ""

                if url.lower().startswith(('http://', 'https://')):
                    if not fig_id:
                        url_hash = hashlib.md5(url.encode()).hexdigest()[:8]
                        fig_id = f"fig-auto-{url_hash}"

                    matches.append((full_match, caption, url, fig_id, attributes))

            idx = end

    return matches


class ImageDownloader:
    """Validator and manager for external image assets."""

    def __init__(self, base_dir: str):
        """Store the directory tree to scan for QMD files."""
        self.base_dir = Path(base_dir)

    def find_qmd_files(self) -> List[Path]:
        """Return every ``.qmd`` file under the base directory, skipping generated dirs."""
        if not self.base_dir.exists():
            return []
        return iter_qmd_files(self.base_dir)

    def validate_external_images(
        self,
        ignore_external: bool = False,
        *,
        files: Optional[List[Path]] = None,
        text_cache: Optional[Dict[Path, str]] = None,
    ) -> Tuple[int, List[Tuple[Path, str, str]]]:
        """Collect external (HTTP/HTTPS) image references across QMD files.

        Files that cannot be read are skipped silently. The
        ``ignore_external`` argument is accepted but not used.

        Returns:
            A tuple of (number of QMD files scanned, list of
            ``(qmd_path, fig_id, url)`` for each external image).
        """
        qmd_files = list(files) if files is not None else self.find_qmd_files()
        all_external_images = []

        for qmd_file in qmd_files:
            try:
                content: Optional[str] = None
                if text_cache is not None:
                    try:
                        key = qmd_file.resolve()
                    except OSError:
                        key = qmd_file
                    content = text_cache.get(key)
                if content is None:
                    with open(qmd_file, 'r', encoding='utf-8') as f:
                        content = f.read()
                    if text_cache is not None:
                        try:
                            key = qmd_file.resolve()
                        except OSError:
                            key = qmd_file
                        text_cache[key] = content

                figure_images = extract_figure_images(content)
                for full_match, caption, url, fig_id, attributes in figure_images:
                    all_external_images.append((qmd_file, fig_id, url))
            except Exception:
                continue

        return len(qmd_files), all_external_images
