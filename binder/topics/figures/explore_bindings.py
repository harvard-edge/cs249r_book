"""A figure with an interactive player still matches what was reviewed.

On the web, some figures have a "Step through" player. Its numbers and drawing repeat those of the
chapter, so someone reviews the two together, and the registry records a digest of each. The
website falls back to the plain figure if either has changed since.

Bad: the chapter now says 64 GB, and the player still shows 32 GB.

Good: after the edit, someone compares the player with the chapter, corrects it if needed, and
updates the figure's ``source_sha1`` in ``figure-registry.json``. The digest leaves out the
chapter's contract blocks, so a change to the outline alone needs no review.

This is not part of a plain ``check figures``. The commit hook runs it on changed chapters.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence

from binder.cli.core.explore_figures import (
    apply_implementations,
    enrollment_attributes,
    figure_svg_paths,
    reviewed_source,
    sha1,
    structural_svg,
    without_contracts,
)
from binder.topics.check import Check, Finding, Page

BOOKS = Path(__file__).resolve().parents[3] / "books"
FOLDER = "_extensions/mlsysbook-ext/figure-explore"
REGISTRY = f"{FOLDER}/figure-registry.json"
REVIEWED_ART = f"{FOLDER}/canonical-art/manifest.json"
REVIEWED_PLOTS = f"{FOLDER}/reviewed-plots"


def _finding(message: str) -> Finding:
    return Finding(1, "explore-binding", message)


def _stale(
    page: Page, digest: str, key: str, entry: Mapping[str, Any], rebuilt: Mapping[str, Any]
) -> Iterator[str]:
    """Yield what has changed since one figure was reviewed."""
    enrolled = f' data-explore="{entry["name"]}" data-explore-key="{key}"'
    if enrollment_attributes(page.text, entry["figure_id"]) != enrolled:
        yield f"{key} has a different figure enrollment"
    if digest != entry["source_sha1"]:
        yield f"{key} needs a review of the changed chapter and artwork"
    if rebuilt != entry:
        yield f"{key} needs a review of the changed player or data bundle"


def _stale_art(pages: Mapping[Path, Page], registry: Mapping[str, Any]) -> Iterator[str]:
    """Yield differences from the reviewed artwork. Any of them stops the HTML build."""
    file = BOOKS / REVIEWED_ART
    if not file.exists():
        return
    manifest = json.loads(file.read_text(encoding="utf-8"))
    chapter = BOOKS.parent / manifest["owning_source"]
    if chapter not in pages:
        return
    if sha1(without_contracts(pages[chapter].text).encode()) != manifest["source_bytes_sha1"]:
        yield (
            f"{manifest['owning_source']} changed: review the reviewed figures' blocks, "
            "then update source_bytes_sha1"
        )
    for key, art in manifest["figures"].items():
        if registry.get(key, {}).get("source_sha1") != art["source_sha1"]:
            yield f"{key} source_sha1 differs from figure-registry.json"


def _stale_plot(page: Page, key: str, entry: Mapping[str, Any]) -> Iterator[str]:
    """Yield a problem with the stored plot or TikZ drawing that a player draws on."""
    kind = entry.get("art_kind")
    if kind not in ("png", "svg"):
        return
    file = BOOKS / REVIEWED_PLOTS / f"vol{entry['volume']}" / f"{entry['figure_id']}.{kind}"
    if not file.exists():
        # The same on every machine: an SVG file in the chapter, or one in canonical-art.
        if kind == "svg" and (
            figure_svg_paths(page.text, entry["figure_id"])
            or key in json.loads((BOOKS / REVIEWED_ART).read_text(encoding="utf-8"))["figures"]
        ):
            return
        yield f"{key} has no stored plot in {REVIEWED_PLOTS}"
    elif sha1(file.read_bytes()) != entry["art_sha1"]:
        yield f"{key} has a stored plot that differs from figure-registry.json"


# 2026-12-25: verify direct chapter SVGs against art_structural_sha1 / art_sha1
# so direct SVG edits without figure-registry recompilation cannot silently fail verifyArtwork().
def _stale_svg(page: Page, key: str, entry: Mapping[str, Any]) -> Iterator[str]:
    """Yield a problem with a direct chapter SVG file that a player draws on."""
    if entry.get("art_kind") != "svg":
        return
    paths = figure_svg_paths(page.text, entry["figure_id"])
    if not paths:
        return
    chapter_dir = (BOOKS.parent / entry["source"]).parent
    expected = entry.get("art_structural_sha1") or entry["art_sha1"]
    for rel in paths:
        svg_file = (chapter_dir / rel).resolve()
        if not svg_file.is_file():
            yield f"{key} has no chapter SVG at {rel}"
            continue
        if structural_svg(svg_file.read_bytes()) != expected:
            yield f"{key} has a chapter SVG ({rel}) that differs from figure-registry.json"


def find_across(pages: Sequence[Page]) -> Iterator[tuple[Page, Finding]]:
    """Report interactive figures whose chapter or player changed after their review."""
    by_file = {page.file.resolve(): page for page in pages}
    registry = json.loads((BOOKS / REGISTRY).read_text(encoding="utf-8"))
    enrolled = {
        key: by_file[BOOKS.parent / entry["source"]]
        for key, entry in registry.items()
        if BOOKS.parent / entry["source"] in by_file
    }
    if not enrolled:
        return
    rebuilt = dict(registry)
    try:
        players = apply_implementations(BOOKS / FOLDER, rebuilt)
        if players.keys() != registry.keys():
            raise ValueError("Explore implementations and registered figures differ")
    except (OSError, ValueError) as exc:
        yield Page(REGISTRY, ""), _finding(str(exc))
        return
    digests = {page.path: sha1(reviewed_source(page.text).encode()) for page in enrolled.values()}
    for key, page in enrolled.items():
        try:
            for message in _stale(page, digests[page.path], key, registry[key], rebuilt[key]):
                yield page, _finding(message)
            for message in _stale_plot(page, key, registry[key]):
                yield page, _finding(message)
            for message in _stale_svg(page, key, registry[key]):
                yield page, _finding(message)
        except ValueError as exc:  # the figure is gone from the chapter, or is there twice
            yield page, _finding(str(exc))
    for message in _stale_art(by_file, registry):
        yield Page(REVIEWED_ART, ""), _finding(message)


CHECK = Check(
    group="figures",
    name="explore-bindings",
    report_name="explore-bindings",
    description="Explore chapter and player bindings",
    find_across=find_across,
    note="check Explore enrollments and player digests before rendering",
    default=False,
)
