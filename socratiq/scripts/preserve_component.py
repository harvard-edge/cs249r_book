"""Carry the deployed SocratiQ pin into a replacement book volume before copying."""

import argparse
import re
from pathlib import Path

from deploy_component import BUNDLES, directory, read_release, require, unpinned_pair

EMBED = Path("shared/assets/scripts/socratiq")


def preserve(active, incoming):
    """Preserve the active bytes even if a newer release exists in the archive."""
    require(not active.is_symlink() and not incoming.is_symlink(), "Linked volume")
    require(incoming.is_dir(), "Missing incoming volume")
    source = directory(active, EMBED)
    target = directory(incoming, EMBED)
    manifest = directory(source, Path("release.json"))
    # Only the component promotion workflow may establish a new pin.
    require(not directory(target, Path("release.json")).exists(), "Book contains a release pin")
    if manifest.exists():
        version, payload = read_release(source, allow_extra=True)
    elif any(directory(source, Path(name)).exists() for name in BUNDLES):
        # A routine book build must not promote an unreviewed component
        # before the first browser release has established its manifest.
        version, payload = "unversioned", unpinned_pair(source)
    else:
        return None

    for name in payload:
        path = directory(target, Path(name))
        if path.exists():
            require(path.is_file() and path.stat().st_nlink == 1, f"Invalid destination {path}")
    target.mkdir(parents=True, exist_ok=True)
    for name, contents in payload.items():
        (target / name).write_bytes(contents)
        require((target / name).read_bytes() == contents, "Release copy mismatch")
    return version


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("active")
    parser.add_argument("incoming", type=Path)
    args = parser.parse_args()
    require(re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_-]*", args.active), "Unsafe volume path")
    pinned = preserve(Path(args.active), args.incoming)
    print(f"{args.active} SocratiQ version: {pinned or 'book build'}")
