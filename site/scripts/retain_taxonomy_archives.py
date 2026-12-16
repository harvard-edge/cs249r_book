"""Retain previously published downloads when replacing the taxonomy site.

Run in the publication checkout, including after a retry. Only copy archives
whose bytes match their names. Never restore an old page or a mutable manifest.
"""
import argparse
from hashlib import sha256
from pathlib import Path
import re
from shutil import copyfile

ARCHIVE = re.compile(r"mlsys-taxonomy-[0-9]+(?:\.[0-9]+)+(?:-(?:draft|rc[0-9]+))?-([a-f0-9]{64})\.zip")


def retain(published: Path, built: Path) -> None:
    """Merge verified historical ZIPs into a staged build, without overwrites."""
    source, target = published / "releases", built / "releases"
    if source.is_symlink() or target.is_symlink() or not target.is_dir():
        raise ValueError("Expected a built releases directory and no symbolic links")
    archives = sorted(target.glob("*.zip"))
    if not archives:
        raise ValueError("The build is missing its public archive")
    for item in archives + sorted(source.glob("*.zip")):
        match = ARCHIVE.fullmatch(item.name)
        if (not match or item.is_symlink() or not item.is_file()
                or sha256(item.read_bytes()).hexdigest() != match[1]):
            raise ValueError(f"Unverified taxonomy archive {item}")
        destination = target / item.name
        if not destination.exists():
            copyfile(item, destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("published", type=Path)
    parser.add_argument("built", type=Path)
    args = parser.parse_args()
    retain(args.published, args.built)
