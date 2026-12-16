"""Build one portable, content-addressed download for a taxonomy edition.

The vocabulary digest identifies the YAML. Changes to passage links, schemas
or presentation can change the archive without changing that vocabulary.
A separate archive digest preserves both kinds of identity.
"""
from __future__ import annotations

import json
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo


def deterministic_zip(files: dict[str, bytes]) -> bytes:
    """Use the same path ordering, permissions and timestamp for every build."""
    stream = BytesIO()
    with ZipFile(stream, "w") as archive:
        for name, data in sorted(files.items()):
            # ZipInfo defaults to the DOS epoch rather than the local clock.
            member = ZipInfo(name)
            member.create_system = 3
            member.external_attr = 0o100644 << 16
            archive.writestr(member, data, compress_type=ZIP_DEFLATED, compresslevel=9)
    return stream.getvalue()


def bundle_downloads(site: Path, exports: dict[Path, bytes], release: dict) -> dict:
    """Add a deterministic ZIP and a manifest of the exact public files.

    Work from the compiler's in-memory files. Never include a stale download,
    a private review record, or the StaffML payload with the same basename.
    """
    out = site / "downloads"
    files = {p.name: data for p, data in exports.items() if p.parent == out}
    history = site / "CHANGELOG.md"
    if history.is_file():
        # Keep the latest editorial note with the data it describes. The full
        # changelog also contains historical links relative to the source tree.
        note = history.read_text(encoding="utf-8").partition("\n## ")[2].partition("\n## ")[0]
        if not note.startswith(release["version"] + " "):
            raise ValueError("Write a changelog entry for the release version before packaging it")
        files["changes.txt"] = (note.strip() + "\n").encode()
        exports[out / "changes.txt"] = files["changes.txt"]
    manifest = {
        key: release[key]
        for key in ("name", "version", "status", "content_revision", "license", "citation")
    }
    manifest["files"] = {key: sha256(data).hexdigest() for key, data in files.items()}
    files["manifest.json"] = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode()
    exports[out / "manifest.json"] = files["manifest.json"]

    archive_bytes = deterministic_zip(files)
    digest = sha256(archive_bytes).hexdigest()
    path = Path("releases") / f"mlsys-taxonomy-{release['version']}-{digest}.zip"
    exports[site / path] = archive_bytes
    return {
        "citation": release["citation"],
        "content_revision": release["content_revision"],
        "archive": path.as_posix(),
        "archive_sha256": digest,
    }
