"""Compile a field-only edition, independent of neighboring repositories.

The same validators and renderers power the textbook edition. A temporary
input tree exposes only the vocabulary and its evidence to those routines.
This also gives historical receipts a stable 'taxonomy/...' base when the
source directory has been renamed or unpacked outside a Git checkout.
"""

from __future__ import annotations

import json
import shutil
import tempfile
from hashlib import sha256
from pathlib import Path

from .common import ConceptGraphError
from .visualization.explorer import explorer_artifacts
from .field_graph import load_field, render_field
from .evaluation.agreement import agreement_report
from .evaluation.coverage import coverage_report
from .vocabulary.snapshot import deterministic_zip

SOURCE = Path(__file__).resolve().parents[1]
_REQUIRED = (
    # Preserve the evaluation baseline even if a partial copy still has other
    # valid checklists. New studies are discovered alongside these records.
    "agreement/staffml-300-2026-10.yml",
    "agreement/staffml-300-heldout-2026-10.yml",
    "coverage/courses-and-standards-2026.yml",
    "coverage/euromlsys-2026.yml",
    "coverage/mlsys-papers-2025-2026.yml",
    "coverage/mlsysbook-vol1-vol2-primary.yml",
    "coverage/mlsysbook-vol3-vol4-primary.yml",
    "coverage/production-practices.yml",
    "coverage/systems-venues-2025.yml",
    "coverage/systems-venues-2026.yml",
    "taxonomy.yml",
    "provenance.yml",
    "CHANGELOG.md",
    "schema/mlsys-taxonomy.linkml.yml",
    "method-study/genesis-0.4-baseline.json.gz",
    "method-study/burned-clusters.json",
    "method-study/legacy-burned-clusters-v3.json.gz",
    "method-study/evaluation-reconstruction.json",
)


def stage_inputs(source: Path, root: Path) -> None:
    """Copy only authored inputs. Never consume prior builds or book overlays."""
    files = {source / name for name in _REQUIRED}
    for folder in ("coverage", "agreement"):
        files.update((source / folder).glob("*.yml"))
    # Governed releases may have additional supporting material in method-study.
    files.update(p for p in (source / "method-study").rglob("*") if p.is_file())
    for src in sorted(files):
        name = src.relative_to(source)
        if not src.is_file() or src.resolve() != source.resolve() / name:
            raise ConceptGraphError(f"Missing or linked taxonomy input: {name}")
        dest = root / "taxonomy" / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dest)


def _json(data: dict) -> bytes:
    return (
        json.dumps(data, ensure_ascii=False, sort_keys=True, indent=2) + "\n"
    ).encode()


def compile_edition(source: Path, *, render: bool) -> tuple[dict, dict[Path, bytes]]:
    """Return the validated inventory and, on request, a complete public build."""
    with tempfile.TemporaryDirectory(prefix="mlsys-taxonomy-") as temp:
        root = Path(temp).resolve()
        stage_inputs(source, root)
        field = load_field(root)
        if not field or not field.get("framework"):
            raise ConceptGraphError("Expected a unified ML Systems Taxonomy")
        reports = {
            "coverage": coverage_report(root),
            "agreement": agreement_report(root),
        }
        for report in reports.values():
            if report["errors"]:
                raise ConceptGraphError("\n".join(report["errors"]))
        if not render:
            explorer_artifacts(source)
            return field["summary"], {}
        rendered = render_field(root, field, portable=True)
        site = explorer_artifacts(
            source, graph=rendered[root / "taxonomy/framework-data.json"]
        )
        for path, content in rendered.items():
            relative = path.relative_to(root / "taxonomy")
            if ".." in relative.parts or relative in site:
                raise ConceptGraphError(f"Unexpected output path: {relative}")
            site[relative] = content

    outputs = {Path("site") / path: data for path, data in site.items()}
    for name, report in reports.items():
        outputs[Path(f"reports/{name}.json")] = _json(report)
    archive = deterministic_zip({p.as_posix(): data for p, data in site.items()})
    outputs[Path("standalone-site.zip")] = archive
    outputs[Path("standalone-site.zip.sha256")] = (
        sha256(archive).hexdigest() + "  standalone-site.zip\n"
    ).encode()
    return field["summary"], outputs


def stale_files(output: Path, expected: dict[Path, bytes]) -> list[Path]:
    """Check the complete file set, including retired pages and unexpected files."""
    actual = {
        p.relative_to(output)
        for p in output.rglob("*")
        if p.is_file() or p.is_symlink()
    }
    stale = actual.symmetric_difference(expected)
    for name in actual.intersection(expected):
        path = output / name
        if path.is_symlink() or path.read_bytes() != expected[name]:
            stale.add(name)
    return sorted(stale)


def publish(output: Path, files: dict[Path, bytes]) -> None:
    """Install a complete generated tree, restoring the old one on a failed rename."""
    if output.is_symlink() or (output.exists() and not output.is_dir()):
        raise ConceptGraphError(f"Expected a build directory at {output}")
    if (
        output.exists()
        and any(output.iterdir())
        and not (output / "standalone-site.zip.sha256").is_file()
    ):
        raise ConceptGraphError(
            f"Refusing to replace an unrecognized output directory: {output}"
        )
    with tempfile.TemporaryDirectory(
        dir=output.parent, prefix=".taxonomy-build-"
    ) as temp:
        staging = Path(temp) / "next"
        previous = Path(temp) / "previous"
        for name, data in files.items():
            if name.is_absolute() or ".." in name.parts:
                raise ConceptGraphError(f"Invalid output path: {name}")
            path = staging / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        if output.exists():
            output.rename(previous)
        try:
            staging.rename(output)
        except OSError:
            if previous.exists():
                previous.rename(output)
            raise
