"""Vol I–IV calculations must stay wired to MLSysIM registries.

The book is allowed to have illustrative scenario constants in a chapter, but
model, hardware, dataset, platform, system, infrastructure, literature, and ops
objects used by rendered calculations should resolve through the package API.
"""

from __future__ import annotations

import re
from pathlib import Path

import mlsysim

REPO_ROOT = Path(__file__).resolve().parents[3]
BOOK_ROOTS = tuple(
    REPO_ROOT / "books" / f"vol{i}" for i in range(1, 5)
)

REGISTRY_ROOTS = (
    "Models",
    "Hardware",
    "Systems",
    "Infrastructure",
    "Platforms",
    "Datasets",
    "Literature",
    "Scenarios",
    "ReferenceStats",
    "Ops",
    "Sensors",
    "Actuators",
    "Embodied",
    "Agents",
)
REGISTRY_PATH_RE = re.compile(
    r"\b(" + "|".join(REGISTRY_ROOTS) + r")(?:\.[A-Za-z_]\w*)+"
)

# Quarto examples often call methods after a registry value, e.g.
# ``Hardware.Cloud.H100.memory.capacity.m_as(GB)``.  Resolve the registry object
# and stop before the Pint/Python method suffix.
METHOD_TAILS = frozenset({
    "format_benchmark_table",
    "items",
    "keys",
    "m",
    "m_as",
    "magnitude",
    "to",
    "values",
})

SHORTHAND_SUFFIXES = frozenset({"{", "*"})


def _qmd_files() -> list[Path]:
    files: list[Path] = []
    for root in BOOK_ROOTS:
        files.extend(sorted(root.rglob("*.qmd")))
    return files


def _resolve_registry_ref(ref: str) -> object:
    obj: object = mlsysim
    for part in ref.split("."):
        if part in METHOD_TAILS:
            break
        obj = getattr(obj, part)
    return obj


def test_all_volume_registry_paths_resolve() -> None:
    missing: list[str] = []

    for path in _qmd_files():
        text = path.read_text(encoding="utf-8", errors="ignore")
        rel = path.relative_to(REPO_ROOT)

        for match in REGISTRY_PATH_RE.finditer(text):
            # Ignore comment shorthand such as ``Hardware.Foo.{A,B}``; concrete
            # paths beside it are still scanned and resolved.
            if text[match.end():match.end() + 1] in SHORTHAND_SUFFIXES:
                continue

            ref = match.group(0)
            try:
                _resolve_registry_ref(ref)
            except AttributeError as exc:
                missing.append(f"{rel}: {ref} ({exc})")

    assert not missing, (
        "Vol I–IV QMD registry references must resolve through mlsysim:\n"
        + "\n".join(missing[:80])
        + (f"\n... and {len(missing) - 80} more" if len(missing) > 80 else "")
    )
