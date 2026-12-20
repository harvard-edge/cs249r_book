"""Shared volume-selection and argparse exit helpers for Binder CLI commands."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional, Sequence

from binder.cli.core.discovery import VOLUME_DIRS, discover_volumes, format_volume_display_name


def canonical_volumes(
    book_dir: Optional[Path] = None,
    *,
    include_tinytorch: bool = False,
) -> tuple[str, ...]:
    """Return canonical volume identifiers in deterministic numeric order.

    Always includes at least ``VOLUME_DIRS`` (``vol1``..``vol4``) so CLI flags
    remain stable in isolated test fixtures that only populate one volume.
    Any additional ``volN`` directories discovered under ``book_dir`` are
    appended in numeric order. ``tinytorch`` is included only when
    ``include_tinytorch=True``.
    """
    discovered = discover_volumes(book_dir) if book_dir is not None else list(VOLUME_DIRS)
    vols: list[str] = list(VOLUME_DIRS)
    for v in discovered:
        if v == "tinytorch":
            continue
        if v not in vols:
            vols.append(v)
    vols.sort(key=lambda v: (0, int(v[3:])) if v.startswith("vol") and v[3:].isdigit() else (1, v))
    if include_tinytorch:
        vols.append("tinytorch")
    return tuple(vols)


def volume_flag_usage(
    volumes: Optional[Sequence[str]] = None,
    *,
    include_all: bool = False,
) -> str:
    """Return compact CLI usage text such as ``[--vol1|--vol2|--vol3|--vol4]``."""
    vols = tuple(volumes) if volumes is not None else tuple(VOLUME_DIRS)
    parts = [f"--{v}" for v in vols]
    if include_all:
        parts.append("--all")
    return "[" + "|".join(parts) + "]"


def add_volume_flags(
    parser: argparse.ArgumentParser,
    *,
    volumes: Optional[Sequence[str]] = None,
    book_dir: Optional[Path] = None,
    include_tinytorch: bool = False,
    include_all: bool = False,
    all_dest: str = "all_volumes",
    mutually_exclusive: bool = False,
    required: bool = False,
    help_template: str = "Scope to {label}",
) -> argparse._ArgumentGroup:
    """Register ``--vol1``..``--vol4``, ``--volume VOL``, and optional ``--all``.

    Each ``--volN`` flag stores a boolean on ``ns.<vol>`` (preserving existing
    ``ns.vol1``..``ns.vol4`` attribute names). ``--volume`` accepts any volume
    ID (plus ``"all"`` when ``include_all=True``).
    """
    vols = (
        tuple(volumes)
        if volumes is not None
        else canonical_volumes(book_dir, include_tinytorch=include_tinytorch)
    )
    target = (
        parser.add_mutually_exclusive_group(required=required)
        if mutually_exclusive
        else parser.add_argument_group("volume selection")
    )
    for vol in vols:
        label = format_volume_display_name(vol)
        target.add_argument(
            f"--{vol}",
            dest=vol,
            action="store_true",
            default=False,
            help=help_template.format(label=label, volume=vol),
        )
    vol_choices = [*vols, "all"] if include_all else list(vols)
    target.add_argument(
        "--volume",
        dest="volume",
        choices=vol_choices,
        default=None,
        metavar="VOL",
        help=f"Select volume explicitly ({', '.join(vol_choices)})",
    )
    if include_all:
        target.add_argument(
            "--all",
            dest=all_dest,
            action="store_true",
            default=False,
            help="Select all volumes",
        )
    return target


def selected_volumes(
    ns: argparse.Namespace,
    *,
    default_all: bool = False,
    volumes: Optional[Sequence[str]] = None,
    book_dir: Optional[Path] = None,
    include_tinytorch: bool = False,
    all_dest: str = "all_volumes",
) -> list[str]:
    """Resolve the ordered list of selected volume IDs from parsed CLI flags.

    Precedence:
    1. ``--all`` or ``--volume all`` returns all available volumes.
    2. Explicit ``--volN`` flags and/or ``--volume <vol>`` return those volumes
       in canonical order without duplicates.
    3. If nothing was passed, returns all volumes when ``default_all=True``,
       otherwise ``[]``.
    """
    vols = (
        tuple(volumes)
        if volumes is not None
        else canonical_volumes(book_dir, include_tinytorch=include_tinytorch)
    )
    explicit_vol = getattr(ns, "volume", None)
    if getattr(ns, all_dest, False) or explicit_vol == "all":
        return list(vols)

    chosen: list[str] = [v for v in vols if getattr(ns, v, False)]
    if explicit_vol and explicit_vol not in chosen:
        chosen.append(explicit_vol)
    if not chosen and default_all:
        return list(vols)
    return chosen


def selected_volume(
    ns: argparse.Namespace,
    *,
    volumes: Optional[Sequence[str]] = None,
    book_dir: Optional[Path] = None,
    include_tinytorch: bool = False,
    all_dest: str = "all_volumes",
) -> Optional[str]:
    """Return the single selected volume ID, or ``None`` if none selected.

    Raises ``ValueError`` when multiple volumes were selected on a command that
    requires a single volume.
    """
    chosen = selected_volumes(
        ns,
        default_all=False,
        volumes=volumes,
        book_dir=book_dir,
        include_tinytorch=include_tinytorch,
        all_dest=all_dest,
    )
    if not chosen:
        return None
    if len(chosen) > 1:
        raise ValueError(f"Expected a single volume, got: {', '.join(chosen)}")
    return chosen[0]


def parse_exit_ok(exc: SystemExit) -> bool:
    """Return True iff an argparse ``SystemExit`` represents a clean ``--help`` exit.

    Replaces the brittle ``("-h" in args) or ("--help" in args)`` heuristic
    copy-pasted across command modules.
    """
    return exc.code in (0, None)
