"""Drift-prevention tests for ``binder/cli/data/check_catalog.yaml``."""

from __future__ import annotations

import io
from pathlib import Path

from rich.console import Console

import binder.cli.commands.validate as vmod
from binder.cli.commands.validate import ValidateCommand
from binder.cli.core.catalog import get_check_catalog

REPO_ROOT = Path(__file__).resolve().parents[2]
CATALOG_PATH = REPO_ROOT / "binder" / "cli" / "data" / "check_catalog.yaml"


def test_check_catalog_covers_all_groups_and_live_scopes() -> None:
    """Every group and scope in ValidateCommand.GROUPS must match check_catalog.yaml 1-to-1."""
    catalog = get_check_catalog(CATALOG_PATH)

    live_groups = set(ValidateCommand.GROUPS)
    catalog_groups = set(catalog.groups)

    missing_groups = sorted(live_groups - catalog_groups)
    extra_groups = sorted(catalog_groups - live_groups)
    assert not missing_groups, f"Groups missing from check_catalog.yaml: {missing_groups}"
    assert not extra_groups, f"Stale groups in check_catalog.yaml: {extra_groups}"

    missing_scopes: list[str] = []
    extra_scopes: list[str] = []
    duplicate_scopes: list[str] = []

    for group_name, live_scopes in ValidateCommand.GROUPS.items():
        group_doc = catalog.get_group(group_name)
        assert group_doc is not None
        assert group_doc.group == group_name
        assert group_doc.title.strip(), f"Empty title for catalog group {group_name}"
        assert group_doc.description.strip(), f"Empty description for catalog group {group_name}"

        cat_names = [sc.name for sc in group_doc.scopes]
        if len(cat_names) != len(set(cat_names)):
            duplicate_scopes.append(group_name)

        live_set = {sc.name for sc in live_scopes}
        cat_set = set(cat_names)

        for name in sorted(live_set - cat_set):
            missing_scopes.append(f"{group_name}.{name}")
        for name in sorted(cat_set - live_set):
            extra_scopes.append(f"{group_name}.{name}")

        for sc in group_doc.scopes:
            assert sc.when.strip(), f"Empty 'when' on {group_name}.{sc.name}"
            assert sc.cost.strip(), f"Empty 'cost' on {group_name}.{sc.name}"
            assert sc.invariant.strip(), f"Empty 'invariant' on {group_name}.{sc.name}"

    assert not duplicate_scopes, f"Duplicate scope entries in check_catalog.yaml: {duplicate_scopes}"
    assert not missing_scopes, f"Live scopes missing from check_catalog.yaml: {missing_scopes}"
    assert not extra_scopes, f"Stale scopes in check_catalog.yaml: {extra_scopes}"


def test_epub_catalog_deep_dive_documents_three_layers() -> None:
    """EPUB catalog deep-dive title matches the three-layer check architecture."""
    catalog = get_check_catalog(CATALOG_PATH)
    epub = catalog.get_group("epub")
    assert epub is not None
    assert "Three Layers" in epub.deep_dive
    assert "Two Layers" not in epub.deep_dive


def test_every_catalog_group_renders_help_panel() -> None:
    """Every registered check group renders its catalog help panel cleanly."""
    cmd = object.__new__(ValidateCommand)
    cmd.GROUPS = ValidateCommand.GROUPS

    buf = io.StringIO()
    test_console = Console(file=buf, color_system=None, width=120)
    orig_console = vmod.console
    try:
        vmod.console = test_console
        for group_name in ValidateCommand.GROUPS:
            buf.seek(0)
            buf.truncate(0)
            cmd._print_group_help(group_name)
            rendered = buf.getvalue()
            assert f"binder check {group_name} — scopes" in rendered
    finally:
        vmod.console = orig_console
