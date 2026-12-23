"""Drift-prevention tests for ``binder/cli/data/check_catalog.yaml``."""

from __future__ import annotations

import io
from pathlib import Path

import yaml
from rich.console import Console

from binder.cli.commands import _check_report as report
from binder.cli.commands.validate import ValidateCommand
from binder.cli.core.catalog import get_check_catalog

REPO_ROOT = Path(__file__).resolve().parents[3]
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


def test_epub_catalog_deep_dive_exists() -> None:
    """The document that the EPUB help names is there."""
    catalog = get_check_catalog(CATALOG_PATH)
    epub = catalog.get_group("epub")
    assert epub is not None
    assert (REPO_ROOT / epub.deep_dive).is_file()


def test_every_catalog_group_renders_help_panel() -> None:
    """Every registered check group renders its catalog help panel cleanly."""

    buf = io.StringIO()
    test_console = Console(file=buf, color_system=None, width=120)
    orig_console = report.console
    try:
        report.console = test_console
        for group_name in ValidateCommand.GROUPS:
            buf.seek(0)
            buf.truncate(0)
            report.print_group_help(group_name, ValidateCommand.GROUPS)
            rendered = buf.getvalue()
            assert f"binder check {group_name} — scopes" in rendered
    finally:
        report.console = orig_console


EXTERNAL_EPUBCHECK_CODES = frozenset({
    "RSC-016 (FATAL)",
    "RSC-005",
    "RSC-020",
    "RSC-012",
    "OPF-014",
})


def test_check_catalog_loading_and_integrity():
    """Ensure CheckCatalog loads all groups and validates error code schema."""
    from binder.cli.core.catalog import get_check_catalog

    catalog = get_check_catalog()
    assert len(catalog.groups) >= 6
    expected_groups = ["structure", "numbers", "figures", "prose", "refs", "epub"]
    for grp in expected_groups:
        group_doc = catalog.get_group(grp)
        assert group_doc is not None
        assert group_doc.group == grp
        assert len(group_doc.title) > 0
        assert len(group_doc.scopes) > 0
        assert len(group_doc.error_codes) > 0
        for err in group_doc.error_codes:
            assert len(err.code) > 0
            assert len(err.trigger) > 0
            assert len(err.fix) > 0

    # Cross-group error resolution
    err_stack = catalog.get_error("purpose_stack_missing")
    assert err_stack is not None
    assert err_stack.code == "purpose_stack_missing"
    assert "margin_stack.svg" in err_stack.trigger or "architecture stack" in err_stack.trigger

    # Non-existent error returns None
    assert catalog.get_error("non_existent_diagnostic_code_12345") is None


def test_check_catalog_error_codes_and_default_scopes_match_codebase():
    catalog_path = CATALOG_PATH
    catalog = yaml.safe_load(catalog_path.read_text(encoding="utf-8"))
    all_py = "\n".join(
        p.read_text(encoding="utf-8", errors="ignore")
        for folder in ("cli", "topics", "tools")
        for p in (REPO_ROOT / "binder" / folder).rglob("*.py")
    )

    missing_codes = []
    for group_name, group_doc in catalog["groups"].items():
        for err in group_doc.get("error_codes", []):
            code = err["code"]
            if code in EXTERNAL_EPUBCHECK_CODES:
                continue
            if f'"{code}"' not in all_py and f"'{code}'" not in all_py:
                missing_codes.append(f"{group_name}.{code}")
    assert not missing_codes, f"Catalog error codes not emitted in binder/: {missing_codes}"

    missing_defaults = []
    for group_name, group_doc in catalog["groups"].items():
        catalog_scopes = {s["name"] for s in group_doc.get("scopes", [])}
        for live_scope in ValidateCommand.GROUPS[group_name]:
            if live_scope.default and live_scope.name not in catalog_scopes:
                missing_defaults.append(f"{group_name}.{live_scope.name}")
    assert not missing_defaults, f"Default scopes missing from check_catalog.yaml: {missing_defaults}"


def test_bold_definitions_is_registered_only_in_index():
    prose_scopes = {sc.name for sc in ValidateCommand.GROUPS["prose"]}
    index_scopes = {sc.name for sc in ValidateCommand.GROUPS["index"]}
    assert "bold-definitions" not in prose_scopes
    assert "bold-definitions" in index_scopes
