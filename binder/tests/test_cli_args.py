"""Unit tests for ``binder.cli.core.cli_args``."""

from __future__ import annotations

import argparse
from pathlib import Path

import pytest

from binder.cli.core.cli_args import (
    add_volume_flags,
    canonical_volumes,
    parse_exit_ok,
    selected_volume,
    selected_volumes,
    volume_flag_usage,
)


def test_canonical_volumes_defaults_and_extra_discovery(tmp_path: Path):
    assert canonical_volumes() == ("vol1", "vol2", "vol3", "vol4")

    # Isolated fixture with only vol1 still preserves canonical vol1..vol4 flags.
    (tmp_path / "vol1").mkdir()
    assert canonical_volumes(tmp_path) == ("vol1", "vol2", "vol3", "vol4")

    # Additional numeric volumes sort numerically; tinytorch is opt-in.
    (tmp_path / "vol5").mkdir()
    (tmp_path / "vol10").mkdir()
    (tmp_path / "tinytorch").mkdir()
    assert canonical_volumes(tmp_path) == ("vol1", "vol2", "vol3", "vol4", "vol5", "vol10")
    assert canonical_volumes(tmp_path, include_tinytorch=True) == (
        "vol1",
        "vol2",
        "vol3",
        "vol4",
        "vol5",
        "vol10",
        "tinytorch",
    )


def test_volume_flag_usage():
    assert volume_flag_usage() == "[--vol1|--vol2|--vol3|--vol4]"
    assert volume_flag_usage(include_all=True) == "[--vol1|--vol2|--vol3|--vol4|--all]"
    assert volume_flag_usage(("vol1", "vol3")) == "[--vol1|--vol3]"


def test_add_volume_flags_and_selected_volumes():
    parser = argparse.ArgumentParser(prog="test")
    add_volume_flags(parser, include_all=True)

    ns_empty = parser.parse_args([])
    assert selected_volumes(ns_empty, default_all=False) == []
    assert selected_volumes(ns_empty, default_all=True) == ["vol1", "vol2", "vol3", "vol4"]

    ns_single = parser.parse_args(["--vol3"])
    assert ns_single.vol3 is True
    assert ns_single.vol1 is False
    assert selected_volumes(ns_single) == ["vol3"]

    ns_explicit = parser.parse_args(["--volume", "vol4"])
    assert selected_volumes(ns_explicit) == ["vol4"]

    ns_multi = parser.parse_args(["--vol4", "--vol1"])
    assert selected_volumes(ns_multi) == ["vol1", "vol4"]

    ns_dedup = parser.parse_args(["--vol2", "--volume", "vol2"])
    assert selected_volumes(ns_dedup) == ["vol2"]

    ns_all_flag = parser.parse_args(["--all"])
    assert selected_volumes(ns_all_flag) == ["vol1", "vol2", "vol3", "vol4"]

    ns_volume_all = parser.parse_args(["--volume", "all"])
    assert selected_volumes(ns_volume_all) == ["vol1", "vol2", "vol3", "vol4"]


def test_selected_volume_single_and_conflict():
    parser = argparse.ArgumentParser(prog="test")
    add_volume_flags(parser)

    assert selected_volume(parser.parse_args([])) is None
    assert selected_volume(parser.parse_args(["--vol3"])) == "vol3"
    assert selected_volume(parser.parse_args(["--volume", "vol4"])) == "vol4"
    assert selected_volume(parser.parse_args(["--vol2", "--volume", "vol2"])) == "vol2"

    ns_two = parser.parse_args(["--vol1", "--vol3"])
    with pytest.raises(ValueError, match="Expected a single volume"):
        selected_volume(ns_two)


def test_mutually_exclusive_volume_flags():
    parser = argparse.ArgumentParser(prog="test")
    add_volume_flags(parser, mutually_exclusive=True, required=True)

    ns = parser.parse_args(["--vol4"])
    assert selected_volume(ns) == "vol4"

    with pytest.raises(SystemExit) as exc_info:
        parser.parse_args(["--vol1", "--vol2"])
    assert exc_info.value.code == 2
    assert not parse_exit_ok(exc_info.value)


def test_parse_exit_ok():
    assert parse_exit_ok(SystemExit(0)) is True
    assert parse_exit_ok(SystemExit(None)) is True
    assert parse_exit_ok(SystemExit(1)) is False
    assert parse_exit_ok(SystemExit(2)) is False
    assert parse_exit_ok(SystemExit("error")) is False
