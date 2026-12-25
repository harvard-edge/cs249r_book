"""The source cards on the website name real functions and keep their kinds honest."""

from pathlib import Path

import pytest

yaml = pytest.importorskip("yaml")

import mlsysim.physics as physics
import mlsysim.physics.robotics as robotics

CARDS = yaml.safe_load((Path(__file__).parents[2] / "docs" / "data" / "equation_sources.yaml").read_text())
KINDS = {"law or definition", "published model", "derived from published parts", "our modeling choice"}


def test_every_card_names_a_function_the_package_exports():
    missing = [c["name"] for c in CARDS if not (hasattr(physics, c["name"]) or hasattr(robotics, c["name"]))]
    assert missing == []


def test_every_card_has_one_kind_and_the_conditions_under_which_it_holds_and_fails():
    names = [c["name"] for c in CARDS]
    assert len(names) == len(set(names))
    for card in CARDS:
        assert card["kind"] in KINDS, card["name"]
        assert card["equation"] and card["holds_when"] and card["fails_when"], card["name"]


def test_a_published_model_names_its_source():
    for card in CARDS:
        if card["kind"] == "published model":
            assert card["source"] and not card["source"].lower().startswith("none"), card["name"]
