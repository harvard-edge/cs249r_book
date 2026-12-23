"""Reading the book's word lists."""

import pytest
import yaml

from binder.cli.core import rule_files


@pytest.fixture
def rules(tmp_path, monkeypatch):
    monkeypatch.setattr(rule_files, "resolve_rule_path", lambda root, name: tmp_path / name)
    rule_files.rule_data.cache_clear()
    rule_files.rule_terms.cache_clear()
    yield tmp_path
    rule_files.rule_data.cache_clear()
    rule_files.rule_terms.cache_clear()


def test_a_list_drops_comments_and_empty_lines(rules):
    (rules / "a.txt").write_text("# comment\n\nterm  # note\nother\n")
    assert rule_files.rule_terms("a.txt") == {"term", "other"}


def test_a_missing_file_is_empty(rules):
    assert rule_files.rule_terms("a.txt") == frozenset()
    assert rule_files.rule_data("a.yaml") == {}


def test_a_broken_file_raises(rules):
    (rules / "a.yaml").write_text("a: [\n")
    with pytest.raises(yaml.YAMLError):
        rule_files.rule_data("a.yaml")
