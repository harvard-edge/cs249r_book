"""Reading taxonomy YAML: aliases, repeated keys, and infinite numbers are errors."""

from __future__ import annotations

from pathlib import Path

import pytest

from mlsys_taxonomy import field_graph
from mlsys_taxonomy.common import ConceptGraphError


@pytest.mark.parametrize(
    ("doc", "match"),
    [
        ("a: &x [1, 2]\nb: *x\n", "anchors/aliases"),
        ("a: &x hello\nb: *x\n", "anchors/aliases"),
        ("a: &x {k: 1}\nb: *x\n", "anchors/aliases"),
        ("a: &x {}\nb:\n  <<: *x\n  m: 2\n", "anchors/aliases"),
        ("a:\n  <<: &x {}\nb: *x\n", "anchors/aliases"),
        ("a: *undefined_alias\n", "anchors/aliases"),
        ("a: 1\na: 2\n", "duplicate YAML mapping key"),
        ("nested:\n  k: 1\n  k: 2\n", "duplicate YAML mapping key"),
        ("x: .inf\n", "non-finite YAML float"),
        ("x: -.inf\n", "non-finite YAML float"),
        ("x: .nan\n", "non-finite YAML float"),
        ("x: 1e999\n", "non-finite YAML exponent scalar"),
        ("x: -1e999\n", "non-finite YAML exponent scalar"),
    ],
)
def test_load_taxonomy_yaml_rejects_unsafe_constructs(
    tmp_path: Path, doc: str, match: str
) -> None:
    p = tmp_path / "sample.yml"
    p.write_text(doc, encoding="utf-8")
    with pytest.raises(ConceptGraphError, match=match):
        field_graph.load_taxonomy_yaml(p)


def test_load_taxonomy_yaml_preserves_quoted_overflow_strings(tmp_path: Path) -> None:
    p = tmp_path / "ok.yml"
    p.write_text('a: "1e999"\nb: \'-1e999\'\nc: 1.5\n', encoding="utf-8")
    assert field_graph.load_taxonomy_yaml(p) == {"a": "1e999", "b": "-1e999", "c": 1.5}
