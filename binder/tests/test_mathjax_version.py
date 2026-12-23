"""All HTML volumes load MathJax 3, which the numbered algorithms need."""

from pathlib import Path

import pytest
import yaml

CONFIG = Path(__file__).resolve().parents[2] / "books" / "config"


@pytest.mark.parametrize("volume", ["vol1", "vol2", "vol3", "vol4"])
def test_volume_loads_mathjax_3(volume):
    text = (CONFIG / f"_quarto-html-{volume}.yml").read_text(encoding="utf-8")
    assert "config/shared/html/math.yml" in yaml.safe_load(text)["metadata-files"]
    math = yaml.safe_load((CONFIG / "shared/html/math.yml").read_text(encoding="utf-8"))
    assert "/mathjax@3." in math["html-math-method"]["url"]
