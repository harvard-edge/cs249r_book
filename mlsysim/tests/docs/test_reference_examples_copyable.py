"""Run the prompts a reader sees on the generated API pages."""

import doctest
import importlib.util
import re
from pathlib import Path

import pytest


DOCS = Path(__file__).resolve().parents[2] / "docs"


def load_generator():
    spec = importlib.util.spec_from_file_location("build_api", DOCS / "scripts" / "build_api.py")
    generator = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(generator)
    return generator


def test_example_imports_respect_local_bindings():
    source = (
        "from mlsysim import Q_ as quantity\n"
        "Q_ = quantity\n"
        "values = [calc_laplace_scale(x, 1) for x in range(2)]\n"
        "label = 'Hardware'\n"
        "result = Q_(values[0], 's')\n"
    )
    assert load_generator().example_imports(source) == ["from mlsysim import calc_laplace_scale"]


def test_reference_examples_copyable():
    api = DOCS / "api"
    if not (api / "index.qmd").exists():
        pytest.importorskip("quartodoc", reason="Install the docs extra to generate the API reference")
        load_generator().build()

    parser = doctest.DocTestParser()
    failures = []
    executed = 0
    for page in sorted(api.glob("*.qmd")):
        for match in re.finditer(r"^```python\n(.*?)^```$", page.read_text(encoding="utf-8"), re.M | re.S):
            prompts = parser.get_examples(match[1])
            if not prompts:
                continue
            location = f"{page.name}:{match.string.count(chr(10), 0, match.start()) + 1}"
            source = "".join(prompt.source for prompt in prompts)
            try:
                exec(compile(source, location, "exec", dont_inherit=True), {})
            except Exception as exc:
                failures.append(f"{location} {type(exc).__name__}: {exc}")
            executed += 1

    assert executed, "No API examples found"
    assert not failures, "\n".join(failures)
