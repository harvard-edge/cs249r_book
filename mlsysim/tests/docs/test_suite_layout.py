"""The test tree stays organized by the question each directory answers.

Added 2026-12-10 when the flat 146-file directory was split into behavior
directories (see tests/README.md). A test file left at the top level, or a
directory without an ``__init__.py``, would collide on module names or hide
from the README's map.
"""
from pathlib import Path

TESTS = Path(__file__).resolve().parents[1]


def test_no_test_modules_at_the_top_level():
    stray = sorted(p.name for p in TESTS.glob("test_*.py"))
    assert not stray, f"move these into the directory whose question they answer: {stray}"


def test_every_test_directory_is_a_package():
    missing = sorted(
        str(d.relative_to(TESTS))
        for d in TESTS.rglob("*")
        if d.is_dir() and d.name != "__pycache__" and any(d.glob("test_*.py"))
        and not (d / "__init__.py").exists()
    )
    assert not missing, f"add __init__.py to: {missing}"


def test_readme_lists_every_top_level_directory():
    readme = (TESTS / "README.md").read_text()
    dirs = sorted(d.name for d in TESTS.iterdir() if d.is_dir() and (d / "__init__.py").exists())
    unlisted = [d for d in dirs if f"`{d}/`" not in readme]
    assert not unlisted, f"describe these in tests/README.md: {unlisted}"
