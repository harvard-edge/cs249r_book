"""The rules in binder/topics/README.md that a test can enforce."""

import ast
from pathlib import Path

import pytest

from binder.topics.registry import CHECKS, TOPICS

ROOT = Path(__file__).resolve().parents[3] / "binder" / "topics"
FILES = sorted(ROOT.rglob("*.py"))
WRITERS = {"write_text", "write_bytes", "open", "unlink", "rename"}
READERS = {"Image.open", "pymupdf.open", "pdfplumber.open"}  # these only read


def _imports(tree):
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            yield from (alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0, "use absolute imports"
            yield node.module


@pytest.mark.filterwarnings("error::SyntaxWarning")  # a docstring with "\\ref" must be raw
@pytest.mark.parametrize("path", FILES, ids=lambda p: str(p.relative_to(ROOT)))
def test_topic_files_never_write_and_import_only_what_they_may(path):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    called = {
        getattr(node.func, "attr", getattr(node.func, "id", ""))
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and ast.unparse(node.func) not in READERS
    }
    assert not called & WRITERS, "topics return findings or text; the CLI writes files"

    parts = path.relative_to(ROOT).parts
    allowed = ("binder.cli.core.", "binder.topics.check")
    allowed += ("binder.topics",) if len(parts) == 1 else (f"binder.topics.{parts[0]}",)
    for name in _imports(tree):
        assert not name.startswith("binder.") or name.startswith(allowed), name


def test_each_topic_folder_is_registered_and_documented():
    folders = {p.name for p in ROOT.iterdir() if (p / "__init__.py").is_file()}
    assert folders == {topic.__name__.rsplit(".", 1)[-1] for topic in TOPICS}
    for folder in folders:
        assert (ROOT / folder / "README.md").is_file()


def test_each_check_is_listed_in_its_topic_readme():
    for topic in TOPICS:
        readme = (Path(topic.__file__).parent / "README.md").read_text(encoding="utf-8")
        for check in topic.CHECKS:
            assert f"`check {check.group} --scope {check.name}`" in readme


def test_check_names_are_unique():
    names = [(check.group, check.name) for check in CHECKS]
    assert len(names) == len(set(names))
