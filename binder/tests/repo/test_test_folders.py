"""Every test file is in a folder that the README describes, under a name of its own."""

from collections import Counter
from pathlib import Path

TESTS = Path(__file__).resolve().parents[1]
FILES = sorted(TESTS.rglob("test_*.py"))


def test_no_test_file_lies_outside_a_folder():
    assert [path.name for path in FILES if path.parent == TESTS] == []


def test_the_readme_describes_every_folder():
    readme = (TESTS / "README.md").read_text(encoding="utf-8")
    folders = {path.relative_to(TESTS).parent.as_posix() for path in FILES}
    folders = {"topics/<topic>" if name.startswith("topics/") else name for name in folders}
    assert sorted(name for name in folders if f"`{name}/`" not in readme) == []


def test_topic_folders_match_the_topics():
    ours = {path.parent.name for path in FILES if path.parent.parent.name == "topics"}
    theirs = {path.parent.name for path in (TESTS.parent / "topics").glob("*/__init__.py")}
    assert ours == theirs


def test_file_names_are_unique():
    count = Counter(path.name for path in FILES)
    assert sorted(name for name, times in count.items() if times > 1) == []
