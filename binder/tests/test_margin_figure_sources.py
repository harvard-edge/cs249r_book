"""Check the two sources of Volume IV illustrations without writing to the book."""

import hashlib

import pytest

from binder.tools.scripts.margin_figures import generate_margin_figures as margins


@pytest.fixture
def illustration(tmp_path, monkeypatch):
    monkeypatch.setattr(margins, "ROOT", tmp_path)
    monkeypatch.setattr(margins, "VOL4", tmp_path)
    spec = margins.MarginFigure("margin_example", "chapter", "ladder", "placed", (), lambda: None)
    monkeypatch.setattr(margins, "REGISTRY", {spec.name: spec})
    monkeypatch.setattr(margins, "REVIEWED_ART", {})
    spec.path.parent.mkdir(parents=True)
    qmd = tmp_path / "chapter" / "chapter.qmd"
    qmd.write_text('![](images/svg/margin_example.svg){fig-alt="Run time in seconds"}')
    spec.path.write_bytes(b"<svg>editorial</svg>")

    def render(figure, destination):
        destination.write_bytes(b"<svg>generated</svg>")
        return ["seconds"]

    monkeypatch.setattr(margins, "_render", render)
    return spec


def test_generated_svg_must_match_renderer(illustration):
    assert margins.main(["--check"]) == 1
    assert margins.main([]) == 0
    assert margins.main(["--check"]) == 0


def test_reviewed_art_keeps_its_drawing_and_checks_both_inputs(illustration):
    content = illustration.path.read_bytes()
    margins.REVIEWED_ART[illustration.name] = hashlib.sha256(content).hexdigest()
    assert margins.main([]) == 0
    assert illustration.path.read_bytes() == content
    assert margins.main(["--check"]) == 0
    illustration.path.write_bytes(b"<svg>changed</svg>")
    assert margins.main(["--check"]) == 1
    illustration.path.write_bytes(content)
    chapter = margins.VOL4 / "chapter" / "chapter.qmd"
    chapter.write_text(chapter.read_text().replace("seconds", "hours"))
    assert margins.main(["--check"]) == 1


def test_shared_stack_is_separate_but_unknown_figures_fail(illustration):
    chapter = margins.VOL4 / "chapter" / "chapter.qmd"
    chapter.write_text(chapter.read_text() + "\n![](margin_stack.svg)")
    assert margins.main([]) == 0
    assert margins.main(["--check"]) == 0
    chapter.write_text(chapter.read_text() + "\n![](margin_typo.svg)")
    assert margins.main(["--check"]) == 1


@pytest.mark.parametrize("options", [["--chapter", "absent"], ["--only", "margin_example", "--only", "typo"]])
def test_unknown_selectors_fail_before_writing(illustration, options):
    with pytest.raises(SystemExit) as error:
        margins.main(options)
    assert error.value.code != 0
    assert illustration.path.read_bytes() == b"<svg>editorial</svg>"
