"""Pages are found by the name an author would type."""
from binder.cli.core.discovery import ChapterDiscovery


def test_an_appendix_is_named_apart_from_a_chapter_on_the_same_topic(tmp_path):
    chapter = tmp_path / "vol2/10_inference/10_inference.qmd"
    appendix = tmp_path / "vol2/backmatter/appendix/inference.qmd"
    for page in (chapter, appendix):
        page.parent.mkdir(parents=True)
        page.write_text("# Inference\n")
    discovery = ChapterDiscovery(tmp_path)
    assert discovery.find_chapter_file("vol2/10_inference") == chapter
    assert discovery.find_chapter_file("vol2/appendix_inference") == appendix
    assert discovery.expand_chapter_patterns(["appendix*"], volume="vol2") == ["appendix_inference"]
