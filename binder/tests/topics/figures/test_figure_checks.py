"""Each figure and image check, on text that breaks its rule and text that follows it."""

import pytest

from binder.topics import figures
from binder.topics.check import Page

CHECK_BY_NAME = {check.name: check for check in figures.CHECKS}
PNG = (
    b"\x89PNG\r\n\x1a\n\0\0\0\rIHDR\0\0\0\1\0\0\0\1\x08\0\0\0\0:~\x9bU"
    b"\0\0\0\nIDATx\x9cc`\0\0\0\2\0\1H\xaf\xa4q\0\0\0\0IEND\xaeB`\x82"
)


def margin(*lines, fence=":::"):
    """A margin column that holds ``lines``."""
    return "\n".join([f"{fence} {{.column-margin}}", *lines, fence, ""])


def cell(*options):
    """A code cell with ``#|`` options."""
    return "\n".join(["```{python}", *(f"#| {option}" for option in options), "x = 1", "```", ""])


GAP = "Text.\n" * 40
FLOAT = "::: {#fig-a}\n:::\n"
CODE = "```{python}\n" + "x = 1\n" * 40 + "```\n"

# name: (check, text, the (line, code) pairs it must report)
CASES = {
    "nothing": ("captions", "::: {#fig-a}\n:::\n", [(1, "incomplete_figure")]),
    "no alt text": ("captions", '::: {#fig-a fig-cap="C"}\n:::\n', [(1, "incomplete_figure")]),
    "both": ("captions", '::: {#fig-a fig-cap="C" fig-alt="A"}\n:::\n', []),
    "image text is a caption": ("captions", '![C](a.svg){#fig-a fig-alt="A"}\n', []),
    "cell without alt text": (
        "captions", "Text\n" + cell("label: fig-a", "fig-cap: C"), [(2, "incomplete_figure")]),
    "cell with both": ("captions", cell("label: fig-a", "fig-cap: C", "fig-alt: A"), []),
    "no title": ("caption-heads", 'fig-cap="Plain"\n', [(1, "caption_head_missing_bold")]),
    "colon in title": ("caption-heads", 'fig-cap="**T:** Text"\n', [(1, "caption_head_separator")]),
    "stop in title": (
        "caption-heads", ": **T.**: Text {#tbl-a}\n", [(1, "caption_head_terminal_punctuation")]),
    "lowercase text": (
        "caption-heads", cell('lst-cap: "**T**: text"'), [(2, "caption_body_lowercase_after_colon")]),
    "sentence-case title": (
        "caption-heads", 'fig-cap="**Paged memory**: Text."\n', [(1, "caption_head_case")]),
    "letter label in title": (
        "caption-heads", ": **Results for Group A**: Text. {#tbl-a}\n", []),
    "bold in text": ("caption-heads", 'tbl-cap="**T**: A **b**"\n', [(1, "caption_body_extra_bold")]),
    "good caption": ("caption-heads", 'fig-cap="**T**\\index{T}: Text."\n', []),
    "caption in a code block": ("caption-heads", '```\nfig-cap="Plain"\n```\n', []),
    "labeled image": ("div-syntax", "![C](a.svg){#fig-a}\n", [(1, "markdown_image_fig")]),
    "caption option": ("div-syntax", cell("fig-cap: C"), [(2, "chunk_fig_option")]),
    "figure div": ("div-syntax", "::: {#fig-a}\n![](a.svg)\n:::\n", []),
    "bare image": ("label-required", "![](a.svg)\n", [(1, "figure_missing_label")]),
    "image after a figure": (
        "label-required", "::: {#fig-a}\n:::\n![](a.svg)\n", [(3, "figure_missing_label")]),
    "image in a figure": ("label-required", "::: {#fig-a}\n::: {.x}\n![](a.svg)\n:::\n:::\n", []),
    "image in a callout": ("label-required", "::: {.callout-note}\n![](a.svg)\n:::\n", []),
    "image in the margin": ("label-required", margin("![](a.svg)"), []),
    "cover": ("label-required", "![](images/png/cover_intro.png)\n", []),
    "no margin caption": (
        "margin-caption-required", margin("![](a.svg)"), [(1, "margin_figure_missing_caption")]),
    "bold margin caption": (
        "margin-caption-required", margin("![](a.svg)", "**B**"),
        [(1, "margin_figure_missing_caption")]),
    "margin caption above": (
        "margin-caption-required", margin("*C.*", "![](a.svg)"),
        [(2, "margin_figure_caption_above_image")]),
    "margin caption below": (
        "margin-caption-required", margin("![](a.svg)", "", "*C.*", fence="::::"), []),
    "architecture stack": ("margin-caption-required", margin("![](margin_stack.svg)"), []),
    "margin text": ("margin-caption-required", margin("Text"), []),
    "never cited": ("flow", FLOAT, [(1, "orphan_float")]),
    "cited only by itself": (
        "flow", "::: {#fig-a}\nSee @fig-a.\n:::\n", [(1, "orphan_float")]),
    "late": ("flow", "@fig-a\n" + GAP + FLOAT, [(42, "late_float")]),
    "early": ("flow", FLOAT + GAP + "@fig-a\n", [(1, "early_float")]),
    "close": ("flow", "@Fig-a\n" + FLOAT, []),
    "late but cited again": ("flow", "@fig-a\n" + GAP + "@fig-a\n" + FLOAT, []),
    "only code between": ("flow", "@fig-a\n" + CODE + FLOAT, []),
    "not on disk": ("files", "![](no.svg) ![](no/a.svg)\n", []),
    "folder with other capitals": (
        "files", "![](Images/a.svg)\n", [(1, "image_case_mismatch")]),
    "other capitals": ("files", "![](images/A.svg)\n", [(1, "image_case_mismatch")]),
    "on disk": ("files", "![](images/a.svg) ![](/vol1/ch/images/a.svg) ![](https://x.y/a.png)", []),
    "missing": ("missing", '![](no.pdf)\n<img src="/no.png">\n', [
        (1, "missing_image_file"), (2, "missing_image_file")]),
    "present or not local": (
        "missing", '![](images/a.svg "Title")\n![](data:x)\n```\n![](no.svg)\n```\n', []),
    "from the repository root": ("missing", "![](/root.svg)\n", []),
    "web image": ("external", "![a](a.svg) ![b](https://x.y/b.png)\n", [(1, "external-image")]),
    "web link": ("external", "[a](https://x.y/b.png) ![](a.svg)\n", []),
}  # fmt: skip

# name: (check, file name, contents, the (line, code) pairs it must report)
FILE_CASES = {
    "png": ("formats", "a.png", PNG, []),
    "png named jpg": ("formats", "a.jpg", PNG, [(0, "image-format")]),
    "not an image": ("formats", "a.gif", b"text", [(0, "image-format")]),
    "good svg": ("svg-xml", "a.svg", b"<svg>\n<text>a &amp; b</text></svg>", []),
    "bare ampersand": ("svg-xml", "a.svg", b"<svg>\n<text>a & b</text></svg>", [
        (2, "svg_xml_error")]),
}  # fmt: skip


def found(name, page):
    return sorted((finding.line, finding.code) for finding in CHECK_BY_NAME[name].find(page))


@pytest.fixture
def chapter(tmp_path):
    """The path of a chapter that has the image ``images/a.svg``."""
    folder = tmp_path / "books" / "vol1" / "ch"
    (folder / "images").mkdir(parents=True)
    (folder / "images" / "a.svg").write_text("<svg/>")
    (tmp_path / "root.svg").write_text("<svg/>")
    return folder / "ch.qmd"


@pytest.mark.parametrize("name, text, expected", CASES.values(), ids=CASES)
def test_pages(name, text, expected, chapter):
    assert found(name, Page("vol1/ch/ch.qmd", text, chapter)) == expected


@pytest.mark.parametrize("name, file, contents, expected", FILE_CASES.values(), ids=FILE_CASES)
def test_image_files(name, file, contents, expected, tmp_path):
    path = tmp_path / file
    path.write_bytes(contents)
    assert file.endswith(CHECK_BY_NAME[name].suffix)
    assert found(name, Page(file, "", path)) == expected


def test_the_folders_above_the_book_may_have_any_capitals(chapter):
    """macOS opens ``~/github`` and ``~/GitHub`` alike, so only the image's own path counts."""
    page = Page("vol1/ch/ch.qmd", "![](images/a.svg)", chapter)
    upper = chapter.parents[3] / "BOOKS" / "vol1" / "ch" / "ch.qmd"
    if upper.parent.exists():  # the disk ignores capitals
        page = Page(page.path, page.text, upper)
    assert found("files", page) == []


def test_generated_images_are_not_checked():
    for name in ("formats", "svg-xml"):
        check = CHECK_BY_NAME[name]
        assert check.applies_to("vol1/ch/images/a.svg")
        assert not check.applies_to("_build/html/a.svg")
        assert not check.applies_to("vol1/ch/ch_files/mediabag/a.svg")


def test_every_check_has_a_failing_and_a_passing_case():
    cases = [(case[0], case[-1]) for case in (*CASES.values(), *FILE_CASES.values())]
    failing = {name for name, expected in cases if expected}
    passing = {name for name, expected in cases if not expected}
    own_file = {"print-scale", "explore-bindings"}
    assert failing == passing == CHECK_BY_NAME.keys() - own_file
