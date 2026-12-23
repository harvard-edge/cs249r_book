"""Authored goal companions and evidence-section links stay distinct."""

import pytest
from mlsys_taxonomy.book.concept_graph import ConceptGraphError, sections
from mlsys_taxonomy.book.curriculum_resources import resources_for_chapter, section_resources

URL = "https://mlsysbook.ai/vol1/01_intro/01_intro.html"


def chapter(text="", **resources):
    return {
        "id": "vol1/01_intro",
        "url": URL,
        "sections": sections(text),
        "owned": ["Capacity", "Capacity planning"],
        "contract": {"explorer_graph": {"resources": resources}},
    }


def lab(path):
    return {"kind": "lab", "title": "Capacity lab", "status": "skeleton", "path": path}


def test_explicit_companions_keep_goal_key_and_readiness(tmp_path):
    (tmp_path / "lab 1.py").touch()
    ch = chapter(Capacity=[lab("lab 1.py")])
    assert resources_for_chapter(tmp_path, ch) == {
        "Capacity": [
            {
                "kind": "lab",
                "label": "Capacity lab (skeleton)",
                "url": "https://github.com/harvard-edge/cs249r_book/blob/dev/lab%201.py",
                "basis": "Linked by chapter author",
            }
        ]
    }
    assert resources_for_chapter(tmp_path, chapter()) == {}
    with pytest.raises(ConceptGraphError, match="owned"):
        resources_for_chapter(tmp_path, chapter(Other=[lab("lab 1.py")]))


@pytest.mark.parametrize("path", ["../outside", "missing", "link"])
def test_unsafe_or_missing_source_is_rejected(tmp_path, path):
    folder = tmp_path / "root"
    folder.mkdir()
    outside = tmp_path / "outside"
    outside.touch()
    (folder / "link").symlink_to(outside)
    with pytest.raises(ConceptGraphError, match="unsafe"):
        resources_for_chapter(folder, chapter(Capacity=[lab(path)]))


def test_rendered_callouts_require_local_anchors_and_outputs():
    ch = chapter("""# Intro {#sec-intro}
## Capacity {#sec-capacity}
```{python}
#| label: hidden-cell
class Budget:
    total_str = 'ten'
```
::: {#nbk-budget .callout-notebook title="Compute the budget"}
`{python} Budget.total_str`
:::
::: {#nbk-unknown .callout-notebook title="Missing output"}
`{python} Budget.missing_str`
:::
### Trade-offs {#sec-trade}
::: {#chk-review .callout-checkpoint title="Review"}
Try it.
:::
::: {#nbk-other .callout-notebook title="Cell from another section"}
`{python} Budget.total_str`
:::
```markdown
::: {#chk-quoted .callout-checkpoint title="Example syntax"}
:::
```
""")
    assert section_resources(ch) == {
        "sec-capacity": [
            {
                "kind": "lego",
                "label": "Compute the budget",
                "url": URL + "#nbk-budget",
                "basis": "In the cited section",
            }
        ],
        "sec-trade": [
            {
                "kind": "exercise",
                "label": "Checkpoint · Review",
                "url": URL + "#chk-review",
                "basis": "In the cited section",
            }
        ],
    }


@pytest.mark.parametrize(
    "question", ["**1. Try it.**", "1. **Try it.**", "**Problem 1 (Basic)**"]
)
def test_exercise_section_is_not_assigned_to_other_sections(question):
    ch = chapter(
        f"## Capacity {{#sec-capacity}}\n\n## Exercises {{#sec-practice}}\n{question} Capacity"
    )
    assert section_resources(ch) == {
        "sec-practice": [
            {
                "kind": "exercise",
                "label": "Exercises",
                "url": URL + "#sec-practice",
                "basis": "In the cited section",
            }
        ]
    }


def test_ambiguous_callout_link_is_rejected():
    checkpoint = '::: {#chk-review .callout-checkpoint title="Review"}\nTry it.\n:::\n'
    ch = chapter(
        f"## Intro {{#sec-one}}\n{checkpoint}## More {{#sec-two}}\n{checkpoint}"
    )
    with pytest.raises(ConceptGraphError, match="Ambiguous"):
        section_resources(ch)


def test_invalid_book_url_is_rejected():
    ch = chapter()
    ch["url"] = "https://mlsysbook.ai/vol1/../index.html"
    with pytest.raises(ConceptGraphError, match="URL"):
        section_resources(ch)
