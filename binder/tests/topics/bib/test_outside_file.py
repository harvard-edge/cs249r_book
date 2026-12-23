"""``check bib --path`` works on a bibliography that is not in the repository."""

from binder.topics.bib import style
from binder.topics.check import run_check

ENTRY = """@article{smith2020thing,
  author  = {Smith, John},
  title   = {A thing.},
  journal = {Proc. IEEE},
  volume  = {1},
  year    = {2020},
  pages   = {p. 1-2},
  doi     = {https://doi.org/10.1/x},
}
"""


def test_a_bibliography_outside_the_repository(tmp_path):
    file = tmp_path / "mine.bib"
    file.write_text(ENTRY)
    result = run_check(style.CHECK, [file], read_text=lambda f: f.read_text(), display_path=str)
    assert {issue.code.removeprefix("bib_style_") for issue in result.issues} == {
        "title-trailing-period",
        "journal-abbreviated",
        "pages-has-prefix",
        "pages-single-hyphen",
        "doi-with-prefix",
    }
