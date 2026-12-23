"""Tests for ``figures --scope data-provenance`` and the command that seals datasets."""

import json
import re

import pytest
from dataset_repo import CHAPTER_PATH, DATASET, DATASET_PATH, Repo

from binder.cli.core.catalog import get_check_catalog
from binder.tools.scripts.seal_datasets import Refused, seal
from binder.topics.check import run_check
from binder.topics.datasets.cell_provenance import CHECK as CELLS
from binder.topics.datasets.data_provenance import CHECK, find_across
from binder.topics.datasets.manifest import MANIFEST, SEAL, SEAL_DATA

REASON = "Initial admission of checked Table 2 benchmark rows"


def opens(url):
    return ""


def seal_all(repo, **options):
    return seal(repo.books, **{"rows_too": True, "reason": REASON, "check_url": opens, **options})


@pytest.fixture
def repo(tmp_path):
    """A repository whose dataset is sealed."""
    repo = Repo(tmp_path)
    seal_all(repo)
    return repo


def findings(repo, *paths):
    return [(page.path, found.line, found.code) for page, found in find_across(repo.pages(*paths))]


def codes(repo, *paths):
    return {code for _, _, code in findings(repo, *paths)} - {"series_manifest_drift"}


def test_a_complete_dataset_passes(repo):
    assert findings(repo) == []


# Text in the dataset, what replaces it, the line reported, and the code.
# fmt: off
HEADER_AND_ROWS = [
    ("# Figures: vol1:fig-demo-curve\n", "", 1, "series_missing_figures"),
    ("# Source: Demo et al. (2025), Benchmarking Systems (@demo2025paper)\n", "", 1, "series_missing_source"),
    ("# Locator: Table 2, p. 4\n", "", 1, "series_missing_locator"),
    ("# URL: https://arxiv.org/abs/2501.00001\n", "", 1, "series_missing_url"),
    ("# License: CC-BY-4.0\n", "", 1, "series_missing_license"),
    ("# Verified: 2026-10-15\n", "", 1, "series_missing_verified"),
    (re.search(r"# Epistemic.*\n", DATASET).group(), "", 1, "series_missing_epistemic"),
    (re.search(r"# Method.*\n", DATASET).group(), "", 1, "series_missing_method"),
    (re.search(r"(?s)# Columns.*?(?=# Notes)", DATASET).group(), "", 1, "series_missing_columns"),
    ("(@demo2025paper)", "(2025)", 2, "series_missing_citekey"),
    ("@demo2025paper", "@missing2099cite", 2, "series_unresolved_citekey"),
    ("Benchmarking Systems (", "TODO (", 2, "series_placeholder_metadata"),
    ("Table 2, p. 4", "table", 3, "series_vacuous_metadata"),
    ("https://arxiv.org/abs/2501.00001", "ftp://arxiv.org", 4, "series_invalid_url"),
    ("https://arxiv.org/abs/2501.00001", "https://example.com/x", 4, "series_placeholder_metadata"),
    ("CC-BY-4.0", "TBD", 5, "series_placeholder_metadata"),
    ("2026-10-15", "Oct 2026", 6, "series_invalid_verified"),
    ("2026-10-15", "2099-01-01", 6, "series_invalid_verified"),
    ("2026-10-15", "2019-01-01", 6, "series_invalid_verified"),
    ("measured (board", "empirical (board", 7, "series_invalid_epistemic"),
    (" (board-level power meter integrated over run duration)", "", 7, "series_vacuous_metadata"),
    ("transcribed (", "scraped (", 8, "series_invalid_method"),
    ("Single-node", "Genuine", 16, "series_banned_reassurance_word"),
    ("# Notes:", "# Upstream-SHA256: deadbeef\n# Notes:", 16, "series_invalid_sha256"),
    ("#   step: integer [step] — B", "#   step B", 11, "series_invalid_column_spec"),
    ("step: integer", "step: float", 11, "series_invalid_column_spec"),
    ("number [ms]", "number [unit]", 12, "series_placeholder_metadata"),
    ("Median request latency", "latency ms", 12, "series_vacuous_metadata"),
    ("step,latency_ms,", "latency_ms,step,", 10, "series_column_mismatch"),
    ("1,12.5", "1.5,12.5", 18, "series_column_type_mismatch"),
    ("2026-01-15", "2026-13-15", 18, "series_column_type_mismatch"),
    ("1,12.5", "1,nan", 18, "series_column_type_mismatch"),
    ("True", "yes", 18, "series_column_type_mismatch"),
    (DATASET[DATASET.index("1,12.5"):], "", 17, "series_empty_rows"),
    ("step,latency_ms,model_tag", "step,step,model_tag", 17, "series_empty_rows"),
    ("2026-02-20", "2026-02-20,extra", 19, "series_ragged_row"),
    ("vol1:fig-demo-curve", "fig-demo-curve", 1, "series_unresolved_figure_target"),
    ("vol1:fig-demo-curve", "vol1:fig-gone", 1, "series_unresolved_figure_target"),
    ("vol1:fig-demo-curve", "auxiliary (README.md)", 1, "series_unresolved_figure_target"),
    ("vol1:fig-demo-curve", "auxiliary (slides/other.py)", 1, "series_unresolved_figure_target"),
    ("# Notes:", "# Generator: python3 binder/gone.py\n# Notes:", 16, "series_missing_generator_script"),
    ("# Notes:", "# Generator: python3 slides/other.py --x\n# Notes:", 16, "series_missing_generator_script"),
    ("# Notes:", "# Generator: python3 slides/writer.py --x\n# Notes:", None, None),
]
# fmt: on


@pytest.mark.parametrize("old, new, line, code", HEADER_AND_ROWS)
def test_header_and_rows(repo, old, new, line, code):
    repo.write("README.md", "demo.csv")
    repo.write("slides/other.py", "print('hello')")
    repo.write("slides/writer.py", "OUT = 'data/demo.csv'")
    repo.change(old, new)
    found = findings(repo, DATASET_PATH)
    if code is None:
        assert {c for _, _, c in found} == {"series_manifest_drift"}
    else:
        assert (DATASET_PATH, line, code) in found


def test_notes_may_replace_computation_but_one_must_say_something(repo):
    computation = re.search(r"# Computation.*\n", DATASET).group()
    repo.change(computation, "")
    assert codes(repo) == set()
    repo.change("Single-node baseline measurements on reference hardware.", "Short.")
    assert codes(repo) == {"series_vacuous_metadata"}
    repo.change("# Notes: Short.\n", "")
    assert codes(repo) == {"series_missing_computation_or_notes"}


def test_an_empty_column_is_reported(repo):
    repo.change("demo-small", "")
    repo.change("demo-large", "")
    assert codes(repo) == {"series_empty_column"}


def test_rows_may_cite_works_too(repo):
    repo.change("model_tag", "source_key")
    repo.change("demo-small", "demo2025paper")
    repo.change("demo-large", "@demo2025paper; gone2020x")
    assert (DATASET_PATH, 19, "series_unresolved_citekey") in findings(repo, DATASET_PATH)


def test_a_script_that_moved_is_found_under_its_new_path(repo):
    old = "binder/tools/scripts/extract_epoch_sustainability_data.py"
    repo.change("# Notes:", f"# Generator: python3 {old} --download\n# Notes:")
    assert codes(repo) == {"series_missing_generator_script"}
    repo.write("books/shared/scripts/extract_epoch_sustainability_data.py", "demo.csv")
    assert codes(repo) == set()


def test_cited_works_must_be_checked_and_unchanged(repo):
    repo.change("Benchmarking", "Invented", path="bibs/references.bib")
    assert codes(repo) == {"series_unverified_citekey"}
    repo.record(status="pending")
    assert codes(repo) == {"series_unverified_citekey"}


# Code added to the chapter, and the code reported for it.
CHAPTER_CODE = [
    ('df = pd.read_csv("x.csv")', "qmd_bypass_series_loader"),
    ("rows = csv.reader(file)", "qmd_bypass_series_loader"),
    ('file = open("x.csv")', "qmd_bypass_series_loader"),
    ("# df = pd.read_csv(x)", None),
    ("rows = load_series(name)", "qmd_dynamic_load_series"),
    ("def load_series(name):", None),
    ('rows = load_series("vol1/gone.csv")', "missing_figure_series"),
    ('rows = load_series("slides/deck.csv")', "stray_chapter_dataset"),
    ('rows = load_series("data/demo.csv")', None),
]


@pytest.mark.parametrize("code_line, expected", CHAPTER_CODE)
def test_how_a_chapter_reads_data(repo, code_line, expected):
    repo.write("slides/deck.csv", "x\n1\n")
    chapter = repo.books / CHAPTER_PATH
    text = chapter.read_text(encoding="utf-8")
    chapter.write_text(f"{text}\n```{{python}}\n{code_line}\n```\n", encoding="utf-8")
    line = text.count("\n") + 3
    assert findings(repo) == ([(CHAPTER_PATH, line, expected)] if expected else [])


def test_a_dataset_lists_every_figure_that_uses_it(repo):
    other = '::: {#fig-other}\n```{python}\nload_series("data/demo.csv")\n```\n:::\n'
    repo.write(f"books/{CHAPTER_PATH}", (repo.books / CHAPTER_PATH).read_text() + other)
    assert codes(repo) == {"series_unlisted_figure_consumer"}
    drawing = "% Source: books/vol1/01_intro/data/demo.csv\n"
    repo.write("books/vol1/02_next/02_next.qmd", f"# Next {{#sec-next}}\n\n{drawing}")
    found = findings(repo, "vol1/02_next/02_next.qmd")
    assert found == [("vol1/02_next/02_next.qmd", 3, "series_unlisted_figure_consumer")]


def test_data_belongs_in_a_data_folder(repo):
    for path in ("vol1/01_intro/loose.csv", "vol1/01_intro/data/rows.parquet"):
        repo.write(f"books/{path}", "x\n1\n")
        assert findings(repo, path) == [(path, 1, "stray_chapter_dataset")]
    repo.write("books/vol1/01_intro/01_intro_files/loose.csv", "x\n")  # made by a build
    assert findings(repo, "vol1/01_intro/01_intro_files/loose.csv") == []


def test_checking_a_chapter_also_checks_the_datasets_it_reads(repo):
    repo.change("CC-BY-4.0", "TBD")
    assert codes(repo, CHAPTER_PATH) == {"series_placeholder_metadata"}


def test_differences_from_the_record(repo):
    record = repo.books / MANIFEST
    before = record.read_bytes()
    assert drift_advice(repo, "Table 2, p. 4", "Table 2, page 4").endswith(SEAL)
    assert drift_advice(repo, "12.5", "13.5").endswith(SEAL_DATA)
    repo.write("books/vol1/01_intro/data/new.csv", DATASET)
    assert ("vol1/01_intro/data/new.csv", 1, "series_manifest_unsealed") in findings(repo)
    (repo.books / "vol1/01_intro/data/new.csv").unlink()
    (repo.books / DATASET_PATH).rename(repo.books / "vol1/01_intro/data/moved.csv")
    assert (MANIFEST, 1, "series_manifest_orphan") in findings(repo)
    assert record.read_bytes() == before, "a check never seals"
    for damaged in ("{", "[]", '{"resources": [1]}'):
        record.write_text(damaged, encoding="utf-8")
        assert (MANIFEST, 1, "series_manifest_missing") in findings(repo)


def drift_advice(repo, old, new):
    repo.change(old, new)
    found = [f for _, f in find_across(repo.pages()) if f.code == "series_manifest_drift"]
    assert len(found) == 1
    return found[0].suggestion


def test_output_of_the_epoch_script_must_match_its_receipt(repo):
    receipt = "books/vol2/15_sustainable_ai/data/epoch_sustainability_manifest.json"
    output = {"repo_relative_path": f"books/{DATASET_PATH}", "sha256": "0" * 64}
    repo.write(receipt, json.dumps({"outputs": {"demo": output}}))
    assert codes(repo) == {"series_receipt_mismatch"}


def test_seal_accepts_only_changes_it_was_told_about(tmp_path):
    repo = Repo(tmp_path)
    with pytest.raises(Refused, match="--seal-data is needed"):
        seal_all(repo, rows_too=False)
    record = json.loads(seal_all(repo).read_text(encoding="utf-8"))
    assert record["resources"][0]["path"] == DATASET_PATH
    assert record["resources"][0]["custom"]["row_count"] == 2

    repo.change("Table 2, p. 4", "Table 2, page 4")
    seal_all(repo, rows_too=False)
    assert findings(repo) == []

    repo.change("12.5", "99.9")
    with pytest.raises(Refused, match="--seal-data is needed"):
        seal_all(repo, rows_too=False)
    for reason in ("fix", "TODO say where this came from", "the genuine rows from the paper"):
        with pytest.raises(Refused, match="--reason"):
            seal_all(repo, reason=reason)
    with pytest.raises(Refused, match="does not open: HTTP 404"):
        seal_all(repo, check_url=lambda url: "HTTP 404")

    repo.change("CC-BY-4.0", "TBD")
    with pytest.raises(Refused, match="series_placeholder_metadata"):
        seal_all(repo)


def test_seal_refuses_a_figure_that_does_not_account_for_its_numbers(repo):
    repo.change("# Provenance: measured", "# measured", path=f"books/{CHAPTER_PATH}")
    with pytest.raises(Refused, match="figure_missing_cell_provenance"):
        seal_all(repo)


def test_a_damaged_file_is_reported_and_does_not_stop_the_command(repo):
    (repo.books / DATASET_PATH).write_bytes(b"\xff\xfe")
    result = run_check(
        CHECK,
        [repo.books / DATASET_PATH],
        read_text=lambda file: "",
        display_path=lambda file: DATASET_PATH,
    )
    assert [issue.code for issue in result.issues] == ["checker_error"]


def test_the_catalog_explains_every_code():
    documented = {error.code for error in get_check_catalog().get_group("figures").error_codes}
    folder = CHECK.find_across.__globals__["__file__"].rsplit("/", 1)[0]
    used = set()
    for name in ("header", "columns", "citations", "links", "chapters", "manifest"):
        with open(f"{folder}/{name}.py", encoding="utf-8") as file:
            used |= set(re.findall(r'"((?:series|qmd|stray|missing)_\w+)"', file.read()))
    assert len(used) > 30 and used <= documented
    assert CELLS.group == CHECK.group == "figures"
