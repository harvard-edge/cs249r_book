"""A small repository with one chapter, one dataset, and one cited work."""

import json

from binder.cli.core.bib_parser import compute_entry_hash
from binder.topics.check import Page

ENTRY = """@inproceedings{demo2025paper,
  title = {Benchmarking Systems},
  author = {Demo, Alice},
  year = {2025}
}
"""

DATASET = """\
# Figures: vol1:fig-demo-curve
# Source: Demo et al. (2025), Benchmarking Systems (@demo2025paper)
# Locator: Table 2, p. 4
# URL: https://arxiv.org/abs/2501.00001
# License: CC-BY-4.0
# Verified: 2026-10-15
# Epistemic: measured (board-level power meter integrated over run duration)
# Method: transcribed (manual extraction of Table 2 rows)
# Computation: Median latency and convergence columns copied for two checkpoints.
# Columns:
#   step: integer [step] — Benchmark iteration index
#   latency_ms: number [ms] — Median request latency
#   model_tag: string [identifier] — Model checkpoint identifier
#   converged: boolean [flag] — Whether run reached target accuracy
#   run_date: date [ISO-8601 date] — Benchmark execution date
# Notes: Single-node baseline measurements on reference hardware.
step,latency_ms,model_tag,converged,run_date
1,12.5,demo-small,True,2026-01-15
2,24.0,demo-large,False,2026-02-20
"""

CHAPTER = """\
# Intro {#sec-intro}

::: {#fig-demo-curve fig-cap="**Demo**: Text." fig-alt="Line chart."}
```{python}
# Provenance: measured latency rows from vol1/01_intro/data/demo.csv (@demo2025paper).
rows = load_series("vol1/01_intro/data/demo.csv").entries
```
:::
"""

CHAPTER_PATH = "vol1/01_intro/01_intro.qmd"
DATASET_PATH = "vol1/01_intro/data/demo.csv"


class Repo:
    """The repository, with helpers to change it and to read its pages."""

    def __init__(self, root):
        self.root, self.books = root, root / "books"
        self.write("bibs/references.bib", ENTRY)
        self.record(entry_hash=compute_entry_hash(ENTRY), status="verified")
        self.write(f"books/{CHAPTER_PATH}", CHAPTER)
        self.write(f"books/{DATASET_PATH}", DATASET)

    def record(self, **fields):
        """Write what is known about the cited work."""
        self.write("bibs/manifest.json", json.dumps({"demo2025paper": fields}))

    def write(self, path, text):
        """Write a file, and return where it is."""
        file = self.root / path
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(text, encoding="utf-8")
        return file

    def change(self, old, new, path=f"books/{DATASET_PATH}"):
        """Replace text that must be in a file."""
        text = (self.root / path).read_text(encoding="utf-8")
        assert old in text
        self.write(path, text.replace(old, new))

    def pages(self, *paths):
        """Return the given pages, or every page in the book."""
        files = [self.books / path for path in paths] or sorted(self.books.rglob("vol*/**/*.*"))
        return [Page(f.relative_to(self.books).as_posix(), "", f) for f in files if f.is_file()]
