"""Preview or apply a draft correction with the full textbook graph.

Usage: python3 taxonomy/scripts/review_taxonomy.py REVIEW.json OUTPUT_DIR [--apply]
The output retains the original and candidate files for recovery.
"""

import argparse
from pathlib import Path
import shutil
import sys

_TAXONOMY_DIR = Path(__file__).resolve().parents[1]
if str(_TAXONOMY_DIR) not in sys.path:
    sys.path.insert(0, str(_TAXONOMY_DIR))
from mlsys_taxonomy import review  # noqa: E402

ROOT = _TAXONOMY_DIR.parent
# Keep the helpers used by existing taxonomy callers and recovery tests.
FILES = review.FILES
install = review.install
prepare = review.prepare
schema = review.provenance


def book_graph(stage: Path) -> dict:
    """Resolve book paths in the checkout before adapting them to the candidate."""
    from mlsys_taxonomy.book.concept_graph import load_graph

    graph = load_graph(ROOT)
    (stage / "books").symlink_to(ROOT / "books", target_is_directory=True)
    alignment = Path("taxonomy/mlsysbook-alignment.yml")
    shutil.copyfile(ROOT / alignment, stage / alignment)
    for chapter in graph["chapters"].values():
        chapter["source"] = stage / chapter["source"].relative_to(ROOT)
    return graph


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    review.add_arguments(parser)
    review.run_review(ROOT / "taxonomy", parser.parse_args(), book_graph=book_graph)


if __name__ == "__main__":
    main()
