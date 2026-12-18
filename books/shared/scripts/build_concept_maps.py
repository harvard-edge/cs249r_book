#!/usr/bin/env python3
"""Quarto hook for chapter concept-map viewers; no model calls at render time."""

from pathlib import Path
import sys

if __name__ == "__main__":
    root = Path(__file__).resolve().parents[3]
    sys.path.insert(0, str(root / "taxonomy"))
    from mlsys_taxonomy.book.commands import run

    raise SystemExit(0 if run(root, ["build", *sys.argv[1:]]) else 1)
