"""Public Python entry point for the standalone ML Systems Taxonomy.

Keep the import name stable in a source checkout, including renamed copies,
without requiring installation. Import components as mlsys_taxonomy.<name>.
"""

from pathlib import Path

# Python searches this directory for mlsys_taxonomy.<component>.
__path__ = [str(Path(__file__).resolve().with_name("src"))]
if __spec__ is not None:
    __spec__.submodule_search_locations = __path__

if __name__ == "__main__":
    from mlsys_taxonomy.cli import main

    raise SystemExit(main())
