"""When a calculation needs SciPy.

Call ``import_scipy`` when a calculation first needs a SciPy submodule. Deferring
the import lets other calculations run without SciPy. The installation hint
covers any missing module during that import. Check the original exception
for the name of the module Python could not find.
"""

from importlib import import_module
from types import ModuleType


def import_scipy(submodule: str) -> ModuleType:
    """Import ``scipy.<submodule>`` or explain how to install SciPy."""
    try:
        return import_module(f"scipy.{submodule}")
    except ModuleNotFoundError as exc:
        raise ImportError("This calculation needs SciPy. Install it with: pip install 'mlsysim[opt]'") from exc
