"""Imports that need an optional dependency, with an error that names the extra."""

from importlib import import_module
from types import ModuleType


def import_scipy(submodule: str) -> ModuleType:
    """Import ``scipy.<submodule>`` or explain how to install SciPy."""
    try:
        return import_module(f"scipy.{submodule}")
    except ModuleNotFoundError as exc:
        raise ImportError("This calculation needs SciPy. Install it with: pip install 'mlsysim[opt]'") from exc
