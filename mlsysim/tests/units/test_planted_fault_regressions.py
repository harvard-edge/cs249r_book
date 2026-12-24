"""Formatter behavior checks with expected strings worked out by hand."""

import ast
import importlib
import inspect
import pkgutil

import pytest

from mlsysim.core.units import Q_
from mlsysim.fmt import assert_qty_close, fmt_power_rate, fmt_range

fmt_package = importlib.import_module("mlsysim.fmt")


def test_every_fmt_function_is_exported_from_the_fmt_package():
    """Each fmt_ function defined in a formatter module is in the package export list and star-importable."""
    defined = {}
    for info in pkgutil.iter_modules(fmt_package.__path__):
        module = importlib.import_module(f"mlsysim.fmt.{info.name}")
        for name, obj in vars(module).items():
            if name.startswith("fmt_") and inspect.isfunction(obj) and obj.__module__ == module.__name__:
                defined[name] = obj
    assert defined, "expected fmt_ functions under mlsysim.fmt"
    missing = sorted(name for name in defined if name not in fmt_package.__all__)
    assert missing == []
    namespace = {}
    exec("from mlsysim.fmt import *", namespace)
    assert all(namespace[name] is defined[name] for name in defined)


def test_power_rate_keeps_an_explicit_precision_and_trims_only_in_auto_mode():
    """An explicit precision is printed as asked; automatic precision drops a spurious '.0'."""
    rate = Q_(153.016, "W/s")
    # 153.016 rounded to one decimal is 153.0; the caller asked for that decimal.
    assert fmt_power_rate(rate, precision=1) == "153.0 W/s"
    # Rounded to two decimals it is 153.02.
    assert fmt_power_rate(rate, precision=2) == "153.02 W/s"
    # With no precision the shortest faithful display is the integer 153.
    assert fmt_power_rate(rate) == "153 W/s"


def test_assert_qty_close_compares_the_difference_to_the_tolerance():
    """Equal quantities pass; a 1% difference fails the default one-part-per-billion tolerance."""
    assert_qty_close(Q_(100, "m"), Q_(100, "m"), "m")
    # 100 m equals 0.1 km: the comparison happens in the display unit.
    assert_qty_close(Q_(0.1, "km"), Q_(100, "m"), "m")
    with pytest.raises(ValueError):
        assert_qty_close(Q_(101, "m"), Q_(100, "m"), "m")
    # |101 - 100| = 1 m is within an absolute tolerance of 2 m.
    assert_qty_close(Q_(101, "m"), Q_(100, "m"), "m", abs_tol=2)


def test_fmt_range_groups_thousands_by_default():
    """Both endpoints carry comma grouping unless the caller turns it off, joined by an en-dash."""
    assert fmt_range(1234, 5678, precision=0) == "1,234\u20135,678"
    assert fmt_range(1992, 1993, precision=0, commas=False) == "1992\u20131993"


def test_fmt_package_export_list_names_everything_it_imports_from_its_modules():
    """Each name mlsysim.fmt imports from its own modules, helper tables included, is in its export list."""
    tree = ast.parse(open(fmt_package.__file__, encoding="utf-8").read())
    imported = [
        alias.asname or alias.name
        for node in tree.body
        if isinstance(node, ast.ImportFrom) and node.level == 1
        for alias in node.names
    ]
    assert imported, "expected relative imports in mlsysim/fmt/__init__.py"
    missing = sorted(name for name in imported if name not in fmt_package.__all__)
    assert missing == []
