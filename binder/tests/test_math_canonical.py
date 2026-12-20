from binder.cli.checks.math_canonical import audit


def test_math_canonical_flags_manual_fmt_string_assembly(tmp_path):
    chapter = tmp_path / "chapter.qmd"
    chapter.write_text(
        """
```{python}
from mlsysim.fmt import fmt, fmt_int

class BadFormatting:
    cost_str = "\\\\$" + str(fmt(10, precision=0))
    size_str = fmt(10, precision=0) + "K"
    rate_str = "$" + fmt_int(10)
```
""",
        encoding="utf-8",
    )

    issues = audit([chapter])

    manual_issues = [
        issue for issue in issues if issue.code == "manual_fmt_string_assembly"
    ]
    assert len(manual_issues) == 3


def test_math_canonical_allows_fmt_prefix_suffix(tmp_path):
    chapter = tmp_path / "chapter.qmd"
    chapter.write_text(
        """
```{python}
from mlsysim.fmt import fmt, fmt_int

class GoodFormatting:
    cost_str = fmt(10, precision=0, prefix="$", suffix="K")
    size_str = fmt(10, precision=0, suffix="K")
    count_str = fmt_int(10, prefix="$")
```
""",
        encoding="utf-8",
    )

    issues = audit([chapter])

    assert not [
        issue for issue in issues if issue.code == "manual_fmt_string_assembly"
    ]


def test_math_canonical_flags_manual_markdownstr_math(tmp_path):
    chapter = tmp_path / "chapter.qmd"
    chapter.write_text(
        """
```{python}
from mlsysim.fmt import MarkdownStr

class BadMath:
    inline_math = MarkdownStr(f"$x={1}$")
    display_eq = MarkdownStr(f"$$x={1}$$")
```
""",
        encoding="utf-8",
    )

    issues = audit([chapter])

    math_issues = [
        issue for issue in issues if issue.code == "manual_markdownstr_math"
    ]
    assert len(math_issues) == 2
    assert "fmt_math" in math_issues[0].message
    assert "fmt_display_math" in math_issues[1].message


def test_math_canonical_allows_fmt_math_helpers(tmp_path):
    chapter = tmp_path / "chapter.qmd"
    chapter.write_text(
        """
```{python}
from mlsysim.fmt import fmt_math, fmt_display_math

class GoodMath:
    inline_math = fmt_math(f"x={1}")
    display_eq = fmt_display_math(f"x={1}")
```
""",
        encoding="utf-8",
    )

    issues = audit([chapter])

    assert not [
        issue for issue in issues if issue.code == "manual_markdownstr_math"
    ]


def test_math_canonical_allows_typed_range_helpers(tmp_path):
    chapter = tmp_path / "chapter.qmd"
    chapter.write_text(
        """
```{python}
from mlsysim.fmt import fmt_usd_range

class GoodFormatting:
    cost_str = fmt_usd_range(25000, 30000, repeat_symbol=False)
```
""",
        encoding="utf-8",
    )

    issues = audit([chapter])

    assert not [
        issue for issue in issues if issue.code == "noncanonical_str_assign"
    ]


def test_math_canonical_allows_rounded_quantity_helper(tmp_path):
    chapter = tmp_path / "chapter.qmd"
    chapter.write_text(
        """
```{python}
from mlsysim.fmt import fmt_qty_int

class GoodFormatting:
    memory_str = fmt_qty_int(memory, GB, commas=False)
```
""",
        encoding="utf-8",
    )

    issues = audit([chapter])

    assert not [
        issue for issue in issues if issue.code == "noncanonical_str_assign"
    ]


def test_math_canonical_allows_domain_formatters(tmp_path):
    chapter = tmp_path / "chapter.qmd"
    chapter.write_text(
        """
```{python}
from mlsysim.fmt import fmt_area, fmt_flop_rate, fmt_heat_flux, fmt_params, fmt_water_rate

class GoodFormatting:
    peak_str = fmt_flop_rate(peak, unit=TFLOP / second, precision=0)
    params_str = fmt_params(params, scale="B", precision=1)
    water_str = fmt_water_rate(water, precision=0)
    area_str = fmt_area(area, unit=ureg.millimeter**2)
    heat_flux_str = fmt_heat_flux(flux, unit=watt / (ureg.centimeter**2))
```
""",
        encoding="utf-8",
    )

    issues = audit([chapter])

    assert not [
        issue for issue in issues if issue.code == "noncanonical_str_assign"
    ]


def test_star_import_does_not_excuse_unexported_helper(tmp_path):
    """`from mlsysim import *` must not be treated as providing a helper the
    package does not actually export.

    Regression guard for star-import allowlist: must not excuse helpers that
    mlsysim does not actually export (such as sci_latex, which lives in
    mlsysim.fmt but is not exported in mlsysim.__all__).
    """
    chapter = tmp_path / "chapter.qmd"
    chapter.write_text(
        """
```{python}
from mlsysim import *
from mlsysim.core.units import *
from mlsysim import Platforms

class Scale:
    ram_str = sci_latex(1e9)
```
""",
        encoding="utf-8",
    )

    issues = audit([chapter])

    missing = [i for i in issues if i.code == "missing_fmt_import"]
    assert len(missing) == 1
    assert "sci_latex" in missing[0].message


def test_star_import_still_excuses_genuinely_exported_helper(tmp_path):
    """The tightened set must not create false positives: a helper mlsysim
    really does export stays excused by the star import."""
    chapter = tmp_path / "chapter.qmd"
    chapter.write_text(
        """
```{python}
from mlsysim import *

class Scale:
    count_str = fmt_count(1024, label="GPU")
    memory_str = fmt_memory(80, unit=None)
```
""",
        encoding="utf-8",
    )

    issues = audit([chapter])

    assert [i for i in issues if i.code == "missing_fmt_import"] == []


def test_parenthesized_import_counts_fmt_itself(tmp_path):
    """`fmt` imported inside a parenthesized `from mlsysim.fmt import (...)`
    is the formatter, not the module name (2026-12-20 regression)."""
    chapter = tmp_path / "chapter.qmd"
    chapter.write_text(
        """
```{python}
from mlsysim.fmt import (
    fmt_int,
    fmt,
)

class Scale:
    ratio_str = fmt(1.25, precision=2, commas=False)
```
""",
        encoding="utf-8",
    )

    issues = audit([chapter])

    assert not [i for i in issues if i.code == "missing_fmt_import"]


def _missing_fmt(tmp_path, cell):
    chapter = tmp_path / "chapter.qmd"
    chapter.write_text("\n```{python}\n" + cell + "\n```\n", encoding="utf-8")
    return [i for i in audit([chapter]) if i.code == "missing_fmt_import"]


def test_import_comment_does_not_count_as_import(tmp_path):
    """A name that appears only in a comment inside the import is not bound."""
    cell = "from mlsysim.fmt import (\n    fmt_int,  # fmt is absent\n)\nvalue_str = fmt(1.25, precision=2, commas=False)"
    assert len(_missing_fmt(tmp_path, cell)) == 1


def test_aliased_import_binds_only_the_alias(tmp_path):
    """`fmt as render` binds render, so a bare fmt(...) is still missing."""
    cell = "from mlsysim.fmt import fmt as render\nvalue_str = fmt(1.25, precision=2, commas=False)"
    assert len(_missing_fmt(tmp_path, cell)) == 1


def test_commented_out_import_binds_nothing(tmp_path):
    """A whole import inside a comment does not import fmt."""
    cell = "# from mlsysim.fmt import fmt\nvalue_str = fmt(1.25, precision=2, commas=False)"
    assert len(_missing_fmt(tmp_path, cell)) == 1


def test_parenthesis_in_comment_does_not_end_import(tmp_path):
    """A `)` inside a comment does not close a parenthesized import early."""
    cell = "from mlsysim.fmt import (\n    fmt,  # fmt()\n)\nvalue_str = fmt(1.25, precision=2, commas=False)"
    assert not _missing_fmt(tmp_path, cell)


def test_commented_out_star_import_excuses_nothing(tmp_path):
    """A commented-out `from mlsysim import *` does not excuse a helper."""
    cell = "# from mlsysim import *\nvalue_str = fmt_int(3)"
    assert len(_missing_fmt(tmp_path, cell)) == 1


def test_inline_comment_is_not_a_call(tmp_path):
    """A formatter name inside a trailing comment is not a call."""
    cell = "x = 1  # from mlsysim.fmt import fmt to use fmt()"
    assert not _missing_fmt(tmp_path, cell)


def test_hash_in_string_keeps_the_import(tmp_path):
    """A `#` inside a string literal does not hide a later import."""
    cell = 'color = "#fff"; from mlsysim.fmt import fmt\nvalue_str = fmt(1.25, precision=2, commas=False)'
    assert not _missing_fmt(tmp_path, cell)


def test_comment_after_multiline_string_binds_nothing(tmp_path):
    cell = 'x = """text\n""" # from mlsysim.fmt import fmt\nfmt(1)'
    assert len(_missing_fmt(tmp_path, cell)) == 1


def test_quoted_wildcard_import_excuses_nothing(tmp_path):
    cell = 'x = "# from mlsysim import *"\nfmt_int(1)'
    assert len(_missing_fmt(tmp_path, cell)) == 1


def test_name_inside_string_is_not_a_call_or_import(tmp_path):
    cell = 'doc = """\nfmt(1)\nfrom mlsysim.fmt import fmt\n"""\nfmt(2)'
    missing = _missing_fmt(tmp_path, cell)
    assert len(missing) == 1 and missing[0].context == "fmt(2)"


def test_statement_order_on_one_line(tmp_path):
    assert len(_missing_fmt(tmp_path, "fmt(1); from mlsysim.fmt import fmt")) == 1
    assert len(_missing_fmt(tmp_path, "from mlsysim.fmt import fmt_int; fmt(1)")) == 1
    assert not _missing_fmt(tmp_path, "from mlsysim.fmt import fmt; fmt(1)")


def test_fmt_star_and_unspaced_imports_bind(tmp_path):
    assert not _missing_fmt(tmp_path, "from mlsysim.fmt import *\nfmt_int(1)")
    assert not _missing_fmt(tmp_path, "from mlsysim.fmt import( fmt )\nfmt(1)")


def test_qualified_call_is_not_a_bare_call(tmp_path):
    assert not _missing_fmt(tmp_path, "import mlsysim.fmt as f\nf.fmt_int(1)")


def test_unparseable_cell_falls_back_to_line_scan(tmp_path):
    cell = "%matplotlib inline\nfmt_int(1)"
    assert len(_missing_fmt(tmp_path, cell)) == 1


def _missing_fmt_cells(tmp_path, *cells):
    chapter = tmp_path / "chapter.qmd"
    chapter.write_text("".join("\n```{python}\n" + c + "\n```\n" for c in cells), encoding="utf-8")
    return [i for i in audit([chapter]) if i.code == "missing_fmt_import"]


def test_function_local_import_does_not_bind_later_cells(tmp_path):
    assert len(_missing_fmt_cells(tmp_path, "def f():\n    from mlsysim.fmt import fmt", "fmt(1)")) == 1


def test_class_body_import_binds_only_the_class(tmp_path):
    cell = "class C:\n    from mlsysim.fmt import fmt\n    x = fmt(1)\nfmt(2)"
    missing = _missing_fmt(tmp_path, cell)
    assert len(missing) == 1 and missing[0].context == "fmt(2)"


def test_deleted_import_is_unbound(tmp_path):
    assert len(_missing_fmt(tmp_path, "from mlsysim.fmt import fmt\ndel fmt\nfmt(1)")) == 1


def test_every_exported_formatter_is_checked(tmp_path):
    cell = "fmt_sci_qty(1)\nfmt_percent_range(1, 2)\nfmt_multiple_range(1, 2)"
    assert len(_missing_fmt(tmp_path, cell)) == 3


def test_function_body_call_is_judged_at_definition(tmp_path):
    """Conservative by design: a helper defined above the import it uses is
    flagged, including when a later cell would call it too early."""
    cells = ("def f():\n    return fmt(1)\nsize_str = f()", "from mlsysim.fmt import fmt")
    assert len(_missing_fmt_cells(tmp_path, *cells)) == 1
    assert not _missing_fmt_cells(tmp_path, "from mlsysim.fmt import fmt\ndef f():\n    return fmt(1)")


def test_later_local_import_does_not_cover_earlier_call(tmp_path):
    cell = "def label(x):\n    result = fmt(x)\n    from mlsysim.fmt import fmt\n    return result"
    assert len(_missing_fmt(tmp_path, cell)) == 1


def test_method_does_not_see_class_body_import(tmp_path):
    cell = "class Labels:\n    from mlsysim.fmt import fmt\n    def size(self, x):\n        return fmt(x)"
    assert len(_missing_fmt(tmp_path, cell)) == 1


def test_default_argument_runs_at_definition(tmp_path):
    assert len(_missing_fmt(tmp_path, "def f(x=fmt(1)):\n    return x\nfrom mlsysim.fmt import fmt")) == 1


def test_form_feed_in_comment_does_not_expose_code(tmp_path):
    assert len(_missing_fmt(tmp_path, "# comment\x0cfrom mlsysim.fmt import fmt\nfmt(1)")) == 1
    assert len(_missing_fmt(tmp_path, "# comment\u2028from mlsysim.fmt import fmt\nfmt(1)")) == 1
