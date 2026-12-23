"""Each number, math, and unit check, on a page that breaks its rule and one that follows it."""

from types import SimpleNamespace

import pytest

from binder.cli.commands.validate import ValidateCommand
from binder.topics import math
from binder.topics.check import Page
from binder.topics.math.currency import DEFINITION

CHECK_BY_NAME = {check.name: check for check in math.CHECKS if check.find_in_repo is None}
USD_DEFINED = "dollar-denominated costs are U.S. dollars (USD)."
TIMES = "$\\times$"


def cell(*code):
    """A page with one cell. The code starts on line 2."""
    return "\n".join(["```{python}", *code, "```", ""])


def table(row):
    """A table whose first body row is on line 3."""
    return f"| A | B |\n|---|---|\n{row}\n"


# name: (check, page text, the (line, code) pairs it must report)
CASES = {
    "glued unit": ("unit-spacing", "It took 100ms to run.\n", [(1, "unit_spacing")]),
    "units in math, code, and tables": (
        "unit-spacing", "It has $4.5GB$ and `450MB` and 70B weights.\n| M | 80GB |\n", []),
    "unit in a part number": ("unit-spacing", "An NVIDIA A100-SXM4-80GB has it.\n", []),
    "every binary unit": (
        "binary-units", "4 KiB, 8 MiB, 16 GiB, and 2 TiB.\n", [(1, "binary_units")] * 4),
    "binary units in math, code, and tables": (
        "binary-units", "$320\\text{ KiB}$ and `--cache 8GiB`.\n| Host | 40 GiB |\n", []),
    "space before %": ("percent-spacing", "`{python} n_str` % more\n", [(1, "percent_spacing")]),
    "no space before %": ("percent-spacing", "`{python} n_str`% more\n", []),
    "spelled-out percentages": (
        "percent-word-before",
        "Five percent, thirty-two percent, and one hundred percent.\n",
        [(1, "percent_word_before")] * 3,
    ),
    "digits before percent": ("percent-word-before", "It is 5 percent, not a percent.\n", []),
    "% in a caption": (
        "percent-in-captions", '![](a.png){fig-cap="Uses 5%"}\n',
        [(1, "mitpress_percent_in_caption")]),
    "percent in a caption": (
        "percent-in-captions", '![](a.png){fig-cap="5 percent" width=5%}\n', []),
    "percent in a table": (
        "percent-in-tables",
        table("| 5 percent | `{python} n_str` percent |"),
        [(3, "percent_in_table")] * 2,
    ),
    "% in a table": (
        "percent-in-tables",
        "It is 5 percent.\n\n" + table("| 5% | 3 percentage points, percent of all |"),
        [],
    ),
    "% in prose": ("percent-in-prose", "It uses 98.5% of memory.\n", [(1, "percent_in_prose")]),
    "range in prose": ("percent-in-prose", "Uses 30–50% of it.\n", [(1, "percent_in_prose")]),
    "% where it belongs": (
        "percent-in-prose",
        '`5%` $5%$ "5%" [a](b%205%) {width=5%} <a style="5%">\n<!--\n5%\n-->\n: Uses 5%\n\n'
        "<style>\n5%\n</style>\n\n" + table("| 5% | 6% |"),
        [],
    ),
    "USD": ("currency", "It costs USD 30K a year.\n", [(1, "currency_usd_literal")]),
    "$ in a formatter": (
        "currency",
        cell('a_str = fmt(x, prefix="$")', r'b_str = fmt(x, prefix="\\$")',
             'c_str = fmt(x, suffix="$/GB")'),
        [(n, "currency_fmt_prefix_suffix") for n in (2, 3, 4)],
    ),
    "dollars": (
        "currency", "It costs \\$30K.\n" + cell('a_str = fmt_usd(x, suffix="/GB")  # USD'), []),
    "markup in the built page": (
        "rendered-currency",
        "<p>Cost: $$50M and USD 50M.</p>\n<p>\\frac{1}{2}</p>\n",
        [(1, "rendered_usd_literal"), (1, "rendered_double_dollar"), (2, "rendered_raw_latex")],
    ),
    "prices read as math": (
        "rendered-currency",
        '<p>from $1M to\n<span class="math inline">\\(10K), per-task cost\\)</span></p>\n',
        [(2, "rendered_currency_math_span")],
    ),
    "math and code in the built page": (
        "rendered-currency",
        '<span class="math display">\\[\\frac{1}{2}\\]</span><pre><code>USD $$ \\frac</code></pre>',
        [],
    ),
    "hidden macro definitions": (
        "rendered-currency",
        '<div style="display: none;">\n$$\n\\newcommand{\\T}{\\text{T}}\n$$\n</div><p>USD 5</p>',
        [(5, "rendered_usd_literal")],
    ),
    "markup after skipped text with an open tag": (
        "rendered-currency",
        "<div style='color:red; DISPLAY : none'><p>$$</div>\n<p>USD 5</p>",
        [(2, "rendered_usd_literal")],
    ),
    "markup after a line break in code": (
        "rendered-currency",
        "<pre>a<br>b<img src='c.png'></pre>\n<p>USD 5</p>",
        [(2, "rendered_usd_literal")],
    ),
    "times sign against a word": ("times-spacing", f"5{TIMES}faster\n", [(1, "times_spacing")]),
    "times sign and a space": ("times-spacing", f"5{TIMES} faster\n", []),
    "tight products": (
        "times-product-spacing",
        f"`a`{TIMES}`b`\n`a`{TIMES}3\n`a`{TIMES}$b$\n3{TIMES}`b`\n",
        [(n, "times_product_spacing") for n in (1, 2, 3, 4)],
    ),
    "spaced product": ("times-product-spacing", f"`a` {TIMES} `b` is 5{TIMES} more\n", []),
    "math in a title": (
        "attr-leaks", '::: {.callout-note title="The $\\alpha$ rule"}\n', [(1, "attr_title_math")]),
    "LaTeX in a title": (
        "attr-leaks",
        '::: {.callout-note title="A \\times B^{2} and ^{3}"}\n',
        [(1, "attr_title_latex"), (1, "attr_title_brace")],
    ),
    "superscript outside math": (
        "attr-leaks",
        '#| fig-cap: "10 ^{3} runs"\n![](a.png){fig-alt="10 ^{3} runs"}\n',
        [(1, "fig_cap_bare_brace"), (2, "fig_alt_bare_brace")],
    ),
    "prices in a title, math in a caption": (
        "attr-leaks",
        '::: {.callout-note title="$500 beats ($100)"}\n![](a.png){fig-cap="$10^{3}$ runs"}\n',
        [],
    ),
    "values made without a formatter": (
        "canonical",
        cell('a_str = f"{x} GB"', "b_str = str(x)", "c_math = fmt(x)", "d_frac = fmt_math(x)"),
        [(2, "noncanonical_fstring_assign"), *((n, "noncanonical_str_assign") for n in (3, 4, 5)),
         (4, "missing_fmt_import"), (5, "missing_fmt_import")],
    ),
    "value without an ending": (
        "canonical", "Has `{python} Fleet.size`.\n", [(1, "inline_ref_no_canonical_suffix")]),
    "misused formatters": (
        "canonical",
        cell(
            "from mlsysim.fmt import *",
            "a_str = fmt(b_str)",
            "a_str = fmt(5, precision=2)",
            "a_str = fmt(round(x), precision=0)",
            'a_str = fmt_percent(x, suffix="%")',
        ),
        [(3, "double_wrap_fmt"), (4, "spurious_decimal_precision"), (5, "prefer_fmt_int"),
         (6, "fmt_percent_suffix")],
    ),
    "text joined to a number": (
        "canonical",
        cell(
            "from mlsysim.fmt import *",
            'a_str = "\\\\$" + str(fmt(10, precision=0))',
            'a_str = fmt(10, precision=0) + "K"',
            'a_str = "$" + fmt_int(10)',
        ),
        [(n, "manual_fmt_string_assembly") for n in (3, 4, 5)],
    ),
    "decimals lost": (
        "canonical",
        cell("from mlsysim.fmt import fmt", "x = 8.75", "y = 8.0", "a_str = fmt(x, precision=0)",
             "b_str = fmt(y, precision=0)"),
        [(5, "precision_zero_on_small_float")],
    ),
    "math made by hand": (
        "canonical",
        cell("from mlsysim.fmt import MarkdownStr", 'a_math = MarkdownStr(f"$x={1}$")',
             'a_eq = MarkdownStr(f"$$x={1}$$")'),
        [(3, "manual_markdownstr_math"), (4, "manual_markdownstr_math")],
    ),
    "good cell": (
        "canonical",
        cell(
            "from mlsysim.fmt import *",
            'a_str = fmt(10, precision=0, suffix="K")',
            "b_str = fmt_usd_range(25000, 30000, repeat_symbol=False)",
            "c_str = fmt_heat_flux(flux, unit=watt / (ureg.centimeter**2))",
            'd_math = fmt_math(f"x={1}")',
            'e_eq = fmt_display_math(f"x={1}")',
            "f_frac = fmt_frac(1, 2)",
            "g_str = Fleet.a_str",
        )
        + "Has `{python} Fleet.a_str`.\n",
        [],
    ),
    "wrong rate": (
        "suffix-consistency", cell('a_str = fmt(x, suffix=" Gbps")'),
        [(2, "suffix_banned_convention")]),
    "slash rate": (
        "suffix-consistency", cell('a_str = fmt(x, suffix=" TFLOP/s")') + 'suffix=" Gbps"\n', []),
    "typed-in multipliers": (
        "multiplier-style",
        cell('a_str = fmt(x, suffix="×")', "a_math = fmt_math(fmt_sci(x))")
        + f"3× faster\n`{{python}} C.a_mult_str`{TIMES} more\n2{TIMES}3\n",
        [(2, "body_multiplier_suffix"), (3, "fmt_sci_math_context"), (5, "unicode_times_in_prose"),
         (6, "mult_double_glyph"), (7, "times_product_spacing")],
    ),
    "good multipliers": (
        "multiplier-style",
        cell("a_mult_str = fmt_multiple(x)", "b_str = fmt_sci(x)")
        + f'3{TIMES} faster, `{{python}} a_mult_str` more, 2 {TIMES} 3\n![](a.png){{fig-alt="3×"}}\n',
        [],
    ),
    "kinds in suffix": (
        "suffix-semantics",
        cell(*(f"a_str = fmt(x, suffix='{kind}')" for kind in (
            " percent", "%", "×", "x", " percentage points", " pp", "M", " million", " tokens/s",
            " FPS"))),
        [(2, "percent_in_suffix"), (3, "percent_in_suffix"), (4, "multiplier_in_suffix"),
         (5, "multiplier_in_suffix"), (6, "pp_in_suffix"), (7, "pp_in_suffix"),
         (8, "scale_glyph_in_suffix"), (9, "scale_word_in_suffix"), (10, "rate_in_suffix"),
         (11, "rate_in_suffix")],
    ),
    "units in suffix": (
        "suffix-semantics",
        cell("a_str = fmt(x, suffix=' GB/s')", "b_str = fmt_usd(x, suffix='M')"),
        [],
    ),
    # Most latex-balance cases are damage that a cleanup script did in August 2026.
    "bare delimiter": (
        "latex-balance", r"$$B = \max\left\{B : T \leq L\right}$$",
        [(1, "latex_bare_delimiter"), (1, "latex_unbalanced_escaped_brace")]),
    "unclosed set": (
        "latex-balance", r"Set $\mathcal{C} \subseteq \{1,\dots,N_L}$ here.",
        [(1, "latex_unbalanced_escaped_brace")]),
    "unopened set": (
        "latex-balance", r"Set $x \in a,b\}$ here.", [(1, "latex_unbalanced_escaped_brace")]),
    "unclosed set in a block": (
        "latex-balance", "$$\n\\{ x\n: x > 0 }\n$$\n", [(1, "latex_unbalanced_escaped_brace")]),
    "lost dollar sign": (
        "latex-balance", "It is small (< 1$ ms).\n", [(1, "latex_unbalanced_dollar")]),
    "lost dollar sign in TikZ": (
        "latex-balance", "```{.tikz}\n\\node{< 1$};\n```\n", [(2, "latex_unbalanced_dollar")]),
    "math split around a value": (
        "latex-balance", "$`{python} a_str` > 1$\n", [(1, "latex_split_math_inline")]),
    "whole math": (
        "latex-balance",
        "$$B = \\max\\left\\{B : T \\leq L\\right\\}$$\n"
        "Set $\\{1,\\dots,N_L\\}$ is small ($<1$ ms) at \\$4.6M, `price=$5`.\n"
        "$$\n\\{ x : x \\in S,\n\\quad x > 0 \\}\n$$\n"
        '::: {#fig-x fig-cap="Fat-Tree (\\\\$3.0/Gb/s)"}\n'
        "```{.tikz}\n\\node (E) {Loss\\\\$\\mathcal{L}(f)$};\n```\n"
        '```python\ncost = f"${x}"\n```\n',
        [],
    ),
    "GiB from a formatter": (
        "binary-in-output", cell("a_str = fmt_memory(size, unit=GiB)"),
        [(2, "binary_unit_in_output")]),
    "GiB from the capacity formatter": (
        "binary-in-output",
        cell("a_str = fmt_memory_capacity(size, unit=GiB)", "b_str = fmt_memory(size, unit=GB)"),
        [],
    ),
    "closed version": (
        "hardware-version-form", "The TPUv4 is fast.\n", [(1, "hardware_version_form")]),
    "spaced version": (
        "hardware-version-form", "The TPU v4 is fast\\index{TPUv4}, as `Cloud.TPUv4` says.\n", []),
    "petajoules": ("physical-units", "5 PJ/bit\n", [(1, "physical_unit_capitalization_error")]),
    "picojoules": ("physical-units", "5 pJ/bit\n", []),
}

# name: (code in class C, prose, the codes it must report)
PROSE_CONTRACT = {
    "% twice": (
        "a_str = fmt_percent(x, style='symbol')", "Up `{python} C.a_str`% now",
        ["percent_dup", "percent_symbol_in_prose"]),
    "percent added to a bare number": (
        "a_str = fmt_percent(x, style='number')", "Up `{python} C.a_str` percent now", []),
    "% in prose": (
        "a_str = fmt_percent(x, style='symbol')", "Up `{python} C.a_str` now",
        ["percent_symbol_in_prose"]),
    "% range in prose": (
        "a_str = fmt_percent_range(x, y, style='symbol')", "Up `{python} C.a_str` now",
        ["percent_symbol_in_prose"]),
    "% in a caption": (
        "a_str = fmt_percent(x, style='symbol')", ": **T**: Up `{python} C.a_str`. {#tbl-x}",
        ["percent_symbol_in_prose"]),
    "percent in a table": (
        "a_str = fmt_percent(x, style='prose')", "| Rate | `{python} C.a_str` |",
        ["percent_prose_in_table"]),
    "percent from a list": (
        "a_str = [fmt_percent(x, style='prose')]", "| Rate | `{python} C.a_str[0]` |",
        ["percent_prose_in_table"]),
    "points twice": (
        "a_str = fmt_pp(7)", "Up `{python} C.a_str` percentage points", ["pp_dup"]),
    "pp in prose": (
        "a_str = fmt_pp(7, style='symbol')", "Up `{python} C.a_str` now",
        ["percent_symbol_in_prose"]),
    "points in a table": (
        "a_str = fmt_pp(7)", "| Gap | `{python} C.a_str` |", ["percent_prose_in_table"]),
    "$ twice": ("a_str = fmt_usd(5)", "Costs \\$`{python} C.a_str` now", ["usd_dup"]),
    "$ that ends math": (
        "a_str = fmt_usd(5)", f"3 {TIMES} `{{python}} C.a_str` a node", []),
    "scale twice": (
        "a_str = fmt_count(x, scale='M')", "Has `{python} C.a_str` million", ["scale_dup"]),
    "multiple without mult": (
        "a_str = fmt_multiple(6)", "Is `{python} C.a_str` faster", ["mult_suffix"]),
    "good multiple": (
        "a_mult_str = fmt_multiple(6)", "Is `{python} C.a_mult_str` faster", []),
    "times twice": (
        "a_mult_str = fmt_multiple(6)", f"Is `{{python}} C.a_mult_str`{TIMES} faster",
        ["mult_double_glyph"]),
    "times twice, typed": (
        "a_mult_str = fmt_multiple(6)", "Is `{python} C.a_mult_str`× faster",
        ["mult_double_glyph"]),
    "plain number as a multiple": (
        "a_str = fmt_int(6)", f"A `{{python}} C.a_str`{TIMES} improvement",
        ["mult_wrong_formatter"]),
    "product": ("a_str = fmt(6)", f"`{{python}} C.a_str` {TIMES} 3 nodes", []),
    "count of devices": ("a_str = fmt_int(8)", f"An `{{python}} C.a_str`{TIMES} H100 node", []),
}
CASES |= {
    f"contract: {name}": (
        "prose-contract",
        cell("class C:", f"    {code}") + f"{prose}\n",
        [(3 if found == "mult_suffix" else 5, found) for found in codes],
    )
    for name, (code, prose, codes) in PROSE_CONTRACT.items()
}


@pytest.mark.parametrize("name, text, expected", CASES.values(), ids=CASES)
def test_check(name, text, expected):
    findings = CHECK_BY_NAME[name].find(Page("vol1/chapter.qmd", text))
    assert sorted((found.line, found.code) for found in findings) == sorted(expected)


def test_every_check_has_a_failing_and_a_passing_case():
    for name in CHECK_BY_NAME:
        outcomes = {bool(expected) for case, _, expected in CASES.values() if case == name}
        assert outcomes == {True, False}, name


def test_a_short_name_that_two_classes_format_differently_is_not_judged():
    text = cell("class A:", "    a_str = fmt(5)", "class B:", "    a_str = fmt_usd(5)")
    find = CHECK_BY_NAME["prose-contract"].find
    assert not list(find(Page("a.qmd", text + "\\$`{python} A.a_str` and \\$`{python} a_str`\n")))
    assert list(find(Page("a.qmd", text + "\\$`{python} B.a_str`\n")))


@pytest.mark.parametrize(
    "path, text, line",
    [
        ("a.json", '{"answer": "USD 10K"}\n', 1),
        ("a.svg", "<svg>\n<!-- cost\nin USD -->\n<text>Spend (USD)</text></svg>\n", 4),
        ("a.svg", "<svg>\n<!-- cost\nin USD -->\n<rect/></svg>\n", 0),
    ],
)
def test_currency_in_data_and_figures(path, text, line):
    found = [finding.line for finding in CHECK_BY_NAME["currency"].find(Page(path, text))]
    assert found == ([line] if line else [])


def test_usd_is_defined_only_on_the_notation_page():
    find = CHECK_BY_NAME["currency"].find
    assert not list(find(Page("shared/_includes/_notation_core_tail.qmd", DEFINITION)))
    assert list(find(Page("vol1/chapter.qmd", DEFINITION)))
    find = CHECK_BY_NAME["rendered-currency"].find
    assert not list(find(Page("notation.html", f"<p>{USD_DEFINED}</p>")))
    assert list(find(Page("chapter.html", f"<p>{USD_DEFINED}</p>")))


def _run(books, group, scope, **options):
    """Run a check on a folder, as ``binder check`` does."""
    config = SimpleNamespace(book_dir=books, root_dir=books.parent)
    command = ValidateCommand(config_manager=config, chapter_discovery=None)
    (result,) = command._run_group(group, scope, books, SimpleNamespace(**options))
    return result


def test_currency_reads_what_readers_see_and_nothing_else(tmp_path):
    books = tmp_path / "books"
    read = ("vol1/a/a.qmd", "vol1/a/a_data.json", "vol1/a/images/a.svg")
    not_read = (
        "vol1/a/a.py", ".quarto/idx/a.qmd.json", "vol1/a/a_files/note.qmd",
        "config/binder/baselines/a.json", "vol2/a/data/epoch_sustainability_manifest.json",
    )
    for name in read + not_read:
        (books / name).parent.mkdir(parents=True, exist_ok=True)
        (books / name).write_text("5 USD\n", encoding="utf-8")
    result = _run(books, "numbers", "currency")
    assert sorted(issue.file for issue in result.issues) == sorted(read)
    assert result.files_checked == len(read)


def test_rendered_currency_reads_the_built_pages(tmp_path):
    books = tmp_path / "books"
    books.mkdir()
    (issue,) = _run(books, "numbers", "rendered-currency").issues
    assert "html-audit" in issue.file
    built = books / "_build" / "html-audit" / "a.html"
    built.parent.mkdir(parents=True)
    built.write_text("<p>USD 5</p>", encoding="utf-8")
    (issue,) = _run(books, "numbers", "rendered-currency").issues
    assert (issue.file, issue.code) == ("books/_build/html-audit/a.html", "rendered_usd_literal")


def test_lightbox_option_also_reports_math_in_figure_captions(tmp_path):
    (tmp_path / "a.qmd").write_text('![](a.png){fig-cap="$x$ runs"}\n', encoding="utf-8")
    assert not _run(tmp_path, "math", "attr-leaks", include_lightbox=False).issues
    (issue,) = _run(tmp_path, "math", "attr-leaks", include_lightbox=True).issues
    assert (issue.code, issue.severity) == ("fig_cap_lightbox_leak", "warning")
