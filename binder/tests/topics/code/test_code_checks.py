"""Each code check, on a page that breaks its rule and one that follows it."""

import pytest

from binder.topics import code
from binder.topics.check import Page
from binder.topics.code import inline, lego_prose_literals

CHECK_BY_NAME = {check.name: check for check in code.CHECKS}
SHOWN_AS_CODE = "````markdown\n```{python}\ny = (\n```\n````\n"


def cell(*lines):
    return "\n".join(["```{python}", "#| echo: false", *lines, "```", ""])


def stages(*output, load=(), banner="# ┌── LEGO ──"):
    """Return a LEGO cell, in which OUTPUT starts on line 6 when there is no load."""
    body = ["    # ┌── 1. LOAD ──", *load, "    # ┌── 4. OUTPUT ──", *output]
    return cell(banner, "class C:", *body)


def example(*lines):
    return "\n".join(["::: {#nbk-a .callout-notebook}", *lines, "`{python} C.a_str`", ":::", ""])


DIVISION = "`{python} a` / `{python} b` = `{python} c`"


def divide(a, b, c, tail="", before=""):
    return cell(f"a = {a!r}", f"b = {b!r}", f"c = {c!r}") + f"{before}{DIVISION}{tail}.\n"


# name: (check, page text, the (line, code) pairs it must report)
# fmt: off
CASES = {
    "failing cell": (
        "exec", cell("x = 1") + cell('raise ValueError("no")'), [(5, "python_exec_error")]),
    "stops at the first failure": (
        "exec", cell("1 / 0") + cell("1 / 0"), [(1, "python_exec_error")]),
    "cell that exits": ("exec", cell("raise SystemExit"), [(1, "python_exec_error")]),
    "cells share names": ("exec", cell("x = 1") + cell("assert x == 1"), []),
    "failing example": ("exec", SHOWN_AS_CODE, []),

    "does not compile": (
        "python-syntax", cell("value = 1", "plain prose"), [(4, "python_syntax")]),
    "compiles": ("python-syntax", cell("value = 1") + SHOWN_AS_CODE, []),

    "code is printed": ("python-echo", "```{python}\nx = 1\n```\n", [
        (1, "python_missing_echo_false")]),
    "option after code": ("python-echo", "```{python}\nx = 1\n#| echo: false\n```\n", [
        (1, "python_missing_echo_false")]),
    "code is hidden": ("python-echo", "```{python}\n#| label: a\n#| echo: false\n```\n", []),

    "undefined": ("inline", "At `{python} C.a_str`.\n", [(1, "undefined_inline_ref")]),
    "defined": ("inline", cell("class C:", "    pass") + "At `{python} C.a_str`.\n", []),
    "several names": ("inline", cell("a, b = 1, 2") + "At `{python} b`.\n", []),
    "undefined in an example": ("inline", "```\n`{python} C.a_str`\n```\n", []),

    "used too early": ("inline-order", "At `{python} C.a_str`.\n\n" + cell("class C:"), [
        (1, "inline_ref_before_definition")]),
    "used after": ("inline-order", cell("class C:") + "At `{python} C.a_str`.\n", []),

    "malformed": (
        "inline-python", "{python} a_str`\n\n${python} a_str`\n\n$$ x = `{python} a_str` $$\n",
        [(1, "missing_backtick"), (1, "unwrapped_python"), (3, "dollar_as_backtick"),
         (3, "missing_backtick"), (3, "unwrapped_python"), (5, "display_math")]),
    "in math": ("inline-python", "$x = `{python} a_str`$\n", [(1, "python_in_math")]),
    "in a grid table": ("inline-python", "+---+\n| `{python} a_str` |\n+---+\n", [
        (2, "grid_table_python")]),
    "in a heading": ("inline-python", "## At `{python} a_str`\n", [(1, "python_in_heading")]),
    "beside an operator": ("inline-python", "`{python} C.value` $\\times$ 3\n", [
        (1, "latex_adjacent_raw")]),
    "well formed": ("inline-python", "| `{python} a_str` |\n\nAt `{python} a_str`.\n", []),

    "LaTeX in a string": (
        "str-latex-leak", cell('a_str = "$x^2$"', r'b_str = f"\\times 3"', 'c_str = "10^{3}"'),
        [(3, "str_export_dollar_math"), (4, "str_export_latex_cmd"),
         (5, "str_export_caret_brace")]),
    "plain strings": (
        "str-latex-leak", cell('a_str = f"${price}"', 'b_str = "$5"', 'c_math = "$x^2$"'), []),

    "dollar without backtick": (
        "python-dollar-collision", "$$\nx\n$$\n\nCosts \\${python} a_str`.\n",
        [(5, "python_dollar_collision")]),
    "dollar and backtick": ("python-dollar-collision", "Costs \\$`{python} a_str`.\n", []),

    "unfilled reference": ("rendered-python-leak", "<p>\n{python} a</p>", [
        (2, "rendered_python_leak")]),
    "reference in sample code": (
        "rendered-python-leak", "<code>`{python} a`</code>\n<p>4</p>", []),

    "value repeats a word": (
        "rendered-doubled-words", cell('a_str = "3 GPUs"') + "Uses `{python} a_str` GPUs.\n",
        [(5, "rendered_doubled_word")]),
    "value alone": (
        "rendered-doubled-words", cell('a_str = "3"') + "Uses `{python} a_str` GPUs.\n", []),
    "words in a failing page": ("rendered-doubled-words", cell("1 / 0") + "GPUs GPUs\n", []),

    "unused export": ("lego-dead-code", stages("    a_str = fmt(1)"), [(7, "lego_dead_code")]),
    "similar name used": (
        "lego-dead-code", stages("    a_str = fmt(1)") + "`{python} C.a_strx`\n",
        [(7, "lego_dead_code")]),
    "no banner": (
        "lego-dead-code", stages("    a_str = fmt(1)", banner="# │ Goal: storage"),
        [(7, "lego_dead_code")]),
    "no output": ("lego-dead-code", cell("# LEGO", "class C:", "    a = 1"), [
        (1, "lego_output_missing")]),
    "used export": (
        "lego-dead-code", stages("    a_str = fmt(1)") + "`{python} C.a_str`\n", []),
    "export used by another": (
        "lego-dead-code",
        stages("    a_str = fmt(1)", '    b_str = f"{a_str}"') + "`{python} C.b_str`\n", []),
    "wrapped arguments": (
        "lego-dead-code",
        stages("    a_str = fmt(", "        n,", "        scale='M',", "    )")
        + "`{python} C.a_str`\n", []),
    "not a LEGO cell": ("lego-dead-code", cell("class C:", "    a = 1"), []),

    "two classes": ("lego-cell-architecture", cell("class A:", " p = 1", "class B:", " q = 1"), [
        (5, "lego_multi_class")]),
    "no class": ("lego-cell-architecture", cell("# ┌── LEGO ──", "x = 1"), [
        (1, "lego_banner_no_class")]),
    "stage above the class": (
        "lego-cell-architecture", cell("# ┌── 1. LOAD ──", "x = 1", "class A:", "    p = 1"),
        [(5, "lego_inverted_cell")]),
    "one class": ("lego-cell-architecture", stages("    a_str = fmt(1)"), []),
    "figure": ("lego-cell-architecture", cell("# ┌── LEGO ──", "plt.show()"), []),

    "output computes": (
        "lego-stage4-purity",
        stages("    a = 1", "    a_str = b + 1", "    b_str = MarkdownStr(fmt(b))"),
        [(7, "lego_stage4_intermediate_var"), (8, "lego_stage4_raw_arithmetic"),
         (9, "lego_stage4_double_wrapping")]),
    "output formats": ("lego-stage4-purity", stages("    a_str = fmt(b)", "    _a = 1"), []),
    "earlier stages compute": (
        "lego-stage4-purity", stages("    a_str = fmt(b)", load=["    b = 1 + 1"]), []),

    "weak guards": (
        "lego-guard-strength",
        cell("check(x > 0)", "check(x is not None, 'x')", "check(len(x) > 0)", "check(",
             "    f(x, 2) >= 0,", "    'x',", ")"),
        [(3, "lego_guard_strength"), (4, "lego_guard_strength"), (5, "lego_guard_strength"),
         (6, "lego_guard_strength")]),
    "strong guards": (
        "lego-guard-strength", cell("check(9 < x < 11)", "check(abs(x - 1) < 0.1, 'x > 0')"), []),

    "input without unit": (
        "lego-load-pint", stages(load=["    power_value = 700", "    cost_rate_value = 3.5"]),
        [(6, "lego_load_pint"), (7, "lego_load_pint")]),
    "input with unit": (
        "lego-load-pint",
        stages(load=["    power_value = 700 * watt", "    gpu_count_value = 8",
                     "    hit_rate_value = 0.9"]), []),

    "wrong time": ("lego-equations", divide("2 GB", "500 MB/s", "4 ms"), [(7, "lego_equation")]),
    "wrong dimension": (
        "lego-equations", divide("2 GB", "500 MB/s", "4000 MB"), [(7, "lego_equation")]),
    "right time": ("lego-equations", divide("2 GB", "500 MB/s", "4000 ms"), []),
    "missing rate": (
        "lego-equations", divide("$150,000", "$120,000/month", "1.25"), [(7, "lego_equation")]),
    "months": ("lego-equations", divide("$150,000/month", "$120,000/month", "1.25"), []),
    "wrong unit in prose": (
        "lego-equations", divide("6 MB", "2 ms", "3", " kg/s"), [(7, "lego_equation")]),
    "unit in prose": ("lego-equations", divide("6 MB", "2 ms", "3000", " MB/s"), []),
    "FLOP per byte": ("lego-equations", divide("6 GFLOP", "2 MB", "3000", " FLOP/byte"), []),
    "count per second": ("lego-equations", divide("6", "2 s", "3", " count/s"), []),
    "unknown unit": (
        "lego-equations", divide("6 MB", "2 ms", "3", " unrecognized_unit"),
        [(7, "lego_equation")]),
    "not a number": (
        "lego-equations", divide("6 MB", "2 ms", "see 3000", " MB/s"), [(7, "lego_equation")]),
    "part of a sum": ("lego-equations", divide("6", "2", "8", before="5 + "), []),
    "division in an example": (
        "lego-equations", cell("a = 1") + f"```text\n{DIVISION}\n```\n", []),
    "division after a failure": (
        "lego-equations", cell("1 / 0") + DIVISION, [(0, "lego_equation")]),

    "typed calculation": (
        "lego-prose-literals", "Energy is 100 GPUs $\\times$ 700 W = `{python} C.a_str`.\n",
        [(1, "lego_prose_literal")]),
    "typed setup": (
        "lego-prose-literals", example("**Problem**: A price of $2/hour."),
        [(2, "lego_prose_literal")]),
    "silenced": (
        "lego-prose-literals", cell("a = 1  # lego-" + "ok: x"), [(3, "lego_prose_literal")]),
    "computed": (
        "lego-prose-literals", "So `{python} C.b_str` $\\times$ 2 = `{python} C.a_str`.\n", []),
    "teaching range": (
        "lego-prose-literals", "Of 10–20 percent, `{python} C.a_str` = half.\n", []),
    "typed result in a table": (
        "lego-prose-literals", "| 100 GPUs | = `{python} C.a_str` |\n", []),
    "listing without caption": (
        "caption-required", "::: {#lst-a}\n", [(1, "listing_missing_caption")]),
    "listing with caption": (
        "caption-required", '::: {#lst-a lst-cap="**A**: b."}\n', []),
}
# fmt: on


@pytest.mark.parametrize(("name", "text", "expected"), CASES.values(), ids=CASES)
def test_check(name, text, expected, tmp_path, monkeypatch):
    monkeypatch.setenv("BINDER_NO_CACHE", "1")
    page = Page("a.qmd", text, tmp_path / "a.qmd")
    found = sorted((f.line, f.code) for f in CHECK_BY_NAME[name].find(page))
    assert found == sorted(expected)


def test_check_patterns_also_reports_unfillable_references():
    text = (
        cell("a = 1")
        + '`{python} f"{a}"` and `{python} fmt(a)`\n\n#| fig-cap: `{python} a`\n\n'
        + "+---+\n| `{python} a` |\n+---+\n\n: The speedup is `{python} a`. {#tbl-a}\n"
    )
    found = [f.code for f in inline.WITH_PATTERNS.find(Page("a.qmd", text))]
    assert found == [
        "inline_fstring",
        "inline_function_call",
        "yaml_option_inline_python",
        "grid_table_inline_python",
    ]
    assert not list(inline.CHECK.find(Page("a.qmd", text)))


def test_strict_reads_every_line_of_an_example():
    text = example(
        "It uses 100 GPUs.",
        "<!-- lego-ok-block: round numbers -->",
        "It uses 200 GPUs.",
        "<!-- end lego-ok-block -->",
    )
    page = Page("a.qmd", text)
    assert [f.line for f in lego_prose_literals.STRICT.find(page)] == [2]
    assert not list(lego_prose_literals.CHECK.find(page))


# (the cell's assignment, the prose after it, whether the prose repeats the unit)
# fmt: off
UNITS = [
    ("a_str = fmt_arithmetic_intensity(x, unit=flop / byte)", "`{python} C.a_str` FLOP/byte", True),
    ("a_str = fmt(0.125, precision=3)", "`{python} C.a_str` FLOP/byte", False),
    ("a_str = fmt_carbon_intensity(x, unit=gram / kWh)", "`{python} C.a_str` g/kWh", True),
    ("area_mm2_str = fmt_area(x)", "`{python} C.area_mm2_str` mm^2", True),
    ("flux_w_per_cm2_str = fmt_heat_flux(x)", "`{python} C.flux_w_per_cm2_str` W/cm^2", True),
    ("a_str = fmt(16, precision=0)", "`{python} C.a_str` bytes", False),
    ("a_str = fmt(4096)", "$n=$ `{python} C.a_str` in", False),
    ("draw_kw_str = fmt_power(x)", "`{python} C.draw_kw_str` when", False),
    ("a_str = fmt_force(x)", "`{python} C.a_str` newtons", True),
    ("a_str = fmt_mass(x)", "`{python} C.a_str` kg", True),
    ("a_str = fmt_angular_velocity(x)", "`{python} C.a_str` rad/s", True),
    ("a_str = fmt(3, suffix=' GB')", "`{python} C.a_str` GB", True),
    ("first_s_str = fmt_int(x)", "`{python} C.first_s_str` seconds", False),
    ("a_pct_str = fmt_percent(x)", "`{python} C.a_pct_str` percent", False),
    ("a_pct_str = fmt_percent(x, style='number')", "`{python} C.a_pct_str`%", False),
    ("a_pct_str = fmt_percent(x, style='prose')", "`{python} C.a_pct_str` percent", True),
]
# fmt: on


@pytest.mark.parametrize(("assignment", "prose", "repeats"), UNITS)
def test_prose_units(assignment, prose, repeats):
    page = Page("a.qmd", cell("class C:", f"    {assignment}") + prose + "\n")
    found = [(f.line, f.code) for f in CHECK_BY_NAME["lego-prose-units"].find(page)]
    assert found == ([(6, "lego_prose_unit")] if repeats else [])


# rule: (lines that break it, lines that do not)
# fmt: off
UNIT_RULES = {
    "L001": (["a = fmt_qty(bw.m_as(GB), GB)"], ["a = fmt_qty(bw, GB)"]),
    "L002": (
        [f'v = fmt(v, suffix="{unit}")' for unit in
         (" GB", " V", " hours", " Mb/s", " N/mm", " rad/s²", " TWh", " Mt")],
        ['n = fmt_count(n, suffix="K")', "v = fmt_voltage(v, unit=volt)"]),
    "L003": (["k = x.to(GB) * watt"], ["k = x.to(GB)"]),
    "L004": (["carbon_tonnes = energy * grid / THOUSAND"], ["carbon = carbon_from_energy(e)"]),
    "L006": (['m = fmt_qty(m, GiB, unit_label="gigabytes")', "m = fmt_qty(m, GiB, unit_label=x)"],
             ['m = fmt_qty(m, GiB, unit_label="GB")']),
    "L007": (["c = x.to(US)", "d = 5 * MS"], ["c = x.to(ms)", "d = _fmt_unit_factor(MS)"]),
    "L008": (["e = 1.9 * TB / second"], ["e = 1.9 * (TB / second)"]),
    "L009": (["x = 3 * ureg.millimeter", "y = 2 * ureg.terawatt_hour", "z = 5 * ureg.degC"],
             ["q = ureg.Quantity(20.0, degC)", "c = 1 * ureg.speed_of_light"]),
    "L011": (["r = (a.magnitude / b.magnitude) * TFLOP / second"], ["r = a / b"]),
    "L014": (["energy_kwh_str = fmt(1.0)"], ["label_str = fmt(1.0)"]),
    "L016": (['h_gb_str = x.m_as("GB")'], ["h_gb_str = fmt_memory(x)"]),
    "L019": (["x = latency.m_as('ms')"], ["# x.m_as('ms')", "x = latency.to(ms).magnitude"]),
    "L020": (["b = fmt_qty(b, GB / second)", "f = fmt_qty(f, newton)", "m = fmt_qty(m, kilogram)",
              "w = fmt_qty(w, radian / second)"],
             ["s = fmt_qty(s, GB * second)", "e = fmt_qty(e, joule)"]),
}
# fmt: on


@pytest.mark.parametrize("rule", UNIT_RULES)
def test_unit_rules(rule):
    bad, good = UNIT_RULES[rule]
    page = Page("a.qmd", cell(*bad, *good))
    found = [f for f in CHECK_BY_NAME["lego-units"].find(page) if f.code == rule]
    assert [f.line for f in found] == list(range(3, 3 + len(bad)))
    assert {f.severity for f in found} == {"error" if rule == "L019" else "warning"}


def test_unit_repeated_in_prose():
    text = "Draws `{python} C.power_kw_str` kilowatts.\n\nUses `{python} C.e_kwh_str` kWh.\n"
    page = Page("a.qmd", text)
    assert [(f.line, f.code) for f in CHECK_BY_NAME["lego-units"].find(page)] == [(3, "L015")]


def test_every_check_has_a_failing_and_a_passing_case():
    outcomes = {(name, bool(expected)) for name, _, expected in CASES.values()}
    tested_above = {"lego-units", "lego-prose-units", "quiz-choices"}  # some in other files
    assert outcomes == {(n, o) for n in CHECK_BY_NAME.keys() - tested_above for o in (True, False)}
