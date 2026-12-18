"""Mutation controls for the executable source, equation, and HTML audit gates."""

import json
import sys
from pathlib import Path

import pytest

AUDIT = Path(__file__).resolve().parents[1] / "tools/audit"
sys.path.insert(0, str(AUDIT))
sys.path.insert(0, str(AUDIT / "fmt"))

import audit_lego_html as html
import audit_lego_rendered_prose as rendered
import audit_prose
import audit_prose_semantics as semantics
import book_check_lego_equations as equations


def test_prose_refs_in_captions_tables_footnotes_math_but_not_examples(tmp_path, monkeypatch, capsys):
    qmd = tmp_path / "sample.qmd"
    qmd.write_text(
        "````markdown\n```{python}\nraise ValueError('sample code ran')\n```\n````\n"
        "~~~text\n`{python} missing`\n~~~\n"
        "```{python}\nx = [4]\n```\n"
        "A literal example is `` `{python} missing` ``.\n"
        "![Size `{python}  x[0] * 2`.](figure.svg)\n"
        "| size | `{python}  missing` |\n"
        "[^note]: Cost `{python} missing`.\n"
        "$k = `{python} missing`$\n"
        "![Missing `{python} missing`.](figure.svg)\n"
    )
    monkeypatch.setattr(sys, "argv", ["audit_prose", str(qmd), "--json"])
    assert audit_prose.main() == 1
    previews = json.loads(capsys.readouterr().out)
    assert [p["flags"] for p in previews] == [[], ["missing_ref"], ["missing_ref"], ["missing_ref"], ["missing_ref"]]
    assert "Size 8." in previews[0]["preview"]


def test_semantics_cli_fails_on_unchecked_input(tmp_path, monkeypatch):
    qmd = tmp_path / "bad.qmd"
    monkeypatch.setattr(sys, "argv", ["audit_prose_semantics", str(qmd)])
    assert semantics.main() != 0
    qmd.write_text("```{python}\nraise ValueError('cell failed')\n```\n")
    assert semantics.main() != 0
    qmd.write_text("```{python}\nx = 4\n```\n`{python} x`\n")
    assert semantics.main() == 0


def test_division_checks_display_units_and_values(tmp_path):
    qmd = tmp_path / "equations.qmd"
    body = (
        "```{python}\nclass C:\n    a_str = '2 GB'\n    b_str = '500 MB/s'\n"
        "    c_str = '4000 ms'\n    c_value = 4\n```\n"
    )
    equation = "`{python} C.a_str` / `{python} C.b_str` = `{python} C.c_str`\n"
    qmd.write_text(body + equation)
    assert equations.check_file(qmd) == []
    for mutation in ("4 ms", "4000 MB"):
        qmd.write_text(body.replace("4000 ms", mutation) + equation)
        assert len(equations.check_file(qmd)) == 1
    qmd.write_text(body.replace("4000 ms", "4 ms") + "```text\n" + equation + "```\n")
    assert equations.check_file(qmd) == []


@pytest.mark.parametrize("audit_chapter", [html.audit_chapter, rendered.audit_chapter])
def test_html_matches_complete_quantities_and_expressions(tmp_path, audit_chapter):
    qmd = tmp_path / "size.qmd"
    page = tmp_path / "size.html"
    qmd.write_text(
        "```{python}\nclass C:\n    sizes = ['8 GB']\n    eq_math = '$12 - 4 = 8$'\n```\n"
        "```text\n`{python} missing`\n```\n"
        "Size `{python} C.sizes[0]`.\n"
        "Budget `{python} C.eq_math`.\n"
    )

    def status(size, expression):
        page.write_text(f"<main><p>Size {size}.</p><p>Budget \\({expression}\\).</p></main>")
        return audit_chapter("vol4", "size", qmd, page)["status"]

    assert status("8 GB", "12 - 4 = 8") == "PASS"
    for wrong in ("18 GB", "-8 GB", "0.8 GB", "8 Gb", "8 GB/s", "8 ms"):
        assert status(wrong, "12 - 4 = 8") == "FAIL"
    assert status("8 GB", "4 - 12 = 8") == "FAIL"

    qmd.write_text(qmd.read_text().replace("C.sizes[0]`.", "C.sizes[0]`/s."))
    assert status("8 GB/s", "12 - 4 = 8") == "PASS"
    assert status("8 GB/ms", "12 - 4 = 8") == "FAIL"


def test_html_discovery_includes_numbered_and_front_backmatter(tmp_path):
    expected = ["vol1/01_intro/01_intro", "vol2/frontmatter/about", "vol3/appendices/a", "vol4/backmatter/appendix_a"]
    for path in expected + ["vol1/parts/no_ref"]:
        qmd = tmp_path / "books" / f"{path}.qmd"
        qmd.parent.mkdir(parents=True, exist_ok=True)
        qmd.write_text("```text\n`{python} x`\n```" if path.endswith("no_ref") else "`{python} x`")
    built = tmp_path / "books/_build/html-vol1/chapters/01_intro--02_next/vol1/01_intro/01_intro.html"
    built.parent.mkdir(parents=True)
    built.write_text("<main>1</main>")
    paths = html._chapter_paths(tmp_path)
    assert [str(q.relative_to(tmp_path / "books").with_suffix("")) for _, _, q, _ in paths] == expected
    assert paths[0][-1] == built


def test_missing_html_and_empty_selection_fail_even_with_json(tmp_path, monkeypatch):
    qmd = tmp_path / "size.qmd"
    qmd.write_text("`{python} missing`")
    monkeypatch.setattr(html, "_chapter_paths", lambda root: [("vol1", "size", qmd, tmp_path / "missing.html")])
    monkeypatch.setattr(sys, "argv", ["audit_lego_html", "--json", "--report", str(tmp_path / "report.json")])
    assert html.main() == 1
    monkeypatch.setattr(rendered, "_chapter_paths", lambda root: [])
    monkeypatch.setattr(sys, "argv", ["audit_lego_rendered_prose", "--chapter", "vol3/absent"])
    with pytest.raises(SystemExit, match="2"):
        rendered.main()


@pytest.mark.parametrize(("a", "b", "c", "tail", "ok"), [
    ("$150,000", "$120,000/month", "1.25", "", False),
    ("$150,000/month", "$120,000/month", "1.25", "", True),
    ("6 MB", "2 ms", "3", " kg/s", False),
    ("6 MB", "2 ms", "3000", " MB/s", True),
    ("6 GFLOP", "2 MB", "3000", " FLOP/byte", True),
    ("6", "2 s", "3", " count/s", True),
    ("6 MB", "2 ms", "3", " unrecognized_unit", False),
    ("6 MB", "2 ms", "see 3000", " MB/s", False),
])
def test_quotient_requires_a_compatible_displayed_result(tmp_path, a, b, c, tail, ok):
    qmd = tmp_path / "units.qmd"
    qmd.write_text(
        f"```{{python}}\na={a!r}\nb={b!r}\nc={c!r}\n```\n"
        f"`{{python}} a` / `{{python}} b` = `{{python}} c`{tail}.\n"
    )
    assert (equations.check_file(qmd) == []) == ok


def test_ordered_inline_evaluation_and_exponents(tmp_path):
    qmd = tmp_path / "order.qmd"
    qmd.write_text(
        "```{python}\nx = ['first']\n```\nInitial sample is `{python} x[0]`.\n"
        "```{python}\nx[0] = 'later'\n```\nFinal sample is `{python} x[0]`.\n"
        "The $x^2$ bound holds for `{python} x[0]` under $a^3$.\n"
    )
    previews = [p.preview for p in audit_prose.audit_prose_previews(qmd)]
    assert previews[:2] == ["Initial sample is first.", "Final sample is later."]
    assert "bound holds for later under" in previews[2]


def test_rendered_attribution_requires_each_value_at_its_source_context(tmp_path):
    qmd = tmp_path / "packet.qmd"
    page = tmp_path / "packet.html"
    qmd.write_text(
        "```{python}\npacket = '24 ms'\nframe = '56 ms'\n```\n"
        "The packet queue holds each sample for\n`{python} packet`.\n\n"
        "Frame completion takes `{python} frame`.\n"
    )

    def locations(content):
        page.write_text(f"<main>{content}</main>")
        result = rendered.audit_chapter("vol1", "fixture", qmd, page)
        return [ref["location"] for ref in result["refs"]]

    assert locations("<p>The packet <b>queue</b> holds each sample\nfor 24&nbsp;ms.</p>"
                     "<p>Frame completion takes<br>56 ms.</p>") == ["MATCHED", "MATCHED"]
    assert locations("<p>The packet queue holds each sample for 56 ms. "
                     "Frame completion takes 24 ms.</p>") == ["CONTEXT_MISMATCH", "CONTEXT_MISMATCH"]
    assert locations("<p>Random source: 24 ms.</p>") == ["CONTEXT_UNRESOLVED", "VALUE_MISSING"]


def test_source_hyphen_cannot_turn_an_unrelated_negative_into_a_match(tmp_path):
    qmd = tmp_path / "model.qmd"
    page = tmp_path / "model.html"
    qmd.write_text("```{python}\nx = '8'\n```\nThe TP-`{python} x` group.\n")
    page.write_text("<main><p>The TP-8 group.</p></main>")
    assert rendered.audit_chapter("vol1", "model", qmd, page)["status"] == "PASS"
    page.write_text("<main><p>The TP--8 group.</p></main>")
    assert rendered.audit_chapter("vol1", "model", qmd, page)["status"] == "FAIL"


@pytest.mark.parametrize(("value", "prefix", "tail", "visible", "wrong"), [
    ("24 pp", "+", "", "+24 pp", "−24 pp"),
    ("2", "4+", "", "4+2", "4−2"),
    ("10 N·m", "−", "", "−10 N·m", "+10 N·m"),
    ("2017--2024", "", "", "2017–2024", "2017–2025"),
    (r"\$3", "", "/Gb/s", "$3/Gb/s", "$3/Gb"),
    ("621", "", "K samples", "621K samples", "621M samples"),
    ("1", "", "T-parameter model", "1T-parameter model", "1B-parameter model, batch 1"),
    ("991", "", "st smallest", "991st smallest", "991th smallest"),
    (r"\$10 $\times$ 3", "", "", r"$10 \(\times\) 3", r"10 \(\times\) 3"),
])
def test_match_preserves_source_signs_units_and_suffixes(value, prefix, tail, visible, wrong):
    assert html._match_html(value, "plain", visible, tail, prefix)
    assert not html._match_html(value, "plain", wrong, tail, prefix)


def test_math_ordinal_across_an_inline_boundary():
    assert html._match_html("$1/4096$", "math", r"\(1/4096\)th", "th")
    assert not html._match_html("$1/4096$", "math", r"\(1/4096\)st", "th")
