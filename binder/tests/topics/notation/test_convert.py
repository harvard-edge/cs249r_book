"""Replacing raw symbols with macros."""

import pytest

from binder.topics.notation.convert import choose_macros, replace_symbols
from binder.topics.notation.latex import tokenize
from binder.topics.notation.markdown import chapter_math
from binder.topics.notation.symbols import Registry, Symbol


def registry(aliases=None, **latex):
    """A registry of ``macro=LaTeX`` entries."""
    symbols = {name: Symbol(name, value, name) for name, value in latex.items()}
    return Registry(symbols, aliases or {})


def edit(text, raw, macro):
    """The edit that writes ``macro`` over the first ``raw`` in the page's first math."""
    math, size = chapter_math(text)[0], len(tokenize(raw))
    tokens = tokenize(math.text)
    start = next(i for i in range(len(tokens)) if "".join(tokens[i : i + size]) == raw)
    return {
        "line": math.line, "col": math.column, "raw": raw, "macro": macro,
        "token_start": start, "token_end": start + size,
    }  # fmt: skip


# name: (text, raw symbol, the macro's LaTeX, the text after the edit)
CASES = {
    "letter": ("Cost $2(N-1)$.\n", "N", "N", "Cost $2(\\M-1)$.\n"),
    "before a letter": ("$N x$\n", "N", "N", "$\\M x$\n"),
    "glued to a letter": ("$Nx$\n", "N", "N", "$\\M x$\n"),
    "macro includes the subscript": ("$D(P_t, 0)$\n", "P", "P_{t}", "$D(\\M, 0)$\n"),
    "macro without the subscript": ("$2N_t$\n", "N", "N", "$2\\M_t$\n"),
    "star": ("$B^*$ or\n", "B", "B^{*}", "$\\M$ or\n"),
    "star in braces": ("$B^{*}$ or\n", "B", "B^{*}", "$\\M$ or\n"),
    "line break after the symbol": ("$$\nT_{a}\n+ 1\n$$\n", "T", "T_{a}", "$$\n\\M\n+ 1\n$$\n"),
    "index is kept": ("$A_{i0}$\n", "A_{i0}", "A", "$\\M_{i0}$\n"),
    "label is dropped": ("$A_{\\text{x}}$\n", "A_{\\text{x}}", "A", "$\\M$\n"),
}


@pytest.mark.parametrize("text, raw, latex, expected", CASES.values(), ids=CASES)
def test_replace(text, raw, latex, expected):
    assert replace_symbols(text, [edit(text, raw, "M")], registry(M=latex)) == (expected, [])


def test_several_edits_in_one_piece_of_math():
    text = "Cost $2(N-1)\\beta$ here.\n"
    edits = [edit(text, "N", "A"), edit(text, "\\beta", "B")]
    new, refused = replace_symbols(text, edits, registry(A="N", B="\\beta"))
    assert (new, refused) == ("Cost $2(\\A-1)\\B$ here.\n", [])


def test_a_mentioned_letter_becomes_a_glyph():
    text = "The book writes $B$ for batch size.\n"
    new, _ = replace_symbols(text, [edit(text, "B", "Glyph")], registry())
    assert new == "The book writes $\\Glyph{B}$ for batch size.\n"


def test_braces_around_one_character_do_not_matter():
    text = "$T_N$\n"
    change = dict(edit(text, "T_N", "M"), raw="T_{N}")
    assert replace_symbols(text, [change], registry(M="T_N")) == ("$\\M$\n", [])


def test_an_edit_is_refused_if_the_page_changed():
    text = "Cost $2(N-1)$.\n"
    change = edit(text, "N", "M")
    for wrong in (dict(change, raw="K"), dict(change, line=9)):
        new, refused = replace_symbols(text, [wrong], registry(M="N"))
        assert new == text and len(refused) == 1
    new, refused = replace_symbols(text, [change, change], registry(M="N"))
    assert new == "Cost $2(\\M-1)$.\n" and len(refused) == 1


SITE = {"line": 3, "col": 5, "token_start": 0, "raw": "\\Old", "kind": "alias", "source": "body"}
ROW = {"symbol": "\\Old", "macro": "New", "lines": [3]}


@pytest.mark.parametrize(
    "site, rows, outcome, macro",
    [
        (SITE, [], "assignments", "Current"),
        (SITE, [ROW], "assignments", "New"),
        (SITE, [ROW, dict(ROW, macro="Other")], "ambiguous", None),
        (SITE, [ROW, dict(ROW, macro="Other", sites=[SITE])], "assignments", "Other"),
        (dict(SITE, kind="letter"), [dict(ROW, lines=[4])], "unresolved", None),
        (dict(SITE, source="caption"), [ROW], "not_body", None),
    ],
)
def test_choose_macros(site, rows, outcome, macro):
    report = {"sections": [{"heading": "Intro", "sites": [site]}]}
    chosen = choose_macros(report, {"rows": rows}, registry(aliases={"Old": "Current"}))
    assert [name for name, sites in chosen.items() if sites] == [outcome]
    assert chosen[outcome][0].get("macro") == macro
