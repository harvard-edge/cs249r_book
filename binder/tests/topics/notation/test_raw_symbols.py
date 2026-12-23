"""What counts as a raw symbol. A small registry stands in for the book's."""

import pytest

from binder.topics.notation.raw_symbols import RawSymbol, candidates, raw_symbols
from binder.topics.notation.symbols import Registry, Symbol

LATEX = "frac sum prod log cdot times left right sqrt le approx in Pr quad top".split()


def registry(*symbols, aliases=None):
    """A registry of ``(macro, LaTeX, kind)`` entries."""
    entries = {name: Symbol(name, latex, name, kind) for name, latex, kind in symbols}
    return Registry(entries, aliases or {}, frozenset(LATEX))


KNOWN = registry(
    ("Devices", "N", "count"),
    ("LinkBandwidth", r"\beta", "scalar"),
    ("DecodeTime", r"T_{\text{decode}}", "scalar"),
    ("Coordinates", r"\mathbf{q}", "vector"),
    ("Bandwidth", r"\text{BW}", "scalar"),
    ("Time", "T", "scalar"),
    ("Layer", "l", "index"),
    ("Weights", r"\mathbf{W}", "matrix"),
    ("DataSize", "D", "scalar"),
    ("Exponent", r"\beta", "scalar"),
    ("Activation", r"\sigma", "function"),
    ("Velocity", r"\dot{\theta}_{\text{enc}}", "scalar"),
    aliases={"OldBandwidth": "Bandwidth"},
)

ALLOWED = [
    r"\Devices \cdot \LinkBandwidth + \Bandwidth",
    r"d\Time + e^{2} + \Weights^T",
    r"\mathbb{E}[\Devices] \in \mathbb{R}",
    r"\begin{array}{cc} \Time & \Time \\[4pt] \end{array} \mkern-3mu",
    r"\frac{`{python} C.saved_str`}{`{python} C.total_str`}",
    r"\Glyph{B} + 5\,\text{s} + \operatorname*{arg\,max}_{i}",
    # A power, an inverse, a transpose, or the best value
    r"\Time^2 + \Devices^{-1} + \Coordinates^\top + \Time^* + \Coordinates^{*\top}",
    r"\DataSize^{\Exponent} + \DataSize^{-\Exponent} + \Time^{\,\Devices} + 2^{\DecodeTime}",
    # An index
    r"\Time_i + \Time_0 + \Time_{k+1} + \Time^{(i)} + \LinkBandwidth^{\,i} + \Weights_{\Layer}",
    r"\Weights^{(\Layer)} + \Weights^{(\Layer-1)} + \Weights^{(1)}",
    r"\Time_{(1)} \le \Time_{(k)} + \Time_{0:\Devices} + \Time_{k:k+1}",
    r"\Time^{*(i)} + \Time_{(\lceil \Devices \LinkBandwidth \rceil)}",
    r"\Time^{\Devices_i} + \Time^{(\Devices_i)}",
    r"{\DecodeTime}_i + \DecodeTime^2 + {\Velocity{}}_k",
    r"\Activation'",
]

# math: the (text, kind) pairs it must report
RAW = {
    r"N + \alpha": [("N", "letter"), (r"\alpha", "greek")],
    r"\sum_{i=1}^{N} x_j": [("N", "letter"), ("x", "letter")],
    r"A_{i0}B_{0j}": [("A", "letter"), ("B", "letter")],
    r"\text{top-}k": [("k", "letter")],
    r"d + e": [("d", "letter"), ("e", "letter")],
    r"2d\Time": [("d", "letter")],
    r"T^{T}": [("T", "letter")],
    r"G=\text{A}": [("G", "letter")],
    # A label is part of the symbol
    r"(A_{\text{part}})^N": [(r"A_{\text{part}}", "letter"), ("N", "letter")],
    r"\alpha_{\text{lr}}": [(r"\alpha_{\text{lr}}", "greek")],
    r"\mathbf{q}_{\text{des}}": [(r"\mathbf{q}_{\text{des}}", "form")],
    r"\hat{x} + \mathsf{y}": [(r"\hat{x}", "form"), (r"\mathsf{y}", "form")],
    r"\Bandwidth_{\text{disk}}": [(r"\Bandwidth_{\text{disk}}", "decorated")],
    r"\Time^{\text{new}}": [(r"\Time^{\text{new}}", "decorated")],
    r"\Weights^{(\DataSize)}": [(r"\Weights^{(\DataSize)}", "decorated")],
    r"\Time'": [(r"\Time'", "decorated")],
    r"\DecodeTime_i": [(r"\DecodeTime_{i}", "double-script")],
    r"{\Velocity}_k": [(r"{\Velocity}_", "accent-group")],
    r"2^\Devices": [(r"^\Devices", "unbraced-script")],
    r"\NotRegistered + \foo": [(r"\NotRegistered", "unknown"), (r"\foo", "unknown")],
    r"\OldBandwidth": [(r"\OldBandwidth", "alias")],
}


@pytest.mark.parametrize("math", ALLOWED)
def test_allowed(math):
    assert raw_symbols(math, KNOWN) == []


@pytest.mark.parametrize("math, expected", RAW.items(), ids=RAW)
def test_raw(math, expected):
    assert [(raw.text, raw.kind) for raw in raw_symbols(math, KNOWN)] == expected


def test_a_macro_must_be_declared():
    found = raw_symbols(r"\Time + \LinkBandwidth", KNOWN, declared={"Time"})
    assert [(raw.text, raw.kind) for raw in found] == [(r"\LinkBandwidth", "out-of-scope")]


@pytest.mark.parametrize(
    "math, names",
    {
        r"\beta": ["LinkBandwidth", "Exponent"],
        r"T_{\text{decode}} + 1": ["DecodeTime"],  # not Time, which matches only the T
        r"\OldBandwidth": ["Bandwidth"],
        r"\foo": [],
        "x": [],
    }.items(),
)
def test_candidates(math, names):
    [raw] = raw_symbols(math, KNOWN)
    assert [symbol.macro for symbol in candidates(math, raw, KNOWN)] == names


def test_positions_count_tokens():
    assert raw_symbols(r"2 + A_{\text{x}}", KNOWN) == [RawSymbol(r"A_{\text{x}}", "letter", 4, 12)]
