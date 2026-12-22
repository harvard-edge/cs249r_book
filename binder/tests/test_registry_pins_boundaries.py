"""Number-boundary rules of the registry pin checker.

Each case is a reader-visible edit that changes a pinned number without
touching the quote (it must be caught), or ordinary prose next to a quote
that must not be mistaken for a longer number. The cases come from the
Codex re-audits of 2026-12-18 (second F2; third N1; fourth G1, G2, G4; fifth H1).
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools" / "audit"))
import registry_pins as rp  # noqa: E402

EXTENDED = [
    ("800 MB", "is 1,", " / 51"),
    ("800 MB", "is 1{,}", " / 51"),
    ("800 MB", "is 1\\,", " / 51"),
    ("800 MB", "is 1'", " / 51"),
    ("800 MB", "is 1\u2019", " / 51"),
    ("800 MB", "is 1 ", " / 51"),
    ("800 MB", "is 1  ", " / 51"),
    ("800 MB", "is 1\u2007", " / 51"),
    ("800 MB", "is 1\u2009", " / 51"),
    ("800 MB", "is 1\u202f", " / 51"),
    ("800 MB", "is .", " / 51"),
    ("800 MB", "is \u2212", " / 51"),
    ("800 MB", "is 1", " / 51"),
    ("x 0.003", "288,000 ", "% of checks"),
    ("x 0.003", "288,000 ", " percent"),
    ("x 0.003", "288,000 ", "5"),
    ("x 0.003", "288,000 ", ".5"),
    ("x 1", "a ", ",800"),
    ("Two GPUs hold", "Twenty-", ""),
    ("Two GPUs hold", "Twenty\u2011", ""),
    ("Two GPUs hold", "Twenty ", ""),
    ("GPUs hold", "Two", ""),
]

SEPARATE = [
    ("3D U-Net about", "MLPerf Storage v1.0 ", ""),
    ("201 KB fits", "At INT8 ", ""),
    ("800 MB", "reads ", " / 51 GB/s"),
    ("800 MB", "step 2: ", " / 51"),
    ("x 0.003", "288,000 ", " = 864"),
    ("Two GPUs hold", "Here ", ""),
    ("accelerator time gives", "by on-", ""),
    ("accelerator time gives", "by on\u2011", ""),
]


@pytest.mark.parametrize("quote,before,after", EXTENDED)
def test_edit_that_changes_the_number_is_caught(quote, before, after):
    assert rp._extends_a_number(quote, before, after)


@pytest.mark.parametrize("quote,before,after", SEPARATE)
def test_separate_number_or_word_is_not_flagged(quote, before, after):
    assert not rp._extends_a_number(quote, before, after)


def test_json_escape_decodes_like_the_literal_character():
    assert rp._decode_json_escapes("1\\u202f") == "1\u202f"


@pytest.mark.parametrize("words, value", [
    ("twice the TF32 peak", 2), ("Each fourfold increase", 4), ("at five workers", 5),
    ("by seven workers", 7), ("three Linux boards", 3), ("triples review spend", 3),
    # 2026-12-18 final re-sweep: cardinals to 99, -fold, and fractions.
    ("twenty-three people", 23), ("sixteen FP32 values", 16), ("fifteen nodes", 15),
    ("the roughly ninefold gap", 9), ("falls threefold", 3), ("half the power draw", 0.5),
    ("nearly a third of", 1 / 3), ("one quarter as much", 0.25), ("two thirds of", 2 / 3),
    ("about a fifth of the power", 0.2), ("roughly an eighth as many", 0.125),
    ("holds one-eighth of the state", 0.125), ("a twentieth of the requests", 0.05),
    ("by roughly four-fifths", 0.8), ("under a tenth as much", 0.1), ("a dozen full requests", 12),
    ("more than quadrupled", 4), ("roughly doubling every year", 2), ("the remaining quarter", 0.25),
    # 2026-12-18 typed-match pass: halving, scale words, compound hundreds and thousands.
    ("halving the token price", 0.5), ("if you halve that", 0.5), ("a two-hundred-token reply", 200),
    ("an eight-thousand-token prompt", 8000), ("the million latch trials", 1e6),
    ("the thousand in the final softmax", 1000), ("a single-channel image", 1),
])
def test_spelled_words_name_their_value(words, value):
    assert rp._spelled_number(words) == value


def test_fourfold_is_not_read_as_unrelated_text():
    assert rp._spelled_number("a foursome") is None


def test_ordinal_third_is_not_a_fraction():
    assert rp._spelled_number("the third layer") is None


def test_fraction_matches_at_displayed_precision_only():
    pin = {"quote": "nearly a third of runs", "spelled": "a third", "value": "0.33"}
    assert rp._value_in_quote(pin)
    assert not rp._value_in_quote({**pin, "value": "0.35"})


# 2026-12-18 (Codex gate 14): swapping a track record's napkin math and common
# mistake, or moving a quote to another record, left every global-quote pin green.
TRACK = "staffml/app/src/data/tracks/edge.json"
ROWS = [
    {"id": "a", "scenario": "s", "details": {"napkin_math": "Memory floor: 0.208ms", "common_mistake": "m"}},
    {"id": "b", "scenario": "t", "details": {"napkin_math": "n", "common_mistake": "c"}},
]
PIN = {"file": TRACK, "quote": "Memory floor: 0.208ms", "record": "a", "field": "details.napkin_math"}


def _problem(rows, **pin):
    import json
    return rp._record_owner_problem(json.dumps(rows), {**PIN, **pin})


def test_quote_in_its_record_and_field_passes():
    assert _problem(ROWS) is None


def test_quote_swapped_into_another_field_fails():
    import copy
    rows = copy.deepcopy(ROWS)
    d = rows[0]["details"]
    d["napkin_math"], d["common_mistake"] = d["common_mistake"], d["napkin_math"]
    assert "not in a.details.napkin_math" in _problem(rows)


def test_quote_moved_to_another_record_fails():
    import copy
    rows = copy.deepcopy(ROWS)
    rows[0]["details"]["napkin_math"], rows[1]["details"]["napkin_math"] = "n", "Memory floor: 0.208ms"
    assert _problem(rows) is not None


def test_track_pin_without_record_fails_and_other_json_is_exempt():
    assert "need record" in _problem(ROWS, record=None, field=None)
    assert _problem(ROWS, record=None, field=None, file="books/vol1/x/x_quizzes.json") is None


def test_non_canonical_track_path_is_rejected(monkeypatch):
    """'./staffml/...' must not dodge the record/field rule (Codex gate 15)."""
    monkeypatch.setattr(rp, "_base_namespace", lambda: {})
    for alias in ("./" + TRACK, "staffml/app/src/data/../data/tracks/edge.json"):
        failures = rp.check([{**PIN, "file": alias, "record": None, "field": None, "id": "x",
                              "expr": "0.208", "value": "0.208"}])
        assert failures and "canonical" in failures[0]


@pytest.mark.parametrize("alias", ["STAFFML/app/src/data/tracks/edge.json",
                                   "staffml/app/src/data/tracks/edge.JSON"])
def test_case_variant_path_is_rejected(alias):
    """A case-insensitive filesystem would read these; the pin must not (Codex gate 16)."""
    assert rp._path_problem(alias) is not None
    # The track files were retired (2026-12-18); any tracked file shows the
    # exact spelling passes.
    assert rp._path_problem("binder/tools/audit/registry_pins.py") is None
    assert rp._path_problem("BINDER/tools/audit/registry_pins.py") is not None


# 2026-12-18, Codex gate 18 S2-3/S2-4: a word quote may not stop short of a longer
# number, separators are normalized, and a fraction never matches an integer display.
@pytest.mark.parametrize("words, value", [
    ("three-quarters", 0.75), ("twenty-onefold", 21), ("twenty\u2011one", 21), ("twenty one", 21),
    ("twenty-one-fold", 21), ("two-thirds", 2 / 3), ("one-half", 0.5),
])
def test_separator_and_hyphen_forms_name_their_value(words, value):
    assert rp._spelled_number(words) == pytest.approx(value)


@pytest.mark.parametrize("after", [" hundred micro-batches", " and a half times", " thirds of it", "fold"])
def test_word_quote_cannot_stop_short_of_a_longer_number(after):
    assert rp._extends_a_number("over two", "and ", after)


def test_word_quote_followed_by_ordinary_prose_is_complete():
    assert not rp._extends_a_number("over two", "and ", " micro-batches per step")


def test_fraction_never_matches_an_integer_display():
    assert not rp._value_in_quote({"quote": "about a fifth of it", "spelled": "a fifth", "value": "0"})
    assert rp._value_in_quote({"quote": "about a fifth of it", "spelled": "a fifth", "value": "0.2"})


# 2026-12-18, Codex gates 18 S2-5 and 20 S2-4: a pin on a matplotlib SVG comment
# also checks that the glyphs drawn after it are the font's outlines for that text.
_LADDER = (rp.REPO_ROOT / "books/vol2/03_network_fabrics/images/svg/network_fabrics_physical_reach_ladder.svg")


def _outline(svg, glyph):
    return re.search(rf'<path id="{glyph}" d="([^"]+)"', svg).group(1)


def test_svg_glyphs_match_comments_and_font():
    assert rp._svg_glyph_problem(_LADDER.read_text(encoding="utf-8")) is None


def test_svg_glyph_reference_swap_is_caught():
    svg = _LADDER.read_text(encoding="utf-8")
    old = '<use xlink:href="#TeXGyreHeros-Regular-7a" transform="translate(166.78125 0)"/>'
    assert svg.count(old) >= 1
    edited = svg.replace(old, old.replace("Regular-7a", "Regular-6b"), 1)
    assert rp._svg_glyph_problem(edited) is not None


def test_svg_glyph_outline_swap_is_caught():
    svg = _LADDER.read_text(encoding="utf-8")
    zero, three = _outline(svg, "TeXGyreHeros-Regular-7a"), _outline(svg, "TeXGyreHeros-Regular-6b")
    edited = svg.replace(f'id="TeXGyreHeros-Regular-7a" d="{zero}"', f'id="TeXGyreHeros-Regular-7a" d="{three}"', 1)
    assert edited != svg
    assert rp._svg_glyph_problem(edited) is not None


# 2026-12-18, Codex gate 21 S2-4: a glyph hidden, stacked, moved, re-referenced,
# or overlaid, and a renamed text group, all fail.
_ZERO = '<use xlink:href="#TeXGyreHeros-Regular-7a" transform="translate(166.78125 0)"/>'


@pytest.mark.parametrize("old, new", [
    (_ZERO, _ZERO.replace("/>", ' display="none"/>')),
    (_ZERO, _ZERO.replace("/>", ' style="visibility: hidden"/>')),
    (_ZERO, _ZERO.replace("166.78125", "111.1875")),
    (_ZERO, _ZERO.replace("166.78125 0", "166.78125 40")),
    (_ZERO, _ZERO.replace("/>", ' href="#TeXGyreHeros-Regular-6b"/>')),
    ('<g id="text_6">', '<g id="reach_label">'),
    ('<g id="text_6">', '<g id="text_6" opacity="0">'),
    ("</svg>", '<text x="30" y="57">3–33 m</text></svg>'),
    ("</style>", " #text_6 {display: none}</style>"),
])
def test_svg_glyph_tampering_is_caught(old, new):
    svg = _LADDER.read_text(encoding="utf-8")
    assert old in svg
    assert rp._svg_glyph_problem(svg.replace(old, new, 1)) is not None


def test_svg_renamed_group_with_swapped_glyph_is_caught():
    svg = _LADDER.read_text(encoding="utf-8").replace('<g id="text_6">', '<g id="reach_label">', 1)
    assert rp._svg_glyph_problem(svg.replace(_ZERO, _ZERO.replace("Regular-7a", "Regular-6b"), 1)) is not None


# 2026-12-18, Codex gate 19 S2-1/S2-2: a spelled phrase must stand in its quote as
# a whole number, and compounds the table lacks name no number at all.
@pytest.mark.parametrize("words, value", [
    ("ten thousand", 10000), ("seven-billion", 7e9), ("two\u2011hundred", 200), ("one million", 1e6),
    ("two thirds", 2 / 3), ("twenty one", 21),
])
def test_scale_and_fraction_compounds(words, value):
    assert rp._spelled_number(words) == pytest.approx(value)


@pytest.mark.parametrize("words", ["three halves", "one hundred thousand"])
def test_unsupported_compound_names_no_number(words):
    assert rp._spelled_number(words) is None


@pytest.mark.parametrize("quote, spelled, value", [
    ("Those same ten million contact events", "million", "1000000"),
    ("the singleton-channel case", "single", "1"),
    ("about four-fifths of the way", "four", "4"),
    ("a ninefold budget gap", "nine", "9"),
    ("a job on ten thousand GPUs", "ten", "10"),
])
def test_spelled_part_of_a_longer_number_fails(quote, spelled, value):
    assert not rp._value_in_quote({"quote": quote, "spelled": spelled, "value": value})


@pytest.mark.parametrize("quote, spelled, value", [
    ("on one eight-H100 machine", "eight", "8"),
    ("breach that threshold six quarters later", "six", "6"),
    ("about four-fifths of the way", "four-fifths", "0.80"),
    ("a job on ten thousand GPUs", "ten thousand", "10000"),
])
def test_spelled_whole_number_passes(quote, spelled, value):
    assert rp._value_in_quote({"quote": quote, "spelled": spelled, "value": value})


def test_quote_ending_mid_word_is_part_of_a_longer_number():
    assert rp._extends_a_number("rack total by four", "the ", "teen nodes")


# 2026-12-18, Codex gate 20 S2-1/S2-2: one compound recognizer at quote edges
# and inside spelled phrases (dozen, mixed fractions, digit multipliers, "and").
@pytest.mark.parametrize("quote, before, after", [
    ("split across two", "forcing a ", ' dozen"'),
    ("by four", "total ", " dozen assigns"),
    ("over two", "x ", " and one half"),
    ("by four", "x ", " and three quarters"),
    ("million contact events", "Those same 2 ", " in"),
])
def test_compound_continuation_at_quote_edges(quote, before, after):
    assert rp._extends_a_number(quote, before, after)


@pytest.mark.parametrize("quote, before, after", [
    ("one", "", " eight-GPU node"),
    ("175", "GPT-3 has ", " billion parameters"),
    ("six", "threshold ", " quarters later"),
])
def test_adjacent_but_separate_numbers(quote, before, after):
    assert not rp._extends_a_number(quote, before, after)


@pytest.mark.parametrize("words", [
    "one hundred and five", "one hundred ten", "one hundred twenty-three", "twenty onefold",
    "two trillion", "three and one half", "three halves",
])
def test_partial_readings_name_no_number(words):
    assert rp._spelled_number(words) is None


def test_digit_multiplier_before_spelled_scale_fails():
    assert not rp._value_in_quote({"quote": "Those same 2 million contact events", "spelled": "million",
                                   "value": "1000000"})


# 2026-12-18, Codex gate 21 S2-1/S2-2/S3: fractional multipliers, TeX ties,
# hyphenated mixed fractions, ordinals, and "score".
@pytest.mark.parametrize("quote, before, after", [
    ("million contact", "Those same one and a half ", " events"),
    ("million contact", "Those same half a ", " events"),
    ("million contact", "Those same two-thirds of a ", " events"),
    ("over two", "x ", "~hundred micro"),
    ("over two", "x ", "~dozen micro"),
    ("by four", "total ", "-and-a-half assigns"),
    ("by four", "total ", "\u2011and\u2011a\u2011half assigns"),
    ("twenty", "", "-first"),
])
def test_gate21_continuations(quote, before, after):
    assert rp._extends_a_number(quote, before, after)


@pytest.mark.parametrize("words", ["one and a half million", "half a million", "twenty-first", "twenty-third",
                                   "one millionth", "two-thirds of a million"])
def test_gate21_partial_readings_name_no_number(words):
    assert rp._spelled_number(words) is None


@pytest.mark.parametrize("words, value", [("two-and-a-half", 2.5), ("two\u2011and\u2011a\u2011half", 2.5),
                                          ("tens", 10)])
def test_gate21_whole_readings(words, value):
    assert rp._spelled_number(words) == pytest.approx(value)


@pytest.mark.parametrize("quote, before, after", [
    ("one", "", " of the"), ("one", "", " or two"), ("one", "a ", "-second clip"), ("two", "", " score higher"),
])
def test_gate21_separate_constructions(quote, before, after):
    assert not rp._extends_a_number(quote, before, after)


# 2026-12-18, Codex gate 22 S2-1: a number shown twice in one quote lets either
# copy certify the other, unless the pin declares the repeat.
@pytest.mark.parametrize("pin", [
    {"quote": "four-node rack total by four assigns", "spelled": "four", "value": "4"},
    {"quote": "Why do INT4 weights give 4 times and 4 bytes", "value": "4"},
    {"quote": "50,000 h / 1,000 = 50 h, then 50 more", "value": "50"},
])
def test_repeated_value_fails(pin):
    assert not rp._value_in_quote(pin)


@pytest.mark.parametrize("pin", [
    {"quote": "$4{\\times}4{\\times}4$ mesh", "value": "4", "repeats": 3},
    {"quote": "50,000 h / 1,000 = 50 h.", "value": "50"},
    {"quote": "Why do INT4 weights give about 3.1x rather than 4x?", "value": "4"},
    {"quote": "the leaf target moves from p99 to roughly p99.99.", "value": "99.99"},
    {"quote": "\\foreach \\b in {0,80,200,400}{", "value": "80"},
])
def test_single_or_declared_value_passes(pin):
    assert rp._value_in_quote(pin)


# Codex gate 22 S2-2: markup, vulgar fractions, TeX spaces and zero before a scale.
@pytest.mark.parametrize("before, quote, after", [
    ("Those same **2** ", "million contact", " events"),
    ("Those same **two** ", "million contact", " events"),
    ("Those same $2$ ", "million contact", " events"),
    ("Those same 1\u00bd ", "million contact", " events"),
    ("Those same zero ", "million contact", " events"),
    ("x ", "feedback (up to two", "\\ dozen"),
    ("x ", "feedback (up to two", "\\,dozen"),
])
def test_formatted_multipliers_continue(before, quote, after):
    assert rp._extends_a_number(quote, before, after)


def test_spoken_decimal_names_no_number():
    assert rp._spelled_number("two point five million") is None


# Codex gate 22 S2-3: a range label must stay on its own row.
def test_svg_owner_holds_on_the_committed_ladder():
    svg = _LADDER.read_text(encoding="utf-8")
    for label, owner in (("<!-- 1\u20133 m -->", "DAC"), ("<!-- 3\u201330 m -->", "AOC"), ("<!-- &gt;30 m -->", "Optics")):
        assert rp._svg_owner_problem(svg, {"quote": label, "svg_owner": owner}) is None


def test_svg_swapped_rows_are_caught():
    svg = _LADDER.read_text(encoding="utf-8")
    a, b = "translate(25.8246 39.437655)", "translate(25.8246 57.280414)"
    assert a in svg and b in svg
    swapped = svg.replace(a, "@A@").replace(b, a).replace("@A@", b)
    assert rp._svg_glyph_problem(swapped) is None  # glyphs and advances are untouched
    assert rp._svg_owner_problem(swapped, {"quote": "<!-- 1\u20133 m -->", "svg_owner": "DAC"}) is not None


# 2026-12-18, gate 22 follow-up: one id names one pin.
def test_duplicate_ids_fail():
    pin = {"id": "X-1", "file": "binder/tools/audit/registry_pins.py", "quote": "def check(", "expr": "1", "value": "1"}
    failures = rp.check([pin, dict(pin)])
    assert any("id is used by more than one pin" in f for f in failures)



# 2026-12-18, Codex gate 23 S2-4: wrapped or bracketed multipliers before a scale.
@pytest.mark.parametrize("before", [
    "Those same $\\frac{1}{2}$ ", "Those same $\\mathbf{2}$ ", "Those same $\\text{two}$ ",
    "Those same $ {2} $ ", "Those same (2) ", "Those same $\\tfrac{3}{4}$ ",
])
def test_wrapped_multipliers_continue(before):
    assert rp._extends_a_number("million contact", before, " events")


def test_plain_words_before_a_scale_do_not_continue():
    assert not rp._extends_a_number("million contact", "Those same ", " events")


# Codex gate 23 S2-5: a thousands group is not a list item; a bracketed pair is.
def test_value_inside_grouped_number_is_not_counted():
    assert rp._value_spans({"quote": "Group A: TP 4,500, FN ", "value": "500"}) == []
    assert rp._value_spans({"quote": "TP 4,500, FN 500", "value": "500"}) == [(13, 16)]


def test_bracketed_pair_and_list_items_count():
    assert rp._value_spans({"quote": "\\node[]at(TT2){matrix(6,768)};", "value": "768"}) != []
    assert rp._value_spans({"quote": "\\foreach \\b in {0,80,200,400}{", "value": "200"}) != []


def test_value_spans_index_the_quote_as_written():
    q = "\\times 3{,}000 \\text{ min}"
    (a, b), = rp._value_spans({"quote": q, "value": "3,000"})
    assert q[a:b] == "3{,}000"


# Codex gate 23 S2-5: repeats must name its slots in form.
# FORM-PROBE: a 7 by 7 grid
def test_repeats_needs_matching_form():
    quote = "FORM-PROBE: a " + "7 by 7 grid"
    pin = {"id": "R-1", "file": "binder/tests/test_registry_pins_boundaries.py", "quote": quote,
           "expr": "7", "value": "7", "repeats": 2}
    assert any("needs form" in f for f in rp.check([pin]))
    pin["form"] = "FORM-PROBE: a {v} by {v} grid"
    assert rp.check([pin]) == []
    pin["form"] = "FORM-PROBE: a {v} by 7 grid"
    assert any("value moved within its quote" in f for f in rp.check([pin]))


# Codex gate 24 S2-1: every pin names its slot, so a value that moves within a
# refreshed quote fails ("{\times}224$ |" -> "{\times}112$ (224 pixels wide) |").
# SLOT-PROBE: {\times}112$ (224 pixels wide) |
def test_single_value_moving_within_its_quote_fails():
    pin = {"id": "S-1", "file": "binder/tests/test_registry_pins_boundaries.py",
           "quote": "SLOT-PROBE: {\\times}112$ (224 pixels wide) |", "expr": "224", "value": "224",
           "form": "SLOT-PROBE: {\\times}{v}$ |"}
    assert any("value moved within its quote" in f for f in rp.check([pin]))
    pin["form"] = rp.slot_form(pin)
    assert pin["form"] == "SLOT-PROBE: {\\times}112$ ({v} pixels wide) |"
    assert rp.check([pin]) == []


# Codex gate 24 S2-4: a sign belongs to its number; a range or a joiner is not a sign.
@pytest.mark.parametrize("quote,value,counted", [
    ("populated minus-3-millimeter cell", "3", False),
    ("populated plus-3-millimeter cell", "3", True),
    ("populated minus-3-millimeter cell", "-3", True),
    ("| -6% |", "6", False),
    ("a \u22126 shift", "6", False),
    ("$10^{-9}$ per hour", "9", False),
    ("$10^{-9}$ per hour", "-9", True),
    ("10 to the minus 9 per hour", "-9", True),
    ("plus or minus 9.8 points", "9.8", True),
    ("draws 7--15 W", "15", True),
    ("draws 7-15 W", "15", True),
    ("draws 7\u201315 W", "15", True),
    ("|          20         |    -10 terminating    |", "-10", True),
    ("|          20         |    -10 terminating    |", "10", False),
])
def test_signs(quote, value, counted):
    assert bool(rp._value_spans({"quote": quote, "value": value})) == counted


# Codex gate 24 S3: a 3-digit-group value inside a longer grouped number does not count.
@pytest.mark.parametrize("quote,value", [
    ("TP (4,500) cases", "500"), ("a 4,500.25 total", "500.25"), ("4,500,000 rows", "500,000"),
])
def test_grouped_numbers_hide_their_groups(quote, value):
    assert rp._value_spans({"quote": quote, "value": value}) == []


# Codex gate 24 S2-5: compact fractions, scalable delimiters, siunitx and any
# unresolved math directly before a bare scale word count as a multiplier.
@pytest.mark.parametrize("before", [
    "Those same $\\frac12$ ", "Those same $\\left(2\\right)$ ", "Those same $\\num{2}$ ",
    "Those same \\SI{2}{} ", "Those same $\\sqrt{4}$ ", "Those same $\\mathcal{N}$ ",
])
def test_math_multipliers_continue(before):
    assert rp._extends_a_number("million contact", before, " events")


def test_article_scale_after_markup_is_not_a_multiplier():
    assert not rp._extends_a_number("A thousand clean runs", "\\item ", " prove")


# Codex gate 25 S2-3 and S3: one sign grammar for both polarities.
@pytest.mark.parametrize("quote,value,counted", [
    ("9 minus 6", "6", True), ("9 minus 6", "-6", False),
    ("plus or minus 6", "-6", False), ("plus or minus 6", "6", True),
    ("| \u2212 6% |", "6", False), ("| \u2212 6% |", "-6", True),
    ("1e-9 per hour", "9", False),
    ("populated minus\u20113-millimeter", "3", False),
    ("populated \u2212 3-millimeter", "3", False),
    ("T \u2212 5.6 s", "5.6", True),
    ("\\TimeInstant - 10$ when", "10", True),
    ("x.magnitude - 5.6) < 1e-9", "5.6", True),
    ("- 1 percent for 2 hours", "1", True),
    ("\\begin{bmatrix} -0.414 \\\\ 0.0", "-0.414", True),
    ("so = -6 here", "-6", True),
    ("\\approx -6 here", "6", False),
])
def test_sign_grammar(quote, value, counted):
    assert bool(rp._value_spans({"quote": quote, "value": value})) == counted


def test_sign_before_the_quote_counts():
    pin = {"quote": "62 ms is that first wait", "value": "62"}
    assert rp._value_spans(dict(pin, _before="the first arrival waits \u2212 ")) == []
    assert rp._value_spans(dict(pin, _before="the first arrival waits minus ")) == []
    assert rp._value_spans(dict(pin, _before="the first arrival waits ")) != []


# Codex gate 25 S2-1: a dimension is pinned through its whole shape.
def test_shape_extent_and_x_separator():
    t = "Resize to $3{\\times}224{\\times}224$ |"
    a = t.index("224")
    s, e = rp._shape_extent(t, a, a + 3)
    assert t[s:e] == "3{\\times}224{\\times}224"
    u = "a 224x224 input"
    assert u[slice(*rp._shape_extent(u, 2, 5))] == "224x224"
    assert rp._shape_extent("$3 \\times 3/2$", 1, 2) == (1, 2)  # spaced \times is arithmetic
    assert len(rp._value_spans({"quote": "from 224x224 input", "value": "224"})) == 2


# SHAPE-PROBE: resize to 224{\times}224 then crop
def test_pin_on_one_operand_must_quote_the_shape():
    head, tex = "SHAPE-PROBE: resize to ", "{" + "\\" + "times}"  # built so only the comment matches
    pin = {"id": "SH-1", "file": "binder/tests/test_registry_pins_boundaries.py",
           "quote": head + "224" + tex[:2], "expr": "224", "value": "224", "form": head + "{v}" + tex[:2]}
    assert any("quote the whole shape" in f for f in rp.check([pin]))
    pin.update(quote=head + "224" + tex + "224 then", repeats=2, form=head + "{v}" + tex + "{v} then")
    assert rp.check([pin]) == []


# Codex gate 25 S2-4: bracketed math before a bare scale word.
@pytest.mark.parametrize("before", ["Those same $\\left(1+1\\right)$ ", "Those same $\\left[2\\right]$ "])
def test_bracketed_math_multipliers_continue(before):
    assert rp._extends_a_number("million contact", before, " events")


# Codex gate 25 S3: both coordinates of a named pair count.
def test_both_pair_coordinates_count():
    assert rp._value_spans({"quote": "\\node[]at(TT2){matrix(6,768)};", "value": "6"}) != []
    assert rp._value_spans({"quote": "\\node[]at(TT2){matrix(6,768)};", "value": "768"}) != []


# Codex gate 26 S2-2 and S3: short prose words, math minus, numeric subtraction, pair signs.
@pytest.mark.parametrize("quote,value,counted", [
    ("a delay of \u2212 62 ms", "62", False),
    ("is \u2212 6 here", "6", False), ("at \u2212 6 here", "6", False),
    ("a logit of \u2212 2.", "2", False),
    ("9 \u22126 left", "6", True),
    ("$-$ 62 ms is that first wait", "62", False),
    ("T \u2212 5.6 s", "5.6", True),
    ("\\node[]at(TT2){matrix(-6,768)};", "6", False),
    ("save (ROI \u22129.1%) and", "9.1", False), ("save (ROI \u22129.1%) and", "-9.1", True),
    ("TB/s \u22120.05", "0.05", True), ("x \u22125", "5", True),
])
def test_sign_grammar_short_words(quote, value, counted):
    assert bool(rp._value_spans({"quote": quote, "value": value})) == counted


# Codex gate 26 S2-5: spacing entities and multiplying words before a bare scale word.
@pytest.mark.parametrize("before", ["Those same 2&nbsp;", "Those same 2&#8239;", "Roughly twice a ", "double the "])
def test_entity_and_word_multipliers_continue(before):
    assert rp._extends_a_number("million contact", before, " events")


def test_shape_coverage_flags_an_unpinned_operand():
    pin = {"id": "SC-1", "file": "binder/tests/test_registry_pins_boundaries.py",
           "quote": "SHAPE-PROBE: resize to 224" + "{" + "\\" + "times}224 then", "value": "224"}
    assert rp.shape_coverage([pin]) == []  # both operands are copies of the pinned value


# Codex gate 27 S2-3 and S3: capitalized labels, units before a dash, entities, signed pairs.
@pytest.mark.parametrize("quote,value,counted", [
    ("Wait \u2212 62 ms is", "62", False), ("Wait \u2212 62 ms is", "-62", True),
    ("124 ms \u2212 62 ms is", "62", True), ("2 times \u2212 3 here", "3", False),
    ("an offset of \u2212&nbsp;30 ms past", "30", False),
    ("a delay of &minus;30 ms", "30", False), ("a delay of &minus;30 ms", "-30", True),
    ("\\node[]at(TT2){matrix(-6,768)};", "-6", True), ("\\node[]at(TT2){matrix(-6,768)};", "768", True),
    ("\\node[]at(TT2){matrix(+6,768)};", "+6", True), ("\\node[]at(TT2){matrix(6,768)};", "-6", False),
])
def test_sign_grammar_labels_units_entities_pairs(quote, value, counted):
    assert bool(rp._value_spans({"quote": quote, "value": value})) == counted


# Codex gate 28 checker S2-3: every Unicode space and HTML5 space name sits
# inside a sign, and the word "minus" after a number and unit subtracts.
@pytest.mark.parametrize("quote,value,counted", [
    ("a loss of \u2212\u200262 ms", "62", False), ("a loss of \u2212\u200262 ms", "-62", True),
    ("a loss of -&NonBreakingSpace;62 ms", "62", False), ("a loss of -&NonBreakingSpace;62 ms", "-62", True),
    ("a loss of &ensp;&minus;&ensp;62 ms", "62", False),
    ("124 ms minus 62 ms is", "62", True), ("124 ms minus 62 ms is", "-62", False),
    ("a reading of minus 62 ms", "62", False), ("a reading of minus 62 ms", "-62", True),
])
def test_sign_grammar_unicode_spaces_and_word_minus(quote, value, counted):
    assert bool(rp._value_spans({"quote": quote, "value": value})) == counted


# Codex gate 29 S2-1/S2-2: entity names with digits or several characters, and
# only a recognized unit (not "was" or "reports") makes a following minus subtract.
@pytest.mark.parametrize("quote,value,counted", [
    ("The change at p99 was minus 62 ms", "62", False), ("The change at p99 was minus 62 ms", "-62", True),
    ("Stage 2 reports negative 62 ms", "62", False), ("Stage 2 reports negative 62 ms", "-62", True),
    ("124 \u03bcs minus 62 \u03bcs", "62", True), ("124 \u00b5s minus 62 \u00b5s", "62", True),
    ("8 GB/s \u2212 2 GB/s", "2", True), ("40 percent minus 5 percent", "5", True),
    ("of \u2212&emsp13;70 ms", "70", False), ("of \u2212&emsp14;70 ms", "-70", True),
    ("of \u2212&ThickSpace;70 ms", "70", False), ("of \u2212&ThickSpace;70 ms", "-70", True),
])
def test_sign_grammar_recognized_units_and_entity_names(quote, value, counted):
    assert bool(rp._value_spans({"quote": quote, "value": value})) == counted


# Codex gate 30 S2-1/S2-2: "negative" is unary, a numbered label is not a
# quantity, and binary bytes, cycles, time aliases and word rates are units.
@pytest.mark.parametrize("quote,value,counted", [
    ("Table 2 calls minus 62 ms an outlier", "62", False), ("Table 2 calls minus 62 ms an outlier", "-62", True),
    ("the profiler assigns the first 2 calls negative 70 ms", "70", False),
    ("the profiler assigns the first 2 calls negative 70 ms", "-70", True),
    ("124 GiB minus 62 GiB", "62", True), ("124 GiB minus 62 GiB", "-62", False),
    ("124 cycles minus 62 cycles", "62", True), ("124 tokens/s minus 62 tokens/s", "62", True),
    ("the difference of 124 msec minus 62 msec", "62", True), ("12 calls minus 2 calls", "2", True),
])
def test_sign_grammar_unary_negative_labels_and_more_units(quote, value, counted):
    assert bool(rp._value_spans({"quote": quote, "value": value})) == counted


# Codex gate 31 S2-3 and its book probes: a quantity may carry a short noun
# phrase ("100 ms request target"), and a variable or acronym ("PUE", "t")
# before "minus" is the left operand.
@pytest.mark.parametrize("quote,value,counted", [
    ("the 100 ms request target minus 70 ms of model execution", "70", False),
    ("the 100 ms request target minus 70 ms of model execution", "-70", False),
    ("a 50 ms budget minus 20 ms", "20", False), ("PUE minus 1", "1", True), ("PUE minus 1", "-1", False),
    ("t minus 2", "2", True), ("a minus 3 shift", "-3", True), ("124 ms was minus 62 ms", "-62", True),
])
def test_sign_grammar_quantity_phrases_and_variable_operands(quote, value, counted):
    assert bool(rp._value_spans({"quote": quote, "value": value})) == counted


# Codex gate 48: a second sign before a quote whose own sign stands behind an
# opening math delimiter or bracket.
@pytest.mark.parametrize("before,extends", [
    ("advantage gives ", False), ("advantage gives \u2212", True), ("advantage gives -", True),
    ("advantage gives minus ", True), ("the reward 1 \u2212 ", False),
])
def test_second_sign_before_a_grouped_signed_quote(before, extends):
    assert rp._extends_a_number("$(-1/3)/\\sqrt{2/9}=-1/\\sqrt 2$", before, " for") == extends


# Codex gate 47: spacing inside or after a braced TeX minus, and a sign word
# before a quote that opens with its own sign.
@pytest.mark.parametrize("head,signed", [
    ("stage-3 ${-} ", True), ("stage-3 ${-}\\,", True), ("stage-3 ${ - }", True), ("stage-3 $- {}", True),
    ("stage-3 $-{} ", True), ("$5 {-} ", False), ("$5{-}", False),
])
def test_sign_grammar_spaced_braced_minus(head, signed):
    assert (rp._sign_start(head) is not None) == signed


@pytest.mark.parametrize("before,extends", [
    ("| INT8 | minus ", True), ("| INT8 | negative ", True), ("| INT8 | Minus ", True),
    ("| INT8 | \u2212 ", True), ("the 10 dB minus ", False), ("10 \u2212 ", False), ("| INT8 | ", False),
    ("| INT8 |" + " " * 45 + "- ", True), ("\n- ", False),
])
def test_word_sign_before_a_signed_quote(before, extends):
    assert rp._extends_a_number("-128 to 127", before, " |") == extends


# Codex gate 46: spaced doubled signs, a closed emphasis pair before a space,
# invisible joiners and braced TeX minus signs.
@pytest.mark.parametrize("quote,before,extends", [
    ("-128 to 127", "| INT8 | \u2212 ", True), ("-128 to 127", "| INT8 | \u2212\u2009", True),
    ("\u22125</tspan>", '<tspan dy="-5">&#8722; ', True), ("-5 dB", "the 10 dB \u2212 ", False),
    ("-5 dB", "gain (10) \u2212 ", False), ("-128 to 127", "| INT8 | **\u2212** ", True),
    ("-128 to 127", "| INT8 | -\\,", True), ("-128 to 127", "| INT8 | \u2212&NoBreak;", True),
])
def test_spaced_second_sign_before_a_signed_quote(quote, before, extends):
    assert rp._extends_a_number(quote, before, " x") == extends


@pytest.mark.parametrize("head,signed", [
    ("-5ef3, **\u2212** ", True), ("-5ef3, *\u2212* ", True), ("| **\u2212**\u2009**", True),
    ("-5ef3, \u2212&NoBreak;", True), ("-5ef3, \u2212\u2060", True), ("-5ef3, \u2212\u200b", True),
    ("stage-3 ${-}", True), ("stage-3 $-{}", True), ("$5{-}", False), ('.to("Hz**-', True),
])
def test_sign_grammar_joiners_braces_and_spaced_emphasis(head, signed):
    assert (rp._sign_start(head) is not None) == signed


# Codex gate 45: a second sign before a quote that opens with its own sign, a
# sign in its own emphasis pair beside an emphasized value, and escaped
# spacing between a sign and its digits.
@pytest.mark.parametrize("quote,before,extends", [
    ("\u22125</tspan></text>", '<tspan dy="-5">', False), ("\u22125</tspan></text>", '<tspan dy="-5">\u2212', True),
    ("\u22125</tspan></text>", '<tspan dy="-5">&#8722;', True), ("-128 to 127", "INT8 covers ", False),
    ("-128 to 127", "INT8 covers \u2212", True), ("-128 to 127", "INT8 covers -", True),
    ("-128 to 127", "INT8 covers $-$", True), ("-5 dB", "the 10 dB \u2212 ", False),
])
def test_second_sign_before_a_signed_quote(quote, before, extends):
    assert rp._extends_a_number(quote, before, " x") == extends


@pytest.mark.parametrize("head,signed", [
    ("| **\u2212****", True), ("| **-****", True), ("| _\u2212___", True), ("the \u2212\\ ", True),
    ("stage-3 $-\\,", True), ("stage-3 $-\\!", True), ("stage-3 $\u2212\\quad ", True),
    ('.to("Hz**-', True), ("| **", False), ("the 124 ms \u2212\\ ", False),
])
def test_sign_grammar_emphasized_signs_and_escaped_spacing(head, signed):
    assert (rp._sign_start(head) is not None) == signed


# Codex gate 44: a labeled number ("stage-3", "Table 2") is never a left
# operand, so a minus after it signs the next number; identifiers are not labels.
@pytest.mark.parametrize("head,signed", [
    ("ResNet-50's stage-3 \u2212", True), ("- **Stage-3 \u2212", True), ("only the stage-3 \u2212 ", True),
    ("the stage-3 minus ", True), ("Table 2 \u2212", True), ("step 3 \u2212", True),
    ("check(abs(s3_phase2 - ", False), ("the 124 ms \u2212", False), ("ResNet-50 \u2212", False),
])
def test_sign_grammar_labeled_numbers(head, signed):
    assert (rp._sign_start(head) is not None) == signed


# The quote holds two 3s: a flipped first operand leaves one positive copy,
# which moves the slot form, so check() fails the pin.
@pytest.mark.parametrize("before,value,copies", [
    ("ResNet-50's stage-3 $", "3", 2), ("ResNet-50's stage-3 \u2212$", "3", 1),
    ("ResNet-50's stage-3 -$", "3", 1), ("ResNet-50's stage-3 &minus;$", "3", 1),
    ("ResNet-50's stage-3 minus $", "3", 1), ("ResNet-50's stage-3 \u2212$", "-3", 1),
    ("ResNet-50's stage-3 $", "-3", 0),
])
def test_sign_before_math_opener_outside_the_quote(before, value, copies):
    pin = {"quote": "3{\\times}3$ convolution", "value": value, "_before": before, "_clause_before": before}
    assert len(rp._value_spans(pin)) == copies


# Edge mutation sweep after gate 43: a sign inserted before every pin whose
# quote opens with its value. Sentence ends, possessives, operators and range
# dashes, emphasis and the approximation tilde, and encoded or math-span signs
# at the quote edge all keep the sign.
@pytest.mark.parametrize("head,signed", [
    ("answer: 6.35. \u2212", True), ("answer: 6.35. \u2212 ", True), ("10 days. \u2212", True),
    ("before 2010; \u2212", True), ("Added data's \u2212", True), ("Added data's minus ", True),
    ("0.25 - \u2212", True), ("10^{-5}$--\u2212", True), ("| \u2212~", True), ("| \u2212**$", True),
    ("the 124 ms \u2212", False), ("124 ms minus ", False), ("4--", False), ("4 - ", False),
    ("t minus ", False), ("PUE minus ", False), ("7 per \\$10,000. Added data's ", False),
])
def test_sign_grammar_edge_mutation_classes(head, signed):
    assert (rp._sign_start(head) is not None) == signed


@pytest.mark.parametrize("before", ["answer: 10 days. &minus;", "answer: 10 days. &#8722;", "answer: 10 days. $-$"])
def test_encoded_sign_at_quote_edge_extends_the_number(before):
    assert rp._extends_a_number("1,000 examples at 100 per day", before, " x")


def test_plain_text_at_quote_edge_does_not_extend():
    assert not rp._extends_a_number("1,000 examples at 100 per day", "answer: 10 days. ", " x")


# Codex gate 43: a currency prefix or an opening math delimiter between a sign
# and its digits does not hide the sign, inside a quote or at its start.
@pytest.mark.parametrize("quote,value,counted", [
    ("| NVMe SSD | \\$100\u2013300 |", "100", True),
    ("| NVMe SSD | \u2212\\$100\u2013300 |", "100", False),
    ("| NVMe SSD | \u2212\\$100\u2013300 |", "-100", True),
    ("| NVMe SSD | -\\$100\u2013300 |", "100", False),
    ("| NVMe SSD | &minus;\\$100\u2013300 |", "100", False),
    ("together occupy $2\\times$ the parameter footprint", "2", True),
    ("together occupy \u2212$2\\times$ the parameter footprint", "2", False),
    ("together occupy \u2212$2\\times$ the parameter footprint", "-2", True),
    ("| \\$10K--\\$100K |", "100", True), ("~\\$30,000-\\$44,000 at", "44,000", True),
    ("latency ($10$--$30$ ms)", "30", True), ("a 5\u2212\\$100 range", "100", True),
    ("an initial performance $-$100", "-100", True),
])
def test_sign_grammar_currency_and_math_prefixes(quote, value, counted):
    assert bool(rp._value_spans({"quote": quote, "value": value})) == counted


@pytest.mark.parametrize("before,ok", [("| NVMe SSD | ", True), ("| NVMe SSD | \u2212", False),
                                       ("| NVMe SSD | -", False), ("| NVMe SSD | &minus;", False)])
def test_sign_grammar_currency_prefix_at_quote_start(before, ok):
    pin = {"quote": "\\$100\u2013300", "value": "100", "_before": before, "_clause_before": before}
    assert bool(rp._value_spans(pin)) == ok


# Codex gate 42: more allocation verbs, and a parenthetical deadline after a
# recipient is not a grouped operand.
@pytest.mark.parametrize("quote", [
    "In the illustrative example the scheduler guarantees each request due in 100 ms minus 70 ms of model execution",
    "In the illustrative example the scheduler guarantees each request due in 100 ms \u2212 70 ms of model execution",
    "In the illustrative example the scheduler guarantees each request due in 100 ms &minus;70 ms of model execution",
    "In the illustrative example the scheduler promises each request due in 100 ms minus 70 ms of model execution",
    "the scheduler gives each request (due in 100 ms) minus 70 ms of model execution",
    "the scheduler gives each interactive request (deadline 100 ms) \u2212 70 ms of model execution",
    "the scheduler gives each request (due in 100 ms) &minus;70 ms of model execution",
    "the scheduler gives each request (due in 100 ms) $-$70 ms of model execution",
])
def test_sign_grammar_more_allocation_verbs_and_asides(quote):
    assert not rp._value_spans({"quote": quote, "value": "70"})
    assert not rp._value_spans({"quote": quote, "value": "-70"})


@pytest.mark.parametrize("quote,value", [
    ("the 124 ms minus 62 ms gap", "62"), ("the total (124 ms) minus 62 ms", "62"),
    ("the non-IT term (PUE minus 1) scales", "1"),
])
def test_sign_grammar_grouped_operands_still_subtract(quote, value):
    assert rp._value_spans({"quote": quote, "value": value})


# Codex gate 41: the allocation verb is found across the whole clause, and an
# encoded attached sign after a recipient quantity is ambiguous too.
@pytest.mark.parametrize("quote", [
    "the scheduler gives each interactive request due in 100 ms minus 70 ms of model execution",
    "the scheduler gives each interactive request due in 100 ms \u2212 70 ms of model execution",
    "the scheduler gives each request that must finish in 100 ms minus 70 ms of model execution",
    "the scheduler gives each request due in 100 ms minus **70 ms of model execution**",
    "the scheduler gives each of 32 requests &minus;70 ms of model execution",
    "the scheduler gives each of 32 requests &#8722;70 ms of model execution",
    "the scheduler gives each of 32 requests $-$70 ms of model execution",
    "the scheduler gives jobs due in 100 ms &minus;70 ms of model execution",
])
def test_sign_grammar_long_recipients_and_encoded_signs(quote):
    assert not rp._value_spans({"quote": quote, "value": "70"})
    assert not rp._value_spans({"quote": quote, "value": "-70"})


@pytest.mark.parametrize("quote,value", [
    ("the 124 ms minus 62 ms gap", "62"), ("124 ms &minus; 62 ms", "62"),
    ("a delay of 112 ms leaves &minus;30 ms of margin", "-30"),
])
def test_sign_grammar_same_unit_subtraction_and_signs_after_verbs(quote, value):
    assert rp._value_spans({"quote": quote, "value": value})


# Codex gate 40: a bare quantity before a minus is a left operand only when the
# units match and no allocation verb earlier in the clause makes it a recipient;
# emphasis before the number does not hide its sign.
@pytest.mark.parametrize("quote", [
    "the scheduler gives each of the 32 requests minus 70 ms of model execution",
    "the scheduler gives each of the 32 requests \u2212 70 ms of model execution",
    "the scheduler gives each request due in 100 ms minus 70 ms of model execution",
    "the scheduler gives each request due in 100 ms \u2212 70 ms of model execution",
])
def test_sign_grammar_recipient_quantities_are_ambiguous(quote):
    assert not rp._value_spans({"quote": quote, "value": "70"})
    assert not rp._value_spans({"quote": quote, "value": "-70"})


@pytest.mark.parametrize("quote,value,counted", [
    ("the 100 ms budget allows minus **70 ms of model execution** and", "70", False),
    ("the 100 ms budget allows \u2212 **70 ms of model execution** and", "70", False),
    ("the 100 ms budget allows **minus 70 ms of model execution** and", "70", False),
    ("the 100 ms budget allows minus **70 ms of model execution** and", "-70", True),
    ("the 124 ms minus 62 ms gap", "62", True), ("124 ms minus 62", "62", True),
    ("124 ms minus **62 ms**", "62", True),
    ("Table 2 calls minus 62 ms an outlier", "-62", True),
    ("the 30 ms deadline minus 12 ms of queueing", "12", False),
])
def test_sign_grammar_units_clauses_and_emphasis(quote, value, counted):
    assert bool(rp._value_spans({"quote": quote, "value": value})) == counted


# Codex gate 39 / D100: after a quantity and words, the word "minus" or a minus
# spaced on both sides could be a sign or a subtraction ("designers of the 100
# ms service budget minus 70 ms"), so the number counts as neither and the pin
# fails loudly. Bare subtraction and an attached sign after words still read.
@pytest.mark.parametrize("quote", [
    "the team working under a 100 ms deadline budgets minus 70 ms of model execution",
    "the scheduler for the 100 ms service budgets minus 70 ms of model execution",
    "designers of the 100 ms service budget minus 70 ms of model execution",
    "designers of the 100 ms service target \u2212 70 ms of model execution",
    "the 100 ms service budget minus 70 ms of model execution",
])
def test_sign_grammar_minus_after_quantity_words_is_ambiguous(quote):
    assert not rp._value_spans({"quote": quote, "value": "70"})
    assert not rp._value_spans({"quote": quote, "value": "-70"})


@pytest.mark.parametrize("quote,value", [
    ("the 124 ms minus 62 ms gap", "62"), ("124 ms \u2212 62 ms", "62"),
    ("a delay of 112 ms represents \u221230 ms of onset margin", "-30"),
    ("a delay of 112 ms leaves minus 30 ms of onset margin", "-30"),
    ("5 runs (net ROI minus 9.1%) and", "-9.1"), ("the non-IT term (PUE minus 1) scales", "1"),
])
def test_sign_grammar_unambiguous_readings_still_match(quote, value):
    assert rp._value_spans({"quote": quote, "value": value})


# Codex gate 38: the quantity phrase must end in a head noun, so a listed noun
# used as a finite verb keeps the sign.
@pytest.mark.parametrize("quote,value,counted", [
    ("under a 100 ms deadline reserved minus 70 ms of model execution", "70", False),
    ("the 100 ms service targets minus 70 ms of model execution", "70", False),
    ("the 100 ms service targets \u2212 70 ms of model execution", "70", False),
    ("the 100 ms service targets minus 70 ms of model execution", "-70", False),  # D100: ambiguous
    ("a 100 ms request totals minus 70 ms of model execution", "70", False),
    ("with a 100 ms deadline average minus 70 ms of model execution", "70", False),
    ("the designers of the 100 ms service allotted minus 70 ms", "70", False),
    ("the 100 ms request target minus 70 ms of model execution", "70", False),
    ("the 100 ms average latency minus 70 ms of model execution", "70", False),
    ("the 100 ms set aside per request minus 70 ms of model execution", "70", False),
    ("100 ms of total latency minus 70 ms of model execution", "70", False),
    ("a budget of 100 ms end-to-end minus 70 ms of model execution", "70", False),
])
def test_sign_grammar_phrase_must_end_in_a_head(quote, value, counted):
    assert bool(rp._value_spans({"quote": quote, "value": value})) == counted


# Codex gate 37 / D97: an unlisted word between the quantity and the minus keeps
# the sign, so a verb nobody listed cannot turn a sign into subtraction.
@pytest.mark.parametrize("quote,value,counted", [
    ("the 100 ms budget allows minus 70 ms of model execution", "-70", True),
    ("the 100 ms budget allows minus 70 ms of model execution", "70", False),
    ("the 100 ms budget allows \u2212 70 ms of model execution", "70", False),
    ("the 100 ms budget permits minus 70 ms of model execution", "70", False),
    ("the 100 ms budget minus 70 ms of model execution", "70", False),
    ("the 100 ms end-to-end latency budget minus 70 ms", "70", False),
    ("the 100 ms reserved for inference minus 70 ms", "70", False),  # D97: fail-safe, unlisted participle
])
def test_sign_grammar_unlisted_words_keep_the_sign(quote, value, counted):
    assert bool(rp._value_spans({"quote": quote, "value": value})) == counted


# Codex gate 36: an attached sign after words that follow a quantity is unary;
# "represents", "signed" and modal base forms introduce a value; "set aside" is
# a participle.
@pytest.mark.parametrize("quote,value,counted", [
    ("a delay of 112 ms with a signed \u221230 ms onset margin", "-30", True),
    ("a delay of 112 ms with a signed \u221230 ms onset margin", "30", False),
    ("a delay of 112 ms with a signed minus 30 ms onset margin", "-30", True),
    ("a delay of 112 ms represents minus 30 ms of onset margin", "-30", True),
    ("a delay of 112 ms represents \u221230 ms of onset margin", "-30", True),
    ("a delay of 112 ms represents \u221230 ms of onset margin", "30", False),
    ("a delay of 112 ms would imply minus 30 ms of onset margin", "-30", True),
    ("a delay of 112 ms would mean minus 30 ms of onset margin", "-30", True),
    ("a delay of 112 ms would produce minus 30 ms of onset margin", "-30", True),
    ("the 100 ms set aside per request minus 70 ms of model execution", "70", False),
    ("the 100 ms set aside per request minus 70 ms of model execution", "-70", False),
    ("the 124 ms deadline sets minus 62 ms", "-62", True),
    ("124 ms \u2212 62 ms", "62", True), ("the 100 ms service budget \u2212 70 ms", "70", False),
])
def test_sign_grammar_attached_signs_after_quantity_words(quote, value, counted):
    assert bool(rp._value_spans({"quote": quote, "value": value})) == counted


# Codex gate 35: a verb ends the quantity phrase anywhere; a preposition only
# when it stands right before the sign.
@pytest.mark.parametrize("quote,value,counted", [
    ("a delay of 112 ms leaves minus 30 ms of onset margin", "-30", True),
    ("a delay of 112 ms leaves minus 30 ms of onset margin", "30", False),
    ("a delay of 112 ms leaves \u2212 30 ms of onset margin", "-30", True),
    ("a delay of 112 ms leaves \u221230 ms of onset margin", "-30", True),
    ("100 ms of total latency minus 70 ms of model execution", "70", False),
    ("100 ms of total latency minus 70 ms of model execution", "-70", False),
    ("the 100 ms budget for inference minus 70 ms of model execution", "70", False),
    ("the 100 ms budget for inference \u2212 70 ms of model execution", "70", False),
    ("a 40 ms margin of minus 30 ms", "-30", True), ("a 40 ms margin of minus 30 ms", "30", False),
    ("124 ms was minus 62 ms", "-62", True), ("the 124 ms minus 62 ms gap", "62", True),
])
def test_sign_grammar_verbs_and_inner_prepositions(quote, value, counted):
    assert bool(rp._value_spans({"quote": quote, "value": value})) == counted


# Codex gate 34: a quantity phrase may run up to four plain words after the unit,
# and "net ROI" is a metric label.
@pytest.mark.parametrize("quote,value,counted", [
    ("a budget of 100 ms end-to-end minus 70 ms of model execution", "70", False),
    ("a budget of 100 ms end-to-end minus 70 ms of model execution", "-70", False),
    ("the 100 ms latency objective minus 70 ms of model execution", "70", False),
    ("the 100 ms latency objective minus 70 ms of model execution", "-70", False),
    ("the 100 ms end-to-end tail target minus 70 ms of model execution", "70", False),
    ("the 100 ms end-to-end tail target \u2212 70 ms of model execution", "70", False),
    ("124 ms was minus 62 ms", "-62", True), ("124 ms is \u2212 62 ms", "-62", True),
    ("the 124 ms delay fell to minus 62 ms", "-62", True),
    ("5 runs (net ROI minus 9.1%) and", "-9.1", True), ("5 runs (net ROI minus 9.1%) and", "9.1", False),
    ("5 runs (net ROI \u2212 9.1%) and", "-9.1", True),
    ("the non-IT term (PUE minus 1) scales", "1", True),
    ("Table 2 calls minus 62 ms an outlier", "-62", True),
])
def test_sign_grammar_quantity_phrases_and_net_roi(quote, value, counted):
    assert bool(rp._value_spans({"quote": quote, "value": value})) == counted


# Codex gate 33: only a named metric label in parentheses keeps the sign, with
# or without space after it; other parenthesized acronyms subtract; a plain
# modifier may precede a quantity noun.
@pytest.mark.parametrize("quote,value,counted", [
    ("the non-IT term (PUE minus 1) scales", "1", True), ("the non-IT term (PUE minus 1) scales", "-1", False),
    ("5 runs (ROI \u2212 9.1%) and", "-9.1", True), ("5 runs (ROI \u2212 9.1%) and", "9.1", False),
    ("5 runs (ROI \u2212&NonBreakingSpace;9.1%) and", "-9.1", True),
    ("5 runs (ROI \u2212\u20099.1%) and", "-9.1", True),
    ("5 runs (ROI minus 9.1%) and", "-9.1", True),
    ("the 100 ms service budget minus 70 ms of model execution", "70", False),
    ("the 100 ms service budget minus 70 ms of model execution", "-70", False),
    ("124 ms was minus 62 ms", "-62", True), ("124 ms was minus 62 ms", "62", False),
    ("the 124 ms minus 62 ms gap", "62", True),
])
def test_sign_grammar_metric_labels_and_plain_modifiers(quote, value, counted):
    assert bool(rp._value_spans({"quote": quote, "value": value})) == counted


# Codex gate 32 S2-1/S2-2: a parenthesized acronym labels a signed value, and a
# hyphenated modifier may sit inside a quantity phrase.
@pytest.mark.parametrize("quote,value,counted", [
    ("5 runs save \\$50,000 (ROI minus 9.1%) and", "-9.1", True), ("5 runs save \\$50,000 (ROI minus 9.1%) and", "9.1", False),
    ("the 100 ms end-to-end latency budget minus 70 ms of model execution", "70", False),
    ("the 100 ms end-to-end latency budget minus 70 ms of model execution", "-70", False),
    ("PUE minus 1", "1", True),
])
def test_sign_grammar_parenthesized_labels_and_hyphenated_modifiers(quote, value, counted):
    assert bool(rp._value_spans({"quote": quote, "value": value})) == counted


@pytest.mark.parametrize("before", ["Those same 2&#x2009;", "Those same 2&ThinSpace;", "two times a "])
def test_more_entity_and_word_multipliers_continue(before):
    assert rp._extends_a_number("million contact", before, " events")


def test_entity_padding_keeps_offsets():
    text = "a delay of &minus;30"
    assert len(rp._decode_spacing(text)) == len(text)
    assert rp._decode_spacing(text).endswith("\u221230")


# 2026-12-18: pins live beside the content they check, never under binder/.
@pytest.mark.parametrize("rel,home", [
    ("books/vol1/13_model_serving/model_serving_quizzes.json", "books/vol1/13_model_serving/model_serving_pins.yml"),
    ("books/vol4/07_evaluation/images/svg/x.svg", "books/vol4/07_evaluation/evaluation_pins.yml"),
    ("books/vol2/backmatter/glossary/glossary.qmd", "books/vol2/backmatter/backmatter_pins.yml"),
    ("mlsysim/mlsysim/core/provenance_catalog.py", "mlsysim/mlsysim_pins.yml"),
    ("tinytorch/src/17_acceleration/17_acceleration.py", "tinytorch/src/17_acceleration/acceleration_pins.yml"),
    ("staffml/app/src/app/roofline/page.tsx", "staffml/app/src/app/roofline/roofline_pins.yml"),
])
def test_pins_home(rel, home):
    assert rp.pins_home(rel) == home


def test_pins_live_beside_their_content():
    files = rp.pin_files()
    assert files and not any("binder" in f.relative_to(rp.REPO_ROOT).parts for f in files)
    assert rp.misplaced(rp.load_pins()) == []
    stray = {"id": "X", "file": "books/vol1/13_model_serving/model_serving_quizzes.json",
             "_home": "books/vol1/01_introduction/introduction_pins.yml"}
    assert rp.misplaced([stray])


# 2026-12-19: pins on gitignored study-sheet number files passed in a rendered
# worktree and failed in a fresh checkout, because the path check required the
# generated file to exist. The path check now validates the tracked generator.
STUDYSHEET = "books/vol1/09_data_selection/data_selection_studysheet_numbers.tex"


def test_absent_studysheet_numbers_file_checks_its_generator():
    if (rp.REPO_ROOT / STUDYSHEET).exists():
        pytest.skip("generated file present; the fresh-checkout case needs it absent")
    assert rp._path_problem(STUDYSHEET) is None


def test_studysheet_numbers_file_needs_an_exact_generator_path():
    assert rp._path_problem(STUDYSHEET.replace("data_selection_studysheet", "Data_selection_studysheet")) is not None
    assert rp._path_problem("books/vol1/09_data_selection/nosuch_studysheet_numbers.tex") is not None
