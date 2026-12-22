#!/usr/bin/env python3
"""Registry pins: hand-typed numbers in static text, tied to the computation behind them.

SVG labels, plot data files, TikZ and app code cannot run inline ``{python}``, so
a number there is typed by hand even when MLSysIM or a chapter's LEGO cell
computes it. Prose, captions, alt text, equations, quizzes and study sheets print
computed values instead and need no pin (binder/docs/LEGO_CELLS.md). Each pin records where such a number appears and how to
recompute it. Pins live beside the content they check, one ``<unit>_pins.yml``
per chapter folder (``books/vol1/13_model_serving/model_serving_pins.yml``), per
volume ``frontmatter``, ``backmatter`` or ``parts`` folder, per TinyTorch module
or StaffML page folder, and ``mlsysim/mlsysim_pins.yml`` for MLSysIM sources
(``pins_home``). Binder holds the check, not the data (2026-12-18):

    - id: L5-Q0123                 # SSOT audit errata id, or a new slug
      file: books/vol1/.../x_quizzes.json
      quote: "51.2\\\\text{ GB/s}"   # exact text that must occur in the file
      expr: Hardware.Mobile.iPhone15Pro.memory.bandwidth.m_as("GB/s")
      value: "51.2"                # the number as displayed (string keeps its digits)
      tol: 0.05                    # optional absolute tolerance; default: half a unit
                                   # in the last displayed digit
      chapter: books/vol1/.../x.qmd  # optional: also evaluate in the chapter's cells
      anchor: answer               # optional (quiz JSON): the quote must open the answer
      question_sha1: "4f1c..."     # ...of this question (question_fingerprint of its full text)
      spelled: "eight times"       # optional: the number is written in words
      record: edge-roofline-...    # JSON record files: the "id" of the record that owns
      field: details.napkin_math   # ...the quote, and the dotted field it sits in

``--check`` fails a pin when
  * the expression no longer rounds to the displayed value: the source changed,
    so update the text, then the pin's value;
  * the quote no longer occurs in the file: the text changed, so re-pin or drop it;
  * the expression raises.

Expressions see ``from mlsysim import *`` and ``from mlsysim.core.units import *``;
a pin with ``chapter:`` also sees that chapter's executed Python cells.

Added 2026-12-17 by the SSOT audit (Phase 5) for hand-typed values in surfaces
that cannot hold ``{python}``; the manifest holds the current set.

Tightened 2026-12-18 (final audit): the quote must occur exactly once, it must
contain the pin's value as a whole number (or its ``spelled:`` words, for a
number written out), and a non-finite expression result fails. A pin's value
therefore cannot drift from the text it guards.

Tightened again 2026-12-18 (Codex re-audit): a quote that is part of a longer
number in the file fails ("116 ms" no longer hides "16 ms"); an
``anchor: answer`` pin fails unless its quote opens a quiz answer, so a wrong
answer cannot be put in front of it; spelled words must name the pin's value;
displayed values and tolerances must be finite.

Third pass 2026-12-18 (Codex second re-audit): answer anchoring parses the quiz
JSON and finds the question by the SHA-1 of its full text, so swapping answers
between questions, or editing a premise in the question, fails; digit grouping ("1,800", "1{,}800") and number words
("Twenty-Two") before a quote count as a longer number. A guarded verdict
(memory-bound vs compute-bound) is put inside the quote, and its expression
returns NaN when the registry no longer supports the inequality. Still unseen:
a wrong number added to a sentence that no pin quotes.

Fourth pass 2026-12-18 (Codex gate 14): a pin on a JSON array of records
(the StaffML track files) names its ``record`` id and dotted ``field``, and
fails unless the quote sits in that field of that record, so swapping text
between records or between fields of one record fails. Pins on track files
must carry both keys. (The track files were retired later the same day; the keys
remain for any JSON array of records.)
"""

from __future__ import annotations

import argparse
import html
import html.entities
import math
import os
import re
import unicodedata
import sys
import warnings
from decimal import Decimal
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
# Where pin files live: beside the content, never under binder/ (2026-12-18).
PINS_GLOBS = ("books/vol*/*/*_pins.yml", "mlsysim/*_pins.yml",
              "tinytorch/src/*/*_pins.yml", "staffml/app/src/**/*_pins.yml")
GLYPH_OUTLINES_PATH = REPO_ROOT / "binder" / "tools" / "audits" / "svg_glyph_outlines.json"
CELL_RE = re.compile(r"^```\{python\}[^\n]*\n(.*?)^```", re.S | re.M)


def _base_namespace() -> dict:
    """Return a namespace holding the MLSysIM public API and unit names."""
    for p in (REPO_ROOT / "mlsysim", REPO_ROOT, REPO_ROOT / "books"):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))
    ns: dict = {"__name__": "__registry_pins__"}
    exec("from mlsysim import *\nfrom mlsysim.core.units import *\nimport mlsysim", ns)
    return ns


_CHAPTERS: dict[str, dict] = {}


def _chapter_namespace(qmd: str, base: dict) -> dict:
    """Execute a chapter's Python cells once (cwd books/, as the render does) and cache the globals."""
    if qmd not in _CHAPTERS:
        os.environ.setdefault("MPLBACKEND", "Agg")
        ns = dict(base)
        ns["__name__"] = "__qmd__"
        src = (REPO_ROOT / qmd).read_text(encoding="utf-8")
        cwd = os.getcwd()
        os.chdir(REPO_ROOT / "books")
        try:
            for i, cell in enumerate(CELL_RE.findall(src)):
                exec(compile(cell, f"{qmd}#cell{i}", "exec"), ns)
        finally:
            os.chdir(cwd)
            try:
                import matplotlib.pyplot as plt
                plt.close("all")
            except Exception:
                pass
        _CHAPTERS[qmd] = ns
    return _CHAPTERS[qmd]


def _displayed(value) -> tuple[float, float]:
    """Parse a displayed number ("36,000", "0.95", "1.2e21") into (value, half-unit tolerance)."""
    text = str(value).replace(",", "").strip()
    dec = Decimal(text)
    exp = dec.as_tuple().exponent
    half_unit = 0.5 * 10.0 ** exp if isinstance(exp, int) else 0.0
    return float(dec), half_unit


# Number words a spelled pin may use, longest first so "two and a half" wins
# over "two". A spelled pin's words must name the pin's value (2026-12-18,
# Codex re-audit N4: "Two GPUs" with value 999 used to pass).
# "twice", "triples", and "fourfold" added 2026-12-18 (final S3 triage: the book
# writes guarded ratios as words, and "fourfold" has no word boundary after "four").
# Extended 2026-12-18 (final whole-book re-sweep: 169 correct numbers written as
# words could not be pinned): every cardinal to ninety-nine, "-fold" multiples,
# and the fractions the book writes ("half", "a third", "two thirds", "a quarter").
# A fraction is compared at the pin value's displayed precision ("0.33" names "a third").
_UNITS = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
          "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen",
          "eighteen", "nineteen"]
_TENS = {"twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70,
         "eighty": 80, "ninety": 90}


def _cardinal_words() -> dict[str, float]:
    words: dict[str, float] = {w: float(i) for i, w in enumerate(_UNITS)}
    for t, tv in _TENS.items():
        words[t] = float(tv)
        for i in range(1, 10):
            words[f"{t}-{_UNITS[i]}"] = float(tv + i)
            words[f"{t} {_UNITS[i]}"] = float(tv + i)
    return words


_CARDINALS = _cardinal_words()
_ORDINALS = {3: "third", 4: "fourth", 5: "fifth", 6: "sixth", 7: "seventh", 8: "eighth", 9: "ninth",
             10: "tenth", 12: "twelfth", 16: "sixteenth", 20: "twentieth", 100: "hundredth"}


def _fraction_words() -> dict[str, float]:
    """Unit and simple fractions as the book writes them: "a fifth", "an eighth",
    "one-eighth", "four-fifths" (2026-12-18, final re-sweep second pass)."""
    words: dict[str, float] = {}
    for d, name in _ORDINALS.items():
        article = "an" if name[0] in "aeiou" else "a"
        for lead in (f"{article} {name}", f"one {name}", f"one-{name}"):
            words[lead] = 1 / d
        for n in range(2, min(d, 10)):
            for sep in (" ", "-"):
                words[f"{_UNITS[n]}{sep}{name}s"] = n / d
    return words
_NUMBER_WORDS = {
    **_CARDINALS,
    **{f"{w}fold": v for w, v in _CARDINALS.items() if v >= 2 and " " not in w},
    "hundredfold": 100, "a hundred": 100, "one hundred": 100, "a thousand": 1000,
    # Mixed numbers "one and a half" .. "twenty and a half" (gate 22 follow-up:
    # "four and a half orders of magnitude" is one number, not "half").
    **{f"{w} and a half": v + 0.5 for w, v in _CARDINALS.items() if 1 <= v <= 20 and " " not in w},
    "twice": 2, "doubles": 2, "triples": 3, "quadruples": 4,
    "half": 0.5, "one half": 0.5, "a third": 1 / 3, "one third": 1 / 3, "two thirds": 2 / 3,
    "a quarter": 0.25, "one quarter": 0.25, "three quarters": 0.75, "quarter": 0.25,
    "one-half": 0.5, "one-third": 1 / 3, "two-thirds": 2 / 3, "one-quarter": 0.25,
    "three-quarters": 0.75,
    "a dozen": 12, "doubling": 2, "doubled": 2, "tripling": 3, "tripled": 3,
    "quadruple": 4, "quadrupling": 4, "quadrupled": 4,
    # 2026-12-18 (typed-match pass): halving, bare scale words, and hyphenated or
    # spaced hundreds and thousands ("two-hundred-token", "eight thousand").
    "halve": 0.5, "halves": 0.5, "halved": 0.5, "halving": 0.5, "single": 1,
    "thousand": 1000, "million": 1e6, "a million": 1e6,
    # "tens of watts" names the decade of ten (2026-12-18, Codex gate 21: the
    # ML Ops ladder's automotive rung).
    "tens": 10,
    **{f"{w}{sep}{scale}": n * sv for w, n in _CARDINALS.items() if n >= 1 for sep in (" ", "-")
       for scale, sv in (("hundred", 100), ("thousand", 1000), ("million", 1e6), ("billion", 1e9))},
    **_fraction_words(),
}


def _spelled_number(words: str) -> float | None:
    """The number a spelled phrase names ("nearly three times" -> 3), or None."""
    lowered = re.sub(r"[\u2010\u2011\u2012\u2013]", "-", words.lower())
    lowered = re.sub(r"[\s\u00a0\u202f~]+", " ", lowered)
    lowered = re.sub(r"-and-(an?|one)-", r" and \1 ", lowered)  # "two-and-a-half"
    if re.search(r"\bpoint\b", lowered):
        return None  # spoken decimals ("two point five million") are not supported (Codex gate 22 S3)
    for phrase in sorted(_NUMBER_WORDS, key=len, reverse=True):
        match = re.search(rf"\b{re.escape(phrase)}\b", lowered)
        if match:
            # A compound the table does not hold ("three halves", "one hundred
            # thousand", "two trillion") names no number rather than a part of
            # one (2026-12-18, Codex gates 19-20).
            if _number_continues(lowered[:match.start()], phrase, lowered[match.end():]):
                return None
            # "halves" after a cardinal counts parts ("three halves"), never the verb.
            if _token_kind(phrase) == "fraction" and re.search(
                rf"\b(?:{_UNIT_WORD}|{_TEEN_WORD}|{_TENS_WORD})(?:\s|{_HYPHEN})+$", lowered[:match.start()]
            ):
                return None
            return _NUMBER_WORDS[phrase]
    return None


# "score" (a verb far more often than twenty) and "second" (a time unit in
# "one-second") are left out on purpose (Codex gate 21 S3).
_SCALE = r"(?:hundred|thousand|million|billion|trillion|dozen)"
_TENS_WORD = r"(?:twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety)"
_UNIT_WORD = r"(?:zero|one|two|three|four|five|six|seven|eight|nine)"
_TEEN_WORD = r"(?:ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen)"
_FRACTION_WORD = (
    r"(?:halves|half|thirds?|quarters?|fourths?|fifths?|sixths?|sevenths?|eighths?|ninths?|tenths?|"
    r"twelfths?|sixteenths?|twentieths?|hundredths?)"
)
# Ordinals that continue a cardinal: "twenty-first", "one millionth".
_ORDINAL_WORD = r"(?:first|thousandths?|millionths?|billionths?)"
# Digits, with decimals, thousands separators, or a vulgar fraction ("1½").
_DIGITS = r"(?:\d[\d,]*(?:\.\d+)?[\u00bc-\u00be\u2150-\u215e]?|[\u00bc-\u00be\u2150-\u215e])"
# Spaces, TeX ties and nonbreaking spaces, and hyphens of every width.
_SEP = r"(?:[\s\u00a0\u202f~]|[-\u2010\u2011\u2012\u2013])+"
# One number token: digits, a cardinal or scale word (with an optional "fold"),
# a fraction word, or an ordinal. Alternatives are tried with a trailing word
# boundary, so "fourteen" is not read as "four".
_TOKEN = (
    rf"(?:{_DIGITS}|(?:{_TENS_WORD}|{_TEEN_WORD}|{_UNIT_WORD}|{_SCALE})(?:fold)?"
    rf"|{_FRACTION_WORD}|{_ORDINAL_WORD})"
)


def _token_kind(token: str) -> str | None:
    """Classify one number token: digits, unit, teen, tens, scale, fraction or ordinal."""
    t = token.lower()
    if re.fullmatch(_DIGITS, t):
        return "digits"
    if re.fullmatch(_FRACTION_WORD, t):
        return "fraction"
    if re.fullmatch(_ORDINAL_WORD, t):
        return "ordinal"
    t = re.sub(r"fold$", "", t)
    for kind, pattern in (("scale", _SCALE), ("tens", _TENS_WORD), ("teen", _TEEN_WORD), ("unit", _UNIT_WORD)):
        if re.fullmatch(pattern, t):
            return kind
    return None


def _joins(left: str, right: str, digits_scale: bool = True) -> bool:
    """True when two adjacent number tokens make one number in English.

    "ten thousand", "2 million", "two dozen", "half [a] million", "twenty
    one", "twenty onefold", "twenty-first", "one millionth", "hundred five",
    and a proper fraction ("two thirds", "one half") join; "one eight-GPU
    node" and "six quarters later" do not. A scale word after digits joins
    only when ``digits_scale`` is set: a quote ending in "175" before
    "billion" shows 175 in billions, a legitimate display unit.
    """
    kl, kr = _token_kind(left), _token_kind(right)
    if kl is None or kr is None:
        return False
    if kr == "scale":
        return kl != "digits" or digits_scale
    if kr == "ordinal":
        return kl in ("tens", "unit", "teen", "scale", "digits")
    if kl == "tens" and kr == "unit":
        return True
    if kl == "scale" and kr in ("unit", "teen", "tens", "digits"):
        return True
    if kr == "fraction" and kl == "tens":
        return True  # "twenty-third" (an ordinal) or "twenty fifths"
    if kr == "fraction" and kl in ("unit", "teen"):
        name = right.lower()
        if not name.endswith("s"):
            return left.lower() == "one"  # "one half", "one third"
        numerator, denominator = _CARDINALS.get(left.lower()), _DENOMINATORS.get(name)
        return numerator is not None and denominator is not None and numerator < denominator
    return False


_MARKUP_WRAPPER = re.compile(
    r"\\(?:mathbf|mathrm|mathit|mathsf|text|textbf|textit|textrm|textsf|mbox|boldsymbol|bm|operatorname|num)\s*\{([^{}]*)\}")
_FRAC_ARG = r"(\{[^{}]*\}|\d)"


def _plain_markup(text: str) -> str:
    """Text with the markup that cannot separate two numbers removed.

    Emphasis, math delimiters, code ticks, TeX spaces (2026-12-18, Codex gate
    22 S2-2), and, after gate 23 S2-4, wrapper commands (``\\mathbf{2}``,
    ``\\text{two}``), ``\\frac{1}{2}`` (read as 1/2), bare braces and a
    parenthesized number: each of "$\\frac{1}{2}$ million", "$\\mathbf{2}$
    million", "$ {2} $ million" and "(2) million" shows a multiplier.
    """
    # Gate 24 S2-5 (2026-12-18): compact "\\frac12", "\\left(2\\right)",
    # "\\num{2}" and "\\SI{2}{...}" also show a multiplier.
    # HTML spacing entities are spaces ("2&nbsp;million"; Codex gate 26 S2-5).
    text = re.sub(r"&(#[0-9]+|#[xX][0-9a-fA-F]+|[A-Za-z]+);",
                  lambda m: " " if _entity_char(m.group(1)) == " " else m.group(0), text)
    text = re.sub(r"\\(?:left|right|[bB]igg?[lr]?)(?![A-Za-z])", "", text)
    text = re.sub(r"\\SI\s*\{([^{}]*)\}\s*\{([^{}]*)\}", r"\1 \2", text)
    for _ in range(3):
        text = _MARKUP_WRAPPER.sub(r"\1", text)
    text = re.sub(rf"\\[dt]?frac\s*{_FRAC_ARG}\s*{_FRAC_ARG}",
                  lambda m: m.group(1).strip("{}") + "/" + m.group(2).strip("{}"), text)
    text = re.sub(r"[*_$`{}]|\\[()]", "", text)
    text = re.sub(r"\\[ ,;:!]", " ", text)
    return re.sub(r"\(\s*([^()\s]{1,24})\s*\)",
                  lambda m: m.group(1) if re.fullmatch(_TOKEN, m.group(1), re.I) else m.group(0), text)


def _number_continues(before: str, phrase: str, after: str, digits_scale: bool = True) -> bool:
    """True when the text on either side makes a longer number with ``phrase``.

    The one compound recognizer for quote edges and spelled phrases (2026-12-18,
    Codex gates 20-21): adjacent tokens that join (see ``_joins``), also across
    "a" or "of a" ("half a million", "two-thirds of a million"), a scale word
    with "and" ("one hundred and five"), and a mixed fraction ("two and a
    half", "four-and-a-half", "three and one half").
    """
    # Inline markup and TeX spacing do not separate numbers: "**2** million",
    # "$2$ million", "two\\ dozen" (2026-12-18, Codex gate 22 S2-2).
    raw_before = before
    before, after = (_plain_markup(t) for t in (before, after))
    sep = _SEP
    # Math that is still unresolved directly before a scale word may hold a
    # multiplier the reader sees ("$\\tfrac{3}{x}$ million"): treat it as one
    # (2026-12-18, Codex gate 24 S2-5).
    head = re.match(rf"({_TOKEN})\b", phrase, re.I)  # a bare scale word; "a thousand" has its article
    if head and _token_kind(head.group(1)) == "scale" and (
            re.search(r"\\[A-Za-z]+[^A-Za-z]*$", before)
            # Any inline math directly before a bare scale word may hold a
            # multiplier ("$\\left(1+1\\right)$ million"; Codex gate 25 S2-4).
            or re.search(r"(?:\$|\\\))[\s\u00a0~]*$", raw_before)
            or re.search(r"[)\]}\d/+*^=][\s\u00a0~]*$", before)
            # A multiplying word: "twice a million", "double the million".
            or re.search(rf"\b(?:twice|thrice|double|triple|quadruple|half|times)(?:{sep}(?:a|an|the|of))*{sep}$", before, re.I)):
        return True
    fraction_phrase = rf"(?:an?|one|{_UNIT_WORD}|{_TEEN_WORD}|{_TENS_WORD}){sep}{_FRACTION_WORD}\b"
    first = re.match(rf"(?:an?{sep})?({_TOKEN})\b", phrase, re.I)
    last = re.search(rf"\b({_TOKEN})$", phrase, re.I)
    if first or re.match(fraction_phrase, phrase, re.I):
        left = re.search(rf"\b({_TOKEN}){sep}(?:(?:of{sep})?an?{sep})?$", before, re.I)
        if left and first and _joins(left.group(1), first.group(1)):
            return True
        # "one and a half": the article may stand between "and" and the
        # fraction (2026-12-18, gate 22 follow-up: "half" alone used to pass).
        left_and = re.search(rf"\b({_TOKEN}){sep}and{sep}(?:an?{sep})?$", before, re.I)
        if left_and and (_token_kind(left_and.group(1)) == "scale" or re.match(fraction_phrase, phrase, re.I)
                         or (first and _token_kind(first.group(1)) == "fraction")):
            return True
    if last:
        right = re.match(rf"{sep}(?:(?:of{sep})?an?{sep})?({_TOKEN})\b", after, re.I)
        if right and _joins(last.group(1), right.group(1), digits_scale):
            return True
        if re.match(rf"{sep}and{sep}{fraction_phrase}", after, re.I):
            return True
        if _token_kind(last.group(1)) == "scale" and re.match(rf"{sep}and{sep}{_TOKEN}\b", after, re.I):
            return True
    return False


# Separators that group digits in a thousands position ("1,800", "1 800",
# "1'800", "1 800") and a minus sign or decimal point directly before a quote
# change the number it shows (2026-12-18, Codex third re-audit N1, fourth G1).
# A grouping separator counts only between a 1-3 digit group that is not part
# of a word or decimal and a 3-digit group, so "v1.0 3D U-Net" and "INT8 201 KB"
# stay separate numbers (fourth gate G4).
_GROUP_SEP = "(?:,|\\{,\\}|\\\\,|'|\u2019|[ \u2007\u2009\u202f\u00a0]+)"
_HYPHEN = "[-\u2010\u2011\u2012\u2013]"
_NUMBER_WORD = (
    r"(?:one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|"
    r"fifteen|sixteen|seventeen|eighteen|nineteen|twenty|thirty|forty|fifty|sixty|seventy|"
    r"eighty|ninety|hundred|thousand|million|billion)"
)
_DENOMINATORS = {"halves": 2, "thirds": 3, "quarters": 4, "fourths": 4, "fifths": 5, "sixths": 6, "sevenths": 7,
                 "eighths": 8, "ninths": 9, "tenths": 10, "twelfths": 12, "sixteenths": 16, "twentieths": 20,
                 "hundredths": 100}
_JSON_ESCAPE = re.compile(r"\\u([0-9a-fA-F]{4})")


def _decode_json_escapes(text: str) -> str:
    """Turn JSON \\uXXXX escapes into characters, so escaped and literal text compare alike."""
    return _JSON_ESCAPE.sub(lambda m: chr(int(m.group(1), 16)), text)


def _extends_a_number(quote: str, before: str, after: str) -> bool:
    """True when the text around a quote continues the number it starts or ends with.

    Covers digits, a leading decimal point or minus sign, thousands grouping
    by comma, TeX, apostrophe or space ("1,800", "1{,}800", "1'800",
    "1 800"), a percent or per-mille sign after a final number ("0.003%"),
    and, for a quote that opens with a word, a letter or a number word before
    it ("Twenty-Two", "Twenty Two") (Codex second re-audit F2; third N1;
    fourth G1, G2, G4).
    """
    # The doubled-sign test reads a longer stretch: a padded table cell can hold
    # 40 spaces between the delimiter and a pasted sign (sweep after gate 47).
    clause_before = before[-400:]
    before, after = before[-40:], after[:40]
    if quote[0].isdigit():
        if re.search(r"(\d|\.|[\-\u2212])$", before):
            return True
        # An encoded or math-span minus directly before the digits is the same
        # sign: "&minus;1,000", "&#8722;70", "$-$1,000" (Codex gate 41; edge
        # mutation sweep).
        signs = re.sub(r"\$\s*[-\u2212]\s*\$$", "\u2212", _decode_spacing(before))
        if re.search(r"\u2212$", signs):
            return True
        if re.match(r"\d{3}(?!\d)", quote) and re.search(rf"(?<![\w.])\d{{1,3}}{_GROUP_SEP}$", before):
            return True
    # A second sign directly before a quote that opens with its own sign makes
    # "−−5" or "−-128", so the shown number is no longer the pinned one (Codex
    # gate 45 S2-1). A spaced binary minus before a negative operand stays.
    # The quote's own sign may stand behind an opening math delimiter, bracket
    # or emphasis: "$(-1/3)/\\sqrt{2/9}$" (Codex gate 48 S2).
    if re.match(r"(?:\\?\$|\\\(|[({\[]|\*{1,3}|~)*[-\u2212\u2011]\d", quote):
        if re.search(r"[-\u2212\u2011]$", _sign_context(before)):
            return True
        # Any sign the grammar reads as unary, spaced or spelled ("− -128",
        # "minus -128", "negative -128"), or as possibly unary, doubles the
        # quote's own sign; after an operand it subtracts: "10 − −5" (Codex
        # gates 46 S2-1, 47 S2-2).
        if _sign_start(clause_before) is not None or _sign_ambiguous(clause_before):
            return True
    if quote[-1].isdigit():
        if re.match(r"(\d|[.,]\d|\{,\}\d|\\,\d|\s?(?:[%\u2030]|\\%|percent\b))", after):
            return True
        if re.search(r"(?<![\w.])\d{1,3}$", quote) and re.match(rf"{_GROUP_SEP}\d{{3}}(?!\d)", after):
            return True
    # A letter directly before a word quote continues the word; a hyphen joins
    # a longer number only between number words ("Twenty-Two"), so
    # "on-accelerator" is ordinary prose (fifth gate H1).
    if quote[0].isalpha() and re.search(r"[A-Za-z]$", before):
        return True
    # Likewise a letter directly after a quote that ends in a letter: "by four"
    # inside "by fourteen" (2026-12-18, Codex gate 19 S2-1).
    if quote[-1].isalpha() and re.match(r"[A-Za-z]", after):
        return True
    # A number word or scale word beside the quote continues its number:
    # "two" + " hundred", "over two" + " dozen", "2 " + "million", "by four" +
    # " and a half" (Codex gates 18-20). Digits before a scale word keep their
    # display unit ("175" + " billion").
    if _number_continues(before, quote, after, digits_scale=False):
        return True
    return False


_SVG_NS = "{http://www.w3.org/2000/svg}"
_XLINK_HREF = "{http://www.w3.org/1999/xlink}href"
_MPL_STYLE = "*{stroke-linejoin: round; stroke-linecap: butt}"
_NUM = r"-?\d+(?:\.\d+)?(?:e-?\d+)?"
# Elements that can draw or hide text outside matplotlib's outlined glyphs.
_SVG_FORBIDDEN = {"text", "tspan", "textPath", "foreignObject", "script", "image", "a", "switch",
                  "animate", "set", "animateTransform", "animateMotion", "mask", "filter", "symbol"}


def svg_text_labels(svg: str) -> tuple[list[tuple[str, list[tuple[str, float]], tuple[float, float]]], str | None]:
    """The labels of a matplotlib SVG as (text, [(glyph id, x offset)], (x, y)), or a reason it is not one.

    Parses the XML and accepts only the structure matplotlib writes for
    outlined text (2026-12-18, Codex gate 21 S2-4): each ``<!-- text -->``
    comment opens its own ``<g id="text_N">``, whose single inner group
    carries a fill and a translate/scale, an optional ``<defs>`` of glyph
    outlines, and one ``<use>`` per glyph with an xlink reference and an
    optional ``translate(x 0)``. Hiding attributes (display, visibility,
    opacity), SVG 2 ``href``, extra stylesheets, and elements that draw
    text of their own fail anywhere in the file.
    """
    import xml.etree.ElementTree as ET

    try:
        root = ET.fromstring(svg.encode("utf-8"), parser=ET.XMLParser(target=ET.TreeBuilder(insert_comments=True)))
    except ET.ParseError as error:
        return [], f"the SVG does not parse ({error})"
    parent = {child: node for node in root.iter() for child in node}
    for el in root.iter():
        if el.tag is ET.Comment:
            holder = parent.get(el)
            if (holder is None or holder.tag != _SVG_NS + "g" or not re.fullmatch(r"text_\d+", holder.get("id", ""))
                    or holder[0] is not el):
                return [], f"comment {el.text.strip()!r} does not open a matplotlib text group"
            continue
        name = el.tag.replace(_SVG_NS, "")
        if name in _SVG_FORBIDDEN:
            return [], f"the SVG has a <{name}> element, which can draw text the pins do not see"
        if name == "style" and (el.text or "").strip() != _MPL_STYLE:
            return [], "the SVG has a stylesheet other than matplotlib's"
        for attr, value in el.attrib.items():
            if attr in ("display", "visibility", "href") or (attr == "style" and re.search(r"display|visibility", value)):
                return [], f"<{name}> sets {attr}={value!r}, which can hide or replace glyphs"
    labels = []
    for group in root.iter(_SVG_NS + "g"):
        if not re.fullmatch(r"text_\d+", group.get("id", "")):
            continue
        if len(group) != 2 or group[0].tag is not ET.Comment or set(group.attrib) != {"id"}:
            return [], f"text group {group.get('id')} is not one comment and one glyph group"
        node = parent.get(group)
        while node is not None and node is not root:
            if set(node.attrib) - {"id", "clip-path"}:
                return [], f"an ancestor of {group.get('id')} sets {sorted(node.attrib)}"
            node = parent.get(node)
        text, inner = html.unescape(group[0].text.strip()), group[1]
        if (inner.tag != _SVG_NS + "g" or set(inner.attrib) - {"style"} != {"transform"}
                or not re.fullmatch(r"fill: #[0-9a-fA-F]{6}", inner.get("style", "fill: #000000"))
                or not re.fullmatch(rf"translate\({_NUM} {_NUM}\)(?: rotate\({_NUM}\))? scale\(({_NUM}) -\1\)",
                                    inner.get("transform"))):
            return [], f"label {text!r} has a glyph group matplotlib does not write"
        origin = re.match(rf"translate\(({_NUM}) ({_NUM})\)", inner.get("transform"))
        glyphs = []
        for child in inner:
            if child.tag == _SVG_NS + "defs":
                if any(d.tag != _SVG_NS + "path" or set(d.attrib) - {"id", "d", "transform"}
                       or d.get("transform", "scale(0.015625)") != "scale(0.015625)" for d in child):
                    return [], f"label {text!r} defines something other than a glyph outline"
                continue
            transform = child.get("transform", "translate(0 0)")
            offset = re.fullmatch(rf"translate\(({_NUM}) 0\)", transform)
            if child.tag != _SVG_NS + "use" or set(child.attrib) - {_XLINK_HREF, "transform"} or not offset \
                    or not child.get(_XLINK_HREF, "").startswith("#"):
                return [], f"label {text!r} places a glyph in a way matplotlib does not write"
            glyphs.append((child.get(_XLINK_HREF)[1:], float(offset.group(1))))
        labels.append((text, glyphs, (float(origin.group(1)), float(origin.group(2)))))
    return labels, None


def _svg_glyph_problem(svg: str) -> str | None:
    """Why the outlined glyphs of a matplotlib SVG may not show its text comments, or None.

    matplotlib writes each label as ``<!-- text -->`` followed by one ``<use>``
    glyph reference per character, so a pin on the comment guards the drawing
    only when the glyphs draw that text. Each label must parse as matplotlib
    writes it (``svg_text_labels``), map characters to glyphs one to one
    (Codex gate 18 S2-5), use the font's outlines (gate 20 S2-4), and place
    its glyphs at the font's advances (gate 21 S2-4: a hidden, stacked or
    moved glyph). The table comes from svg_glyph_outlines.py, which renders
    the labels in the font, so a label missing from it fails.
    """
    import hashlib
    import json

    labels, problem = svg_text_labels(svg)
    if problem:
        return problem + "; regenerate the SVG"
    table = json.loads(GLYPH_OUTLINES_PATH.read_text(encoding="utf-8"))
    trusted, layouts = table["glyphs"], table["labels"]
    outlines = {g: d or "" for g, d in re.findall(r'<path id="([^"]+)"(?: d="([^"]*)")?', svg)}
    char_to_glyph: dict[str, str] = {}
    glyph_to_char: dict[str, str] = {}
    for text, glyphs, _ in labels:
        if len(glyphs) != len(text):
            return f"label {text!r} has {len(glyphs)} glyphs for {len(text)} characters; regenerate the SVG"
        for char, (glyph, _) in zip(text, glyphs):
            if char_to_glyph.setdefault(char, glyph) != glyph or glyph_to_char.setdefault(glyph, char) != char:
                return f"label {text!r} draws {char!r} with glyph {glyph}, which the file uses for another character"
            digest = hashlib.sha1(" ".join(outlines.get(glyph, "").split()).encode("utf-8")).hexdigest()
            if glyph not in outlines or trusted.get(glyph) != digest:
                return (f"label {text!r} draws {char!r} with an outline for {glyph} that is not the font's; "
                        "regenerate the SVG, or the table with svg_glyph_outlines.py")
        expected = layouts.get(text)
        if expected is None:
            return f"label {text!r} is not in the glyph table; run svg_glyph_outlines.py --write"
        if [g for g, _ in glyphs] != [g for g, _ in expected] or any(
                abs(x - ex) > 1e-3 for (_, x), (_, ex) in zip(glyphs, expected)):
            return f"label {text!r} places its glyphs differently from the font; regenerate the SVG"
    return None


def _svg_owner_problem(svg: str, pin: dict) -> str | None:
    """Check that a pinned SVG label sits directly below the label it belongs to, or say why not.

    A range label such as "3–30 m" means something only beside its row's
    name ("AOC"). With ``svg_owner: AOC`` the pinned label must be the
    nearest label below the owner at the same x, so swapping two rows'
    positions fails (2026-12-18, Codex gate 22 S2-3).
    """
    labels, problem = svg_text_labels(svg)
    if problem:
        return problem
    label = html.unescape(re.fullmatch(r"<!-- (.*) -->", pin["quote"].strip()).group(1))
    owners = [pos for text, _, pos in labels if text == pin["svg_owner"]]
    if len(owners) != 1:
        return f"owner label {pin['svg_owner']!r} appears {len(owners)} times"
    ox, oy = owners[0]
    below = sorted((y - oy, text) for text, _, (x, y) in labels if abs(x - ox) < 0.5 and y > oy)
    if not below or below[0][1] != label:
        return f"label {label!r} is not the nearest label below {pin['svg_owner']!r}"
    return None


def _quiz_items(node):
    """Yield every dict in a quiz JSON tree that has both a question and an answer."""
    if isinstance(node, dict):
        if isinstance(node.get("question"), str) and isinstance(node.get("answer"), str):
            yield node
        for value in node.values():
            yield from _quiz_items(value)
    elif isinstance(node, list):
        for value in node:
            yield from _quiz_items(value)


def question_fingerprint(question: str) -> str:
    """SHA-1 of a question with whitespace collapsed: any change to its premises changes it."""
    import hashlib

    return hashlib.sha1(" ".join(question.split()).encode("utf-8")).hexdigest()


def _answer_owner_problem(text: str, pin: dict) -> str | None:
    """Check that the pinned answer still opens the answer of its own, unchanged question.

    The quiz file is parsed and the question found by the SHA-1 of its whole
    text, so moving the answer to another question, putting a different
    answer in front of it (Codex second re-audit F1), or changing a number in
    the question while keeping the old answer (third re-audit N2) all fail.
    """
    import json

    fingerprint = pin.get("question_sha1")
    if not fingerprint:
        return "anchor: answer needs question_sha1 (question_fingerprint of its question)"
    try:
        items = list(_quiz_items(json.loads(text)))
    except ValueError as err:
        return f"quiz file does not parse: {err}"
    owners = [item for item in items if question_fingerprint(item["question"]) == fingerprint]
    if len(owners) != 1:
        return ("its question changed or is gone; check the answer against the new premises, "
                "then re-pin question_sha1")
    if not owners[0]["answer"].startswith(_json_unescape(pin["quote"])):
        return "quote no longer opens the answer of its own question"
    return None


RECORD_FILES_RE = re.compile(r"^staffml/app/src/data/tracks/[^/]+\.json$")


def _path_problem(rel: str) -> str | None:
    """Reject any spelling of a pin's file other than its exact repo-relative path.

    Each component must match a directory entry exactly (case included) and
    none may be a symlink, so 'STAFFML/...' or 'edge.JSON' on a
    case-insensitive checkout cannot dodge the rules keyed on the path
    (2026-12-18, Codex gates 15 and 16).
    """
    if rel != os.path.normpath(rel) or os.path.isabs(rel) or rel.startswith(".."):
        return f"file must be a canonical repo-relative path ({os.path.normpath(rel)!r})"
    # A study-sheet number file is gitignored build output, absent from a fresh
    # checkout (and from CI); _source_text checks its tracked generator's output
    # instead, so validate the generator's path, whose name fixes the file's
    # (2026-12-19: pins passed in a rendered worktree and failed at pre-push).
    if rel.endswith("_studysheet_numbers.tex") and not (REPO_ROOT / rel).exists():
        problem = _path_problem(rel[: -len(".tex")] + ".py")
        return f"generator of a generated file: {problem}" if problem else None
    here = REPO_ROOT
    for part in rel.split("/"):
        try:
            names = os.listdir(here)
        except OSError:
            return "file not found"
        if part not in names:
            return f"path component {part!r} does not match the directory entry exactly"
        here = here / part
        if here.is_symlink():
            return f"path goes through a symlink at {part!r}"
    return None


def _record_owner_problem(text: str, pin: dict) -> str | None:
    """Check that the quote sits in the named field of the named record (JSON record arrays)."""
    import json

    record, field = pin.get("record"), pin.get("field")
    if not (record and field):
        if RECORD_FILES_RE.match(pin["file"]):
            return "pins on track files need record: and field: (the owning record id and dotted field)"
        return None
    try:
        rows = json.loads(text)
    except ValueError as err:
        return f"record file does not parse: {err}"
    owners = [r for r in rows if isinstance(r, dict) and r.get("id") == record] if isinstance(rows, list) else []
    if len(owners) != 1:
        return f"record {record!r} not found exactly once"
    value = owners[0]
    for key in field.split("."):
        value = value.get(key) if isinstance(value, dict) else None
    if not isinstance(value, str):
        return f"record {record!r} has no text field {field!r}"
    if _json_unescape(pin["quote"]) not in value:
        return f"quote is not in {record}.{field}"
    return None


def _json_unescape(quote: str) -> str:
    """The quote as text, undoing JSON escapes (the quote is matched against raw file bytes)."""
    import json

    try:
        return json.loads(f'"{quote}"')
    except ValueError:
        return quote


def _value_in_quote(pin: dict) -> bool:
    """True when the quote shows the pin's value as a whole number, or its spelled-out words."""
    if pin.get("spelled"):
        named = _spelled_number(pin["spelled"])
        shown, half_unit = _displayed(pin["value"])
        # A fraction ("a fifth") never matches an integer display such as "0"
        # (Codex gate 18 S2-4).
        if named is not None and not float(named).is_integer() and half_unit >= 0.5:
            return False
        # The spelled words must stand in the quote as a whole number, not as
        # the tail or head of a longer one ("million" in "ten million",
        # "single" in "singleton-channel"; Codex gate 19 S2-2).
        spelled, quote = pin["spelled"], pin["quote"]
        # The phrase must appear once: "four-node rack total by four" let either
        # "four" certify the other (2026-12-18, Codex gate 22 S2-1).
        # A pin whose quote shows the same quantity several times declares it
        # with ``repeats`` (Codex gate 22 S2-1: "$4{\\times}4{\\times}$").
        if len(re.findall(rf"(?<![A-Za-z]){re.escape(spelled)}(?![A-Za-z])", quote, re.I)) != int(pin.get("repeats", 1)):
            return False
        whole = any(
            not re.search(r"[A-Za-z]$", quote[:m.start()]) and not re.match(r"[A-Za-z]", quote[m.end():])
            and not _number_continues(quote[:m.start()], spelled, quote[m.end():])
            for m in re.finditer(re.escape(spelled), quote)
        )
        return (whole and named is not None
                and (math.isclose(named, shown) or abs(named - shown) <= half_unit))
    # The displayed value must appear exactly once as a whole number: not the
    # head of "50,000" (a comma list such as "{0,80,200}" is not grouping),
    # and not twice, where either copy would certify the other (2026-12-18,
    # Codex gate 22 S2-1). A copy after a letter is a name ("INT4", "FP32")
    # and counts only when the quote shows the value no other way ("p99.99",
    # "1024x10").
    return len(_value_spans(pin)) == int(pin.get("repeats", 1))


# Any horizontal space, U+2002 and the other Unicode spaces included, may sit
# between a sign and its number (Codex gate 28 checker S2-3).
_SIGN_SYMBOL = re.compile(r"[-\u2212\u2011][^\S\n]*$")
# TeX relations and operators after which a minus is a sign ("\\approx -6");
# after any other command (a variable macro such as \\TimeInstant) it subtracts.
_SIGN_OPERATOR = (r"\\(?:approx|sim|simeq|le|leq|ge|geq|lt|gt|ll|gg|times|cdot|div|to|rightarrow|"
                  r"leftarrow|Rightarrow|in|pm|mp|equiv|neq|ne|propto|quad|qquad|left|[bB]igg?[lr]?|colon|mid)$")
_SIGN_WORD = re.compile(r"(?<![A-Za-z])(?:minus|negative)[\s\u00a0\u2010-\u2015-]+$", re.I)


def _entity_char(ref: str) -> str | None:
    """The character an HTML entity names, for the spaces and minus signs the
    checker reads through ("&nbsp;", "&#x2009;", "&ThinSpace;", "&minus;")."""
    # Every HTML5 name is resolved, so "&NonBreakingSpace;", "&emsp13;" and the
    # two-character "&ThickSpace;" read as spaces like "&nbsp;" (Codex gate 28
    # checker S2-3, gate 29 S2-1).
    if ref.startswith("#"):
        try:
            ch = chr(int(ref[2:], 16) if ref[1:2] in "xX" else int(ref[1:]))
        except ValueError:
            return None
    else:
        ch = html.entities.html5.get(ref + ";")
        if not ch:
            return None
    if ch in ("-", "\u2212"):
        return "\u2212"
    # Invisible joiners and break controls ("&NoBreak;", "&ZeroWidthSpace;")
    # keep nothing apart either (Codex gate 46 S2-3).
    return " " if all(unicodedata.category(c) in ("Zs", "Cf") for c in ch) else None


# Literal invisible format characters: word joiner, zero-width space and joiners,
# byte-order mark, soft hyphen (Codex gate 46 S2-3).
_INVISIBLE = re.compile("[\u200b\u200c\u200d\u2060\ufeff\u00ad]")


def _decode_spacing(text: str) -> str:
    """Space and minus entities as their characters, padded to keep offsets:
    "&minus;" becomes six spaces and a minus, so the sign stays attached."""
    def one(m):
        ch = _entity_char(m.group(1))
        return m.group(0) if ch is None else " " * (len(m.group(0)) - 1) + ch
    text = re.sub(r"&(#[0-9]+|#[xX][0-9a-fA-F]+|[A-Za-z][A-Za-z0-9]*);", one, text)
    return _INVISIBLE.sub(" ", text)


# Units a number can carry before a subtracting minus: an SI symbol with a
# decimal or binary prefix (micro as U+00B5 or Greek U+03BC), a spelled unit
# word, and rates built from either ("GB/s", "tokens/s"). Any other word after
# a number ("p99 was", "Stage 2 reports") is not a unit, so a minus after it
# signs the next number (Codex gate 29 S2-2, gate 30 S2-2).
_UNIT_SYMBOL = (r"(?:(?:[KMGTPE]i|[pnu\u00b5\u03bcmckMGTPE])?(?:s|m|g|W|Wh|J|Hz|B|b|bit|V|A|N|Pa|K|L|FLOPs?|ops?|"
                r"OPS|FLOPS|IOPS|bps|Bps)|min|h|hr|msec|usec|nsec|secs?|°C|°F|%|x|×|dB|ppm|rpm|kph|mph|USD|\$)")
_UNIT_WORDS = (r"(?:percent|percentage points?|points?|seconds?|minutes?|hours?|days?|weeks?|months?|years?|"
               r"milliseconds?|microseconds?|nanoseconds?|bytes?|bits?|tokens?|watts?|kilowatts?|megawatts?|"
               r"joules?|meters?|millimeters?|kilometers?|centimeters?|grams?|kilograms?|degrees?|volts?|"
               r"amps?|newtons?|cycles?|steps?|samples?|requests?|calls?|GPUs?|nodes?|dollars?|cents?|tasks?|"
               r"instructions?|operations?|frames?|images?|queries?|examples?|sequences?|layers?|workers?)")
_UNIT = r"(?:" + _UNIT_SYMBOL + r"|" + _UNIT_WORDS + r")"
# A number that names a table, step or stage is a label, not a quantity: in
# "Table 2 calls minus 62 ms an outlier" the minus signs 62 (Codex gate 30 S2-1).
# Words that, standing last between a quantity and a minus, introduce the value
# after them, so the minus is its sign: "124 ms was minus 62 ms", "a delay of
# 112 ms leaves minus 30 ms", "a margin of minus 30 ms". Any other last word
# leaves the minus ambiguous (see _sign_ambiguous): no word list can tell a
# noun from a verb ("designers of the 100 ms service budget minus 70 ms"),
# which gates 31 to 39 showed one phrasing at a time. A word missing here only
# makes a correct signed edit fail loudly (D97).
_SIGN_INTRODUCERS = frozenset("""
    was is are were be been being am becomes became become reads read equals equal equaled
    gives give gave yields yield returns shows show reaches reach reached hits
    falls fell drops dropped rises rose changes shifts shifted moves moved sets stays stayed
    remains remained goes went sits sat lands landed comes came
    leaves leave left costs saves saved adds added takes took taken needs needed requires required
    buys bought loses lost gains gained nets netted means meant implies implied makes made
    produces produced produce brings brought cuts raises raised lowers lowered grows grew shrinks shrank
    represents represent represented imply mean constitutes constitute amounts signed
    allows allow allowed permits permit permitted
    and or but nor so yet while whereas versus vs then
    approximately roughly nearly almost only just about around
    of at to by from as for into onto than with without via per near in on
    the a an this that these those its their it which who whose where when
    """.split())
# A parenthesized metric label reports the signed value that follows it: "(ROI
# minus 9.1%)", "(ROI − 9.1%)". Other acronyms in parentheses are operands:
# "(PUE minus 1)" at vol2 15:1532 (Codex gate 32 S2-1, gate 33 S2-1/S2-2).
_METRIC_LABEL = re.compile(r"\((?:net\s+)?ROI$")  # "(net ROI − 9.1%)" (Codex gate 34 S2-3)
_NUMBERED_LABEL = re.compile(r"(?:table|figure|fig\.?|section|stage|step|equation|eq\.?|chapter|part|phase|"
                             r"level|case|example|exercise|row|column|tier|class|version|item|rank|gpu|node)$", re.I)
# A labeled number ("stage-3", "Table 2") names a thing, so it is never the left
# operand of a minus that follows it: "stage-3 −$3{\times}3$" signs the 3
# (Codex gate 44 S2).
_LABELED_NUMBER = re.compile(r"(?<!\w)" + _NUMBERED_LABEL.pattern[:-1] + r"[\s\u00a0\-\u2011]?\d+[a-z]?$", re.I)


def _quantity_words(prefix: str) -> list[str] | None:
    """The plain words (at most four) between a trailing number-and-unit quantity
    and the end of ``prefix``, or None when ``prefix`` does not end that way or
    the number labels a table, step or stage ("Table 2 calls")."""
    m = re.search(r"(\S+)?\s*\d[\d,.]*\s*" + _UNIT + r"(?:/" + _UNIT + r")*((?:\s+[A-Za-z]+(?:-[A-Za-z]+)*){0,4})$",
                  prefix, re.I)
    if not m or (m.group(1) and _NUMBERED_LABEL.search(m.group(1))):
        return None
    return [w.lower() for w in m.group(2).split()]


def _number_unit_before(prefix: str) -> bool:
    """Whether ``prefix`` ends in a bare quantity, a number and a recognized unit,
    so a minus sign or the word "minus" right after it subtracts: "124 ms −
    62", "124 µs minus 62", "124 GiB minus 62", "124 tokens/s minus 62" (Codex
    gate 27 S2-3, gate 28 checker S2-3, gate 29 S2-2, gate 30 S2-2). Words
    between the quantity and the minus make it a sign or ambiguous instead (see
    _sign_ambiguous); numbered labels ("Table 2 calls minus 62") are not
    quantities, so the sign stays."""
    return _quantity_words(prefix) == []


def _words_leave_sign_ambiguous(prefix: str) -> bool:
    words = _quantity_words(prefix)
    return bool(words) and words[-1] not in _SIGN_INTRODUCERS


# Verbs that hand an amount to a recipient. When one stands earlier in the same
# clause, a quantity just before a minus may name the recipient instead of a
# left operand: "the scheduler gives each request due in 100 ms minus 70 ms"
# (Codex gate 40 S2-1).
_ALLOCATION_VERBS = re.compile(
    r"\b(?:gives?|gave|given|allows?|allowed|grants?|granted|assigns?|assigned|allots?|allotted|allocates?|allocated|"
    r"budgets?|budgeted|reserves?|reserved|offers?|offered|hands?|handed|awards?|awarded|leaves?|left|provides?|"
    r"provided|credits?|credited|charges?|charged|debits?|debited|guarantees?|guaranteed|promises?|promised|"
    r"ensures?|ensured|affords?|afforded|pays?|paid|lends?|lent|earmarks?|earmarked|sets? aside|"
    r"receives?|received|gets?|got|grants?|commits?|committed|schedules?|scheduled|apportions?|apportioned|"
    r"distributes?|distributed|splits?|divides?|divided|spends?|spent|devotes?|devoted|dedicates?|dedicated)\b", re.I)


def _unit_key(unit: str) -> str:
    unit = unit.lower()
    return unit[:-1] if len(unit) > 2 and unit.endswith("s") else unit


def _bare_quantity_ambiguous(prefix: str, after: str) -> bool:
    """A minus right after a bare quantity subtracts only when nothing marks the
    quantity as a recipient: the unit after the minus, when there is one, must
    match the unit before it ("124 ms minus 62 ms", not "32 requests minus 70
    ms"), and no allocation verb may stand earlier in the clause. A numbered
    label ("Table 2 calls minus 62 ms") is not a quantity."""
    if _quantity_words(prefix) != []:
        return False
    m = re.search(r"\d[\d,.]*\s*(" + _UNIT + r"(?:/" + _UNIT + r")*)$", prefix, re.I)
    if not m:
        return False
    nxt = re.match(r"[\d,.]*\s*(" + _UNIT + r"(?:/" + _UNIT + r")*)(?![A-Za-z])", after, re.I)
    if nxt and _unit_key(nxt.group(1)) != _unit_key(m.group(1)):
        return True
    clause = re.split(r"[.;:!?\n]\s", prefix[:m.start()])[-1]
    return bool(_ALLOCATION_VERBS.search(clause))


def _recipient_aside_ambiguous(prefix: str) -> bool:
    """A quantity set off in parentheses after a recipient, in a clause with an
    allocation verb, is not a grouped left operand: "the scheduler gives each
    request (due in 100 ms) minus 70 ms" (Codex gate 42 S2-2)."""
    m = re.search(r"\(([^()]*\d[^()]*)\)$", prefix)
    if not m:
        return False
    clause = re.split(r"[.;:!?\n]\s", prefix[:m.start()])[-1]
    return bool(_ALLOCATION_VERBS.search(clause))


# Escaped spacing typesets as space, so it separates nothing a plain space
# would not: Markdown "\\ " and TeX "\\,", "\\:", "\\;", "\\!", "\\>",
# "\\quad" (Codex gate 45 S2-3: "−\\ 70 ms", "$-\\,3{\\times}3$").
_ESCAPED_SPACE = re.compile(r"\\[ ,:;!>]|\\(?:q?quad|thinspace|enspace|negthinspace|medspace|thickspace)(?![A-Za-z])")


def _sign_context(head: str) -> str:
    """The text before a number, normalized for reading its sign. Offsets before
    the sign are kept; only trailing characters are removed.

    Entities, invisible joiners and Markdown or TeX escaped spaces read as the
    characters or spaces they print; a minus in its own math span ("$-$") is the
    sign. A sign in a closed emphasis pair of its own, then optional space and
    value prefixes, is the sign: "**−****8 kHz**" and "**−** \\$100" print
    "−8 kHz" and "− $100" (Codex gates 45 S2-2, 46 S2-2). Otherwise currency,
    math openers, emphasis and "~" before the number are removed (gates 40, 43),
    and a braced TeX minus or a minus before an empty group is the sign:
    "${-}3{\\times}3$", "$-{}3$" (gate 46 S2-4); "$5{-}3$" still subtracts.
    "Hz**-0.5" is a Python exponent, not emphasis."""
    head = _ESCAPED_SPACE.sub(lambda m: " " * len(m.group(0)), _decode_spacing(head))
    head = re.sub(r"\$\s*[-\u2212]\s*\$", lambda m: " " * (len(m.group(0)) - 1) + "\u2212", head)
    m = re.search(r"(?<![\w*])(\*{1,3}|_{1,2})([-\u2212\u2011])\1([^\S\n]*)" + _VALUE_PREFIX.pattern[:-2] + "*$", head)
    if m:
        return head[:m.start()] + " " * (m.start(2) - m.start()) + m.group(2) + m.group(3)
    head = _strip_value_prefix(head)
    # Spacing inside or after the group changes nothing in TeX: "{-} 3",
    # "{ - }", "- {}" (Codex gate 47 S2-1). The sign keeps its offset and any
    # space after it stays, so the plain grammar still sees a spaced sign.
    m = re.search(r"\{[^\S\n]*([-\u2212])[^\S\n]*\}([^\S\n]*)$", head)
    if m:
        return head[:m.start()] + " " * (m.start(1) - m.start()) + m.group(1) + " " * (m.end() - m.end(1) - 1)
    m = re.search(r"([-\u2212])([^\S\n]*)\{[^\S\n]*\}([^\S\n]*)$", head)
    if m:
        return head[:m.start()] + m.group(1) + (" " if m.group(2) or m.group(3) else "")
    return head


# A currency prefix, an opening math delimiter, emphasis or the approximation
# tilde between a sign and its digits does not separate them: "−\\$100",
# "−$2\\times$", "−**$0.05", "−~20 pJ/bit" (Codex gate 43 S2-1, S2-2; edge
# mutation sweep).
# Only trailing characters go, so offsets into the head stay valid.
_VALUE_PREFIX = re.compile(r"(?:\\?\$|\\\(|[\u20ac\u00a3\u00a5~]|\*{1,3}|_{1,2})+$")


def _strip_value_prefix(head: str) -> str:
    return _VALUE_PREFIX.sub("", head)


def _sign_ambiguous(head: str, after: str = "") -> bool:
    """Whether a minus before the number after ``head`` could be either sign or
    subtraction: the word "minus", or a minus spaced on both sides, after a
    number, a unit and one or more words. "Designers of the 100 ms service
    budget minus 70 ms" may subtract or may give the designers a signed
    allocation, and any noun turns into a verb with a plural subject, so no
    word list can settle it (Codex gates 31 to 39). The checker then counts
    the number as neither sign, and the pin fails loudly (D97). Bare "124 ms
    minus 62 ms" subtracts; an attached "−62" after the words is the sign."""
    head = _sign_context(head)
    m = _SIGN_WORD.search(head)
    if m:
        if m.group(0).lower().startswith("negative"):
            return False
        prefix = head[:m.start()].rstrip()
        if _METRIC_LABEL.search(prefix):
            return False
        return (_words_leave_sign_ambiguous(prefix) or _bare_quantity_ambiguous(prefix, after)
                or _recipient_aside_ambiguous(prefix))
    m = _SIGN_SYMBOL.search(head)
    if m:
        prefix = re.sub(r"[^\S\n]+$", "", head[:m.start()])
        if m.start() <= len(prefix) or _METRIC_LABEL.search(prefix) or re.search(r"[.;:!?]$", prefix):
            return False
        # After a bare recipient quantity an attached sign is ambiguous too:
        # "gives each of 32 requests &minus;70 ms", "$-$70" (Codex gate 41 S2-2).
        # After words, only a doubly spaced minus is.
        spaced_after = m.end() - m.start() > 1
        return ((spaced_after and _words_leave_sign_ambiguous(prefix)) or _bare_quantity_ambiguous(prefix, after)
                or _recipient_aside_ambiguous(prefix))
    return False


def _sign_start(head: str) -> int | None:
    # A minus in its own math span ("$-$ 62 ms") is the same sign; space and
    # minus entities read as their characters (Codex gate 27 S2-3).
    return _sign_start_plain(_sign_context(head))


def _sign_start_plain(head: str) -> int | None:
    """Where a minus sign that applies to the number after ``head`` starts, or None.

    A sign is "-", U+2212 or a non-breaking hyphen, possibly followed by a
    space, or the word "minus"/"negative", when what stands before it is not
    a number, word, closing bracket or dash: "-6%", "| − 6% |", "{-9}",
    "= -6", "\\approx -6", "minus‑3-millimeter", "1e-9" (an exponent). It is
    subtraction or a range after a number ("4-6", "7--15", "9 minus 6"), a
    joiner after a word ("plus-3"), and a margin in "plus or minus 6".
    """
    m = _SIGN_WORD.search(head)
    if m:
        # "negative" is always unary: "the first 2 calls negative 70 ms" signs
        # the 70 (Codex gate 30 S2-1). "minus" after a number or a quantity
        # subtracts, and "plus or minus" is a margin.
        if m.group(0).lower().startswith("negative"):
            return m.start()
        prefix = head[:m.start()].rstrip()
        if _METRIC_LABEL.search(prefix):
            return m.start()
        if _LABELED_NUMBER.search(prefix):
            return m.start()
        if (re.search(r"[\d)\]}]$", prefix) or re.search(r"plus[\s-]+or$", prefix, re.I)
                or _number_unit_before(prefix)):
            return None
        # A variable or an acronym before the word is the left operand: "PUE
        # minus 1", "t minus 2" (Codex gate 31, book text at vol2 15:1532 and
        # vol3 12:860). The articles "a", "A" and the pronoun "I" are not.
        # A possessive "s" is not a variable: "data's minus 2 points".
        if re.search(r"(?<![\w.'\u2019])(?:[A-Z]{2,6}|[b-zB-HJ-Z])$", prefix):
            return None
        return m.start()
    m = _SIGN_SYMBOL.search(head)
    if m:
        prefix = re.sub(r"[^\S\n]+$", "", head[:m.start()])
        # "- 1 percent" opening a line is a list marker, not a sign.
        if head[m.start()] == "-" and m.end() - m.start() > 1 and (not prefix or prefix.endswith("\n")):
            return None
        if (re.search(r"\d[eE]$", prefix) or re.search(_SIGN_OPERATOR, prefix)
                or re.search(r"(?:\\begin\{[^{}]*\}|&|\\\\)$", prefix)):
            return m.start()
        if not prefix or not re.search(r"[\w)\]}.\-\u2010-\u2015]$", prefix):
            return m.start()
        spaced_before = m.start() > len(prefix)
        attached_after = m.end() - m.start() == 1
        if spaced_before and _LABELED_NUMBER.search(prefix):
            return m.start()
        # After the end of a sentence or clause the dash opens a new number:
        # "6.35. −$12.7 Wh", "10 days. −1,000 examples" (edge mutation sweep).
        if spaced_before and re.search(r"[.;:!?]$", prefix):
            return m.start()
        # A true minus attached to the number right after a lone operator or a
        # range dash is the number's sign: "0.25 - −0.12", "10^{-5}$--−6.55";
        # "4--6" and "4 - 6" are untouched.
        if attached_after and (head[m.start()] == "\u2212" or spaced_before) and re.search(
                r"(?:(?:^|\s)[-\u2212+]|--|[\u2013\u2014])$", prefix):
            return m.start()
        # After a word, an attached hyphen joins ("plus-3"). A true minus
        # sign or a spaced dash after a plain prose word signs the number
        # ("populated − 3-millimeter"); after an identifier, unit or macro it
        # subtracts ("T − 5.6 s", "TB/s − 0.05", "x.magnitude - 5.6",
        # "\\TimeInstant - 10").
        last = re.search(r"\S+$", prefix)
        if _METRIC_LABEL.search(prefix):
            return m.start()
        # A number and its unit before the dash make it subtraction: "124 ms − 62"
        # (Codex gate 27 S2-3). Operator words after a number do not: "2 times − 3".
        # After a quantity, a spaced and attached sign subtracts only when it
        # follows the unit itself ("x −5" style); after words that name or
        # describe the quantity, the attached glyph is the typeset unary minus:
        # "a delay of 112 ms leaves −30 ms", "30 ms with a signed −30 ms" (Codex
        # gate 36 S2-1/S2-2). The books hold no attached sign after such words.
        q_words = _quantity_words(prefix)
        if q_words is not None:
            # Right after the unit the minus subtracts ("124 ms − 62"). After
            # words, an attached glyph is the sign, and so is a spaced one after
            # a word that introduces the value ("124 ms is − 62 ms"); any other
            # spaced minus is ambiguous and _value_spans counts it as neither.
            if q_words and ((m.start() > len(prefix) and m.end() - m.start() == 1)
                            or q_words[-1] in _SIGN_INTRODUCERS):
                return m.start()
            return None
        # A possessive is a prose word too: "Added data's −2 points".
        word = bool(last and re.fullmatch(r"(?:[a-z]{2,}|a|[A-Z][a-z]+)(?:['\u2019]s)?", last.group(0)))  # "of", "Wait"; not x, T, TB/s
        # A label before a spaced, attached sign: "(ROI −9.1%)", "a −6 shift".
        label = bool(last and re.fullmatch(r"\(?(?:[a-z]{2,}|a|[A-Z][A-Za-z]+)(?:['\u2019]s)?", last.group(0)))
        if label and spaced_before and attached_after:
            return m.start()
        # After a prose word ("of", "is", "populated") a true minus or a
        # spaced dash signs the number (2026-12-18, Codex gate 26 S2-2).
        if word and (head[m.start()] == "\u2212" or not attached_after):
            return m.start()
        return None
    return None


def _value_spans(pin: dict) -> list[tuple[int, int]]:
    """Where in the quote the pin's value stands, one span per counted copy.

    Spans index the quote as written. Spelled pins count the letter-bounded
    phrase; digit pins count whole numbers as ``_value_in_quote`` describes. A
    3-digit value after "N," is the thousands group of a grouped number ("500"
    in "4,500"), not a list item (2026-12-18, Codex gate 23 S2-5). The closure
    ledger uses these spans to tie a finding to the pin on its own token.
    """
    quote = pin["quote"]
    if pin.get("spelled"):
        return [m.span() for m in re.finditer(rf"(?<![A-Za-z]){re.escape(pin['spelled'])}(?![A-Za-z])", quote, re.I)]
    # Grouping spellings ("{,}", "\\,") become a comma; ``where`` maps each
    # normalized index back to the quote so spans index the quote as written.
    text, where, i = "", [], 0
    while i < len(quote):
        for form in ("{,}", "\\,"):
            if quote.startswith(form, i):
                text += ","; where.append(i); i += len(form)
                break
        else:
            text += quote[i]; where.append(i); i += 1
    where.append(len(quote))
    raw = str(pin["value"])
    negative, plus = raw[:1] in "-\u2212", raw[:1] == "+"
    magnitude = raw[1:] if (negative or plus) else raw
    value = re.escape(magnitude)
    context = pin.get("_before", "")
    # The ambiguity test reads the whole clause before the number, so a long
    # recipient ("gives each interactive request due in 100 ms") cannot push
    # the allocation verb out of a 40-character window (Codex gate 41 S2-1).
    clause_context = pin.get("_clause_before", context)
    found = []
    for m in re.finditer(rf"(?:(?<=,){value}(?![\d]|\.\d)|(?<![\d.,]){value}(?![\d]|\.\d))", text):
        head = text[:m.start()]
        # A bracketed pair after a name, such as TikZ "matrix(6,768)", is a
        # list, not 6,768; "(4,500)" in prose is still one number (gate 24 S3).
        # Both coordinates count (gate 25 S3).
        # A coordinate may carry its own sign ("matrix(-6,768)"); the sign is
        # validated below like any other (Codex gate 27 S3).
        pair = ((re.search(r"\w[({\[][-\u2212+]?\d{1,3},$", head) and re.match(r"[)}\]]", text[m.end():]))
                or (re.search(r"\w[({\[][-\u2212+]?$", head) and re.match(r",[-\u2212+]?\d{1,3}[)}\]]", text[m.end():])))
        # The head of a grouped number ("6" in "6,768") is not the value.
        if not pair and not head.endswith(",") and re.match(r",\d{3}(?!\d)", text[m.end():]):
            continue
        # A value whose integer part is one 3-digit group is not counted
        # inside a longer grouped number: 500 in 4,500, 4,500.25 or 4,500,000.
        if (head.endswith(",") and not pair and re.fullmatch(r"\d{3}(?:,\d{3})*(?:\.\d+)?", raw)
                and re.search(r"(?<![\d.,])[1-9]\d{0,2}(?:,\d{3})*,$", head)):
            continue
        # The sign belongs to the number, for both polarities and with the
        # file text before the quote in view (2026-12-18, Codex gates 24 S2-4
        # and 25 S2-3): see _sign_start.
        if _sign_ambiguous(clause_context + head, text[m.end():m.end() + 40]):
            continue
        sign = _sign_start(context + head)
        if negative != (sign is not None):
            continue
        if plus and not head.endswith("+"):
            continue
        start = m.start()
        if negative:
            start = max(0, sign - len(context))
        elif plus:
            start -= 1
        found.append((start, m.end()))
    # A copy after a letter is a name ("INT4"), except x between digits,
    # which separates dimensions ("224x224"; Codex gate 25 S2-1).
    numbers = [sp for sp in found if not (sp[0] and text[sp[0] - 1].isalpha()
                                          and not (text[sp[0] - 1] in "xX" and sp[0] > 1 and text[sp[0] - 2].isdigit()))]
    return [(where[a], where[b]) for a, b in (numbers or found)]


_SHAPE_OP = r"(?:\{\\times\}|\u00d7|(?<=\d)[xX](?=\d))"
_SHAPE_NUM = r"\d+(?:[.,]\d+)*"


def _shape_extent(text: str, a: int, b: int) -> tuple[int, int]:
    """The dimension shape around text[a:b] ("3{\\times}224{\\times}224", "224x224").

    Braced ``{\\times}``, U+00D7 and an x between digits join dimensions;
    a spaced ``\\times`` is arithmetic and joins nothing.
    """
    a0, b0 = a, b
    while True:
        m = re.search(rf"{_SHAPE_NUM}\s*{_SHAPE_OP}\s*$", text[max(0, a - 40):a])
        if not m:
            break
        a = max(0, a - 40) + m.start()
    right = re.compile(rf"\s*{_SHAPE_OP}\s*{_SHAPE_NUM}")
    while True:
        m = right.match(text, b, b + 40)  # match at b keeps the digit before an x in view
        if not m or _raised(text, m.end()):
            break
        b = m.end()
    # "1.4 × 10<tspan dy=-5>9", "3.3×10^{-7}", "1.34 × 2⁻³": a raised power
    # makes the product scientific notation, not a shape (Codex gate 27 S3).
    if _raised(text, b):
        return a0, b0
    return a, b


def _raised(text: str, at: int) -> bool:
    """Whether a power follows text[:at]: ^, a superscript digit, or an SVG
    tspan shifted upward (dy="-...") or set smaller (a raised exponent)."""
    return bool(re.match(r"\s*(?:</tspan>\s*)?(?:\^|[\u2070\u00b9\u00b2\u00b3\u2074-\u207b]|<tspan[^>]*\bdy=\"-)", text[at:at + 60]))


def slot_form(pin: dict) -> str:
    """The pin's quote with each counted copy of its value written {v}."""
    slotted, last = "", 0
    for a, b in _value_spans(pin):
        slotted += pin["quote"][last:a] + "{v}"
        last = b
    return slotted + pin["quote"][last:]


def _magnitude(result) -> float:
    """Return a plain float from an expression result (bare number or dimensionless quantity)."""
    if hasattr(result, "magnitude") and not isinstance(result, (int, float)):
        if getattr(result, "dimensionless", False):
            return float(result.to("").magnitude)
        raise TypeError(f"expression returned a dimensioned quantity ({result}); convert with .m_as(unit)")
    return float(result)


def shape_coverage(pins: list[dict]) -> list[str]:
    """Every operand of a dimension shape that a pin touches has a pin of its own.

    A pin on 112 in "112{\\times}112{\\times}72" checks one axis; the other
    axes need their own tokens, or a change to them passes (2026-12-18, Codex
    gate 26 S2-4). Runs on the whole manifest only, since a slice need not
    hold every owner.
    """
    texts: dict[str, str] = {}
    owned: dict[str, set[tuple[int, int]]] = {}
    shapes: dict[str, dict[tuple[int, int], str]] = {}
    for pin in pins:
        rel = pin["file"]
        text = texts.setdefault(rel, _source_text(rel))
        at = text.find(pin["quote"])
        if at < 0:
            continue
        ctx = dict(pin, _before=text[max(0, at - 40):at], _clause_before=text[max(0, at - 400):at])
        for a, b in _value_spans(ctx):
            owned.setdefault(rel, set()).add((at + a, at + b))
            s, e = _shape_extent(text, at + a, at + b)
            if (s, e) != (at + a, at + b):
                shapes.setdefault(rel, {}).setdefault((s, e), pin.get("id", "?"))
    failures = []
    for rel, found in shapes.items():
        text = texts[rel]
        for (s, e), pid in sorted(found.items()):
            for m in re.finditer(_SHAPE_NUM, text[s:e]):
                lo, hi = s + m.start(), s + m.end()
                if not any(a < hi and lo < b for a, b in owned.get(rel, ())):
                    failures.append(f"{rel}: [{pid}] shape {text[s:e]!r} has no pin on its operand {m.group(0)!r}")
    return failures


def _source_text(rel: str) -> str:
    """The text a pin checks: the file, or for a generated study-sheet number
    file (``*_studysheet_numbers.tex``, gitignored) its tracked generator's
    output, computed in memory, so a fresh checkout and a stale local copy
    check the same numbers (2026-12-18, Codex gates 24-25 S3).
    """
    path = REPO_ROOT / rel
    generator = path.with_suffix(".py")
    if rel.endswith("_studysheet_numbers.tex") and generator.exists():
        import runpy
        numbers = runpy.run_path(str(generator), run_name="studysheet_numbers")["numbers"]()
        return ("% generated by " + generator.name + "; do not edit\n"
                + "".join(f"\\setnum{{{k}}}{{{v}}}\n" for k, v in numbers.items()))
    return path.read_text(encoding="utf-8") if path.exists() else ""


def check(pins: list[dict]) -> list[str]:
    """Return one failure message per broken pin."""
    warnings.filterwarnings("ignore")
    base = _base_namespace()
    failures: list[str] = []
    texts: dict[str, str] = {}
    # Ids name pins in reports, notes and the closure ledger, so one id must
    # name one pin (2026-12-18, gate 22 follow-up: two hand pins shared an id
    # and a by-id edit removed the wrong one).
    seen: set[str] = set()
    for pin in pins:
        pid = pin.get("id", "?")
        if pid in seen:
            failures.append(f"{pin.get('file', '?')}: [{pid}] id is used by more than one pin")
        seen.add(pid)
        rel = pin["file"]
        # A non-canonical spelling ("./staffml/...") would dodge the track-file
        # owner rule, so only canonical repo-relative paths are accepted
        # (2026-12-18, Codex gate 15).
        problem = _path_problem(rel)
        if problem:
            failures.append(f"{rel}: [{pid}] {problem}")
            continue
        if rel not in texts:
            texts[rel] = _source_text(rel)
        occurrences = texts[rel].count(pin["quote"])
        if occurrences == 0:
            failures.append(f"{rel}: [{pid}] quote not found (text changed; re-pin or drop): {pin['quote'][:80]!r}")
            continue
        if occurrences > 1:
            failures.append(f"{rel}: [{pid}] quote occurs {occurrences} times; lengthen it until it is unique")
            continue
        # The quote must not be the tail or head of a longer number in the
        # file ("116 ms" contains "16 ms"), and an answer-anchored pin must
        # still open its answer, so a wrong answer cannot be put in front of
        # the pinned one (2026-12-18, Codex re-audit N1).
        start = texts[rel].index(pin["quote"])
        before, after = texts[rel][:start], texts[rel][start + len(pin["quote"]):]
        if rel.endswith(".json"):
            before, after = _decode_json_escapes(before[-80:]), _decode_json_escapes(after[:80])
        if _extends_a_number(pin["quote"], before, after):
            failures.append(f"{rel}: [{pid}] quote is part of a longer number in the text")
            continue
        if pin.get("anchor") == "answer":
            problem = _answer_owner_problem(texts[rel], pin)
            if problem:
                failures.append(f"{rel}: [{pid}] {problem}")
                continue
        problem = _record_owner_problem(texts[rel], pin) if rel.endswith(".json") else None
        if problem:
            failures.append(f"{rel}: [{pid}] {problem}")
            continue
        if rel.endswith(".svg") and "<!--" in pin["quote"]:
            problem = _svg_glyph_problem(texts[rel])
            if not problem and pin.get("svg_owner"):
                problem = _svg_owner_problem(texts[rel], pin)
            if problem:
                failures.append(f"{rel}: [{pid}] {problem}")
                continue
        # The text just before the quote can sign its first number ("− " in
        # front of "62 ms"; Codex gate 25 S2-3).
        ctx = dict(pin, _before=before[-40:], _clause_before=before[-400:])
        if not _value_in_quote(ctx):
            shown_as = pin.get("spelled") or pin["value"]
            hint = ""
            if re.search(r"\d[\d,.]*\s*\S+(?:\s+[A-Za-z-]+)+\s+(?:minus|[-\u2212])\s", ctx["_before"] + pin["quote"], re.I):
                hint = ("; a minus after a quantity and words can be a sign or a subtraction, so it counts as neither:"
                        " write the subtraction with no words between (\"124 ms minus 62 ms\") or state the signed"
                        " result after a verb (\"leaves \u221262 ms\")")
            failures.append(f"{rel}: [{pid}] quote does not contain {shown_as!r}; the pin no longer guards its text{hint}")
            continue
        # A count does not say where the value stands: with "{\\times}224$ |"
        # refreshed to "{\\times}112$ (224 pixels wide) |" the quote still
        # shows 224 once. Every pin names its slots in ``form``, its quote with
        # each counted copy written {v}, so a value that moves within its quote
        # fails (2026-12-18, Codex gate 23 S2-5 for repeats; gate 24 S2-1 for
        # every pin).
        slotted = slot_form(ctx)
        if "form" not in pin:
            failures.append(f"{rel}: [{pid}] needs form {slotted!r}")
            continue
        if pin["form"] != slotted:
            failures.append(f"{rel}: [{pid}] value moved within its quote: form {pin['form']!r}, quote reads {slotted!r}")
            continue
        # A pin on one operand of a dimension ("224{\\times}224", "224x224")
        # quotes the whole shape, so "224{\\times}112$ or $112{\\times}224"
        # cannot lend each pin an operand from a different shape (2026-12-18,
        # Codex gate 25 S2-1).
        shape = next((_shape_extent(texts[rel], start + a, start + b) for a, b in _value_spans(ctx)
                      if not (start <= _shape_extent(texts[rel], start + a, start + b)[0]
                              and _shape_extent(texts[rel], start + a, start + b)[1] <= start + len(pin["quote"]))), None)
        if shape:
            failures.append(f"{rel}: [{pid}] value is one operand of {texts[rel][shape[0]:shape[1]]!r}; quote the whole shape")
            continue
        try:
            ns = _chapter_namespace(pin["chapter"], base) if pin.get("chapter") else base
            got = _magnitude(eval(pin["expr"], ns))  # expressions are repo-authored data
        except Exception as exc:  # report, never crash the whole check
            failures.append(f"{rel}: [{pid}] expression failed: {type(exc).__name__}: {exc}")
            continue
        if not math.isfinite(got):
            failures.append(f"{rel}: [{pid}] {pin['expr']} = {got}; expected a finite number")
            continue
        shown, half_unit = _displayed(pin["value"])
        if not math.isfinite(shown):
            failures.append(f"{rel}: [{pid}] value {pin['value']!r} must be a finite number")
            continue
        tol = float(pin["tol"]) if "tol" in pin else half_unit
        # A NaN, infinite or negative tolerance would accept (or reject)
        # every value; reject the pin instead (2026-12-18, Codex final audit 16).
        if not (math.isfinite(tol) and tol >= 0):
            failures.append(f"{rel}: [{pid}] tol {pin.get('tol')!r} must be a finite number >= 0")
            continue
        if abs(got - shown) > tol * (1 + 1e-9):
            failures.append(
                f"{rel}: [{pid}] shows {pin['value']} but {pin['expr']} = {got:.6g} "
                f"(tolerance {tol:g}); update the text, then the pin"
            )
    return failures


def pins_home(rel: str) -> str:
    """The pins file that owns a pin on ``rel``: the content unit's folder.

    A chapter folder (``books/vol1/13_model_serving/...`` ->
    ``books/vol1/13_model_serving/model_serving_pins.yml``), a volume's
    ``frontmatter``/``backmatter``/``parts`` folder, ``mlsysim/mlsysim_pins.yml``
    for MLSysIM sources (kept outside the package and its YAML data folders),
    and otherwise the file's own folder (a TinyTorch module, a StaffML page).
    """
    parts = rel.split("/")
    if parts[0] == "books" and len(parts) > 3 and parts[1].startswith("vol"):
        unit = "/".join(parts[:3])
    elif parts[0] == "mlsysim":
        return "mlsysim/mlsysim_pins.yml"
    else:
        unit = "/".join(parts[:-1])
    return f"{unit}/{re.sub(r'^[0-9]+_', '', unit.rsplit('/', 1)[-1])}_pins.yml"


def pin_files() -> list[Path]:
    """Every pins file in the repo, outside build output and node_modules."""
    found = {p for pattern in PINS_GLOBS for p in REPO_ROOT.glob(pattern)}
    return sorted(p for p in found if not {"_build", "node_modules"} & set(p.relative_to(REPO_ROOT).parts))


def load_pins(path: Path | None = None) -> list[dict]:
    """Load pins from one YAML file with a top-level ``pins:`` key, or with no
    path from every pins file in the repo. Each pin carries ``_home``, the file
    it was read from, so the check can hold it to ``pins_home``."""
    import yaml

    pins = []
    for f in [path] if path is not None else pin_files():
        data = yaml.safe_load(f.read_text(encoding="utf-8")) or {}
        rel = f.resolve().relative_to(REPO_ROOT).as_posix() if f.resolve().is_relative_to(REPO_ROOT) else str(f)
        pins += [dict(p, _home=rel) for p in (data.get("pins") or [])]
    return pins


def misplaced(pins: list[dict]) -> list[str]:
    """A pin sits in the pins file beside the content it checks (``pins_home``)."""
    return [f"{p['file']}: [{p.get('id', '?')}] belongs in {pins_home(p['file'])}, not {p['_home']}"
            for p in pins if p.get("_home") and p["_home"] != pins_home(p["file"])]


def main(argv: list[str] | None = None) -> int:
    """Check the pins file (or another YAML given with --file); exit 1 on any failure."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true", help="verify every pin (default action)")
    ap.add_argument("--file", type=Path, help="check this pins YAML alone (default: every *_pins.yml)")
    args = ap.parse_args(argv)
    pins = load_pins(args.file)
    failures = check(pins)
    if args.file is None:
        failures += shape_coverage(pins) + misplaced(pins)
    for line in failures:
        print(f"✗ {line}")
    print(f"registry pins: {len(pins)} checked, {len(failures)} failing")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
