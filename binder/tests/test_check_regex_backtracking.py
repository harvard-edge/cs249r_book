"""Check regexes that read contributor-supplied manuscript text stay linear.

2026-12-18: CodeQL (py/redos) flagged two patterns whose alternatives could
consume the same characters two ways, so a crafted line made a pre-commit
check backtrack exponentially. Each timing test feeds a worst case sized so
the old pattern needs several seconds (measured: the old string pattern took
1.0 s at 28 backslashes and grew about 1.6x per character) while the new one
is instant; the other tests pin the behavior the rewrites keep.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from binder.cli.checks import notation_strict, prose_integrity  # noqa: E402

BUDGET_S = 1.0  # the old patterns needed far longer at these sizes


def _timed(fn):
    start = time.perf_counter()
    result = fn()
    assert time.perf_counter() - start < BUDGET_S
    return result


def test_sentence_break_scan_is_linear_in_emphasis_runs():
    text = "." + "*" * 44 + "!"
    assert _timed(lambda: prose_integrity.find_bad_sentence_starts(text)) == []


def test_sentence_break_still_sees_emphasis_before_a_lowercase_start():
    starts = [m.group(1) for m in prose_integrity._SENTENCE_BREAK.finditer("End.** next. *_x")]
    assert starts == ["next"]


def test_unterminated_python_literal_is_linear():
    source = 'fmt_math("' + "\\" * 32 + "x" * 50
    _timed(lambda: notation_strict.extract_fmt_math(source))


def test_python_literals_keep_their_escapes():
    match = notation_strict._PY_STR_TOKEN.match
    assert match(r'r"\frac{a}{b}"').group(5) == r"\frac{a}{b}"
    assert match(r'"say \"hi\""').group(5) == r'say \"hi\"'
    assert match('"""multi\nline"""').group(3) == "multi\nline"
    assert match('"no closing quote') is None


def test_python_literals_end_where_python_ends_them():
    """Even and odd trailing backslashes, checked against Python itself."""
    match = notation_strict._PY_STR_TOKEN.match
    assert match(r'r"x\\"').group(5) == "x\\\\"  # r"x\\" is x and two backslashes
    assert match(r'r"x\"') is None  # Python: unterminated, the quote is escaped
    assert match(r'"\""').group(5) == '\\"'
    assert match(r'r"""x\""""').group(3) == 'x\\"'


def test_fmt_math_extraction_reads_the_literal_body():
    spans = notation_strict.extract_fmt_math('y = fmt_math(r"\\frac{a}{b}")\n')
    assert [(s.text, s.display) for s in spans] == [(r"\frac{a}{b}", False)]
