#!/usr/bin/env python3
"""Write and check the worked calculations in the speaker notes.

A deck with worked calculations has one file, ``calculations.yml``, beside its
``.tex``. Each entry names its inputs, says where each one comes from, and
gives the formula as it should appear. This script computes the values with
MLSysIM and writes the finished formula into the notes as plain LaTeX.

    python3 slides/tools/calc.py update                 # every deck
    python3 slides/tools/calc.py update vol2/10_inference
    python3 slides/tools/calc.py check                  # changes nothing

``update`` prints every formula line that changed, old and new, so the output
doubles as the list of slides to read again. ``check`` fails when a formula in
the notes is not what the file produces, or when its arithmetic is wrong.

    chapter: books/vol2/10_inference/10_inference.qmd   # optional
    calculations:
      - id: yearly-bill
        values:
          users: Scenarios.LlmServingFirstYear.daily_users
          price: {given: 0.001, source: "assumed on the slide"}
          bill: users * 365 * price / 1e6
        lines:
          - '\\text{yearly bill} = \\text{users} \\times 365 \\times \\text{price}'
          - '<users:,> \\times 365 \\times \\$<price> = \\$<bill:.2f>\\ \\text{million}'

* A value is a Python expression over MLSysIM, over the chapter's own classes
  when ``chapter`` is given, and over the values above it. A number from a
  paper, or one assumed on the slide, is written ``{given: ..., source: ...}``.
* ``<name:format>`` prints a value with a Python format. ``.2e`` prints a power of ten.
* In the notes the formula sits between ``\\begin{gathered}% calc: <id>`` and
  ``\\end{gathered}``. Change the file, never that text.

The arithmetic check works from the printed line alone: it reads the numbers and
units a student sees, computes both sides, and compares them. ``=`` must hold
exactly; use ``\\approx`` when a printed term or result is rounded.
"""

import argparse
import math
import re
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "binder" / "tools" / "audit"))
sys.path.insert(0, str(ROOT / "mlsysim"))

STAMP = re.compile(r"(Worked calculations: MLSysIM )(\d+\.\d+\.\d+)")
SLOT = re.compile(r"<([A-Za-z_]\w*)(?::([^<>]*))?>")
FRAME = re.compile(r"\\begin\{frame\}(?:\[[^\]]*\])?\{(.*)\}[ \t]*$", re.M)
# Numbers a formula may contain without naming a source: counts of units, not data.
PLAIN = {1, 2, 8, 10, 24, 60, 100, 365, 1000, 1024, 3600, 8760, 10**6, 10**9, 10**12}


class CalcError(Exception):
    """A calculation that cannot be written or does not hold."""


# --- reading a printed line -------------------------------------------------

_UNIT = {"s": (1, "s"), "h": (3600, "s"), "min": (60, "s"), "Hz": (1, "/s"), "B": (8, "b"), "bit": (1, "b"),
         "W": (1, "e/s"), "J": (1, "e"), "Wh": (3600, "e"), "g": (1, "g"), "m": (1, "m"), "L": (1, "l"),
         "FLOP": (1, ""), "FLOPs": (1, ""), "MAC": (1, ""), "OP": (1, ""), "OPs": (1, "")}
_PREFIX = {"": 1, "p": 1e-12, "n": 1e-9, "u": 1e-6, "µ": 1e-6, "m": 1e-3, "c": 1e-2, "k": 1e3, "K": 1e3, "M": 1e6,
           "G": 1e9, "T": 1e12, "P": 1e15, "E": 1e18, "Z": 1e21}
_WORDS = {"second": (1, "s"), "minute": (60, "s"), "hour": (3600, "s"), "day": (86400, "s"), "week": (604800, "s"),
          "year": (31536000, "s"), "t": (1e6, "g"), "tonne": (1e6, "g"), "bits": (1, "b"), "byte": (8, "b"),
          "KiB": (8 * 2**10, "b"), "MiB": (8 * 2**20, "b"), "GiB": (8 * 2**30, "b"), "TiB": (8 * 2**40, "b"),
          "thousand": (1e3, ""), "million": (1e6, ""), "billion": (1e9, ""), "trillion": (1e12, ""),
          "percent": (0.01, ""), "%": (0.01, "")}


def _dims(text):
    """{'e': 1, 's': -1} for 'e/s'."""
    top, _, bottom = text.partition("/")
    return {d: n for d, n in ((top, 1), (bottom, -1)) if d}


def _word_unit(word):
    """(scale, dims) of one unit word; a word that is not a unit counts as 1."""
    for name in (word, word[:-1] if word.endswith("s") else word):
        if name in _WORDS:
            return _WORDS[name][0], _dims(_WORDS[name][1])
    for unit, (scale, dims) in _UNIT.items():
        if word.endswith(unit) and word[: len(word) - len(unit)] in _PREFIX:
            return scale * _PREFIX[word[: len(word) - len(unit)]], _dims(dims)
    return 1, {}


class Num:
    """A number with units."""

    def __init__(self, value, dims=None):
        self.value, self.dims = value, {k: v for k, v in (dims or {}).items() if v}

    def times(self, other, sign=1):
        """Product, or quotient when ``sign`` is -1."""
        dims = dict(self.dims)
        for k, v in other.dims.items():
            dims[k] = dims.get(k, 0) + sign * v
        if sign < 0 and other.value == 0:
            raise CalcError("divides by zero")
        return Num(self.value * other.value if sign > 0 else self.value / other.value, dims)

    def plus(self, other, sign=1):
        """Sum or difference; the units must agree."""
        if self.dims != other.dims:
            raise CalcError("adds or subtracts different units")
        return Num(self.value + sign * other.value, self.dims)


def _unit(text):
    """The quantity a ``\\text{...}`` stands for: 'GB/s', 'kWh', 'tokens per second'."""
    total, sign = Num(1.0), 1
    for part in re.split(r"(/|\bper\b)", text.replace("\\", " ")):
        if part in ("/", "per"):
            sign = -1
            continue
        for word in re.split(r"[\s·()-]+", part):
            if word:
                scale, dims = _word_unit(word)
                total = total.times(Num(scale, dims), sign)
    return total


TOKEN = re.compile(r"""
    (?P<num>\d+(?:(?:\{,\}|,)\d{3})*(?:\.\d+)?|\.\d+) | (?P<unit>\\(?:text|mathrm)\{(?P<u>[^{}]*)\}|\\%)
  | (?P<mul>\\times|\\cdot|\*) | (?P<div>/) | (?P<add>[+-]) | (?P<pow>\^) | (?P<fn>\\(?:ln|log_\{?2\}?|log_\{?10\}?|exp|max|min))
  | (?P<floor>\\lfloor|\\lceil) | (?P<endfloor>\\rfloor|\\rceil)
  | (?P<open>\(|\[|\{) | (?P<close>\)|\]|\}) | (?P<comma>,) | (?P<skip>\\[,;:! ]|\\left|\\right|\\\$|\\bigl|\\bigr|~|\s+)
""", re.X)


class Side:
    """One side of a printed equation, evaluated with the numbers as printed."""

    def __init__(self, text):
        self.tokens, at = [], 0
        while at < len(text):
            m = TOKEN.match(text, at)
            if not m:
                raise LookupError(text[at:at + 20])  # a symbol: this side is not numeric
            kind = m.lastgroup if m.lastgroup != "u" else "unit"
            if kind != "skip":
                self.tokens.append((kind, m.group("u") if m.group("u") is not None else m.group(0)))
            at = m.end()
        self.count = sum(k == "num" for k, _ in self.tokens)

    def value(self, nudge=None):
        """The value; ``nudge`` moves one printed number by half its last digit."""
        self.i, self.seen, self.nudge = 0, 0, nudge
        result = self._sum()
        if self.i != len(self.tokens):
            raise CalcError("cannot be read as arithmetic")
        return result

    def slack(self):
        """How far the value can move when each printed number is off by half its last digit."""
        base = self.value().value
        return sum(abs(self.value(n).value - base) for n in range(self.count))

    def _peek(self):
        return self.tokens[self.i][0] if self.i < len(self.tokens) else None

    def _next(self):
        self.i += 1
        return self.tokens[self.i - 1]

    def _sum(self):
        total = self._product()
        while self._peek() == "add":
            sign = 1 if self._next()[1] == "+" else -1
            total = total.plus(self._product(), sign)
        return total

    def _product(self):
        total = self._factor()
        while self._peek() in ("mul", "div"):
            sign = 1 if self._next()[0] == "mul" else -1
            total = total.times(self._factor(), sign)
        return total

    def _factor(self):
        """Things written side by side: a number with its unit, or (a)(b)."""
        if self._peek() == "add":
            sign = -1 if self._next()[1] == "-" else 1
            return self._factor().times(Num(sign))
        total = self._power()
        while self._peek() in ("num", "unit", "open", "fn", "floor"):
            total = total.times(self._power())
        return total

    def _power(self):
        base = self._atom()
        while self._peek() == "pow":
            self._next()
            power = self._power() if self._peek() != "add" else self._factor()
            if power.dims:
                raise CalcError("has a unit in an exponent")
            base = Num(base.value ** power.value, {k: v * power.value for k, v in base.dims.items()})
        return base

    def _atom(self):
        if self.i >= len(self.tokens):
            raise CalcError("ends early")
        kind, text = self._next()
        if kind == "num":
            digits = text.replace("{,}", "").replace(",", "")
            value = float(digits)
            if self.nudge == self.seen:
                value += 0.5 * 10.0 ** -len(digits.partition(".")[2])
            self.seen += 1
            return Num(value)
        if kind == "unit":
            return _unit(text if text != r"\%" else "%")
        if kind == "open":
            inner = self._sum()
            if self._peek() != "close":
                raise CalcError("has unbalanced brackets")
            self._next()
            return inner
        if kind == "floor":
            inner = self._sum()
            if self._peek() != "endfloor":
                raise CalcError("has unbalanced floor or ceiling marks")
            self._next()
            return Num((math.floor if text == r"\lfloor" else math.ceil)(inner.value + 0.0), inner.dims)
        if kind == "fn":
            return self._function(text)
        raise CalcError(f"has a stray '{text}'")

    def _function(self, name):
        if name in (r"\max", r"\min"):
            if self._peek() != "open":
                raise CalcError(f"needs brackets after {name}")
            self._next()
            items = [self._sum()]
            while self._peek() == "comma":
                self._next()
                items.append(self._sum())
            if self._peek() != "close":
                raise CalcError("has unbalanced brackets")
            self._next()
            if any(i.dims != items[0].dims for i in items):
                raise CalcError("compares different units")
            return (max if name == r"\max" else min)(items, key=lambda n: n.value)
        x = self._power()
        if x.dims:
            raise CalcError(f"takes {name} of a quantity with units")
        if name != r"\exp" and x.value <= 0:
            raise CalcError(f"takes {name} of a number that is not positive")
        f = {"n": math.log, "p": math.exp}.get(name[-1]) or (math.log10 if "10" in name else math.log2)
        return Num(f(x.value))


RELATION = re.compile(r"(=|\\approx|\\leq?(?![a-z])|\\geq?(?![a-z])|\\ll|\\gg|<|>)")


def arithmetic_problems(line):
    """What is wrong with the arithmetic printed on one line, and how many equations were checked."""
    problems, checked = [], 0
    for part in re.split(r"\\q?quad", line):
        part = re.sub(r"^\s*\\text\{[^{}]*:\s*\}(?:\\ )?", "", part)
        pieces = RELATION.split(part)
        sides = []
        for text in pieces[::2]:
            try:
                side = Side(text.strip())
                sides.append(side if side.count else None)
            except LookupError:
                sides.append(None)
        for n, relation in enumerate(pieces[1::2]):
            left, right = sides[n], sides[n + 1]
            if left is None or right is None:
                continue
            shown = f"{pieces[2 * n].strip()} {relation} {pieces[2 * n + 2].strip()}"
            try:
                a, b = left.value(), right.value()
                if a.dims != b.dims:
                    raise CalcError(f"has different units on its two sides ({a.dims or 'none'} and {b.dims or 'none'})")
                scale = max(abs(a.value), abs(b.value), 1e-300)
                gap = abs(a.value - b.value)
                if relation == "=" and gap > 1e-9 * scale:
                    raise CalcError(f"does not hold exactly: the left side is {a.value / (b.value or 1):.6g} times the right")
                if relation == r"\approx" and gap > right.slack() * (1 + 1e-9) + 1e-12 * scale:
                    raise CalcError(f"does not hold at the printed precision: the left side is {a.value / (b.value or 1):.6g} times the right")
                if relation[:2] in ("<", r"\l") and a.value > b.value or relation[:2] in (">", r"\g") and a.value < b.value:
                    raise CalcError("is false")
            except CalcError as e:
                problems.append(f"'{shown}' {e}")
            checked += 1
    return problems, checked


# --- computing the values and writing the lines -----------------------------

def _printed(value, spec):
    """A value as LaTeX text: 1{,}024, 0.35, 1.5 \\times 10^{21}."""
    if hasattr(value, "magnitude"):
        if not value.dimensionless:
            raise CalcError(f"has units ({value.units}); convert it with .m_as(...)")
        value = value.m_as("")
    value = float(value)
    if not math.isfinite(value):
        raise CalcError("is not a finite number")
    if spec in ("", ",") and value == int(value):
        value = int(value)
    elif spec in ("", ","):
        if len(repr(value)) > 8:
            raise CalcError(f"is {value!r}; give it a format such as :.2f")
    text = format(value, spec)
    if "e" in text:
        mantissa, exponent = text.split("e")
        return rf"{mantissa} \times 10^{{{int(exponent)}}}"
    return text.replace(",", "{,}")


def render(entry, namespace):
    """The finished lines of one calculation."""
    names = dict(namespace)
    values = {}
    for name, source in entry["values"].items():
        if isinstance(source, dict):
            if set(source) != {"given", "source"} or not str(source["source"]).strip():
                raise CalcError(f"value '{name}' needs both 'given' and 'source'")
            values[name] = names[name] = source["given"]
            continue
        if not re.search(r"[A-Za-z_]\w*", re.sub(r"\d[\d_.]*(?:e[+-]?\d+)?", "", str(source))):
            raise CalcError(f"value '{name}' is a typed number; name its source with given/source")
        try:
            values[name] = names[name] = eval(str(source), names)  # noqa: S307 - our own files
        except Exception as e:
            raise CalcError(f"value '{name}' cannot be computed: {type(e).__name__}: {e}") from e
    used, proven, lines = set(), set(), []
    for line in entry["lines"]:
        def fill(m):
            used.add(m[1])
            if m[1] not in values:
                raise CalcError(f"line uses <{m[1]}>, which has no value")
            try:
                return _printed(values[m[1]], m[2] or "")
            except CalcError as e:
                raise CalcError(f"value '{m[1]}' {e}") from e
        typed = re.sub(r"\\(?:text|mathrm)\{[^{}]*\}|[_^]\{[^{}]*\}|[_^]\w|\\log_\w+", "", SLOT.sub("", line))
        for number in re.findall(r"\d+(?:(?:\{,\}|,)\d{3})*(?:\.\d+)?", typed):
            if float(number.replace("{,}", "").replace(",", "")) not in PLAIN:
                raise CalcError(f"the number {number} is typed into a line; make it a value with a source")
        text = SLOT.sub(fill, line)
        problems, _ = arithmetic_problems(text)
        if problems:
            raise CalcError("; ".join(problems))
        for part in re.split(r"\\q?quad", line):
            if arithmetic_problems(SLOT.sub(fill, part))[1]:
                proven |= {m[1] for m in SLOT.finditer(part)}
        lines.append(text)
    if used - proven and not entry.get("unchecked"):
        raise CalcError(f"printed but not part of any equation with numbers on both sides: {', '.join(sorted(used - proven))}; "
                        "write the equation out, or say why under 'unchecked'")
    referenced = set(re.findall(r"[A-Za-z_]\w*", " ".join(str(v) for v in entry["values"].values() if not isinstance(v, dict))))
    if idle := set(values) - used - referenced:
        raise CalcError(f"unused value(s): {', '.join(sorted(idle))}")
    return lines


def _block(name):
    """The pattern of one calculation's text in the notes."""
    return re.compile(rf"(\\begin\{{gathered\}}% calc: {re.escape(name)}[ \t]*\n)(.*?)(\n?[ \t]*\\end\{{gathered\}})", re.S)


def slide_title(tex, at):
    """The title of the slide that contains position ``at``."""
    titles = [m for m in FRAME.finditer(tex) if m.start() < at]
    return titles[-1][1] if titles else "(opening note)"


def version():
    """The MLSysIM version in this checkout."""
    return re.search(r'^version\s*=\s*"([^"]+)"', (ROOT / "mlsysim/pyproject.toml").read_text(encoding="utf-8"), re.M)[1]


def run_deck(folder, write):
    """Update or check one deck. Returns (problems, changes) as lists of text."""
    import registry_pins as source  # the same MLSysIM and chapter names the registry pins use
    folder = Path(folder)
    deck, tex_path = f"{folder.parent.name}/{folder.name}", folder / f"{folder.name}.tex"
    data = yaml.safe_load((folder / "calculations.yml").read_text(encoding="utf-8")) or {}
    before = tex = tex_path.read_text(encoding="utf-8")
    problems, changes = [], []
    warnings.filterwarnings("ignore", category=UserWarning)  # chapter cells draw figures
    names = source._base_namespace()
    if data.get("chapter"):
        names = source._chapter_namespace(data["chapter"], names)
    entries = data.get("calculations") or []
    ids = [e["id"] for e in entries]
    for name in sorted({i for i in ids if ids.count(i) > 1}):
        problems.append(f"{deck}: two calculations are named '{name}'")
    for name in re.findall(r"% calc: (\S+)", tex):
        if name not in ids:
            problems.append(f"{deck}: the notes contain '{name}', which is not in calculations.yml")
    for entry in entries:
        name = entry["id"]
        found = list(_block(name).finditer(tex))
        if len(found) != 1:
            problems.append(f"{deck}: '% calc: {name}' occurs {len(found)} times in the notes, not once")
            continue
        m = found[0]
        try:
            lines = render(entry, names)
        except CalcError as e:
            problems.append(f"{deck}: {name}: {e}")
            continue
        indent = re.match(r"[ \t]*", tex[tex.rfind("\n", 0, m.start()) + 1:m.start()])[0] + "  "
        text = "\\\\\n".join(indent + line for line in lines)
        old = [part.strip() for part in re.split(r"\\\\\n", m[2]) if part.strip()]
        if old != lines:
            title = slide_title(tex, m.start())
            changes.append(f"{deck}: \"{title}\" ({name})")
            changes += [f"    - {x}" for x in old if x not in lines] + [f"    + {x}" for x in lines if x not in old]
        tex = tex[:m.start(2)] + text + "\n" + m[3].lstrip("\n") + tex[m.end():]
    stamp = STAMP.search(tex)
    if not stamp:
        problems.append(f"{deck}: no slide says 'Worked calculations: MLSysIM {version()}, except where a slide cites another source.'")
    elif stamp[2] != version():
        changes.append(f"{deck}: version line {stamp[2]} -> {version()}")
        tex = STAMP.sub(rf"\g<1>{version()}", tex)
    if write and tex != before:
        tex_path.write_text(tex, encoding="utf-8")
    elif not write and tex != before and not changes:
        changes.append(f"{deck}: line breaks or spacing differ from what update writes")
    return problems, changes


def main():
    """Run one command over the chosen decks."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("command", choices=("update", "check"))
    ap.add_argument("decks", nargs="*", help="such as vol2/10_inference; default: every deck with a calculations.yml")
    args = ap.parse_args()
    folders = [ROOT / "slides" / d.strip("/").removeprefix("slides/") for d in args.decks] or \
        sorted(p.parent for p in ROOT.glob("slides/vol*/*/calculations.yml"))
    write = args.command == "update"
    with ProcessPoolExecutor(max_workers=min(6, len(folders) or 1)) as pool:
        results = list(pool.map(run_deck, folders, [write] * len(folders)))
    problems = [p for r in results for p in r[0]]
    changes = [c for r in results for c in r[1]]
    if changes:
        print("Changed; read these slides again:" if write else "The notes differ from calculations.yml (run update, or undo a hand edit):")
        print("\n".join(changes))
    if problems:
        print("Problems:\n" + "\n".join(problems))
    print(f"{len(folders)} deck(s), {len(problems)} problem(s), {sum(not c.startswith('    ') for c in changes)} change(s), MLSysIM {version()}")
    return 1 if problems or (changes and not write) else 0


if __name__ == "__main__":
    sys.exit(main())
