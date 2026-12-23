r"""Find what a piece of math contains besides registered macros.

Allowed: macros, commands that LaTeX defines (``\frac``, ``\sum``), numbers,
punctuation, and the exemptions in ``exempt.yaml``, such as an index in ``x_i``.
``ADVICE`` lists the kinds of thing that are not.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional

from binder.topics.notation.latex import (
    outer_scripts,
    read_group,
    skip_option,
    skip_space,
    tokenize,
    without_space,
)
from binder.topics.notation.symbols import Exemptions, Registry, Symbol

ADVICE = {
    "letter": "write the macro whose meaning fits",
    "greek": "write the macro whose meaning fits",
    "form": "register the bold, calligraphic, or accented symbol; its LaTeX carries the form",
    "decorated": "a new subscript, superscript, or prime makes a new symbol: register it",
    "accent-group": (
        "write {\\Macro{}}_i: LaTeX ignores braces around a single accent "
        "and reports a double subscript"
    ),
    "unbraced-script": "write x^{\\Macro}: without braces, LaTeX takes only its first token",
    "double-script": "the macro already has this script: write {\\Macro}_i",
    "unknown": "neither a registered macro nor LaTeX: fix the spelling or register the symbol",
    "alias": "retired name: write the current macro",
    "out-of-scope": (
        "not declared for this chapter: add it to the volume's notation page, or to the "
        "chapter's notation-local list if only this chapter uses it"
    ),
}

# Commands whose argument is text, a label, or a length. ``\Glyph{B}`` mentions a letter.
_TAKES_TEXT = set(
    "text textrm textit textbf texttt textsf mathrm operatorname mbox label tag hspace "
    "vspace color textcolor href url begin end eqref ref Glyph".split()
)
_TAKES_LENGTH = set("mkern mskip kern hskip vskip mspace".split())
_HAS_COLUMNS = {"array", "tabular", "alignat", "alignedat"}
_FONTS_AND_ACCENTS = set(
    "mathbf boldsymbol bm mathcal mathscr mathbb mathfrak mathsf mathtt mathit vec hat bar "
    "tilde dot ddot overline widehat widetilde check breve underline acute grave".split()
)
_GREEK = set(
    "alpha beta gamma delta epsilon varepsilon zeta eta theta vartheta iota kappa lambda mu "
    "nu xi omicron rho varrho sigma varsigma tau upsilon phi varphi chi psi omega varpi Gamma "
    "Delta Theta Lambda Xi Pi Sigma Upsilon Phi Psi Omega ell pi digamma varkappa".split()
)
_ACCENTED = re.compile(
    r"\\(?:dot|ddot|dddot|hat|widehat|bar|overline|tilde|widetilde|vec|check|breve|acute|grave"
    r"|mathring)\b"
)
_NAME = re.compile(r"\\([A-Za-z]+)")
_THIN_SPACES = {"\\,", "\\;", "\\:", "\\!"}


@dataclass(frozen=True)
class RawSymbol:
    """Something that is not a registered macro, at tokens ``start`` to ``end``."""

    text: str
    kind: str  # a key of ADVICE
    start: int
    end: int


def raw_symbols(
    math: str, registry: Registry, declared: Optional[set[str]] = None
) -> list[RawSymbol]:
    """Return everything in ``math`` that is not a registered macro used correctly.

    ``declared`` holds the macros the chapter may use; None allows all of them.
    """
    tokens = tokenize(math)
    scan = _Scan(tokens, registry, declared)
    scan.run()
    return (
        _accents_with_index(math, registry) + _scripts_without_braces(tokens, registry) + scan.found
    )


def candidates(math: str, raw: RawSymbol, registry: Registry) -> list[Symbol]:
    """Return the symbols that look like ``raw``, taking the longest match."""
    tokens = tokenize(math)
    if raw.kind in ("alias", "out-of-scope"):
        return [registry.get(raw.text[1:])]
    if raw.kind == "unknown":
        return []
    for end in range(min(len(tokens), raw.start + 4 * registry.longest_latex), raw.start, -1):
        found = registry.rendered_as([t for t in tokens[raw.start : end] if not t.isspace()])
        if found:
            return found
    return []


def is_position(script: str, exempt: Exemptions) -> bool:
    """Return True for a script that leaves a symbol's meaning alone.

    That is a power, an inverse, a transpose, or an index: ``2``, ``-1``, ``k+1``, ``(i)``.
    """
    index = "|".join(map(re.escape, sorted(exempt.index)))
    return (
        script in ("\\top", "-1")
        or script in exempt.transpose
        or script.isdigit()
        or bool(re.fullmatch(rf"\(?(?:{index}|\\ell)(?:[+-]\d+)?\)?", script))
        or bool(re.fullmatch(rf"(?:{index}|\d)(?:,?(?:{index}|\d))+", script))
    )


class _Scan:
    """One pass over the tokens, collecting raw symbols in ``found``."""

    def __init__(self, tokens: list[str], registry: Registry, declared: Optional[set[str]]):
        self.tokens = tokens
        self.registry = registry
        self.exempt = registry.exempt
        self.declared = declared
        self.found: list[RawSymbol] = []
        self.in_subscript: list[bool] = []  # one entry for each open brace
        self.before_brace = ""  # the token before the latest open brace

    def run(self) -> None:
        """Read every token."""
        i, previous = 0, ""
        while i < len(self.tokens):
            token, start = self.tokens[i], i
            i += 1
            if token.isspace():
                continue
            if token == "{":
                self.before_brace = previous
                self.in_subscript.append(previous == "_")
            elif token == "}":
                if self.in_subscript:
                    self.in_subscript.pop()
            elif token == "\\\\":
                i = skip_option(self.tokens, i)
            elif token[0] == "\\" and token[1:].isalpha():
                i = self._command(start)
            elif len(token) == 1 and token.isalpha() and not self._has_role(start, previous):
                i = self._add_with_label(token, "letter", start, i)
            previous = token

    def _add(self, text: str, kind: str, start: int, end: int) -> None:
        self.found.append(RawSymbol(text, kind, start, end))

    def _add_with_label(self, text: str, kind: str, start: int, end: int) -> int:
        r"""Record a symbol with its label, as in ``A_{\text{total}}``; return where it ends."""
        script = skip_space(self.tokens, end)
        if script < len(self.tokens) and self.tokens[script] == "_":
            group, after = read_group(self.tokens, script + 1)
            if not is_position(without_space(group), self.exempt):
                text, end = f"{text}_{{{''.join(group).strip()}}}", after
        self._add(text, kind, start, end)
        return end

    def _has_role(self, i: int, previous: str) -> bool:
        """Return True for a letter used in its exempt role, such as d in ``dx``."""
        letter, following = self.tokens[i], skip_space(self.tokens, i + 1)
        after = self.tokens[following] if following < len(self.tokens) else ""
        if letter in self.exempt.index and (previous == "_" or any(self.in_subscript)):
            return True
        if letter in self.exempt.transpose:
            alone_in_braces = previous == "{" and self.before_brace == "^" and after == "}"
            if previous == "^" or alone_in_braces:
                return True
        if letter in self.exempt.euler and after == "^":
            return True
        before_variable = re.fullmatch("[A-Za-z]", after) or (
            after.startswith("\\") and after[1:] in self.registry
        )
        return letter in self.exempt.differential and before_variable and not previous.isdigit()

    def _command(self, i: int) -> int:
        """Read a command and its arguments; return the index after them."""
        token, end = self.tokens[i], i + 1
        name = token[1:]
        if self.tokens[end : end + 1] == ["*"]:  # \operatorname*
            end += 1
        if name in _TAKES_TEXT:
            argument, end = read_group(self.tokens, end)
            if name == "begin" and without_space(argument) in _HAS_COLUMNS:
                _, end = read_group(self.tokens, end)
        elif name in _TAKES_LENGTH:
            end = skip_space(self.tokens, end)
            while end < len(self.tokens) and re.fullmatch(r"[-+.\da-z]", self.tokens[end]):
                end += 1
        elif name in _FONTS_AND_ACCENTS:
            argument, end = read_group(self.tokens, end)
            text = f"{token}{{{''.join(argument).strip()}}}"
            if text not in self.exempt.forms:
                end = self._add_with_label(text, "form", i, end)
        elif name in self.registry:
            end = self._macro(i, end)
        elif name in _GREEK:
            if name not in self.exempt.commands:
                end = self._add_with_label(token, "greek", i, end)
        elif name not in self.registry.builtins:
            self._add(token, "unknown", i, end)
        return end

    def _macro(self, i: int, end: int) -> int:
        """Read a registered macro with its scripts and primes; return the index after them."""
        token = self.tokens[i]
        name = token[1:]
        symbol = self.registry.get(name)
        if name in self.registry.aliases:
            self._add(token, "alias", i, end)
        elif self.declared is not None and name not in self.declared:
            self._add(token, "out-of-scope", i, end)
        end = skip_space(self.tokens, end)
        while end < len(self.tokens) and self.tokens[end] in ("_", "^", "'"):
            mark = self.tokens[end]
            if mark == "'":
                end += 1
                if symbol.kind != "function":  # f' is the derivative of f
                    self._add(token + mark, "decorated", i, end)
            else:
                group, end = read_group(self.tokens, end + 1)
                text = f"{token}{mark}{{{''.join(group).strip()}}}"
                if mark in outer_scripts(symbol.latex):
                    self._add(text, "double-script", i, end)
                elif not _keeps_meaning(mark, group, symbol, self.registry):
                    self._add(text, "decorated", i, end)
            end = skip_space(self.tokens, end)
        return end


def _accents_with_index(math: str, registry: Registry) -> list[RawSymbol]:
    r"""Find ``{\Macro}_i`` where the macro is an accent that already has a subscript."""
    found = []
    for match in re.finditer(r"\{\\([A-Za-z]+)\}\s*_", math):
        symbol = registry.get(match[1])
        if symbol and _ACCENTED.match(symbol.latex) and "_" in outer_scripts(symbol.latex):
            found.append(RawSymbol(f"{{\\{match[1]}}}_", "accent-group", 0, 0))
    return found


def _scripts_without_braces(tokens: list[str], registry: Registry) -> list[RawSymbol]:
    r"""Find ``x^\Macro``."""
    found = []
    for i, mark in enumerate(tokens):
        j = skip_space(tokens, i + 1)
        if mark in ("_", "^") and j < len(tokens) and tokens[j][0] == "\\":
            if tokens[j][1:] in registry:
                found.append(RawSymbol(mark + tokens[j], "unbraced-script", i, j + 1))
    return found


def _keeps_meaning(mark: str, group: list[str], symbol: Symbol, registry: Registry) -> bool:
    r"""Return True if a macro with this script is still the same symbol.

    Allowed are an index (``_t``, ``^{(\LayerIndex)}``), a power (``^{\Exponent}``), and
    ``*`` for the best value. Anything else, above all a label in words, is a new symbol.
    """
    script = without_space([token for token in group if token not in _THIN_SPACES])
    if is_position(script, registry.exempt):
        return True
    script = re.sub(r"\\Glyph\{(?:[^{}]|\{[^{}]*\})*\}", "1", script)
    in_parentheses = script.startswith("(") and script.endswith(")")
    if mark == "_":
        return _is_argument(script, symbol, registry) or _is_index(
            script[1:-1] if in_parentheses else script, registry
        )
    if script.startswith("*"):
        rest = script[1:]
        replicate = rest.startswith("(") and rest.endswith(")")
        return (
            not rest
            or is_position(rest, registry.exempt)
            or (replicate and _is_index(rest[1:-1], registry))
        )
    if in_parentheses:
        return _is_index(script[1:-1], registry)
    return _is_power(script, registry)


def _is_argument(script: str, symbol: Symbol, registry: Registry) -> bool:
    """Return True for a function's argument written as a subscript."""
    return (
        symbol.kind == "function"
        and all(name in registry for name in _NAME.findall(script))
        and re.fullmatch(r"(?:\\[A-Za-z]+|[\d,+\-])+", script) is not None
    )


def _is_index(script: str, registry: Registry) -> bool:
    r"""Return True for an index expression: ``i``, ``t:t+1``, ``\LayerIndex-1``.

    Only indices and counts may appear, except inside a rounded rank, ``\lceil ... \rceil``.
    """
    rounded = re.search(r"\\l(?:ceil|floor)", script) is not None
    rest = re.sub(r"\\(?:lceil|rceil|lfloor|rfloor|left|right)\b", "", script)
    for name in _NAME.findall(rest):
        symbol = registry.get(name)
        if name not in ("ell", "cdot", "times"):
            if symbol is None or (symbol.kind not in ("index", "count") and not rounded):
                return False
        rest = rest.replace("\\" + name, "", 1)
    letters = set(re.findall("[A-Za-z]", rest))
    return letters <= registry.exempt.index and bool(re.fullmatch(r"[\dA-Za-z+\-,:_{}\s]*", rest))


def _is_power(script: str, registry: Registry) -> bool:
    """Return True for arithmetic on numbers and macros, which may carry an index."""

    def without_index(match: re.Match[str]) -> str:
        letters = set(re.findall("[A-Za-z]", match[1]))
        return "" if letters <= registry.exempt.index else match[0]

    rest = re.sub(r"\\(?:frac|cdot|times|left|right|over)\b", "", script)
    if not all(name in registry for name in _NAME.findall(rest)):
        return False
    rest = re.sub(r"_(\{[\dA-Za-z+\-,]*\}|[\dA-Za-z])", without_index, _NAME.sub("", rest))
    return re.fullmatch(r"[\d+\-./(){}\s]*", rest) is not None
