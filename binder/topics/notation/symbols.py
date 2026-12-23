r"""The registered symbols, read from ``mlsysim/mlsysim/notation/data``.

Each has a macro (``\LinkBandwidth``), the LaTeX that readers see (``\beta``), a
meaning, and a kind. Names here have no backslash.
"""

from __future__ import annotations

import json
import re
import sys
from dataclasses import dataclass, field
from functools import cached_property, lru_cache
from pathlib import Path
from typing import Any, Sequence

import yaml

from binder.cli.core.project_config import default_repo_root
from binder.topics.notation.latex import normalized, tokenize

DATA = "mlsysim/mlsysim/notation/data"
GUIDE = f"{DATA}/README.md"
# The iron law's symbols, which every volume's notation page has.
IRON_LAW = {
    "Bandwidth": r"\text{BW}",
    "DataVolume": r"D_{\text{vol}}",
    "EfficiencyHw": r"\eta_{\text{hw}}",
    "Latency": r"L_{\text{lat}}",
    "Operations": "O",
    "PeakRate": r"R_{\text{peak}}",
}


@dataclass(frozen=True)
class Symbol:
    """One entry of the registry."""

    macro: str
    latex: str
    meaning: str
    kind: str = "scalar"
    domain: str = ""


@dataclass(frozen=True)
class Exemptions:
    """What math may contain that is not a registered symbol, from ``exempt.yaml``."""

    index: frozenset[str] = frozenset("ijk")
    differential: frozenset[str] = frozenset("d")
    euler: frozenset[str] = frozenset("e")
    transpose: frozenset[str] = frozenset("T")
    commands: frozenset[str] = frozenset({"pi", "infty", "ell"})
    forms: frozenset[str] = frozenset({r"\mathbb{R}", r"\mathbb{E}", r"\mathcal{O}"})


@dataclass(frozen=True)
class Registry:
    """The symbols, and what else a check needs to judge a piece of math."""

    symbols: dict[str, Symbol]
    aliases: dict[str, str] = field(default_factory=dict)  # a retired name -> the current one
    builtins: frozenset[str] = frozenset()  # commands that LaTeX itself defines
    exempt: Exemptions = Exemptions()
    may_look_alike: frozenset[frozenset[str]] = frozenset()

    def __contains__(self, name: str) -> bool:
        return name in self.symbols or name in self.aliases

    def canonical(self, name: str) -> str:
        """Return the current name of a macro."""
        return self.aliases.get(name, name)

    def get(self, name: str) -> Symbol | None:
        """Return the symbol of a macro or alias, or None."""
        return self.symbols.get(self.canonical(name))

    def rendered_as(self, tokens: Sequence[str]) -> list[Symbol]:
        """Return the symbols whose LaTeX is exactly these tokens."""
        return self._by_latex.get(tuple(tokens), [])

    @cached_property
    def longest_latex(self) -> int:
        """The number of tokens in the longest symbol."""
        return max(map(len, self._by_latex), default=1)

    @cached_property
    def _by_latex(self) -> dict[tuple[str, ...], list[Symbol]]:
        found: dict[tuple[str, ...], list[Symbol]] = {}
        for symbol in self.symbols.values():
            tokens = tuple(token for token in tokenize(symbol.latex) if not token.isspace())
            found.setdefault(tokens, []).append(symbol)
        return found

    def appearance(self, name: str) -> str:
        """Return the LaTeX of a macro with every macro inside it replaced."""

        def expand(latex: str, depth: int) -> str:
            if depth > 8:
                return latex
            return re.sub(
                r"\\([A-Za-z]+)",
                lambda m: expand(self.get(m[1]).latex, depth + 1) if m[1] in self else m[0],
                latex,
            )

        return normalized(expand("\\" + name, 0))

    def macro_table(self) -> dict[str, str]:
        r"""Return ``{"\Name": LaTeX}`` for every macro, as the book compiles it."""
        table = {"\\" + name: symbol.latex for name, symbol in self.symbols.items()}
        table |= {"\\" + old: "\\" + new for old, new in self.aliases.items()}
        return table | {"\\Glyph": "#1"}


@lru_cache(maxsize=None)
def registry() -> Registry:
    """Load the book's registry."""
    notation = notation_class()
    exempt = _data("exempt.yaml")
    roles = exempt.get("letters_by_role", {})
    builtins = Path(__file__).with_name("katex_builtins.json").read_text(encoding="utf-8")
    pairs = _data("vocabulary.yaml").get("same_glyph_ok") or []
    return Registry(
        symbols={
            s.macro[1:]: Symbol(s.macro[1:], s.latex, str(s.definition), s.kind, s.domain)
            for s in notation.list()
        },
        aliases={old[1:]: new[1:] for old, new in notation.aliases().items()},
        builtins=frozenset(json.loads(builtins)["commands"]),
        exempt=Exemptions(
            *(frozenset(roles.get(role, ())) for role in ("index", "differential", "euler")),
            frozenset(roles.get("transpose", ())),
            frozenset(exempt.get("commands", ())),
            frozenset(exempt.get("forms", ())),
        ),
        may_look_alike=frozenset(
            frozenset(macro.lstrip("\\") for macro in pair["macros"]) for pair in pairs
        ),
    )


def notation_class() -> Any:
    """Return ``mlsysim.notation.Notation``.

    Without it every result would be wrong, so a failed import stops the check.
    """
    folder = str(default_repo_root() / "mlsysim")
    if folder not in sys.path:
        sys.path.insert(0, folder)
    try:
        from mlsysim.notation import Notation
    except Exception as exc:
        raise RuntimeError(
            f"cannot import mlsysim ({type(exc).__name__}: {exc}). "
            "Run binder with the project virtual environment on PATH."
        ) from exc
    return Notation


def _data(filename: str) -> dict[str, Any]:
    """Read a YAML file that sits beside the registry's data."""
    text = (default_repo_root() / DATA / filename).read_text(encoding="utf-8")
    return yaml.safe_load(text) or {}
