r"""Words in TikZ diagrams are spelled correctly.

Bad: ``\node {Gatewey};``. Good: ``\node {Gateway};``.

Labels, legends, comments, and the names of macros and pictures are checked.
Terms that aspell does not know go in ``rules/spelling_allowlist.yaml`` (``tikz``).
"""

from __future__ import annotations

import re
from typing import Iterator

from binder.cli.core.rule_files import rule_terms
from binder.topics.check import Check, Finding, Page
from binder.topics.prose.aspell import misspelled

ALLOWLIST_FILE = "spelling_allowlist.yaml"

_DIAGRAM = re.compile(r"\\begin\{tikzpicture\}.*?\\end\{tikzpicture\}[^\n]*", re.DOTALL)

# Where visible text appears: (how the report names the place, pattern).
_LABELS = (
    ("\\node{...}", re.compile(
        r"\\node\s*(?:\[[^\]]*\])?\s*(?:\([^)]*\))?\s*(?:at\s*\([^)]*\))?\s*\{([^}]+)\}")),
    ("node{...} in draw/path/fill", re.compile(r"(?<!\\)node\s*(?:\[[^\]]*\])?\s*\{([^}]+)\}")),
    ("\\textbf{...}", re.compile(r"\\textbf\{([^}]+)\}")),
    ("\\textit{...}", re.compile(r"\\textit\{([^}]+)\}")),
    ("\\emph{...}", re.compile(r"\\emph\{([^}]+)\}")),
    ("\\text{...}", re.compile(r"\\text\{([^}]+)\}")),
    ("label={...}", re.compile(
        r"(?:label|pin|xlabel|ylabel)\s*=\s*(?:\[[^\]]*\])?\s*\{([^}]+)\}")),
    ("\\legend{...}", re.compile(r"\\legend\s*\{([^}]+)\}")),
)  # fmt: skip
_LOOP = re.compile(r"\\foreach[^{]+in\s*\{([^}]+)\}")
_LOOP_TEXT = re.compile(r"/\{([^}]+)\}/")
_PICTURE = re.compile(r"pics/([a-zA-Z_]+)/")
_PICTURE_USE = re.compile(r"\\pic\s*(?:\[[^\]]*\])?\s*(?:at\s*\([^)]*\))?\s*\{([^}]+)\}")
_COMMENT = re.compile(r"%\s*(.+?)(?:\n|$)")
_MACRO = re.compile(r"\\def\\([a-zA-Z]+)\{")

_NUMBERS = re.compile(r"[\d\s.,\-+*/()_^]+")
_COLOR = re.compile(r"[a-z]+!?\d*")  # blue!20, but also any single lowercase word
_FONT = re.compile(
    r"\\(?:tiny|scriptsize|footnotesize|small|normalsize|large|Large|LARGE|huge|Huge)\s+"
    r"|\\usefont(?:\{[^}]*\}){4}"
    r"|\\fontsize(?:\{[^}]*\}){2}\\selectfont"
    r"|\\bfseries\s*"
)
_STYLED = re.compile(
    r"\\(textbf|textit|emph|text|mathbf|mathrm|textsubscript|textsuperscript|textcolor\{[^}]*\})"
    r"\{([^}]+)\}"
)
_SCRIPTS = {"textsubscript": "_", "textsuperscript": "^"}


def find(page: Page) -> Iterator[Finding]:
    """Report each text with a misspelled word, at the line where its diagram starts."""
    texts = [
        (page.text.count("\n", 0, diagram.start()) + 1, text, place)
        for diagram in _DIAGRAM.finditer(page.text)
        for text, place in _texts(diagram[0])
    ]
    results = misspelled([text for _, text, _ in texts], rule_terms(ALLOWLIST_FILE, "tikz"))
    for (number, _, place), words in zip(texts, results):
        if words:
            yield Finding(
                number,
                "spelling-tikz",
                f"TikZ text typo: {', '.join(words)}",
                context=place[:120],
                suggestion="Correct the spelling, or add a legitimate TikZ term to "
                f"books/config/binder/rules/{ALLOWLIST_FILE}.",
                severity="warning",
            )


def _texts(tikz: str) -> Iterator[tuple[str, str]]:
    """Yield each text once per kind of place, with a description of where it is."""
    seen = set()
    for kind, text, place in _all_texts(tikz):
        if (kind, text.lower()) not in seen:
            seen.add((kind, text.lower()))
            yield text, place


def _all_texts(tikz: str) -> Iterator[tuple[str, str, str]]:
    """Yield ``(kind, text, place)`` for the labels, comments, and names in a diagram."""
    for kind, pattern in _LABELS:
        for label in pattern.findall(tikz):
            text = _plain(label)
            if len(text) > 1 and not _NUMBERS.fullmatch(text) and not _COLOR.fullmatch(text):
                yield kind, text, f'{kind}: "{label}"'
    for items in _LOOP.findall(tikz):
        for item in _LOOP_TEXT.findall(items):
            text = _plain(item)
            if len(text) > 2 and not _NUMBERS.fullmatch(text):
                yield "loop", text, f"\\foreach loop: /{{{item}}}/"
    for name in _PICTURE.findall(tikz):
        if len(name) > 2:
            yield "picture", name, f"pics/{name}/"
    for name in _PICTURE_USE.findall(tikz):
        if len(name) > 2 and not _NUMBERS.fullmatch(name):
            yield "picture use", name, f"\\pic{{...}}{{{name}}}"
    for comment in _COMMENT.findall(tikz):
        if comment.strip(" \t-=*"):
            yield "comment", comment.strip(), f"% {comment.strip()}"
    for name in _MACRO.findall(tikz):
        if len(name) > 3 and not name.isupper() and not name.startswith("r"):
            yield "macro", name, f"\\def\\{name}"


def _plain(label: str) -> str:
    """Remove the LaTeX commands from a label."""
    text = _FONT.sub(" ", label.replace("\\\\", " "))
    for _ in range(3):  # commands can be nested
        text = _STYLED.sub(lambda match: _SCRIPTS.get(match[1], "") + match[2], text)
    return " ".join(re.sub(r"\\[a-zA-Z]+\s*", " ", text.replace("$", "")).split())


CHECK = Check(
    group="spelling",
    name="tikz",
    report_name="spelling-tikz",
    description="Spell check TikZ diagram text (aspell)",
    find=find,
    needs="aspell",
    rule_file=ALLOWLIST_FILE,
    default=False,
)
