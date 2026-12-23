"""The ``binder notation`` command: look up, replace, and verify the symbols in math."""

from __future__ import annotations

import argparse
import json
import re
import subprocess
from collections import Counter
from dataclasses import asdict, dataclass
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Callable, Sequence

import yaml

from binder.cli.core.project_config import default_repo_root
from binder.cli.core.qmd import iter_qmd_files
from binder.topics.check import Page
from binder.topics.notation.convert import choose_macros, replace_symbols
from binder.topics.notation.markdown import NOTATION_PAGE, chapter_math
from binder.topics.notation.raw_symbols import ADVICE, candidates
from binder.topics.notation.strict import declared_symbols, symbols_to_replace
from binder.topics.notation.symbols import DATA, GUIDE, Symbol, registry

USAGE = """\
./binder/binder notation report [--json] <files>       raw symbols by section, with candidates
./binder/binder notation find <words>                  search the registry by meaning
./binder/binder notation verify [--json] <ref> <files> compare rendered math with a git ref
./binder/binder notation concordance [--json] <macro>  every use of one macro, in context
./binder/binder notation assign <glossary> <file>      choose macros from a chapter glossary
./binder/binder notation apply <assignments> <file>    write the chosen macros into the file
"""
_CONTEXT = 220  # characters of a line to show around a use


@dataclass(frozen=True)
class Difference:
    """A piece of math that no longer renders as it did."""

    file: str
    line: int
    reason: str
    before: str
    after: str


def run(args: Sequence[str]) -> bool:
    """Run one subcommand. Return False if it found a problem or could not run."""
    if not args or args[0] in ("help", "-h", "--help"):
        print(USAGE)
        return True
    try:
        options = _parser().parse_args(args)
    except SystemExit as exit_:
        return exit_.code == 0
    return options.run(options)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="binder notation", usage=USAGE, add_help=False)
    commands = parser.add_subparsers(required=True, metavar="subcommand")

    def add(name: str, handler: Callable[[argparse.Namespace], bool], *arguments: str) -> None:
        command = commands.add_parser(name)
        command.set_defaults(run=handler)
        if name in ("report", "verify", "concordance"):
            command.add_argument("--json", action="store_true", help="print JSON")
        for argument in arguments:
            command.add_argument(argument.rstrip("+"), nargs="+" if argument[-1] == "+" else None)

    add("report", _report, "files+")
    add("find", _find, "words+")
    add("verify", _verify, "ref", "files+")
    add("concordance", _concordance, "macro")
    add("assign", _assign, "glossary", "file")
    add("apply", _apply, "assignments", "file")
    return parser


def _report(options: argparse.Namespace) -> bool:
    """List the raw symbols in each file."""
    reports = [report(Path(file)) for file in options.files]
    if options.json:
        print(json.dumps(reports, indent=1))
    else:
        print("\n\n".join(map(_as_text, reports)))
    return not any(found["raw_symbols"] for found in reports)


def _find(options: argparse.Namespace) -> bool:
    """Search macro names and meanings for words. Entries with every word come first."""
    words = re.findall(r"[a-z0-9]+", " ".join(options.words).lower())

    def score(symbol: Symbol) -> int:
        name = re.sub(r"(?<!^)(?=[A-Z])", " ", symbol.macro)
        text = f"{name} {symbol.meaning}".lower()
        return sum(bool(re.search(rf"\b{re.escape(word)}", text)) for word in words)

    found = [symbol for symbol in registry().symbols.values() if score(symbol)]
    found.sort(key=lambda symbol: (-score(symbol), symbol.macro))
    for symbol in found[:25]:
        print(
            f"\\{symbol.macro:<34} {symbol.latex:<26} {symbol.kind:<9} "
            f"{symbol.domain:<12} {symbol.meaning}"
        )
    more = " (first 25; matches on every word come first)" if len(found) > 25 else ""
    print(f"{len(found)} match(es){more}")
    return True


def _verify(options: argparse.Namespace) -> bool:
    """Compare how each file's math renders now and at a git ref."""
    before, after = _macros_at(options.ref), registry().macro_table()
    changed = []
    for file in options.files:
        path = _relative(Path(file))
        text = Path(file).read_text(encoding="utf-8")
        changed += differences(_git("show", f"{options.ref}:{path}"), text, path, before, after)
    if options.json:
        print(json.dumps([asdict(difference) for difference in changed], indent=1))
        return not changed
    for found in changed:
        print(f"{found.file}:{found.line}: {found.reason}")
        print(f"    before: {found.before}\n    after:  {found.after}")
    if changed:
        print(f"{len(changed)} math span(s) render differently")
    else:
        print("rendering check passed: every math span renders exactly as before")
    return not changed


def _concordance(options: argparse.Namespace) -> bool:
    """List every use of a macro, to check that all of them have the registered meaning."""
    known = registry()
    name = known.canonical(options.macro.lstrip("\\"))
    names = {name} | {old for old, new in known.aliases.items() if new == name}
    pattern = re.compile(rf"\\(?:{'|'.join(map(re.escape, sorted(names)))})(?![A-Za-z])")
    uses = []
    for file in iter_qmd_files(default_repo_root() / "books"):
        text = file.read_text(encoding="utf-8")
        if not re.search(r"/vol\d+/", file.as_posix()) or not pattern.search(text):
            continue
        for math in chapter_math(text):
            if pattern.search(math.text):
                start = max(0, math.column - 1 - _CONTEXT // 2)
                context = text.split("\n")[math.line - 1][start : start + _CONTEXT].strip()
                uses.append(
                    {
                        "file": _relative(file),
                        "line": math.line,
                        "context": context,
                        "math": math.text.strip()[:160],
                    }
                )
    symbol = known.get(name)
    meaning = symbol.meaning if symbol else ""
    if options.json:
        print(json.dumps({"macro": name, "meaning": meaning, "uses": uses}, indent=1))
        return True
    print(f"\\{name} = {meaning or '(not registered)'}  [{len(uses)} uses]")
    for use in uses:
        print(f"  {use['file']}:{use['line']}: {use['context']}")
    return True


def _assign(options: argparse.Namespace) -> bool:
    """Print the edits that a glossary decides."""
    glossary = json.loads(Path(options.glossary).read_text(encoding="utf-8"))
    chosen = choose_macros(report(Path(options.file), check_declared=False), glossary, registry())
    print(json.dumps(chosen, indent=1))
    return not (chosen["unresolved"] or chosen["ambiguous"])


def _apply(options: argparse.Namespace) -> bool:
    """Write edits into a file."""
    path = Path(options.file)
    edits = json.loads(Path(options.assignments).read_text(encoding="utf-8"))
    text, refused = replace_symbols(path.read_text(encoding="utf-8"), edits, registry())
    for reason in refused:
        print("refused:", reason)
    path.write_text(text, encoding="utf-8")
    return not refused


def report(path: Path, check_declared: bool = True) -> dict[str, Any]:
    """Return a file's raw symbols by section, and a summary of each symbol."""
    page = Page(_relative(path), path.read_text(encoding="utf-8"))
    volume = next((part for part in Path(page.path).parts if re.fullmatch(r"vol\d+", part)), "")
    notation = default_repo_root() / "books" / volume / NOTATION_PAGE
    declared = None
    if check_declared and volume and notation.is_file():
        other = Page(_relative(notation), notation.read_text(encoding="utf-8"))
        declared = declared_symbols(page, [other])

    sections: dict[str, dict[str, Any]] = {}
    symbols: dict[tuple[str, str], dict[str, Any]] = {}
    for math, raw in symbols_to_replace(page, declared):
        heading = math.section or "(before the first heading)"
        section = sections.setdefault(heading, {"heading": heading, "sites": []})
        section["sites"].append(
            {
                "line": math.line,
                "col": math.column,
                "source": math.source,
                "raw": raw.text,
                "kind": raw.kind,
                "token_start": raw.start,
                "token_end": raw.end,
                "math": math.text,
            }
        )
        options = [asdict(symbol) for symbol in candidates(math.text, raw, registry())]
        summary = symbols.setdefault(
            (raw.text, raw.kind),
            {"raw": raw.text, "kind": raw.kind, "count": 0, "lines": [], "candidates": options},
        )
        summary["count"] += 1
        if math.line not in summary["lines"]:
            summary["lines"].append(math.line)
    return {
        "file": page.path,
        "volume": volume,
        "raw_symbols": sum(len(section["sites"]) for section in sections.values()),
        "sections": list(sections.values()),
        "symbols": sorted(symbols.values(), key=lambda symbol: -symbol["count"]),
    }


def _as_text(found: dict[str, Any]) -> str:
    """Return a report for a person to read."""
    sections, symbols = found["sections"], found["symbols"]
    out = [f"{found['file']}: {found['raw_symbols']} raw symbol(s) in {len(sections)} section(s)"]
    for section in sections:
        counts = Counter(site["raw"] for site in section["sites"]).most_common()
        lines = sorted({site["line"] for site in section["sites"]})
        shown = ", ".join(map(str, lines[:10])) + (" ..." if len(lines) > 10 else "")
        listed = "  ".join(f"{raw} x{n}" if n > 1 else raw for raw, n in counts)
        out += [f"  {section['heading'][:72]}", f"      lines {shown}:  {listed}"]
    if symbols:
        out.append("  Symbols to resolve:")
    for symbol in symbols:
        options = [f"\\{s['macro']} ({s['meaning']})" for s in symbol["candidates"][:4]]
        hint = (
            "candidates: " + "; ".join(options) if options else "no registered symbol looks like it"
        )
        out.append(
            f"    {symbol['raw']:<20} x{symbol['count']:<4} [{symbol['kind']}] "
            f"{ADVICE[symbol['kind']]}; {hint}"
        )
    if symbols:
        out.append(
            "  Next: read each symbol's sentence and choose by meaning, or register a new "
            f"symbol ({GUIDE}). Full site list: --json."
        )
    return "\n".join(out)


def differences(
    before: str,
    after: str,
    path: str,
    macros_before: dict[str, str],
    macros_after: dict[str, str],
) -> list[Difference]:
    """Return the math that renders differently in two versions of a page.

    Each version uses the macros of its time, so a changed registry entry shows up too.
    """
    old, new = chapter_math(before), chapter_math(after)
    old_html = render([(math.text, math.display) for math in old], macros_before)
    new_html = render([(math.text, math.display) for math in new], macros_after)
    found = []
    matcher = SequenceMatcher(a=old_html, b=new_html, autojunk=False)
    for tag, old_start, old_end, new_start, new_end in matcher.get_opcodes():
        if tag == "equal":
            continue
        for i in range(max(old_end - old_start, new_end - new_start)):
            was = old[old_start + i] if old_start + i < old_end else None
            now = new[new_start + i] if new_start + i < new_end else None
            reason = (
                "renders differently" if was and now else "math removed" if was else "math added"
            )
            found.append(
                Difference(
                    path,
                    (now or was).line,
                    reason,
                    was.text if was else "",
                    now.text if now else "",
                )
            )
    return found


def render(math: list[tuple[str, bool]], macros: dict[str, str]) -> list[str]:
    """Return the MathML that KaTeX makes of each ``(LaTeX, is display)`` pair."""
    items = [{"id": str(i), "math": m, "display": display} for i, (m, display) in enumerate(math)]
    folder = default_repo_root() / "binder" / "tools" / "notation"
    done = subprocess.run(
        ["node", "render_math.js"],
        input=json.dumps({"macros": macros, "items": items}),
        capture_output=True,
        text=True,
        check=True,
        cwd=folder,
    )
    rendered = json.loads(done.stdout)
    return [rendered[item["id"]] for item in items]


def _macros_at(ref: str) -> dict[str, str]:
    """Return the registry's macro table as it was at a git ref."""
    table = {"\\Glyph": "#1"}  # the build defines this one
    for name in _git("ls-tree", "--name-only", f"{ref}:{DATA}").split():
        if name.endswith(".yaml"):
            data = yaml.safe_load(_git("show", f"{ref}:{DATA}/{name}")) or {}
            for entry in data.get("symbols") or []:
                table[entry["macro"]] = entry["latex"]
                table |= dict.fromkeys(entry.get("aliases") or [], entry["macro"])
    return table


def _git(*args: str) -> str:
    """Run git in the repository and return its output."""
    command = ["git", "-C", str(default_repo_root()), *args]
    return subprocess.run(command, capture_output=True, text=True, check=True).stdout


def _relative(path: Path) -> str:
    """Return a path from the root of the repository."""
    return path.resolve().relative_to(default_repo_root()).as_posix()
