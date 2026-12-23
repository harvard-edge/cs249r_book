"""What ``chapter_html_verify.py`` and ``chapter_pdf_verify.py`` have in common.

Both build one chapter at a time, check its source and the page or PDF that comes out, and
keep the results in a ledger: ``books/_build/audit/chapter_<kind>_audit.json``, and the same
name with ``.md`` for a table. Each script adds its own build output, scans, and columns.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Mapping, Optional, Sequence

import yaml

from binder.cli.core.cli_args import canonical_volumes
from binder.cli.core.process import BuildInProgress, build_lock

REPO_ROOT = Path(__file__).resolve().parents[3]
BOOK_DIR = REPO_ROOT / "books"
BUILD_DIR = BOOK_DIR / "_build"
VOLUMES: tuple[str, ...] = canonical_volumes(BOOK_DIR)

_NOT_A_CHAPTER = ("frontmatter/", "parts/")
_NOT_A_CHAPTER_NAME = {"index", "references", "glossary"}


@dataclass
class ChapterResult:
    """The ledger's record of one chapter.

    ``prose_ok`` and ``registry_ok`` are None when that check did not run. ``qmd`` and the
    paths that a subclass adds are relative to the repository.
    """

    vol: str
    chapter: str
    qmd: str
    status: str = "pending"  # pass | fail | pending | skip
    build_ok: bool = False
    build_seconds: float = 0.0
    prose_ok: Optional[bool] = None
    registry_ok: Optional[bool] = None
    notes: str = ""
    updated_at: str = ""

    def note(self, label: str, problem: object) -> None:
        """Add a problem to the notes."""
        self.notes += f"{label}: {problem}; "


def chapters(volume: str, book_dir: Path = BOOK_DIR) -> list[str]:
    """Return a volume's chapters and appendices, such as ``08_training/08_training``.

    They come from the volume's PDF configuration, in the order of the book.
    """
    config = book_dir / "config" / f"_quarto-pdf-{volume}.yml"
    if not config.is_file():
        return []
    book = (yaml.safe_load(config.read_text(encoding="utf-8")) or {}).get("book") or {}
    files = [*_files(book.get("chapters")), *_files(book.get("appendices"))]
    prefix = f"{volume}/"
    names = [
        file[len(prefix) : -len(".qmd")]
        for file in files
        if file.startswith(prefix) and file.endswith(".qmd")
    ]
    return [
        name
        for name in dict.fromkeys(names)
        if not name.startswith(_NOT_A_CHAPTER) and short_name(name) not in _NOT_A_CHAPTER_NAME
    ]


def _files(entries: object) -> list[str]:
    """Return the files in Quarto's nested list of parts and chapters."""
    files: list[str] = []
    for entry in entries if isinstance(entries, list) else []:
        if isinstance(entry, str):
            files.append(entry)
        elif isinstance(entry, dict):
            files += [entry["file"]] if entry.get("file") else []
            files += _files(entry.get("chapters"))
    return files


def short_name(chapter: str) -> str:
    """Return the last part of a chapter's path, such as ``08_training``."""
    return chapter.rsplit("/", 1)[-1]


def find_chapter(name: str, among: Sequence[str]) -> Optional[str]:
    """Return the chapter with this path, this file name, or this name without its number."""
    for chapter in among:
        if name in (chapter, short_name(chapter)):
            return chapter
    matches = [c for c in among if re.sub(r"^\d+_", "", short_name(c)) == name]
    return matches[0] if len(matches) == 1 else None


def start(record: type[ChapterResult], volume: str, chapter: str) -> tuple[ChapterResult, Path]:
    """Check a chapter's source, and return the new record and the source file.

    The status is ``skip`` if the file does not exist, ``fail`` if a check of the source fails,
    and ``pending`` otherwise.
    """
    qmd = BOOK_DIR / volume / f"{chapter}.qmd"
    result = record(
        vol=volume,
        chapter=short_name(chapter),
        qmd=str(qmd.relative_to(REPO_ROOT)),
        updated_at=datetime.now(timezone.utc).isoformat(),
    )
    if not qmd.is_file():
        result.status, result.notes = "skip", "QMD missing"
        return result, qmd
    result.registry_ok, message = check_registry(qmd)
    if not result.registry_ok:
        result.note("registry", message)
    result.prose_ok, message = run_cells(qmd)
    if not result.prose_ok:
        result.note("prose", message)
    if not (result.registry_ok and result.prose_ok):
        result.status = "fail"
    return result, qmd


def check_registry(qmd: Path) -> tuple[bool, str]:
    """Run ``check registry --scope sources`` on a chapter; return the end of its output."""
    command = ["check", "registry", "--scope", "sources", "--path", str(qmd)]
    done = _run([str(REPO_ROOT / "binder" / "binder"), *command])
    return done.returncode == 0, (done.stdout or done.stderr).strip()[-200:]


def run_cells(qmd: Path, timeout: int = 120) -> tuple[bool, str]:
    """Run a chapter's Python cells and the numbers in its prose with ``fmt/audit_prose.py``."""
    script = REPO_ROOT / "binder" / "tools" / "audit" / "fmt" / "audit_prose.py"
    env = {**os.environ, "PYTHONPATH": str(REPO_ROOT / "mlsysim"), "MPLBACKEND": "Agg"}
    command = [sys.executable, "-W", "ignore::UserWarning", str(script), str(qmd)]
    try:
        done = _run(command, env=env, timeout=timeout)
    except subprocess.TimeoutExpired:
        return False, f"prose exec timed out after {timeout}s"
    if done.returncode:
        return False, (done.stderr or done.stdout or "prose exec failed").strip()[:300]
    return True, "ok"


def build(
    result: ChapterResult, kind: str, arguments: Sequence[str], outputs: Sequence[Path]
) -> bool:
    """Run ``binder build <kind>``, record how it went, and keep its output in a log.

    The build must write every file in ``outputs``, so an old page can never be checked in place
    of a new one.
    """
    before = [_version(path) for path in outputs]
    log = BUILD_DIR / "audit" / f"{kind}-{result.vol}-{result.chapter}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    done = _run([str(REPO_ROOT / "binder" / "binder"), "build", kind, *arguments])
    result.build_seconds = round(time.monotonic() - started, 1)
    log.write_text(done.stdout + done.stderr, encoding="utf-8")
    result.build_ok = done.returncode == 0
    if not result.build_ok:
        result.status = "fail"
        result.notes += f"build failed ({log}); "
        return False
    missing = [
        str(path) for path, old in zip(outputs, before) if _version(path) in (None, old)
    ]
    if missing:
        result.status = "fail"
        result.note("not written by the build", missing)
    return not missing


def _version(path: Path) -> Optional[tuple[int, int]]:
    """Identify one writing of a file; return None if there is no file."""
    if not path.is_file():
        return None
    status = path.stat()
    return status.st_ino, status.st_mtime_ns


def _run(command: Sequence[str], **options) -> subprocess.CompletedProcess:
    return subprocess.run(command, cwd=REPO_ROOT, capture_output=True, text=True, **options)


def mark(ok: Optional[bool]) -> str:
    """Return a table cell: a check, a cross, or a dash for a check that did not run."""
    return {True: "✅", False: "❌"}.get(ok, "—")


@dataclass(frozen=True)
class Audit:
    """One of the two audits.

    ``verify`` checks one chapter; its third argument is True to reuse the last build.
    ``columns`` are the table's own columns, each with a function from a ledger entry to a cell.
    """

    kind: str  # "html" or "pdf"
    steps: str
    verify: Callable[[str, str, bool], ChapterResult]
    columns: Mapping[str, Callable[[dict], str]]
    folder: Path = BUILD_DIR / "audit"
    book_dir: Path = BOOK_DIR

    @property
    def ledger_file(self) -> Path:
        """Return the JSON ledger; the table is beside it."""
        return self.folder / f"chapter_{self.kind}_audit.json"

    @property
    def table_file(self) -> Path:
        """Return the Markdown table."""
        return self.ledger_file.with_suffix(".md")

    def load(self) -> dict:
        """Return the ledger, or an empty one."""
        if self.ledger_file.is_file():
            return json.loads(self.ledger_file.read_text(encoding="utf-8"))
        return {"updated_at": "", "chapters": {}}

    def save(self, ledger: dict) -> None:
        """Write the ledger and its table."""
        self.folder.mkdir(parents=True, exist_ok=True)
        ledger["updated_at"] = datetime.now(timezone.utc).isoformat()
        self.ledger_file.write_text(json.dumps(ledger, indent=2), encoding="utf-8")
        self.table_file.write_text(self.table(ledger), encoding="utf-8")

    def table(self, ledger: dict) -> str:
        """Return the ledger as a Markdown table with totals."""
        columns: dict[str, Callable[[dict], object]] = {
            "Vol": lambda c: c["vol"],
            "Chapter": lambda c: c["chapter"],
            "Status": lambda c: f"**{c['status']}**",
            "Build": lambda c: mark(c["build_ok"]),
            **self.columns,
            "Prose": lambda c: mark(c["prose_ok"]),
            "Registry": lambda c: mark(c["registry_ok"]),
            "s": lambda c: c["build_seconds"],
            "Notes": lambda c: c["notes"].replace("\n", " ").replace("|", "\\|")[:80],
        }
        entries = [entry for _, entry in sorted(ledger["chapters"].items())]
        counts = Counter(entry["status"] for entry in entries)
        waiting = len(entries) - counts["pass"] - counts["fail"]
        rows = [list(columns), ["---"] * len(columns)]
        rows += [[str(cell(entry)) for cell in columns.values()] for entry in entries]
        return "\n".join(
            [
                f"# Chapter {self.kind.upper()} audit ledger",
                "",
                f"Updated: {ledger['updated_at']}",
                "",
                self.steps,
                "",
                *(f"| {' | '.join(row)} |" for row in rows),
                "",
                f"**Summary:** {counts['pass']} pass / {counts['fail']} fail / "
                f"{waiting} pending / {len(entries)} total",
                "",
                f"Run one chapter again: `./binder/binder audit chapter-{self.kind} "
                "--vol1 training`",
                "",
            ]
        )

    def main(self, description: Optional[str], arguments: Optional[Sequence[str]] = None) -> int:
        """Check the chapters that the command line names, saving the ledger after each one.

        Returns 0 only if every chapter passes, and 2 if none was named.
        """
        parser = self._parser(description)
        args = parser.parse_args(arguments)
        if args.list:
            for volume in VOLUMES:
                names = [short_name(chapter) for chapter in chapters(volume, self.book_dir)]
                print("\n  ".join([f"\n{volume}:", *names]))
            return 0
        if args.report:
            self.save(self.load())
            print(f"Wrote {self.table_file}")
            return 0
        targets = self._targets(parser, args)
        if not targets:
            parser.print_help()
            return 2

        self.folder.mkdir(parents=True, exist_ok=True)
        # Chapters of two volumes can share a file name, and all audits share the ledger.
        try:
            with build_lock(self.folder):
                return self._check(targets, args.skip_build)
        except BuildInProgress as busy:
            print(f"Another audit is running. {busy}", file=sys.stderr)
            return 1

    def _check(self, targets: list[tuple[str, str]], skip_build: bool) -> int:
        """Check the chapters one by one, saving the ledger after each."""
        ledger, failed = self.load(), False
        for volume, chapter in targets:
            key = f"{volume}/{short_name(chapter)}"
            print(f"\n=== {key} ===")
            result = self.verify(volume, chapter, skip_build)
            ledger["chapters"][key] = asdict(result)
            self.save(ledger)
            print(f"  {result.status.upper()} ({result.build_seconds}s) — {result.notes[:120]}")
            failed |= result.status != "pass"
        print(f"\nLedger: {self.ledger_file}\nTable:  {self.table_file}")
        return int(failed)

    def _parser(self, description: Optional[str]) -> argparse.ArgumentParser:
        parser = argparse.ArgumentParser(
            description=description, formatter_class=argparse.RawDescriptionHelpFormatter
        )
        for volume in VOLUMES:
            parser.add_argument(
                f"--{volume}",
                nargs="*",
                metavar="CHAPTER",
                help=f"{volume} chapter(s), with or without the number",
            )
        parser.add_argument(
            "--volume",
            choices=VOLUMES,
            metavar="VOL",
            help=f"Another way to choose a volume ({', '.join(VOLUMES)})",
        )
        parser.add_argument(
            "chapters", nargs="*", metavar="CHAPTER", help="Chapter(s) when using --volume"
        )
        parser.add_argument("--all", action="store_true", help="All chapters in the volume(s)")
        parser.add_argument("--list", action="store_true", help="List chapters")
        parser.add_argument("--report", action="store_true", help="Only write the table again")
        parser.add_argument(
            "--skip-build", action="store_true", help="Check the copy that the last run kept"
        )
        return parser

    def _targets(
        self, parser: argparse.ArgumentParser, args: argparse.Namespace
    ) -> list[tuple[str, str]]:
        """Return the volume and path of each chapter to check."""
        wanted = {v: getattr(args, v) for v in VOLUMES if getattr(args, v) is not None}
        if args.volume:
            wanted[args.volume] = [*wanted.get(args.volume, []), *args.chapters]
        elif args.chapters:
            parser.error("Chapters need a volume: --volume VOL, or put them after --volN")
        if args.all:
            volumes = [v for v in VOLUMES if v in wanted] or VOLUMES
            listed = {volume: chapters(volume, self.book_dir) for volume in volumes}
            empty = [volume for volume, names in listed.items() if not names]
            if empty:
                parser.error(f"No chapters are configured for {', '.join(empty)}")
            return [(volume, name) for volume, names in listed.items() for name in names]
        targets = []
        for volume in (v for v in VOLUMES if v in wanted):
            if not wanted[volume]:
                parser.error(f"Provide chapter names or --all for {volume}")
            known = chapters(volume, self.book_dir)
            for name in wanted[volume]:
                chapter = find_chapter(name, known)
                if chapter is None:
                    parser.error(f"Unknown {volume} chapter: {name}")
                targets.append((volume, chapter))
        return targets
