"""
``binder info`` — Book statistics and figure extraction.

Subcommands:
    stats    — Count figures, tables, equations, listings, text lines, words
    figures  — Extract figure list with labels, captions, and alt-text
               Use --with-pdf to merge LaTeX figure numbers and page numbers
               from a previous PDF build.
    contracts — Print each chapter's contract blocks as Markdown, or with --json
               as checked data for other tools
"""

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from binder.cli.commands._chapter_files import (
    chapter_name,
    collect_qmd_files,
    read_text,
)
from binder.cli.commands._figure_list import FigureList
from binder.cli.core.cli_args import (
    add_volume_flags,
    canonical_volumes,
    parse_exit_ok,
    selected_volumes,
)
from binder.cli.core.discovery import display_path

console = Console()


# ---------------------------------------------------------------------------
# Patterns
# ---------------------------------------------------------------------------

_FIGURE_DEF = [
    re.compile(r"\{#(fig-[\w-]+)"),
    re.compile(r"#\|\s*label:\s*(fig-[\w-]+)"),
]
_TABLE_DEF = [re.compile(r"\{#(tbl-[\w-]+)")]
_EQUATION_DEF = [re.compile(r"\{#(eq-[\w-]+)")]
_LISTING_DEF = [re.compile(r"\{#(lst-[\w-]+)")]
_SECTION_DEF = [re.compile(r"\{#(sec-[\w-]+)")]

_CODE_FENCE = re.compile(r"^```")
_YAML_FENCE = re.compile(r"^---\s*$")


class InfoCommand:
    """Native ``binder info`` command group."""

    def __init__(self, config_manager, chapter_discovery):
        """Store the shared config manager and chapter discovery helpers."""
        self.config_manager = config_manager
        self.chapter_discovery = chapter_discovery

    # ------------------------------------------------------------------
    # Entry point
    # ------------------------------------------------------------------

    def run(self, args: List[str]) -> bool:
        """Parse ``binder info`` arguments and dispatch to the chosen subcommand.

        With no subcommand (or ``help``) prints the help panel and returns True.
        Returns False on an argparse error (True for ``-h``/``--help``), when
        the resolved path does not exist, or when the subcommand reports failure.
        """
        if args == ["help"]:
            self._print_help()
            return True

        parser = argparse.ArgumentParser(
            prog="binder info",
            description="Book statistics and figure extraction",
        )
        parser.add_argument(
            "subcommand",
            nargs="?",
            choices=["stats", "figures", "concepts", "concept-map", "contracts", "outline", "headers", "acronyms"],
            help="Subcommand to run",
        )
        parser.add_argument("--path", default=None, help="File or directory")
        book_dir = getattr(self.config_manager, "book_dir", None)
        add_volume_flags(parser, book_dir=book_dir, include_all=True)
        parser.add_argument(
            "--format",
            choices=["text", "markdown", "csv"],
            default="text",
            help="Output format for figures (default: text)",
        )
        parser.add_argument("--output", default=None, help="Write to file")
        parser.add_argument("--json", action="store_true", help="JSON output (stats, contracts)")
        parser.add_argument(
            "--by-chapter",
            action="store_true",
            help="Break down stats per chapter",
        )
        parser.add_argument(
            "--with-pdf",
            action="store_true",
            help="Merge LaTeX figure numbers/pages from a previous PDF build",
        )
        parser.add_argument(
            "--manifest",
            default=None,
            help="Path to LaTeX figure manifest (*_figures.txt). Auto-detected if omitted.",
        )

        try:
            ns = parser.parse_args(args)
        except SystemExit as exc:
            return parse_exit_ok(exc)

        if not ns.subcommand:
            self._print_help()
            return True

        vols = selected_volumes(ns, book_dir=book_dir)
        roots = self._resolve_roots(ns.path, vols)
        missing = [r for r in roots if not r.exists()]
        if missing:
            console.print(f"[red]Path not found: {missing[0]}[/red]")
            return False

        root_arg: Path | List[Path] = roots[0] if len(roots) == 1 else roots

        if ns.subcommand == "stats":
            return self._run_stats(root_arg, ns)
        elif ns.subcommand == "figures":
            return FigureList(self.config_manager).run(root_arg, ns)
        elif ns.subcommand == "concepts":
            return self._run_concepts(root_arg, ns)
        elif ns.subcommand == "concept-map":
            return self._run_concept_map(root_arg, ns)
        elif ns.subcommand in ("contracts", "outline"):  # "outline" is the earlier name
            return self._run_contracts(root_arg, ns)
        elif ns.subcommand == "headers":
            return self._run_headers(root_arg, ns)
        elif ns.subcommand == "acronyms":
            return self._run_acronyms(root_arg, ns)
        return False

    # ------------------------------------------------------------------
    # Help
    # ------------------------------------------------------------------

    def _print_help(self) -> None:
        """Print the subcommand table and usage examples."""
        table = Table(show_header=True, header_style="bold cyan", box=None)
        table.add_column("Subcommand", style="cyan", width=14)
        table.add_column("Description", style="white", width=50)
        table.add_row("stats", "Count figures, tables, equations, listings, words, text lines")
        table.add_row("figures", "Extract figure list with labels, captions, and alt-text")
        table.add_row("concepts", "Extract key concepts (bold terms, definitions, headers)")
        table.add_row("concept-map", "Render a volume's ownership map from its *_concepts.yml contracts")
        table.add_row("contracts", "Print what each chapter and section commits to (Markdown or --json)")
        table.add_row("headers", "List all section headers with levels")
        table.add_row("acronyms", "Find acronyms in parentheses (e.g., (CNN))")
        console.print(Panel(table, title="binder info <subcommand>", border_style="cyan"))
        console.print("[dim]Examples:[/dim]")
        console.print("  [cyan]./binder/binder info stats --vol1[/cyan]")
        console.print("  [cyan]./binder/binder info stats --by-chapter[/cyan]")
        console.print("  [cyan]./binder/binder info figures --vol1[/cyan]")
        console.print("  [cyan]./binder/binder info figures --vol1 --with-pdf[/cyan]            [dim]# merge LaTeX fig numbers + pages[/dim]")
        console.print("  [cyan]./binder/binder info concepts --vol1[/cyan]")
        console.print("  [cyan]./binder/binder info concept-map --path books/vol3 --output vol3_map.md[/cyan]")
        console.print("  [cyan]./binder/binder info contracts --path books/vol1/08_training[/cyan]")
        console.print("  [cyan]./binder/binder info headers --vol1[/cyan]")
        console.print("  [cyan]./binder/binder info acronyms --vol1[/cyan]")
        console.print()

    # ------------------------------------------------------------------
    # Path resolution
    # ------------------------------------------------------------------

    def _resolve_path(
        self,
        path_arg: Optional[str],
        vol1: bool = False,
        vol2: bool = False,
        *,
        volumes: Optional[List[str]] = None,
    ) -> Path:
        """Resolve a single scan root (backward-compatible helper).

        ``--path`` wins (relative paths resolve against the current directory);
        otherwise a single selected volume selects ``book_dir/<vol>``, and the
        fallback is the whole book directory.
        """
        if path_arg:
            p = Path(path_arg)
            return p if p.is_absolute() else Path.cwd() / p
        base = self.config_manager.book_dir
        if volumes:
            if len(volumes) == 1:
                return base / volumes[0]
            return base
        if vol1:
            return base / "vol1"
        if vol2:
            return base / "vol2"
        return base

    def _resolve_roots(
        self,
        path_arg: Optional[str],
        volumes: List[str],
    ) -> List[Path]:
        """Resolve one or more scan roots from ``--path`` and selected volumes."""
        if path_arg:
            p = Path(path_arg)
            return [p if p.is_absolute() else Path.cwd() / p]
        base = self.config_manager.book_dir
        all_vols = canonical_volumes(base)
        if volumes and len(volumes) < len(all_vols):
            return [base / v for v in volumes]
        return [base]


    def _scope_label(self, root: Path | List[Path]) -> str:
        """Format one or more scan roots for summary headers / JSON payloads."""
        if isinstance(root, Path):
            return display_path(root, self.config_manager.book_dir)
        return ", ".join(display_path(r, self.config_manager.book_dir) for r in root)


    # ------------------------------------------------------------------
    # Stats
    # ------------------------------------------------------------------

    def _run_stats(self, root: Path | List[Path], ns: argparse.Namespace) -> bool:
        """Count book elements per chapter file and print totals.

        Files under ``parts/`` and ``frontmatter/`` are excluded. With ``--json``
        prints a JSON payload (per-chapter rows only with ``--by-chapter``);
        otherwise prints a summary or per-chapter Rich table. Returns False when
        no ``.qmd`` files are found under ``root``.
        """
        files = collect_qmd_files(root)
        if not files:
            console.print("[yellow]No QMD files found.[/yellow]")
            return False

        # Filter out parts/, frontmatter/ for cleaner stats
        chapter_files = [
            f for f in files
            if "/parts/" not in str(f) and "/frontmatter/" not in str(f)
        ]

        all_stats: List[Dict] = []
        for path in chapter_files:
            stats = self._count_file(path)
            stats["file"] = display_path(path, self.config_manager.book_dir)
            stats["chapter"] = chapter_name(path)
            all_stats.append(stats)

        if ns.json:
            import json
            totals = self._aggregate(all_stats)
            payload = {
                "path": str(root) if isinstance(root, Path) else [str(r) for r in root],
                "files": len(all_stats),
                "totals": totals,
            }
            if ns.by_chapter:
                payload["chapters"] = all_stats
            print(json.dumps(payload, indent=2))
            return True

        # Rich table output
        totals = self._aggregate(all_stats)

        if ns.by_chapter:
            self._print_chapter_stats(all_stats, totals)
        else:
            self._print_summary_stats(all_stats, totals, root)

        return True

    def _count_file(self, path: Path) -> Dict:
        """Count elements in a single QMD file."""
        content = read_text(path)
        if content is None:
            return self._empty_stats()

        lines = content.splitlines()
        in_code = False
        in_yaml = False
        text_lines = 0
        word_count = 0
        code_blocks = 0
        figures = 0
        tables = 0
        equations = 0
        listings = 0
        sections = 0
        footnotes = 0
        citations = 0

        citation_pat = re.compile(r"@[\w-]+")
        footnote_def_pat = re.compile(r"^\[\^[^\]]+\]:")

        for idx, line in enumerate(lines):
            stripped = line.strip()

            # YAML front matter
            if idx == 0 and _YAML_FENCE.match(stripped):
                in_yaml = True
                continue
            if in_yaml:
                if _YAML_FENCE.match(stripped):
                    in_yaml = False
                continue

            # Code blocks
            if _CODE_FENCE.match(stripped):
                if not in_code:
                    code_blocks += 1
                in_code = not in_code
                continue
            if in_code:
                # Count figure labels inside code blocks
                for pat in _FIGURE_DEF:
                    figures += len(pat.findall(line))
                continue

            # Blank lines don't count as text
            if not stripped:
                continue

            # Skip div fences, HTML comments, raw LaTeX for text counting
            if stripped.startswith(":::") or stripped.startswith("<!--"):
                # But still check for labels in div lines
                for pat in _FIGURE_DEF:
                    figures += len(pat.findall(line))
                for pat in _TABLE_DEF:
                    tables += len(pat.findall(line))
                for pat in _LISTING_DEF:
                    listings += len(pat.findall(line))
                continue

            # Count definitions
            for pat in _FIGURE_DEF:
                figures += len(pat.findall(line))
            for pat in _TABLE_DEF:
                tables += len(pat.findall(line))
            for pat in _EQUATION_DEF:
                equations += len(pat.findall(line))
            for pat in _LISTING_DEF:
                listings += len(pat.findall(line))
            for pat in _SECTION_DEF:
                sections += len(pat.findall(line))

            # Footnote definitions
            if footnote_def_pat.match(stripped):
                footnotes += 1

            # Citations (rough count of unique @cite patterns, excluding cross-refs)
            for cm in citation_pat.finditer(line):
                ref = cm.group(0)[1:]  # strip @
                if not any(ref.startswith(p) for p in ("fig-", "tbl-", "sec-", "eq-", "lst-", "alg-", "algo-", "Algo-")):
                    citations += 1

            # Text lines and words (prose lines only)
            # Skip heading attribute lines, pipe table separators, etc.
            if stripped.startswith("#|") or stripped.startswith("%%|"):
                continue
            if stripped.startswith("|") and set(stripped.replace("|", "").strip()) <= {"-", ":", " "}:
                continue  # table separator line

            text_lines += 1
            # Word count: strip markdown formatting, count words
            clean = re.sub(r"`\{python\}[^`]*`", "PYVAL", stripped)
            clean = re.sub(r"\{[^}]+\}", "", clean)  # strip attributes
            clean = re.sub(r"[#*_`~\[\](){}|>]", " ", clean)
            words = [w for w in clean.split() if len(w) > 0 and not w.startswith("\\")]
            word_count += len(words)

        return {
            "figures": figures,
            "tables": tables,
            "equations": equations,
            "listings": listings,
            "sections": sections,
            "footnotes": footnotes,
            "citations": citations,
            "code_blocks": code_blocks,
            "text_lines": text_lines,
            "words": word_count,
        }

    @staticmethod
    def _empty_stats() -> Dict:
        """Return a zeroed stats dict with the same keys as ``_count_file``."""
        return {
            "figures": 0, "tables": 0, "equations": 0, "listings": 0,
            "sections": 0, "footnotes": 0, "citations": 0,
            "code_blocks": 0, "text_lines": 0, "words": 0,
        }

    @staticmethod
    def _aggregate(stats_list: List[Dict]) -> Dict:
        """Sum every integer-valued field across per-file stats dicts."""
        totals: Dict = {}
        for s in stats_list:
            for k, v in s.items():
                if isinstance(v, int):
                    totals[k] = totals.get(k, 0) + v
        return totals

    def _print_summary_stats(self, all_stats, totals, root) -> None:
        """Print a book-wide totals table titled with ``root`` relative to the book dir."""
        table = Table(show_header=True, header_style="bold cyan", box=None)
        table.add_column("Metric", style="cyan", width=20)
        table.add_column("Count", style="white", justify="right", width=10)

        table.add_row("Chapters", str(len(all_stats)))
        table.add_row("Sections", f"{totals['sections']:,}")
        table.add_row("Figures", f"{totals['figures']:,}")
        table.add_row("Tables", f"{totals['tables']:,}")
        table.add_row("Equations", f"{totals['equations']:,}")
        table.add_row("Listings", f"{totals['listings']:,}")
        table.add_row("Footnotes", f"{totals['footnotes']:,}")
        table.add_row("Citations", f"{totals['citations']:,}")
        table.add_row("Code blocks", f"{totals['code_blocks']:,}")
        table.add_row("Text lines", f"{totals['text_lines']:,}")
        table.add_row("Words (approx)", f"{totals['words']:,}")

        scope = self._scope_label(root)
        console.print(Panel(table, title=f"Book Statistics — {scope}", border_style="cyan"))

    def _print_chapter_stats(self, all_stats, totals) -> None:
        """Print one row of element counts per chapter plus a bold totals row."""
        table = Table(show_header=True, header_style="bold cyan", box=None)
        table.add_column("Chapter", style="white", width=32, no_wrap=True)
        table.add_column("Fig", justify="right", width=5)
        table.add_column("Tbl", justify="right", width=5)
        table.add_column("Eq", justify="right", width=5)
        table.add_column("Lst", justify="right", width=5)
        table.add_column("Sec", justify="right", width=5)
        table.add_column("Fn", justify="right", width=5)
        table.add_column("Cite", justify="right", width=6)
        table.add_column("Words", justify="right", width=8)

        for s in all_stats:
            name = s["chapter"]
            if len(name) > 30:
                name = name[:28] + "…"
            table.add_row(
                name,
                str(s["figures"]),
                str(s["tables"]),
                str(s["equations"]),
                str(s["listings"]),
                str(s["sections"]),
                str(s["footnotes"]),
                str(s["citations"]),
                f"{s['words']:,}",
            )

        # Totals row
        table.add_row(
            "[bold]TOTAL[/bold]",
            f"[bold]{totals['figures']}[/bold]",
            f"[bold]{totals['tables']}[/bold]",
            f"[bold]{totals['equations']}[/bold]",
            f"[bold]{totals['listings']}[/bold]",
            f"[bold]{totals['sections']}[/bold]",
            f"[bold]{totals['footnotes']}[/bold]",
            f"[bold]{totals['citations']}[/bold]",
            f"[bold]{totals['words']:,}[/bold]",
        )

        console.print(Panel(table, title="Book Statistics — By Chapter", border_style="cyan"))

# ------------------------------------------------------------------
    # Concepts  (ported from extract_concepts.py)
    # ------------------------------------------------------------------

    def _run_concept_map(self, root: Path | List[Path], ns) -> bool:
        """Render the schema-v2 ownership map of one volume directory as Markdown."""
        from binder.cli.core.concept_maps import render_volume_map

        if isinstance(root, list) or not re.fullmatch(r"vol\d+", root.name):
            console.print(
                "[red]concept-map needs one volume: --vol1..--vol4, --volume volN, or --path books/volN[/red]"
            )
            return False
        config = self.config_manager.book_dir / "config" / f"_quarto-pdf-{root.name}.yml"
        text = render_volume_map(root, config)
        if ns.output:
            Path(ns.output).write_text(text, encoding="utf-8")
            console.print(f"[green]Wrote {ns.output}[/green]")
        else:
            print(text)
        return True

    def _run_contracts(self, root: Path | List[Path], ns) -> bool:
        """Print what the chapters commit to, as Markdown, or with ``--json`` as data."""
        from binder.topics.check import Page
        from binder.topics.contracts.blocks import read_contract
        from binder.topics.contracts.export import contract_markdown, volumes_data

        book = self.config_manager.book_dir
        pages = [
            Page(display_path(path, book), path.read_text(encoding="utf-8"), path)
            for path in collect_qmd_files(root)
            if re.fullmatch(r"\d\d_.+", path.parent.name) and path.stem == path.parent.name
        ]
        if ns.json:
            volumes, problems = volumes_data(pages)
            if problems:
                print("\n".join(problems), file=sys.stderr)
                return False
            text = json.dumps({"volumes": volumes}, indent=2, ensure_ascii=False)
        else:
            contracts = [(page.path, read_contract(page.text)) for page in pages]
            text = "\n".join(contract_markdown(path, found) for path, found in contracts if found.blocks)
            if not text:
                console.print("[yellow]No chapter with contract blocks found.[/yellow]")
                return False
        if ns.output:
            Path(ns.output).write_text(text, encoding="utf-8")
            console.print(f"[green]Wrote {ns.output}[/green]")
        else:
            print(text)
        return True

    def _run_concepts(self, root: Path | List[Path], ns) -> bool:
        """Extract key concepts from QMD files."""
        files = collect_qmd_files(root)
        chapter_files = [f for f in files if "/parts/" not in str(f) and "/frontmatter/" not in str(f)]

        if not chapter_files:
            console.print("[yellow]No QMD files found.[/yellow]")
            return False

        bold_pat = re.compile(r"\*\*([^*]+)\*\*")
        fn_def_pat = re.compile(r"\[\^fn-([^\]]+)\]:\s*(.+?)(?=\n\n|\[\^|\Z)", re.DOTALL)
        def_patterns = [
            re.compile(r"(\w[\w\s]+?)\s+is defined as", re.IGNORECASE),
            re.compile(r"(\w[\w\s]+?)\s+refers to", re.IGNORECASE),
            re.compile(r"We define\s+(\w[\w\s]+?)\s+as", re.IGNORECASE),
        ]
        heading_pat = re.compile(r"^(#{1,6})\s+(.*)")

        for path in chapter_files:
            content = read_text(path)
            if content is None:
                continue

            lines = content.splitlines()
            chapter = chapter_name(path)

            # Extract H2 topics
            h2_topics = []
            for line in lines:
                m = heading_pat.match(line)
                if m and len(m.group(1)) == 2:
                    text = re.sub(r"\{#[^}]+\}", "", m.group(2)).strip()
                    if not text.startswith("Purpose"):
                        h2_topics.append(text)

            # Bold terms
            bold_terms = set()
            for m in bold_pat.finditer(content):
                term = m.group(1).strip()
                if len(term) > 2 and not term.startswith("Note"):
                    bold_terms.add(term)

            # Definitions
            definitions = set()
            for pat in def_patterns:
                for m in pat.finditer(content):
                    term = m.group(1).strip()
                    if len(term) < 50:
                        definitions.add(term)

            # Footnotes
            footnotes = []
            for m in fn_def_pat.finditer(content):
                footnotes.append(m.group(1))

            # Print
            name = chapter[:40] if len(chapter) <= 40 else chapter[:38] + "…"
            console.print(f"\n[bold cyan]{name}[/bold cyan]  [dim]({display_path(path, self.config_manager.book_dir)})[/dim]")

            if h2_topics:
                console.print(f"  [yellow]Topics:[/yellow] {', '.join(h2_topics[:8])}")
            if bold_terms:
                terms = sorted(bold_terms)[:12]
                console.print(f"  [yellow]Key terms:[/yellow] {', '.join(terms)}")
            if definitions:
                defs = sorted(definitions)[:6]
                console.print(f"  [yellow]Defines:[/yellow] {', '.join(defs)}")
            if footnotes:
                console.print(f"  [yellow]Footnotes:[/yellow] {len(footnotes)}")

        console.print(f"\n[bold]Scanned {len(chapter_files)} files.[/bold]")
        return True

    # ------------------------------------------------------------------
    # Headers  (ported from extract_headers.py)
    # ------------------------------------------------------------------

    def _run_headers(self, root: Path | List[Path], ns) -> bool:
        """List all section headers with levels."""
        files = collect_qmd_files(root)
        chapter_files = [f for f in files if "/parts/" not in str(f)]

        if not chapter_files:
            console.print("[yellow]No QMD files found.[/yellow]")
            return False

        heading_pat = re.compile(r"^(#{1,6})\s+(.*)")

        table = Table(show_header=True, header_style="bold cyan", box=None)
        table.add_column("File", style="dim", width=30, no_wrap=True)
        table.add_column("Lvl", style="cyan", width=5, justify="center")
        table.add_column("Header", style="white", width=50)

        total = 0
        for path in chapter_files:
            content = read_text(path)
            if content is None:
                continue
            lines = content.splitlines()
            rel = display_path(path, self.config_manager.book_dir)
            if len(rel) > 28:
                rel = "…" + rel[-27:]
            for line in lines:
                m = heading_pat.match(line)
                if m:
                    level = m.group(1)
                    text = m.group(2).strip()
                    # Indent based on level for visual hierarchy
                    indent = "  " * (len(level) - 1)
                    table.add_row(rel, level, f"{indent}{text}")
                    total += 1
                    rel = ""  # Only show filename on first header

        console.print(Panel(table, title="Section Headers", border_style="cyan"))
        console.print(f"[bold]Total:[/bold] {total} headers across {len(chapter_files)} files")
        return True

    # ------------------------------------------------------------------
    # Acronyms  (ported from find_acronyms.py)
    # ------------------------------------------------------------------

    def _run_acronyms(self, root: Path | List[Path], ns) -> bool:
        """Find acronyms in parentheses (e.g., (CNN), (GPU))."""
        from collections import Counter

        files = collect_qmd_files(root)
        if not files:
            console.print("[yellow]No QMD files found.[/yellow]")
            return False

        acronym_pat = re.compile(r"\(([A-Z]{2,}s?)\)")
        acronym_counts: Dict[str, int] = Counter()
        acronym_files: Dict[str, List[str]] = defaultdict(list)

        for path in files:
            content = read_text(path)
            if content is None:
                continue
            found = set()
            for m in acronym_pat.finditer(content):
                acr = m.group(1)
                acronym_counts[acr] += 1
                found.add(acr)
            for acr in found:
                acronym_files[acr].append(display_path(path, self.config_manager.book_dir))

        if not acronym_counts:
            console.print("[yellow]No acronyms found.[/yellow]")
            return True

        table = Table(show_header=True, header_style="bold cyan", box=None)
        table.add_column("Acronym", style="cyan", width=12)
        table.add_column("Count", style="white", width=7, justify="right")
        table.add_column("Files", style="dim", width=50)

        for acr, count in sorted(acronym_counts.items(), key=lambda x: -x[1]):
            file_list = acronym_files[acr]
            files_str = ", ".join(f.split("/")[-1].replace(".qmd", "") for f in file_list[:5])
            if len(file_list) > 5:
                files_str += f" +{len(file_list) - 5} more"
            table.add_row(acr, str(count), files_str)

        console.print(Panel(table, title="Acronyms Found", border_style="cyan"))
        console.print(f"[bold]Total:[/bold] {len(acronym_counts)} unique acronyms, {sum(acronym_counts.values())} occurrences")
        return True
