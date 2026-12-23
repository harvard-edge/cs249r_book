"""The ``binder layout`` command: find page-layout problems in a built PDF.

With only a volume it builds the PDF and prints one ordered list of repairs. The subcommands run
a single scan, or render one chapter or one volume's tables. Nothing here changes the source: an
author or agent makes the repairs, rebuilds and scans again.

The scans are in ``binder/cli/layout``; ``_layout_args.py`` defines the arguments.
"""

import json
import subprocess
from collections import Counter
from pathlib import Path
from typing import List, Optional

from rich.console import Console

from binder.cli.commands._layout_args import layout_parser
from binder.cli.core.cli_args import canonical_volumes, parse_exit_ok, selected_volume
from binder.cli.core.discovery import format_volume_display_name
from binder.cli.core.pdf import default_pdf_path
from binder.cli.layout import (
    margin_boxes,
    margin_geometry_report,
    margin_overflow,
    plan,
    table_audit,
    whitespace,
    whitespace_report,
)
from binder.cli.layout.collisions import report_collisions
from binder.cli.layout.source_map import parse_chapter_filter

console = Console()


class LayoutCommand:
    """Run the layout scans on a PDF and print what they find."""

    def __init__(self, config_manager, chapter_discovery):
        """Store the config manager and chapter discovery helper used by the subcommands."""
        self.config_manager = config_manager
        self.chapter_discovery = chapter_discovery

    def run(self, args: List[str]) -> bool:
        """Parse ``binder layout`` arguments and dispatch to the planner or a subcommand.

        With no subcommand, ``--vol1..--vol4`` runs the high-level auto-layout planner; otherwise
        the named diagnostic (chapter, collisions, check, margins, overlaps, release, tables, or
        purpose) runs. Prints help and returns True when called with no arguments, or False when
        called with neither a subcommand nor a volume. Invalid arguments exit through argparse.
        Returns the selected command's pass/fail result.
        """
        book_dir = getattr(self.config_manager, "book_dir", None)
        parser = layout_parser(book_dir)
        if not args:
            parser.print_help()
            return True

        try:
            opts = parser.parse_args(args)
        except SystemExit as exc:
            return parse_exit_ok(exc)

        try:
            volume = selected_volume(opts, book_dir=book_dir)
        except ValueError as exc:
            console.print(f"[red]{exc}[/red]")
            return False

        if opts.subcommand is None:
            if not volume:
                parser.print_help()
                return False
            return self._auto_layout(
                volume,
                build_first=not opts.no_build,
                threshold=opts.threshold,
                limit=opts.limit,
                skip_frontmatter=not opts.include_frontmatter,
                json_out=opts.plan_json,
            )
        if opts.subcommand == "chapter":
            from binder.cli.commands.layout_chapter import render_mapped_chapter

            try:
                result = render_mapped_chapter(
                    self.config_manager,
                    volume=volume,
                    chapter=opts.chapter,
                    aux_path=opts.aux,
                )
            except (
                FileNotFoundError,
                FileExistsError,
                RuntimeError,
                ValueError,
                subprocess.CalledProcessError,
            ) as exc:
                console.print(f"[red]Mapped chapter build failed:[/red] {exc}")
                return False
            console.print(json.dumps(result, indent=2))
            return True
        if opts.subcommand == "collisions":
            return report_collisions(
                Path(opts.pdf),
                chapter_filter=parse_chapter_filter(opts.chapter),
                as_csv=opts.csv,
            )
        if opts.subcommand == "margins":
            return self._margins(
                Path(opts.pdf),
                tol=opts.tol,
                limit=opts.limit,
                csv=opts.csv,
                chapter_filter=parse_chapter_filter(opts.chapter),
                include_overlaps=opts.include_overlaps,
                legacy=opts.legacy,
            )
        if opts.subcommand == "overlaps":
            return self._overlaps(
                Path(opts.pdf),
                limit=opts.limit,
                json_out=opts.json_out,
                strict=opts.strict,
                chapter_filter=parse_chapter_filter(opts.chapter),
                csv=opts.csv,
            )
        if opts.subcommand == "release":
            return self._release_layout(
                Path(opts.pdf),
                limit=opts.limit,
                chapter_filter=parse_chapter_filter(opts.chapter),
                csv=opts.csv,
            )
        if opts.subcommand == "check":
            only = set(s.strip() for s in opts.only.split(",") if s.strip()) if opts.only else set()
            return self._check(
                Path(opts.pdf),
                opts.threshold,
                opts.limit,
                only=only,
                skip_frontmatter=opts.skip_frontmatter,
                csv=opts.csv,
                chapter_filter=parse_chapter_filter(opts.chapter),
            )
        if opts.subcommand == "tables":
            return self._tables(
                volume,
                chapter_filter=parse_chapter_filter(opts.chapter),
                limit=opts.limit,
                min_width=opts.min_width,
                fail_under=opts.fail_under,
                render=not opts.no_render,
                contact_sheets=not opts.no_contact_sheets,
                contact_cols=max(1, opts.contact_cols),
                contact_rows=max(1, opts.contact_rows),
                dpi=max(36, opts.dpi),
            )
        if opts.subcommand == "purpose":
            return self._purpose(Path(opts.pdf), volume, chapter=opts.chapter)

        parser.print_help()
        return False

    def _purpose(self, pdf_path: Path, volume: str, *, chapter: Optional[str] = None) -> bool:
        """Gate: no chapter's Purpose section may overflow past its opener page."""
        from binder.topics.pdf import purpose_overflow

        issues = list(
            purpose_overflow.faults(
                pdf_path, volume, chapter=chapter, books=self._repo_root() / "books"
            )
        )
        if issues:
            for issue in issues:
                console.print(f"[red]{issue.code}:[/red] {issue.message}")
            return False
        console.print(
            f"[green]✓ Opener text fits its chapter title page ({chapter or volume}).[/green]"
        )
        return True

    def _tables(
        self,
        volume: str,
        chapter_filter: Optional[List[str]] = None,
        limit: int = 0,
        min_width: float = 0.68,
        fail_under: float = 0.0,
        render: bool = True,
        contact_sheets: bool = True,
        contact_cols: int = 3,
        contact_rows: int = 4,
        dpi: int = 110,
    ) -> bool:
        """Build a table-only PDF audit using the production PDF geometry."""
        return table_audit.run_table_audit(
            self.config_manager,
            self.chapter_discovery,
            self._repo_root(),
            volume,
            chapter_filter=chapter_filter,
            limit=limit,
            min_width=min_width,
            fail_under=fail_under,
            render=render,
            contact_sheets=contact_sheets,
            contact_cols=contact_cols,
            contact_rows=contact_rows,
            dpi=dpi,
            console=console,
        )

    def _repo_root(self) -> Path:
        """Return the resolved repository root containing ``books/``."""
        root = Path(self.config_manager.root_dir).resolve()
        if (root / "books").is_dir():
            return root
        if (root.parent / "books").is_dir():
            return root.parent
        return root

    def _auto_layout(
        self,
        volume: str,
        build_first: bool = True,
        threshold: float = 0.25,
        limit: int = 0,
        skip_frontmatter: bool = True,
        json_out: str = "",
    ) -> bool:
        """High-level volume layout planner.

        This is the command-level contract for future automatic layout:
        render or reuse a volume PDF, collect both main-flow whitespace and
        margin-geometry findings, then emit one strategy-routed plan. Source
        edits stay out of the default path so an apply loop can rebuild and
        re-measure after each batch.
        """
        valid_vols = set(canonical_volumes(getattr(self.config_manager, "book_dir", None)))
        if volume not in valid_vols:
            choices = ", ".join(f"--{v}" for v in sorted(valid_vols))
            console.print(f"[red]Unknown volume {volume!r}. Use {choices} or --volume VOL.[/red]")
            return False

        volume_label = format_volume_display_name(volume)
        if build_first:
            console.print(f"[bold blue]Auto layout[/bold blue] building {volume_label} PDF first")
            if not self._build_volume_pdf(volume):
                return False

        pdf_path = self._default_volume_pdf(volume)
        if not pdf_path.exists():
            console.print(
                f"[red]PDF not found:[/red] {pdf_path}\n"
                f"[yellow]Run `./binder/binder build pdf --{volume}` or omit "
                "`--no-build`.[/yellow]"
            )
            return False

        whitespace_result = whitespace.collect_reports(
            self._repo_root(),
            pdf_path,
            threshold=threshold,
            limit=limit,
        )
        margin_result = margin_geometry_report.collect_rows(
            pdf_path,
            limit=limit,
        )
        if whitespace_result is None or margin_result is None:
            return False

        whitespace_rows, scanned = whitespace_result
        if skip_frontmatter:
            whitespace_rows = [r for r in whitespace_rows if not r.is_frontmatter]
        margin_rows, margin_scanned, page_count = margin_result

        repairs = plan.build_plan(
            self._repo_root(),
            volume=volume,
            pdf_path=pdf_path,
            whitespace_rows=whitespace_rows,
            margin_rows=margin_rows,
            pages_scanned=max(scanned, margin_scanned),
            page_count=page_count,
        )
        plan.print_plan(repairs)

        if json_out:
            if json_out == "-":
                print(json.dumps(repairs, indent=2))
            else:
                out = Path(json_out)
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_text(json.dumps(repairs, indent=2), encoding="utf-8")
                console.print(f"[dim]wrote {out}[/dim]")

        # Purpose-overflow gate: every chapter Purpose must fit its opener page.
        console.print("\n[bold]Purpose-overflow check[/bold]")
        purpose_ok = self._purpose(pdf_path, volume)

        return (not repairs["items"]) and purpose_ok

    def _build_volume_pdf(self, volume: str) -> bool:
        """Run ``binder build pdf --<volume>`` in a subprocess and return True on exit code 0.

        The command is printed first; False is returned when it cannot be launched.
        """
        binder = self._repo_root() / "binder" / "binder"
        cmd = [str(binder), "build", "pdf", f"--{volume}"]
        console.print(f"[blue]💻 Command: {' '.join(cmd)}[/blue]")
        try:
            proc = subprocess.run(cmd, cwd=self._repo_root())
        except OSError as exc:
            console.print(f"[red]Failed to run build:[/red] {exc}")
            return False
        return proc.returncode == 0

    def _default_volume_pdf(self, volume: str) -> Path:
        """Return the expected built PDF path for a volume under the book ``_build`` directory."""
        return default_pdf_path(self.config_manager.book_dir, volume)

    def _check(
        self,
        pdf_path: Path,
        threshold: float,
        limit: int,
        only: Optional[set] = None,
        skip_frontmatter: bool = False,
        csv: bool = False,
        chapter_filter: Optional[List[str]] = None,
    ) -> bool:
        """Run the ``layout check`` whitespace scan and print a rich report or CSV.

        Frontmatter and culprit filters are applied after collection so the report can show the
        unfiltered count. Returns False only when the scan cannot run; flagged pages do not fail the
        command.
        """
        if not csv:
            console.print(
                f"[bold blue]Scanning[/bold blue] {pdf_path.name} "
                f"[dim](threshold={int(threshold * 100)}%, "
                f"main col <{int(whitespace.MAIN_COL_RIGHT_FRAC * 100)}% page width)[/dim]"
            )

        collected = whitespace.collect_reports(
            self._repo_root(),
            pdf_path,
            threshold=threshold,
            limit=limit,
            chapter_filter=chapter_filter,
        )
        if collected is None:
            return False
        flagged, scanned = collected

        # Apply filters AFTER collection so the unfiltered counts are
        # available for the summary line.
        total_flagged = len(flagged)
        if skip_frontmatter:
            flagged = [r for r in flagged if not r.is_frontmatter]
        if only:
            flagged = [r for r in flagged if r.cause in only]

        if csv:
            whitespace_report.write_csv(self._repo_root(), flagged)
        else:
            whitespace_report.print_report(
                self._repo_root(),
                flagged,
                scanned,
                threshold,
                pdf_path,
                total_flagged=total_flagged,
            )
        return True

    def _margins(
        self,
        pdf_path: Path,
        tol: float = 2.0,
        limit: int = 0,
        csv: bool = False,
        chapter_filter: Optional[List[str]] = None,
        include_overlaps: bool = False,
        legacy: bool = False,
    ) -> bool:
        """Strict margin layout gate.

        By default this uses the Binder-native PyMuPDF geometry scanner, which
        gates both element-on-element margin overlap and footer/header overflow.
        ``--legacy`` keeps the older pdfplumber footer-band heuristic available
        for source nudge recipes.
        """
        if not legacy:
            return self._overlaps(
                pdf_path,
                limit=limit,
                strict=True,
                chapter_filter=chapter_filter,
                csv=csv,
            )

        if not pdf_path.exists():
            console.print(f"[red]PDF not found:[/red] {pdf_path}")
            return False
        try:
            import pdfplumber  # type: ignore  # noqa: F401
        except ImportError:
            console.print(
                "[red]pdfplumber not installed.[/red] Run: [cyan]pip install pdfplumber[/cyan]"
            )
            return False

        console.print(
            f"[bold blue]Scanning margins[/bold blue] {pdf_path.name} "
            f"[dim](margin col <{int(margin_boxes.LEFT_MARGIN_RIGHT_FRAC * 100)}% "
            f"or >{int(margin_boxes.RIGHT_MARGIN_LEFT_FRAC * 100)}% width, "
            f"overflow = below {int((1 - margin_boxes.FOOTER_FRAC) * 100)}% page height "
            f"+ {tol:.0f}pt)[/dim]"
        )
        findings, scanned = margin_overflow.collect_findings(
            pdf_path,
            tol,
            limit,
            chapter_filter=chapter_filter,
            include_overlaps=include_overlaps,
        )
        if csv:
            margin_overflow.write_csv(self._repo_root(), findings)
        else:
            margin_overflow.print_report(findings, scanned, pdf_path)
        return not any(f.severity == "error" for f in findings)

    def _overlaps(
        self,
        pdf_path: Path,
        limit: int = 0,
        json_out: str = "",
        strict: bool = False,
        chapter_filter: Optional[List[str]] = None,
        csv: bool = False,
    ) -> bool:
        """True-geometry margin scan via PyMuPDF. Detects element-on-element
        overlaps (always bugs) and footer/header overflow from rendered bbox
        geometry (the same native scanner used by ``margins`` by default).

        Returns False (gate) when any overlap is found; with ``--strict`` also
        fails on overflow. Overflow alone is reported but non-blocking by
        default, since the known residuals are in-callout figures.
        """
        collected = margin_geometry_report.collect_rows(
            pdf_path,
            limit=limit,
            chapter_filter=chapter_filter,
        )
        if collected is None:
            return False
        rows, pages_scanned, page_count = collected

        by_issue = Counter(row["finding"].issue for row in rows)
        overlaps = by_issue.get("overlap", 0)

        if csv:
            margin_geometry_report.write_csv(self._repo_root(), rows)
        else:
            margin_geometry_report.print_rows(
                self._repo_root(),
                pdf_path,
                rows,
                pages_scanned=pages_scanned,
                page_count=page_count,
            )

        if json_out:
            from dataclasses import asdict

            payload = []
            for row in rows:
                item = asdict(row["finding"])
                item.update(
                    {
                        "label": row["label"],
                        "chapter": row["chapter"],
                        "source_file": row["source_file"],
                        "source_line": row["source_line"],
                        "section": row["section"],
                    }
                )
                payload.append(item)
            Path(json_out).write_text(json.dumps(payload, indent=2))
            if not csv:
                console.print(f"[dim]wrote {json_out}[/dim]")

        if overlaps:
            return False
        if strict and rows:
            return False
        return True

    def _release_layout(
        self,
        pdf_path: Path,
        limit: int = 0,
        chapter_filter: Optional[List[str]] = None,
        csv: bool = False,
    ) -> bool:
        """Release gate with strict body/trim checks and advisory margins."""
        collected = margin_geometry_report.collect_rows(
            pdf_path,
            limit=limit,
            chapter_filter=chapter_filter,
        )
        if collected is None:
            return False
        rows, pages_scanned, page_count = collected
        if csv:
            margin_geometry_report.write_csv(self._repo_root(), rows)
        else:
            margin_geometry_report.print_rows(
                self._repo_root(),
                pdf_path,
                rows,
                pages_scanned=pages_scanned,
                page_count=page_count,
                release_policy=True,
            )
            blocking = sum(
                margin_geometry_report.blocks_release(row["finding"].issue) for row in rows
            )
            advisory = len(rows) - blocking
            console.print(
                f"BLOCKING release geometry [red]{blocking}[/red]  "
                f"ADVISORY margin geometry [yellow]{advisory}[/yellow]"
            )
        return not any(margin_geometry_report.blocks_release(row["finding"].issue) for row in rows)
