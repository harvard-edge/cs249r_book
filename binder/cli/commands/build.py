"""
Build command implementation for MLSysBook CLI.

Handles building chapters and full books in different formats (HTML, PDF, EPUB).
"""

import json
import os
import platform
import re
import subprocess
import sys
import time
from contextlib import nullcontext, redirect_stdout
from pathlib import Path
from typing import Dict, List, Optional

import yaml
from rich.console import Console
from rich.markup import escape as _rich_escape
from rich.progress import Progress, SpinnerColumn, TextColumn

from ..core.config import get_output_file
from ..core.discovery import (
    VOLUME_DIRS,
    AmbiguousChapterError,
    format_volume_display_name,
)
from ..core.errors import describe_exception
from ..core.process import (
    BuildInProgress,
    build_lock,
    interrupts_as_keyboard_interrupt,
    local_render_env,
    start_process_group,
    stop_process_group,
)

console = Console()

#: Quarto ``--to`` target for each binder output format.
RENDER_TARGETS = {"html": "html", "pdf": "titlepage-pdf", "epub": "epub"}


def render_command(format_type: str) -> List[str]:
    """Return the ``quarto render`` command for *format_type*.

    Raises:
        ValueError: If the format is not html, pdf, or epub.
    """
    if format_type not in RENDER_TARGETS:
        raise ValueError(f"Unknown format type: {format_type}")
    return ["quarto", "render", f"--to={RENDER_TARGETS[format_type]}"]


class BuildCommand:
    """Handles build operations for the MLSysBook."""

    def __init__(self, config_manager, chapter_discovery, verbose: bool = False, open_after: bool = False):
        """Initialize build command.

        Args:
            config_manager: ConfigManager instance
            chapter_discovery: ChapterDiscovery instance
            verbose: If True, stream build output in real-time
            open_after: If True, open build output after successful build
        """
        self.config_manager = config_manager
        self.chapter_discovery = chapter_discovery
        self.verbose = verbose
        self.open_after = open_after
        #: Set when a build was stopped by Ctrl-C or a signal, so callers looping
        #: over several builds can stop too.
        self.interrupted = False

    def _preflight_epub_hygiene(self, skip: bool = False) -> bool:
        """Run the `hygiene` scope of `./binder/binder check epub` before an EPUB build.

        Returns True if the build should proceed, False if it should abort.

        Rationale: the hygiene check runs in <1s across all SVG and
        BibTeX source files, while an EPUB render takes ~2 minutes per
        volume. Catching a regression now saves iterations later, and
        short-circuiting avoids producing a half-broken artifact that
        the user then has to diagnose.

        If hygiene fails, the method tells the user how to auto-repair
        (`./binder/binder check epub --scope hygiene --fix`) and how to bypass
        (`--skip-hygiene`) so the blocker is never mysterious.

        Opt-out: `--skip-hygiene` on the build command, or explicit
        `skip=True` for programmatic callers.
        """
        if skip:
            console.print("[yellow]⚠ Skipping EPUB hygiene preflight (--skip-hygiene)[/yellow]")
            return True

        # Lazy import: don't pay the cost when building HTML or PDF.
        from ._epub_checks import find_hygiene_issues

        repo_root = self.config_manager.root_dir
        issues, files_checked = find_hygiene_issues(repo_root)

        if not issues:
            console.print(
                f"[green]✓ EPUB hygiene preflight[/green] [dim]"
                f"({files_checked} SVG/BibTeX files scanned, 0 issues)[/dim]"
            )
            return True

        console.print(
            f"[red]✗ EPUB hygiene preflight failed[/red] [dim]"
            f"({len(issues)} issue(s) across {files_checked} scanned files)[/dim]"
        )
        # Show up to 5 issues so the user sees the shape of the problem
        # without drowning in output. Full detail is one command away.
        for issue in issues[:5]:
            console.print(
                f"  [red]{issue.code}[/red] "
                f"[dim]{issue.file}:{issue.line}[/dim] — {issue.message}"
            )
        if len(issues) > 5:
            console.print(f"  [dim]… {len(issues) - 5} more. "
                          f"See `./binder/binder check epub --scope hygiene` for all.[/dim]")
        console.print()
        console.print("[yellow]Resolve with one of:[/yellow]")
        console.print("  [cyan]./binder/binder check epub --scope hygiene --fix[/cyan]  "
                      "[dim]# auto-repair source files in place[/dim]")
        console.print("  [cyan]./binder/binder build epub --skip-hygiene[/cyan]       "
                      "[dim]# build anyway (not recommended)[/dim]")
        return False

    def _postflight_epub_validation(self, skip: bool = False, output_dir: Optional[Path] = None) -> bool:
        """Run smoke + epubcheck against the built EPUB(s) after render.

        Returns True if validation passed (or was skipped), False on a
        hard failure the caller should surface via a non-zero exit code.

        Called from every `./binder/binder build epub` entry point on success.
        Mirrors the CI gate so a local build that passes here will pass
        the `epub-validate` job in book-validate-dev.yml, and vice versa.

        Rationale: the pre-render hygiene preflight catches source-level
        problems, but it cannot catch renderer-emitted issues (markup
        the post-process sanitizer handled, or a new class epubcheck
        flags after a Quarto upgrade). Running smoke + epubcheck at
        the end closes that loop without asking the user to remember
        a follow-up command. Roughly ~7s added to a ~120s build.

        Opt-out: `--skip-validate` on the build command, or explicit
        `skip=True` for programmatic callers.
        """
        if skip:
            console.print("[yellow]⚠ Skipping post-build EPUB validation (--skip-validate)[/yellow]")
            return True

        from ._epub_checks import (
            _discover_built_epubs,
            emit_github_annotations,
            run_epubcheck_on,
            run_smoke_checks_on,
        )

        repo_root = self.config_manager.root_dir
        epubs = sorted(output_dir.glob("*.epub")) if output_dir is not None else _discover_built_epubs(repo_root)
        if not epubs:
            console.print("[dim]ⓘ No EPUB artifacts found under _build/epub-vol*/; skipping post-build validation.[/dim]")
            return True

        console.print("[cyan]🔍 Post-build EPUB validation[/cyan]")
        overall_ok = True

        # --- Smoke (reader-compat, no Java) ----------------------------
        smoke_issues = []
        for epub in epubs:
            smoke_issues.extend(run_smoke_checks_on(epub, repo_root=repo_root))

        if smoke_issues:
            console.print(
                f"  [red]✗ smoke[/red]: {len(smoke_issues)} reader-compat issue(s)"
            )
            for issue in smoke_issues[:5]:
                console.print(
                    f"    [red]{issue.code}[/red] "
                    f"[dim]{issue.file}:{issue.line}[/dim] — {issue.message}"
                )
            if len(smoke_issues) > 5:
                console.print(f"    [dim]… {len(smoke_issues) - 5} more[/dim]")
            overall_ok = False
        else:
            console.print(f"  [green]✓ smoke[/green] [dim]({len(epubs)} EPUB(s), reader-compat clean)[/dim]")

        # --- Epubcheck (W3C, needs Java) -------------------------------
        # Use the same baseline file CI uses so local behaviour matches.
        try:
            from ..core.project_config import resolve_baseline_path
        except ImportError:
            try:
                from core.project_config import resolve_baseline_path
            except ImportError:
                from binder.cli.core.project_config import resolve_baseline_path
        baseline_path = resolve_baseline_path(repo_root, "epubcheck-baseline.json")
        baseline_counts: Dict[str, Dict[str, int]] = {}
        if baseline_path.exists():
            try:
                import json as _json
                baseline_counts = _json.loads(
                    baseline_path.read_text(encoding="utf-8")
                ).get("volumes", {}) or {}
            except (OSError, ValueError):
                baseline_counts = {}

        total_fatal = 0
        total_errors = 0
        any_epubcheck_issue = False
        ratchet_violations: List[str] = []

        for epub in epubs:
            vol_key = epub.parent.name.replace("epub-", "") or epub.stem
            issues, counts = run_epubcheck_on(epub, repo_root=repo_root)
            emit_github_annotations(issues)
            total_fatal += counts.get("FATAL", 0)
            total_errors += counts.get("ERROR", 0)
            if issues:
                any_epubcheck_issue = True

            # Ratchet comparison per volume
            recorded = baseline_counts.get(vol_key, {})
            for severity in ("FATAL", "ERROR", "WARNING"):
                current = counts.get(severity, 0)
                allowed = int(recorded.get(severity, 0))
                if current > allowed:
                    ratchet_violations.append(
                        f"{vol_key} {severity}: {current} > baseline {allowed} "
                        f"(+{current - allowed})"
                    )

            # Missing-epubcheck sentinel — short-circuit gracefully.
            if any(i.code == "epubcheck-missing" for i in issues):
                console.print(
                    "  [yellow]⚠ epubcheck[/yellow]: not installed locally; "
                    "skipping full validation "
                    "[dim](install via `pip install epubcheck` or `./binder/binder doctor` for details)[/dim]"
                )
                # Don't fail the build just because Java is missing locally —
                # CI will catch anything this local pass would have.
                return overall_ok

        if ratchet_violations:
            console.print(
                f"  [red]✗ epubcheck[/red]: regression against baseline "
                f"({total_fatal} FATAL, {total_errors} ERROR total)"
            )
            for v in ratchet_violations:
                console.print(f"    [red]•[/red] {v}")
            console.print(
                "    [dim]If this is an accepted increase, rerun with "
                "`./binder/binder check epub --scope epubcheck --baseline "
                "books/config/binder/baselines/epubcheck-baseline.json --update-baseline` "
                "and commit the updated JSON.[/dim]"
            )
            overall_ok = False
        elif any_epubcheck_issue:
            # Issues exist but all within baseline — inform, don't fail.
            console.print(
                f"  [yellow]⚠ epubcheck[/yellow]: "
                f"{total_fatal} FATAL, {total_errors} ERROR "
                "[dim](all within baseline — no regression)[/dim]"
            )
        else:
            console.print(
                f"  [green]✓ epubcheck[/green] [dim]({len(epubs)} EPUB(s); "
                f"0 FATAL, 0 ERROR)[/dim]"
            )

        if not overall_ok:
            console.print()
            console.print(
                "[red]Build artifact written but validation failed.[/red] "
                "Inspect the issues above, then either fix the underlying "
                "cause or rebuild with [cyan]--skip-validate[/cyan] if "
                "you need the artifact as-is."
            )

        return overall_ok

    def _postflight_pdf_validation(self, volume: str, skip: bool = False, log_path=None) -> bool:
        """Scan the built volume PDF for unresolved refs and render leaks.

        Returns True if validation passed (or was skipped), False on findings
        the caller should surface via a non-zero exit code.

        Called from ``./binder/binder build pdf --vol1|--vol2`` on success. Quarto
        can exit 0 while leaving ``?@sec-foo`` literals or ``Figure ??`` in
        the PDF — this closes that loop without a separate manual check.

        Opt-out: ``--skip-validate`` on the build command.
        """
        if skip:
            console.print("[yellow]⚠ Skipping post-build PDF validation (--skip-validate)[/yellow]")
            return True

        console.print(f"[cyan]🔍 Post-build PDF validation ({format_volume_display_name(volume)})[/cyan]")

        from ._pdf_checks import default_log_path, format_checklist, scan_build_log, verify_volume_pdf

        quarto_dir = self.config_manager.book_dir
        latex_log = default_log_path(quarto_dir, volume)
        result = verify_volume_pdf(quarto_dir, volume, log_path=latex_log)
        # Quarto stdout contains its own cross-reference warnings, but is not
        # the LuaLaTeX log: treating it as that log hides dropped glyphs and
        # overfull boxes. Check both independent evidence sources.
        if log_path and log_path != latex_log:
            for issue in scan_build_log(log_path):
                if issue not in result.issues:
                    result.issues.append(issue)
                for check in result.checks:
                    if check.check_id == issue.code:
                        check.passed = False
                        check.skipped = False
        console.print(format_checklist(result))

        # Rendered geometry detail. Physical trim crossings are release
        # blockers; text-box overflow and margin crowding remain triage rows.
        # The summary is computed inside verify_volume_pdf, so this reports the
        # same Binder-native check instead of the older pdfplumber heuristic.
        geom = getattr(result, "margin_geometry", None)
        if geom is not None and getattr(geom, "findings", None):
            console.print()
            edge_overflows = list(getattr(geom, "page_edge_overflows", []))
            if edge_overflows:
                console.print(
                    f"  [bold red]✗ RELEASE BLOCKER: {len(edge_overflows)} rendered "
                    f"object(s) cross the physical trim boundary[/bold red]"
                )
                for finding in edge_overflows[:10]:
                    console.print(
                        f"    [red]sheet {finding.page}: {finding.issue} "
                        f"{finding.side} — {finding.detail}[/red]"
                    )
            console.print(
                f"  [yellow]⚠ margin geometry[/yellow] [dim]("
                f"{len(geom.findings)} rendered margin finding(s) — "
                f"non-blocking in build validation)[/dim]"
            )
            edge_ids = {id(finding) for finding in edge_overflows}
            issue_rank = {
                "trim-overflow-bottom": 0,
                "trim-overflow-top": 0,
                "trim-overflow-left": 0,
                "trim-overflow-right": 0,
                "overlap": 1,
                "overflow-bottom": 2,
                "overflow-top": 3,
            }
            for finding in sorted(
                geom.findings,
                key=lambda f: (
                    0 if id(f) in edge_ids else 1,
                    issue_rank.get(f.issue, 9),
                    f.page,
                ),
            )[:10]:
                console.print(
                    f"    [dim]sheet {finding.page}: {finding.issue} "
                    f"{finding.side} — {finding.detail}[/dim]"
                )
            console.print(
                f"    [dim]→ `binder layout overlaps {result.pdf_path}` to localize; "
                f"`binder layout margins {result.pdf_path}` is the strict gate.[/dim]"
            )

        if not result.ok:
            console.print()
            console.print(
                "[red]Build artifact written but PDF validation failed.[/red] "
                "Inspect the issues above, fix the source QMD, and rebuild — or use "
                "[cyan]--skip-validate[/cyan] if you need the artifact as-is."
            )
            return False

        console.print(
            f"  [green]✓ pdf[/green] [dim]({result.pdf_path.name}: no unresolved refs or render errors in text)[/dim]"
        )
        return True

    @staticmethod
    def _artifact_path(output_dir: Path, format_type: str, config: dict) -> Optional[Path]:
        """Use the configured book name even if an older edition shares the directory."""
        name = (config.get("book") or {}).get("output-file")
        if format_type in ("pdf", "epub") and name:
            suffix = f".{format_type}"
            return output_dir / (name if name.lower().endswith(suffix) else name + suffix)
        return get_output_file(output_dir, format_type)

    @staticmethod
    def _previous_book(output_dir: Path, format_type: str) -> dict:
        """Record existing single-file books. An incremental site may reuse its index."""
        if format_type not in ("pdf", "epub"):
            return {}
        return {p: p.stat() for p in output_dir.iterdir()
                if p.suffix.lower() == f".{format_type}" and p.is_file()}

    def _build_artifact(self, output_dir: Path, format_type: str, config: dict, previous: dict) -> Optional[Path]:
        """Require this render to produce the book even when validation is disabled."""
        target = self._artifact_path(output_dir, format_type, config)
        if target is None or not target.is_file() or not target.stat().st_size:
            console.print(f"Build produced no nonempty {format_type} artifact at {target or output_dir}",
                          style="red", markup=False)
            return None
        if target in previous:
            before, after = previous[target], target.stat()
            if (before.st_ino, before.st_mtime_ns, before.st_size) == (after.st_ino, after.st_mtime_ns, after.st_size):
                console.print(f"Renderer left the previous book unchanged at {target}", style="red", markup=False)
                return None
        return target

    def _open_output(self, target: Path) -> None:
        """Print the selected build artifact and optionally open it."""
        # Print absolute path — Cursor/VSCode terminals auto-linkify file paths
        console.print(f"Output created: {target.resolve()}")

        if not self.open_after:
            return

        console.print(f"[cyan]🔗 Opening {target.name}...[/cyan]")

        system = platform.system()
        if system == "Darwin":
            subprocess.Popen(["open", str(target)])
        elif system == "Linux":
            subprocess.Popen(["xdg-open", str(target)])
        elif system == "Windows":
            subprocess.Popen(["start", "", str(target)], shell=True)

    def build_full(self, format_type: str = "html", skip_hygiene: bool = False, skip_validate: bool = False) -> bool:
        """Use the same index generation and validation as an explicit Volume I build."""
        return self.build_volume("vol1", format_type, skip_hygiene=skip_hygiene,
                                 skip_validate=skip_validate)

    def build_chapters(self, chapter_names: List[str], format_type: str = "html", skip_hygiene: bool = False, skip_validate: bool = False) -> bool:
        """Build chapters named without a volume flag.

        The names are resolved, their volume is inferred, and the build is
        delegated to :meth:`build_chapters_with_volume`. A build renders one
        volume's configuration, so chapters from several volumes are rejected.

        Args:
            chapter_names: Chapter names, titles, paths, or patterns.
            format_type: Format to build ('html', 'pdf', 'epub')
            skip_hygiene: EPUB-only; skip the pre-render hygiene check.
            skip_validate: Skip post-render validation (EPUB smoke/epubcheck;
                PDF unresolved-ref scan).

        Returns:
            True if build and post-build validation succeeded, False otherwise
        """
        # Expand patterns like appendix* / re:^appendix_
        chapter_names = self.chapter_discovery.expand_chapter_patterns(chapter_names)
        try:
            resolved = self.chapter_discovery.validate_chapters(chapter_names)
        except Exception as error:
            console.print(f"[red]Build failed: {error}[/red]")
            return False

        volumes = {self.chapter_discovery._get_volume_from_path(path) for path in resolved}
        if len(volumes) != 1 or None in volumes:
            owners = ", ".join(sorted(volume or "shared" for volume in volumes))
            console.print(f"[red]These chapters do not belong to exactly one volume ({owners}).[/red]")
            console.print("[yellow]Build one volume at a time: "
                          "./binder/binder build <fmt> <chapters> --volN[/yellow]")
            return False
        return self.build_chapters_with_volume(
            [path.relative_to(self.config_manager.book_dir).as_posix() for path in resolved],
            format_type, next(iter(volumes)), skip_hygiene=skip_hygiene, skip_validate=skip_validate)

    def build_chapters_with_volume(self, chapter_names: List[str], format_type: str, volume: str, skip_hygiene: bool = False, skip_validate: bool = False) -> bool:
        """Build the volume index plus selected chapters into their own output directory.

        Output goes to ``<volume output>/chapters/<stem>[--<stem>...]``. Only the
        generated entry points (``_quarto.yml`` and ``index.qmd``) change during
        rendering; the canonical volume configs stay untouched, and the previous
        entry points are restored even if rendering fails or is interrupted
        (2026-09-11).

        Args:
            chapter_names: Chapter names, titles, paths, or patterns within *volume*.
            format_type: ``html``, ``pdf``, or ``epub``.
            volume: Volume whose configuration drives the build.
            skip_hygiene: EPUB-only; skip the pre-render hygiene check.
            skip_validate: Skip post-render validation.

        Returns:
            True if the build produced its artifact and validation passed.
        """
        from ..core.config import ACTIVE_CONFIG_MARKER
        from ..core.volume_index import volume_index_source
        from ..core.discovery import VOLUME_DIRS

        snapshots = {}
        try:
            if volume not in VOLUME_DIRS or format_type not in {"html", "pdf", "epub"}:
                raise ValueError(f"Unsupported volume/format: {volume}/{format_type}")
            chapter_names = self.chapter_discovery.expand_chapter_patterns(chapter_names, volume=volume)
            prefixed = []
            for name in chapter_names:
                specified, _ = self.chapter_discovery._parse_chapter_spec(name)
                if specified and specified != volume:
                    raise ValueError(f"Chapter {name!r} is outside selected {volume}")
                prefixed.append(name if specified else f"{volume}/{name}")
            chapter_files = list(dict.fromkeys(self.chapter_discovery.validate_chapters(prefixed)))
            if not chapter_files:
                raise ValueError("Select at least one chapter")

            # Do not fall back to another volume when this manifest is missing.
            books = self.config_manager.book_dir
            config_file = books / "config" / f"_quarto-{format_type}-{volume}.yml"
            config = yaml.safe_load(config_file.read_text(encoding="utf-8"))
            index_source = volume_index_source(books, volume, format_type)
            if not index_source.is_file():
                raise FileNotFoundError(f"Volume entry point not found: {index_source}")
            selected = [p.relative_to(books).as_posix() for p in chapter_files
                        if p.resolve() != index_source.resolve()]
            files = ["index.qmd", *selected]
            slug = "--".join(p.stem for p in chapter_files)
            output_dir = self.config_manager.get_output_dir(format_type, volume) / "chapters" / slug
            config.setdefault("project", {})["output-dir"] = output_dir.relative_to(books).as_posix()
            if format_type == "html":
                config["project"]["render"] = files
            else:
                config.setdefault("book", {})["chapters"] = files
                config["book"].pop("appendices", None)
                config["book"]["output-file"] = slug
                # The canonical volume config can carry a render list as well.
                config["project"].pop("render", None)

            if format_type == "epub" and not self._preflight_epub_hygiene(skip=skip_hygiene):
                return False
            output_dir.mkdir(parents=True, exist_ok=True)
            for path in (self.config_manager.active_config, self.config_manager.active_index):
                snapshots[path] = (os.readlink(path), None) if path.is_symlink() else (
                    None, path.read_bytes() if path.exists() else None)

            with interrupts_as_keyboard_interrupt():
                self.config_manager.activate_config(format_type, volume)
                header = (f"{ACTIVE_CONFIG_MARKER}{config_file.relative_to(books).as_posix()}\n"
                          "# Temporary selective build; canonical config is unchanged.\n")
                self.config_manager.active_config.write_text(
                    header + yaml.safe_dump(config, sort_keys=False, allow_unicode=True), encoding="utf-8")
                console.print(f"[green]Building {volume} ({format_type}):[/green]")
                for path in files:
                    console.print(f"  {path}")
                previous = self._previous_book(output_dir, format_type)
                success = self._run_command(
                    render_command(format_type), cwd=books,
                    description=f"Building {volume}: {', '.join(p.stem for p in chapter_files)}")
            if not success:
                return False
            artifact = self._build_artifact(output_dir, format_type, config, previous)
            if artifact is None:
                return False
            console.print(f"[green]Build complete: {artifact}[/green]")
            self._open_output(artifact)
            if format_type == "epub":
                return self._postflight_epub_validation(skip=skip_validate, output_dir=output_dir)
            if format_type == "pdf" and not skip_validate:
                from ._pdf_checks import verify_pdf, format_failure_report
                issues = verify_pdf(artifact, log_path=getattr(self, "_last_build_log", None))
                if issues:
                    console.print(format_failure_report("Chapter PDF", artifact, issues), markup=False)
                    console.print("[yellow]References to omitted chapters may be unresolved in this isolated build. "
                                  "Use --skip-validate for layout iteration; validate the full volume before release.[/yellow]")
                    return False
            return True
        except KeyboardInterrupt:
            self.interrupted = True
            console.print("[yellow]Build interrupted; restoring generated entry points.[/yellow]")
            return False
        except (ValueError, OSError, AmbiguousChapterError) as error:
            # Expected request problems: an unknown chapter, a missing config.
            console.print(f"[red]Build failed: {error}[/red]")
            return False
        except Exception as error:
            console.print(f"[red]Build failed: {describe_exception(error)}[/red]")
            return False
        finally:
            for path, (link, content) in snapshots.items():
                if path.is_symlink():
                    path.unlink()
                if link is not None:
                    if path.exists():
                        path.unlink()
                    path.symlink_to(link)
                elif content is not None:
                    path.write_bytes(content)
                elif path.exists():
                    path.unlink()

    def build_volume(
        self,
        volume: str,
        format_type: str = "pdf",
        skip_hygiene: bool = False,
        skip_validate: bool = False,
        no_cover: bool = False,
        print_marks: bool = False,
    ) -> bool:
        """Build one whole volume using its dedicated configuration.

        Uses the volume-specific config (for example ``_quarto-pdf-vol1.yml``),
        which lists every chapter of that volume in order.

        Args:
            volume: Volume to build ('vol1' through 'vol4')
            format_type: Format to build ('html', 'pdf', 'epub')
            skip_hygiene: EPUB-only; skip the pre-render hygiene check.
            skip_validate: Skip post-render validation (EPUB smoke/epubcheck;
                PDF unresolved-ref scan).
            no_cover: PDF-only; omit the designed cover. The switch is set in
                the generated ``_quarto.yml``, so the source config never changes.
            print_marks: PDF-only; enable printer camera/trim marks in the
                shared TeX header for this build and restore it afterwards.

        Returns:
            True if build and post-build validation succeeded, False otherwise
        """
        volume_name = format_volume_display_name(volume)
        console.print(f"[magenta]📖 Building {volume_name} ({format_type.upper()})...[/magenta]")

        if format_type == "epub" and not self._preflight_epub_hygiene(skip=skip_hygiene):
            return False
        if (no_cover or print_marks) and format_type != "pdf":
            console.print("[red]❌ --no-cover and --print-marks apply to PDF builds only[/red]")
            return False

        config_file = self.config_manager.book_dir / "config" / f"_quarto-{format_type}-{volume}.yml"
        if not config_file.exists():
            console.print(f"[red]❌ Volume config not found: {config_file}[/red]")
            return False
        console.print(f"[dim]Using config: {config_file.name}[/dim]")

        output_dir = self.config_manager.get_output_dir(format_type, volume)
        output_dir.mkdir(parents=True, exist_ok=True)
        # Every PDF includes the shared TeX header, so crop marks are switched
        # there for the duration of the build and restored afterwards.
        header_file = self.config_manager.book_dir / "shared" / "tex" / "header-includes.tex"
        header_original: Optional[str] = None

        try:
            with interrupts_as_keyboard_interrupt():
                config_name = self.config_manager.activate_config(format_type, volume)
                console.print(f"[dim]📄 Wrote _quarto.yml from {config_name}[/dim]")
                if no_cover:
                    if self._set_pdf_cover(self.config_manager.active_config, enabled=False):
                        console.print("[yellow]📘 Omitting the designed cover for this build[/yellow]")
                    else:
                        console.print("[dim]📘 Designed cover already omitted[/dim]")
                if print_marks:
                    header_original = header_file.read_text(encoding="utf-8")
                    if self._set_pdf_print_marks(header_file, enabled=True):
                        console.print("[yellow]✂ Temporarily enabled printer camera/trim marks[/yellow]")
                    else:
                        console.print("[dim]✂ Printer camera/trim marks already enabled[/dim]")
                render_cmd = render_command(format_type)
                console.print(f"[blue]💻 Command: {' '.join(render_cmd)}[/blue]")
                previous = self._previous_book(output_dir, format_type)
                success = self._run_command(
                    render_cmd,
                    cwd=self.config_manager.book_dir,
                    description=f"Building {volume_name} ({format_type.upper()})",
                )
        except KeyboardInterrupt:
            self.interrupted = True
            console.print("[yellow]Build interrupted.[/yellow]")
            return False
        finally:
            if header_original is not None:
                header_file.write_text(header_original, encoding="utf-8")
                console.print("[green]✅ Print-mark setting restored[/green]")

        if not success:
            console.print(f"[red]❌ {volume_name} {format_type.upper()} build failed[/red]")
            return False
        config = yaml.safe_load(config_file.read_text(encoding="utf-8")) or {}
        artifact = self._build_artifact(output_dir, format_type, config, previous)
        if artifact is None:
            return False
        console.print(f"[green]✅ {volume_name} {format_type.upper()} build completed: {output_dir}/[/green]")
        self._open_output(artifact)
        if format_type == "epub":
            return self._postflight_epub_validation(skip=skip_validate, output_dir=output_dir)
        if format_type == "pdf":
            build_log = getattr(self, "_last_build_log", None)
            return self._postflight_pdf_validation(
                volume, skip=skip_validate,
                log_path=build_log if build_log and build_log.is_file() else None,
            )
        return True

    @staticmethod
    def _set_pdf_cover(config_file: Path, enabled: bool) -> bool:
        """Set the single titlepage PDF cover switch in a build manifest.

        ``build_volume`` applies it to the generated ``_quarto.yml`` copy, so the
        source configuration is never modified. Returning ``False`` means the
        switch was already in the requested state.
        """
        content = config_file.read_text(encoding="utf-8")
        pattern = re.compile(
            r"^(\s{4}coverpage:\s*)(false|true)(\s*(?:#.*)?)$",
            flags=re.MULTILINE,
        )
        matches = list(pattern.finditer(content))
        if len(matches) != 1:
            raise ValueError(
                f"Expected exactly one four-space `coverpage:` switch in "
                f"{config_file}; found {len(matches)}"
            )

        match = matches[0]
        desired = "true" if enabled else "false"
        if match.group(2) == desired:
            return False

        updated = pattern.sub(rf"\g<1>{desired}\g<3>", content, count=1)
        config_file.write_text(updated, encoding="utf-8")
        return True

    @staticmethod
    def _set_pdf_print_marks(header_file: Path, enabled: bool) -> bool:
        """Set the one active crop-mark switch in the shared TeX header."""
        content = header_file.read_text(encoding="utf-8")
        pattern = re.compile(
            r"^(\\CropMarks)(true|false)(\s*(?:%.*)?)$",
            flags=re.MULTILINE,
        )
        matches = list(pattern.finditer(content))
        if len(matches) != 1:
            raise ValueError(
                f"Expected exactly one active `\\CropMarks` switch in "
                f"{header_file}; found {len(matches)}"
            )

        desired = "true" if enabled else "false"
        match = matches[0]
        if match.group(2) == desired:
            return False

        updated = pattern.sub(rf"\g<1>{desired}\g<3>", content, count=1)
        header_file.write_text(updated, encoding="utf-8")
        return True

    def _run_command(self, cmd: List[str], cwd: Path, description: str) -> bool:
        """Run a command with progress indication.

        Args:
            cmd: Command to run
            cwd: Working directory
            description: Description for progress display

        Returns:
            True if command succeeded, False otherwise
        """
        env = local_render_env(self.config_manager.root_dir)
        process = None
        try:
            if self.verbose:
                # Verbose mode: stream output in real time and keep it for analysis.
                console.print(f"[dim]▶ {description}[/dim]")
                process = start_process_group(
                    cmd, cwd=cwd, env=env, stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT, text=True, bufsize=1,
                )
                lines_buf: list[str] = []
                for line in iter(process.stdout.readline, ''):
                    if line:
                        console.print(line.rstrip())
                        lines_buf.append(line)
                process.wait(timeout=1800)
                self._save_build_log(cwd, "".join(lines_buf))
                if process.returncode != 0:
                    console.print(f"[red]Command failed with exit code {process.returncode}[/red]")
                return process.returncode == 0

            # Quiet mode: show a spinner and print diagnostics on failure.
            with Progress(
                SpinnerColumn(),
                TextColumn("[progress.description]{task.description}"),
                console=console,
                transient=False
            ) as progress:
                task = progress.add_task(description, total=None)
                process = start_process_group(
                    cmd, cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                )
                stdout, stderr = process.communicate(timeout=1800)
                progress.update(task, completed=True)

            self._save_build_log(cwd, "".join(part for part in (stdout, stderr) if part))
            if process.returncode == 0:
                return True
            console.print(f"[red]Command failed with exit code {process.returncode}[/red]")
            if stderr and stderr.strip():
                console.print(f"[red]Error output (stderr):[/red]\n{stderr.strip()}")
            elif stdout and stdout.strip():
                # Quarto often writes fatal Lua/TeX/render errors to stdout.
                stdout_lines = stdout.strip().splitlines()
                error_lines = [
                    line for line in stdout_lines
                    if any(k in line.lower() for k in ("error", "fatal", "failed", "undefined control sequence", "compilation error"))
                ]
                if error_lines:
                    sample = "\n".join(error_lines[-15:])
                    console.print(f"[red]Error diagnostics detected in output:[/red]\n{sample}")
                else:
                    tail = "\n".join(stdout_lines[-20:])
                    console.print(f"[yellow]Last output lines before failure:[/yellow]\n{tail}")
            if cwd and getattr(self, "_last_build_log", None):
                console.print(f"[dim]Full build log saved at: {self._last_build_log}[/dim]")
            return False

        except subprocess.TimeoutExpired:
            stop_process_group(process)
            console.print(f"[red]❌ Build timed out after 30 minutes: {' '.join(cmd)} (in {cwd})[/red]")
            return False
        except (KeyboardInterrupt, SystemExit):
            # Stop Quarto's process group (including TeX children) before the
            # caller restores shared generated files (2026-09-11).
            stop_process_group(process)
            raise
        except FileNotFoundError as e:
            stop_process_group(process)
            console.print(f"[red]❌ Could not start {cmd[0]}: {e}[/red]")
            console.print("[yellow]Check that it is installed and on PATH: ./binder/binder doctor[/yellow]")
            return False
        except Exception as e:
            stop_process_group(process)
            console.print(f"[red]❌ Running {' '.join(cmd)} failed: {describe_exception(e)}[/red]")
            return False

    def _save_build_log(self, cwd: Optional[Path], text: str) -> None:
        """Write renderer output to ``<cwd>/_build/last-build.log`` for post-build checks."""
        if cwd and text:
            build_log = Path(cwd) / "_build" / "last-build.log"
            build_log.parent.mkdir(parents=True, exist_ok=True)
            build_log.write_text(text, encoding="utf-8")
            self._last_build_log = build_log

    @staticmethod
    def _reset_config_comments(content: str) -> str:
        """Reset a config file by uncommenting all .qmd chapter lines.

        This ensures a clean starting state regardless of whether a previous
        build was interrupted and left the config in a partially-commented state.

        Handles patterns like:
            # - vol1/chapter/chapter.qmd  →  - vol1/chapter/chapter.qmd
            #- vol1/chapter/chapter.qmd   →  - vol1/chapter/chapter.qmd

        Also uncomments structural lines (part declarations, chapters: keys)
        that may have been commented out by a previous fast build.

        Args:
            content: Raw config file content

        Returns:
            Content with all .qmd lines and their structural containers uncommented
        """
        lines = content.split('\n')
        reset_lines = []

        for line in lines:
            stripped = line.strip()

            if (stripped.startswith('#') and '.qmd' in line and
                    (stripped.startswith('# - ') or stripped.startswith('#- '))):
                # Uncomment a previously-commented chapter list item.
                # The `# - ` / `#- ` prefix guard distinguishes list items
                # from prose comments that merely mention `.qmd` (which
                # must be left alone, otherwise we'd produce invalid YAML).
                indent = len(line) - len(line.lstrip())
                uncommented = stripped.lstrip('#').lstrip()
                if not uncommented.startswith('-'):
                    uncommented = '- ' + uncommented
                reset_lines.append(' ' * indent + uncommented)
            elif stripped.startswith('#') and (
                'part:' in stripped
                or stripped.lstrip('#').strip().startswith('chapters:')
                or stripped.lstrip('#').strip().startswith('appendices:')
            ):
                # Uncomment structural lines (part declarations, chapters/appendices keys)
                indent = len(line) - len(line.lstrip())
                uncommented = stripped.lstrip('#').lstrip()
                reset_lines.append(' ' * indent + uncommented)
            else:
                reset_lines.append(line)

        return '\n'.join(reset_lines)

    def reset_build_config(self, format_type: str, volume: Optional[str] = None) -> bool:
        """Reset build config by uncommenting all chapter entries.

        Restores YAML manifests that may have been partially commented by a
        chapter-selective build. PDF/EPUB use chapters:/appendices: lists;
        HTML uses render: lists where needed.

        Args:
            format_type: Format to reset ('html', 'pdf', 'epub')
            volume: Optional specific volume ('vol1'..'vol4'). If omitted, reset all book volumes.

        Returns:
            True if at least one config was reset successfully.
        """
        format_type = format_type.lower()
        if format_type not in {"html", "pdf", "epub"}:
            console.print(f"[red]❌ Unsupported format for reset: {format_type}[/red]")
            return False

        if volume:
            targets = [self.config_manager.get_volume_config(volume, format_type)]
        else:
            targets = self.config_manager.iter_volume_configs(format_type)

        reset_count = 0
        reset_volumes: List[str] = []
        stem_prefix = f"_quarto-{format_type}-"

        for cfg in targets:
            if not cfg.exists():
                console.print(f"[yellow]⚠️ Skipping missing config: {cfg.name}[/yellow]")
                continue

            try:
                original_content = cfg.read_text(encoding="utf-8")
                reset_content = self._reset_config_comments(original_content)

                # All formats: uncomment any chapter/appendix/render entries a
                # chapter-selective build commented out, restoring the full
                # default manifest. For HTML this restores the render: list
                # (vol2) and is a no-op for the render-all volume (vol1). The
                # render: section is the HTML scoping mechanism and is no longer
                # stripped on reset — doing so would delete vol2's full manifest.
                cfg.write_text(reset_content, encoding="utf-8")

                backup_file = cfg.with_suffix(".backup")
                if backup_file.exists():
                    backup_file.unlink()

                reset_count += 1
                if cfg.stem.startswith(stem_prefix):
                    reset_volumes.append(cfg.stem[len(stem_prefix):])
                try:
                    rel = cfg.relative_to(self.config_manager.book_dir)
                except ValueError:
                    rel = cfg
                console.print(f"[green]✓[/green] Reset config: {rel}")
            except Exception as e:
                console.print(f"[red]❌ Failed to reset {cfg.name}: {e}[/red]")

        if reset_count == 0:
            console.print("[red]❌ No configs were reset.[/red]")
            return False

        scope = volume if volume else (", ".join(reset_volumes) or "all volumes")
        console.print(f"[green]✅ Reset {format_type.upper()} build config for {scope}[/green]")
        return True


def parse_build_args(args):
    """Parse ``binder build`` arguments into format, scope, and target components.

    Extracts output format ('html', 'pdf', 'epub'), volume selectors
    (e.g., '--vol1', '--vol4', '-1', '--tinytorch'), multi-volume flags ('--all'),
    chapter targets, and execution toggles ('--skip-hygiene', '--skip-validate',
    '--layout', '--no-cover', '--print-marks').

    Args:
        args: Raw CLI argument list.

    Returns:
        Tuple of:
            format_type (str): "html", "pdf", or "epub".
            volume (Optional[str]): Volume identifier or None.
            build_all (bool): True if full multi-volume build requested.
            chapters_arg (Optional[str]): Space/comma separated chapter specifications.
            skip_hygiene (bool): True if EPUB hygiene preflight should be bypassed.
            skip_validate (bool): True if post-render validation should be bypassed.
            layout_after (bool): True if auto-layout analysis should run after build.
            no_cover (bool): True if PDF cover page should be omitted.
            print_marks (bool): True if printer crop/trim marks should be included.

    Raises:
        ValueError: If more than one volume is explicitly specified.
    """
    format_type = None
    volume = None
    build_all = False
    skip_hygiene = False
    skip_validate = False
    layout_after = False
    no_cover = False
    print_marks = False
    remaining = []
    normalized_args = []
    i = 0
    while i < len(args):
        arg = args[i]
        lower = arg.lower()
        if lower == "--vol" and i + 1 < len(args):
            val = args[i + 1]
            v_num = val.removeprefix("vol").removeprefix("v")
            normalized_args.append(f"--vol{v_num}")
            i += 2
            continue
        elif lower.startswith("--vol="):
            val = arg.split("=", 1)[1]
            v_num = val.removeprefix("vol").removeprefix("v")
            normalized_args.append(f"--vol{v_num}")
            i += 1
            continue
        elif lower == "--chapter" and i + 1 < len(args):
            normalized_args.append(args[i + 1])
            i += 2
            continue
        elif lower.startswith("--chapter="):
            normalized_args.append(arg.split("=", 1)[1])
            i += 1
            continue
        normalized_args.append(arg)
        i += 1
    args = normalized_args

    explicit_volumes = set()
    for arg in args:
        lower = arg.lower()
        m_vol = re.match(r"^--(vol\d+)$", lower) or re.match(r"^-(\d+)$", lower)
        if m_vol:
            val = m_vol.group(1)
            explicit_volumes.add(val if val.startswith("vol") else f"vol{val}")
        elif lower == "--physical":
            explicit_volumes.add("vol4")
        elif lower in ("--tinytorch",):
            explicit_volumes.add("tinytorch")

    if len(explicit_volumes) > 1:
        raise ValueError("Select only one volume for a build")

    for arg in args:
        lower = arg.lower()
        previous_volume = volume
        m_vol = (
            re.match(r"^--(vol\d+)$", lower)
            or re.match(r"^-(\d+)$", lower)
            or re.match(r"^(vol\d+)$", lower)
            or re.match(r"^v(\d+)$", lower)
        )
        if m_vol:
            v = m_vol.group(1)
            volume = v if v.startswith("vol") else f"vol{v}"
        elif lower == "--physical":
            volume = "vol4"
        elif lower in ("--tinytorch", "tinytorch"):
            volume = "tinytorch"
        elif lower == "--all":
            build_all = True
        elif lower == "--isolated":
            skip_validate = True
        elif lower == "--skip-hygiene":
            # Emergency bypass for the EPUB pre-render hygiene check
            # added in the fix/epub-issues work. See
            # BuildCommand._preflight_epub_hygiene for context.
            skip_hygiene = True
        elif lower == "--skip-validate":
            # Bypass the post-render smoke + epubcheck validation
            # added in the fix/epub-issues work. See
            # BuildCommand._postflight_epub_validation for context.
            # Use when iterating on a known-broken build or when
            # Java / epubcheck is unavailable locally.
            skip_validate = True
        elif lower == "--layout":
            layout_after = True
        elif lower == "--no-cover":
            no_cover = True
        elif lower == "--print-marks":
            print_marks = True
        elif lower == "--json":
            pass
        elif format_type is None and lower in ("html", "pdf", "epub"):
            format_type = lower
        else:
            remaining.append(arg)
        if previous_volume and volume != previous_volume:
            raise ValueError("Select only one volume for a build")

    if build_all and volume:
        raise ValueError("Choose --all or one volume for a build")
    if format_type is None:
        format_type = "html"

    chapters_arg = " ".join(remaining) if remaining else None
    return (
        format_type,
        volume,
        build_all,
        chapters_arg,
        skip_hygiene,
        skip_validate,
        layout_after,
        no_cover,
        print_marks,
    )


def extract_parallel_options(args):
    """Separate parallel-build flags from the rest of a ``build`` or ``debug`` argument list.

    Recognizes ``--parallel`` (optionally followed by a worker count, or
    written ``--parallel=N``), ``--each-chapter``, and ``--keep-workspaces``.
    The last two imply the worktree runner with one worker when
    ``--parallel`` is absent.

    Args:
        args: Raw arguments after the command name.

    Returns:
        Tuple of (worker count, or None when none of the flags is present;
        keep_workspaces; each_chapter; remaining arguments).

    Raises:
        ValueError: If the worker count is not a positive integer.
    """
    try:
        from cli.core.parallel import DEFAULT_WORKERS
    except ImportError:
        from ..core.parallel import DEFAULT_WORKERS

    workers = None
    keep_workspaces = each_chapter = False
    remaining = []
    index = 0
    while index < len(args):
        arg = args[index]
        lower = arg.lower()
        if lower == "--parallel" or lower.startswith("--parallel="):
            value = lower.partition("=")[2] or None
            if value is None and index + 1 < len(args) and args[index + 1].isdigit():
                index += 1
                value = args[index]
            if value is not None and (not value.isdigit() or int(value) < 1):
                raise ValueError(f"--parallel expects a positive worker count, got {value!r}")
            workers = int(value) if value is not None else DEFAULT_WORKERS
        elif lower == "--keep-workspaces":
            keep_workspaces = True
        elif lower == "--each-chapter":
            each_chapter = True
        else:
            remaining.append(arg)
        index += 1
    if workers is None and (keep_workspaces or each_chapter):
        workers = 1
    return workers, keep_workspaces, each_chapter, remaining


def run_parallel_build(cli, args, workers, keep_workspaces, each_chapter, json_output, status_console):
    """Run a ``binder build`` request with the worktree runner.

    The request becomes one job per format, volume, and chapter, and each
    job builds in its own disposable git worktree of the working tree (see
    ``cli.core.parallel``). Formats may be comma-separated, several volume
    flags may be given, and ``--all`` selects every volume. Logs and output
    are collected under ``books/_build/parallel/<run-id>/``.

    Args:
        cli: ``MLSysBookCLI`` instance providing ``chapter_discovery`` and ``config_manager``.
        args: Build arguments with the parallel flags already removed.
        workers: Maximum number of builds running at once.
        keep_workspaces: Leave the worktrees on disk for inspection.
        each_chapter: Build every chapter of each selected volume on its own.
        json_output: Print a JSON summary on stdout.
        status_console: Console for progress output.

    Returns:
        True when every job succeeded.
    """
    try:
        from cli.core.parallel import new_run_id, plan_build_jobs, results_table, run_jobs
    except ImportError:
        from ..core.parallel import new_run_id, plan_build_jobs, results_table, run_jobs

    formats, volumes, chapter_words, extra_args, volume_pdf_args = [], [], [], [], []
    for arg in args:
        lower = arg.lower()
        volume_match = re.match(r"^(?:--|-)?vol(\d+)$", lower) or re.match(r"^-(\d+)$", lower)
        if lower and all(part in ("html", "pdf", "epub") for part in lower.split(",")):
            formats.extend(lower.split(","))
        elif volume_match:
            volumes.append(f"vol{volume_match.group(1)}")
        elif lower == "--all":
            volumes.extend(VOLUME_DIRS)
        elif lower in ("--skip-hygiene", "--skip-validate"):
            extra_args.append(lower)
        elif lower in ("--no-cover", "--print-marks"):
            volume_pdf_args.append(lower)
        elif lower == "--json":
            continue
        elif lower.startswith("-"):
            status_console.print(f"[red]❌ {_rich_escape(arg)} is not supported with --parallel[/red]")
            return False
        else:
            chapter_words.append(arg)
    chapters = [name.strip() for name in " ".join(chapter_words).split(",") if name.strip()]

    try:
        jobs = plan_build_jobs(
            cli.chapter_discovery, formats or ["html"], volumes, chapters,
            each_chapter=each_chapter, extra_args=extra_args, volume_pdf_args=volume_pdf_args,
        )
    except Exception as error:
        status_console.print(f"[red]❌ {_rich_escape(str(error))}[/red]")
        return False

    run_dir = cli.config_manager.book_dir / "_build" / "parallel" / new_run_id()
    status_console.print(
        f"[green]🏗️ {len(jobs)} build(s), up to {min(workers, len(jobs))} at a time, "
        f"each in its own worktree[/green]"
    )
    status_console.print(f"[dim]Logs and output: {run_dir}[/dim]")

    def started(job):
        """Print a dim line naming a parallel job as it starts."""
        status_console.print(f"[dim]▶ {_rich_escape(job.name)}[/dim]")

    def finished(result):
        """Print a pass or fail mark, job name, duration, and failure note."""
        mark = "[green]✓[/green]" if result.ok else "[red]✗[/red]"
        detail = "" if result.ok else f" [dim]{_rich_escape(result.note)}[/dim]"
        status_console.print(f"{mark} {_rich_escape(result.job.name)} ({result.seconds:.0f}s){detail}")

    started_at = time.time()
    try:
        results = run_jobs(
            cli.config_manager.book_dir.parent, jobs, run_dir, workers=workers,
            keep_workspaces=keep_workspaces, on_start=started, on_finish=finished,
        )
    except KeyboardInterrupt:
        status_console.print("[yellow]Parallel build interrupted; running builds were stopped.[/yellow]")
        return False

    status_console.print(results_table(results))
    ok = all(result.ok for result in results)
    if json_output:
        payload = {
            "success": ok,
            "elapsed_seconds": round(time.time() - started_at, 2),
            "run_dir": str(run_dir),
            "jobs": [result.to_dict() for result in results],
        }
        sys.stdout.write(json.dumps(payload, indent=2) + "\n")
        sys.stdout.flush()
    return ok


def handle_build_command(cli, args, *, active_console=None):
    """Handle the unified ``binder build`` command.

    Coordinates configuration activation, chapter resolution, rendering execution,
    and post-render validation. If ``--json`` is present, redirects diagnostic and
    progress output to stderr and emits a machine-readable JSON summary on stdout.

    Args:
        cli: ``MLSysBookCLI`` instance (or lightweight test double).
        args: CLI arguments passed after 'build'.
        active_console: Console instance for output (defaults to module ``console``).

    Returns:
        True if the build and all post-flight checks passed, False otherwise.
    """
    out_console = active_console if active_console is not None else console

    if args and args[0].lower() == "reset":
        out_console.print("[red]`binder build reset` was removed.[/red]")
        out_console.print("[yellow]Use: ./binder/binder reset <html|pdf|epub|all> [--vol1|--vol2|--vol3|--vol4][/yellow]")
        return False

    if args and args[0].lower() in ("figures", "diagrams"):
        sub = args[0].lower()
        out_console.print(
            f"[red]`binder build {sub}` is not available (figure contact-sheet generator was removed).[/red]"
        )
        out_console.print(
            "[yellow]Use: ./binder/binder render plots [--vol1..--vol4] "
            "or ./binder/binder layout chapter <name> --volN --aux <file>[/yellow]"
        )
        return False

    if "-h" in args or "--help" in args:
        out_console.print("Usage: ./binder/binder build [html|pdf|epub] [chapters] [--vol1|--vol2|--vol3|--vol4|--all] [--skip-hygiene] [--skip-validate] [--layout] [--no-cover] [--print-marks] [--json] [--parallel [N]] [--each-chapter] [--keep-workspaces]", markup=False)
        out_console.print("[dim]Build renders source artifacts. For PDF layout polish, add --layout to a full-volume PDF build.[/dim]")
        out_console.print("[dim]Examples:[/dim]")
        out_console.print("[dim]  ./binder/binder build[/dim]")
        out_console.print("[dim]  ./binder/binder build pdf[/dim]")
        out_console.print("[dim]  ./binder/binder build pdf intro,training --vol1[/dim]")
        out_console.print('[dim]  ./binder/binder build pdf "causal boundary" --vol4 --skip-validate  # isolated layout proof[/dim]')
        out_console.print("[dim]  ./binder/binder build html --all[/dim]")
        out_console.print("[dim]  ./binder/binder build epub --vol1[/dim]")
        out_console.print("[dim]  ./binder/binder build pdf --vol1 --layout       # render Vol I, then emit auto-layout plan[/dim]")
        out_console.print("[dim]  ./binder/binder build pdf --vol2 --layout       # render Vol II, then emit auto-layout plan[/dim]")
        out_console.print("[dim]  ./binder/binder build pdf --vol1               # include the cover; omit printer marks[/dim]")
        out_console.print("[dim]  ./binder/binder build pdf --vol1 --no-cover    # omit the designed cover[/dim]")
        out_console.print("[dim]  ./binder/binder build pdf --vol1 --print-marks # add printer camera/trim marks[/dim]")
        out_console.print("[dim]  ./binder/binder build epub --vol1 --skip-hygiene    # bypass pre-render hygiene check[/dim]")
        out_console.print("[dim]  ./binder/binder build epub --vol1 --skip-validate   # bypass post-render validation[/dim]")
        out_console.print("[dim]  ./binder/binder build pdf --vol1                  # runs pdftotext cross-ref scan after render[/dim]")
        out_console.print("[dim]  ./binder/binder build html intro --vol1 --json    # machine-readable build summary[/dim]")
        out_console.print("[dim]  ./binder/binder build pdf intro,training --vol1 --parallel    # each chapter in its own worktree[/dim]")
        out_console.print("[dim]  ./binder/binder build pdf --vol1 --each-chapter --parallel 4  # every chapter on its own, 4 at a time[/dim]")
        out_console.print("[dim]  ./binder/binder build html,pdf --all --parallel 4              # every volume and format at once[/dim]")
        out_console.print("[dim]Parallel builds run in disposable git worktrees of your working tree; logs and output land in books/_build/parallel/<run-id>/.[/dim]")
        out_console.print("[dim]Layout rule: --layout is accepted only for `build pdf --vol1..--vol4`; it runs the same planner as `binder layout --volN --no-build`.[/dim]")
        return True

    json_output = any(a.lower() == "--json" for a in args) if args else False
    status_console = Console(stderr=True) if json_output else out_console

    try:
        workers, keep_workspaces, each_chapter, args = cli._extract_parallel_options(args)
    except ValueError as error:
        status_console.print(f"[red]❌ {error}[/red]")
        return False
    if workers is not None:
        return cli._run_parallel_build(
            args, workers, keep_workspaces, each_chapter, json_output, status_console)

    def _emit_json(
        success: bool,
        fmt=None,
        vol=None,
        b_all=False,
        chs=None,
        elapsed=0.0,
        err_msg=None,
    ):
        """Emit a pure JSON summary to stdout without soft-wrap distortion."""
        result_payload = {
            "success": bool(success),
            "format": fmt,
            "volume": vol,
            "all": b_all,
            "chapters": chs,
            "elapsed_seconds": round(elapsed, 2),
            "log_path": str(getattr(cli.build_command, "_last_build_log", "")) or None,
        }
        if err_msg:
            result_payload["error"] = err_msg
        json_text = json.dumps(result_payload, indent=2)
        if out_console.file not in (sys.stdout, sys.__stdout__, sys.stderr, sys.__stderr__):
            out_console.print(json_text, soft_wrap=True, highlight=False)
        else:
            sys.stdout.write(json_text + "\n")
            sys.stdout.flush()

    if not json_output:
        cli.config_manager.show_active_config()

    format_type = None
    volume = None
    build_all = False
    chapters_arg = None
    skip_hygiene = False
    skip_validate = False
    layout_after = False
    no_cover = False
    print_marks = False

    try:
        (
            format_type,
            volume,
            build_all,
            chapters_arg,
            skip_hygiene,
            skip_validate,
            layout_after,
            no_cover,
            print_marks,
        ) = cli._parse_build_args(args)
    except ValueError as e:
        status_console.print(f"[red]❌ Invalid build arguments: {_rich_escape(str(e))}[/red]")
        status_console.print("[yellow]See: ./binder/binder build --help[/yellow]")
        if json_output:
            _emit_json(False, fmt=format_type, vol=volume, b_all=build_all, err_msg=str(e))
        return False

    chapter_list = [ch.strip() for ch in chapters_arg.split(",")] if chapters_arg else None

    if build_all and chapters_arg:
        status_console.print("[red]❌ Cannot combine explicit chapters with --all[/red]")
        status_console.print("[yellow]Build chapters one volume at a time: "
                             "./binder/binder build <fmt> <chapters> --volN[/yellow]")
        if json_output:
            _emit_json(
                False,
                fmt=format_type,
                vol=volume,
                b_all=True,
                chs=chapter_list,
                err_msg="Cannot combine explicit chapters with --all",
            )
        return False

    # Resolve the implicit whole-book target before validation and JSON
    # reporting. Chapter discovery still infers a volume from its query.
    if not volume and not build_all and not chapters_arg:
        volume = "vol1"

    if layout_after and (
        format_type != "pdf" or not volume or build_all or chapters_arg
    ):
        status_console.print(
            "[red]❌ `--layout` is supported for full-volume PDF builds only.[/red]"
        )
        status_console.print(
            "[yellow]Use: ./binder/binder build pdf --vol1..--vol4 --layout "
            "(e.g. ./binder/binder build pdf --vol1 --layout)[/yellow]"
        )
        if json_output:
            _emit_json(
                False,
                fmt=format_type,
                vol=volume,
                b_all=build_all,
                err_msg="`--layout` is supported for full-volume PDF builds only",
            )
        return False

    whole_volume_pdf = format_type == "pdf" and bool(volume or build_all) and not chapters_arg
    if no_cover and not whole_volume_pdf:
        status_console.print(
            "[yellow]⚠️ `--no-cover` is honored only for whole-volume PDF builds "
            "(--volN or --all).[/yellow]"
        )

    if print_marks and not whole_volume_pdf:
        status_console.print(
            "[yellow]⚠️ `--print-marks` is honored only for whole-volume PDF builds "
            "(--volN or --all).[/yellow]"
        )

    t0 = time.time()
    ok = False
    stdout_redirect = redirect_stdout(sys.stderr) if json_output else nullcontext()

    try:
        # Key the lock on the books directory, whose generated files collide,
        # so builds started from different working directories still contend.
        with build_lock(cli.config_manager.book_dir), stdout_redirect:
            if build_all:
                # Every volume in turn; --parallel runs them side by side instead.
                # build_volume announces each volume itself.
                ok = True
                for each_volume in VOLUME_DIRS:
                    ok = cli.build_command.build_volume(
                        each_volume,
                        format_type,
                        skip_hygiene=skip_hygiene,
                        skip_validate=skip_validate,
                        no_cover=no_cover,
                        print_marks=print_marks,
                    ) and ok
                    if getattr(cli.build_command, "interrupted", False):
                        # Ctrl-C stops the whole run, not just this volume.
                        status_console.print("[yellow]Interrupted; remaining volumes were not built.[/yellow]")
                        break
            elif volume and not chapters_arg:
                ok = cli.build_command.build_volume(
                    volume,
                    format_type,
                    skip_hygiene=skip_hygiene,
                    skip_validate=skip_validate,
                    no_cover=no_cover,
                    print_marks=print_marks,
                )
                if ok and layout_after:
                    ok = cli.layout_command.run([f"--{volume}", "--no-build"])
            elif volume and chapters_arg:
                status_console.print(f"[green]🏗️ Building {format_type.upper()} chapters in {volume}: {chapters_arg}[/green]")
                ok = cli.build_command.build_chapters_with_volume(chapter_list, format_type, volume, skip_hygiene=skip_hygiene, skip_validate=skip_validate)
            else:
                status_console.print(f"[green]🏗️ Building {format_type.upper()} chapter(s): {chapters_arg}[/green]")
                ok = cli.build_command.build_chapters(chapter_list, format_type, skip_hygiene=skip_hygiene, skip_validate=skip_validate)
    except Exception as e:
        detail = str(e) if isinstance(e, BuildInProgress) else describe_exception(e)
        status_console.print(f"[red]❌ Build error: {_rich_escape(detail)}[/red]")
        if json_output:
            _emit_json(
                False,
                fmt=format_type,
                vol=volume,
                b_all=build_all,
                chs=chapter_list,
                elapsed=time.time() - t0,
                err_msg=str(e),
            )
        return False

    if json_output:
        _emit_json(
            ok,
            fmt=format_type,
            vol=volume,
            b_all=build_all,
            chs=chapter_list,
            elapsed=time.time() - t0,
        )

    return ok
