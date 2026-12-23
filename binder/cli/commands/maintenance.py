"""
Maintenance commands for MLSysBook CLI.

Handles setup, switch, hello, about, and other maintenance operations.
"""

import argparse
import importlib.util
import json
import subprocess
from collections import defaultdict
from pathlib import Path
from typing import Optional

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from binder.cli.commands._footnotes import fix_footnotes
from binder.cli.commands._images import compress_images, large_images
from binder.cli.commands._section_ids import fix_section_ids
from binder.cli.core.cli_args import parse_exit_ok
from binder.cli.core.discovery import discover_volumes, format_volume_display_name
from binder.cli.core.project_config import load_project_config, resolve_volume_title

console = Console()


class MaintenanceCommand:
    """Handles maintenance operations for the MLSysBook."""

    def __init__(self, config_manager, chapter_discovery):
        """Initialize maintenance command.

        Args:
            config_manager: ConfigManager instance
            chapter_discovery: ChapterDiscovery instance
        """
        self.config_manager = config_manager
        self.chapter_discovery = chapter_discovery

    def switch_format(self, format_type: str) -> bool:
        """Switch active configuration format.

        Args:
            format_type: Format to switch to ('html', 'pdf', 'epub')

        Returns:
            True if switch succeeded, False otherwise
        """
        if format_type not in ["html", "pdf", "epub"]:
            console.print("[red]❌ Format must be 'html', 'pdf', or 'epub'[/red]")
            console.print("[yellow]💡 Available formats: html, pdf, epub[/yellow]")
            return False

        console.print(f"[blue]🔄 Switching to {format_type.upper()} configuration...[/blue]")

        try:
            # Write the active _quarto.yml
            config_name = self.config_manager.activate_config(format_type)
            console.print(f"[green]✅ Switched to {format_type.upper()} configuration[/green]")
            console.print(f"[dim]📄 Active config: {config_name}[/dim]")

            # Show current status
            self.config_manager.show_active_config()

            return True

        except Exception as e:
            console.print(f"[red]❌ Error switching format: {e}[/red]")
            return False

    def show_hello(self) -> bool:
        """Show welcome message and quick start guide."""
        # Banner
        banner = Panel(
            "[bold blue]📚 Welcome to MLSysBook CLI v2.0![/bold blue]\n"
            "[dim]⚡ Modular, maintainable, and fast[/dim]\n\n"
            "[green]🎯 Ready to build amazing ML systems content![/green]",
            title="👋 Hello!",
            border_style="cyan",
            padding=(1, 2)
        )
        console.print(banner)

        # Quick start table
        quick_table = Table(show_header=True, header_style="bold green", box=None)
        quick_table.add_column("Action", style="green", width=22)
        quick_table.add_column("Command", style="cyan", width=44)
        quick_table.add_column("Description", style="dim", width=32)

        quick_table.add_row("🚀 Get started", "./binder/binder help", "Show all available commands")
        quick_table.add_row("📋 List chapters", "./binder/binder list", "See all available chapters")
        quick_table.add_row("🏗️ Build a chapter", "./binder/binder build intro --vol1", "Build Volume I introduction")
        quick_table.add_row("🌐 Preview live", "./binder/binder preview vol1/01_introduction", "Start live development server")
        quick_table.add_row("🏥 Health check", "./binder/binder doctor", "Run comprehensive diagnostics")

        console.print(Panel(quick_table, title="🚀 Quick Start", border_style="green"))

        # Tips
        tips = Panel(
            "[bold magenta]💡 Pro Tips:[/bold magenta]\n"
            "• Use [cyan]./binder/binder build intro,system_paradigms --vol1[/cyan] to build multiple chapters\n"
            "• Use [cyan]./binder/binder preview[/cyan] for live development with hot reload\n"
            "• Use [cyan]./binder/binder doctor[/cyan] to check system health\n"
            "• Use [cyan]./binder/binder clean[/cyan] to clean up build artifacts",
            title="💡 Tips",
            border_style="magenta"
        )
        console.print(tips)

        return True

    def show_about(self) -> bool:
        """Show information about the MLSysBook project."""
        repo_root = getattr(self.config_manager, "root_dir", None)
        project_title = load_project_config(repo_root).project_title

        # Project info
        about_panel = Panel(
            f"[bold blue]📚 {project_title}[/bold blue]\n\n"
            "[white]A comprehensive textbook on engineering machine learning systems,[/white]\n"
            "[white]covering principles and practices for building AI solutions in real-world environments.[/white]\n\n"
            "[green]🎯 Author:[/green] Prof. Vijay Janapa Reddi (Harvard University)\n"
            "[green]🌐 Website:[/green] https://mlsysbook.ai\n"
            "[green]📖 Repository:[/green] https://github.com/harvard-edge/cs249r_book\n"
            "[green]⚡ CLI Version:[/green] v2.0 (Modular Architecture)",
            title=f"ℹ️ About {project_title}",
            border_style="blue",
            padding=(1, 2)
        )
        console.print(about_panel)

        # Statistics
        volumes = discover_volumes(self.config_manager.book_dir)
        chapters = self.chapter_discovery.get_all_chapters()
        stats_table = Table(show_header=True, header_style="bold blue", box=None)
        stats_table.add_column("Metric", style="blue", width=22)
        stats_table.add_column("Value", style="green", width=12)
        stats_table.add_column("Description", style="dim", width=52)

        stats_table.add_row("📚 Volumes", str(len(volumes)), "Discovered textbook volumes")
        for vol in volumes:
            vol_chapters = sum(1 for ch in chapters if ch.get("volume") == vol)
            vol_title = resolve_volume_title(vol, repo_root)
            stats_table.add_row(f"   • {vol}", str(vol_chapters), vol_title)
        stats_table.add_row("📄 Chapters", str(len(chapters)), "Total discovered chapters")
        stats_table.add_row("🏗️ Formats", "3", "HTML, PDF, EPUB supported")
        stats_table.add_row("🔧 Commands", "23", "Build, check, layout, bib, release, ...")
        stats_table.add_row("🏥 Doctor Categories", "7", "System, config, chapters, EPUB, artifacts, git, perms")

        console.print(Panel(stats_table, title="📊 Project Statistics", border_style="cyan"))

        # Architecture info
        arch_panel = Panel(
            "[bold magenta]🏗️ Modular CLI Architecture:[/bold magenta]\n\n"
            "[cyan]• ConfigManager & ChapterDiscovery:[/cyan] Quarto configs and four-volume discovery\n"
            "[cyan]• BuildCommand & PreviewCommand:[/cyan] HTML/PDF/EPUB builds, parallel worktrees, live preview\n"
            "[cyan]• ValidateCommand & FormatCommand:[/cyan] Check groups, pre-commit gates, and QMD formatters\n"
            "[cyan]• LayoutCommand & AuditCommand:[/cyan] PDF geometry diagnostics and per-chapter build audits\n"
            "[cyan]• BibCommand & NotationCommand:[/cyan] Shared bibliography pipeline and LaTeX macro registry\n"
            "[cyan]• ReleaseCommand & DoctorCommand:[/cyan] Release gate orchestration and environment diagnostics\n"
            "[cyan]• MaintenanceCommand & CleanCommand:[/cyan] Content fixes, setup, and artifact cleanup",
            title="🔧 Architecture",
            border_style="magenta"
        )
        console.print(arch_panel)

        return True

    def setup_environment(self) -> bool:
        """Setup development environment.

        Two-step onboarding:
          1. Install pre-commit hooks (activates the framework so every
             commit runs the hygiene / corpus-guard / formatting hooks
             declared in .pre-commit-config.yaml).
          2. Run the doctor health check to report state.

        Step 1 is the load-bearing bit: without it, the .pre-commit-
        config.yaml file is committed but never runs on contributor
        commits. Pre-commit-framework's `install` command writes a
        shim to .git/hooks/pre-commit that dispatches to the
        framework; if there was already a different hook there
        (e.g. a hand-installed script) pre-commit moves it aside
        with a `.legacy` suffix, so running this twice is safe.
        """
        console.print("[bold blue]🔧 MLSysBook Environment Setup[/bold blue]")
        console.print("[dim]Setting up your development environment...[/dim]\n")

        # --- Step 1: install pre-commit hooks ---------------------------
        console.print("[blue]🪝 Installing pre-commit hooks...[/blue]")
        hooks_ok = self._install_pre_commit_hooks()
        if hooks_ok:
            console.print(
                "[green]   ✅ Pre-commit framework active[/green] "
                "[dim](hooks in .pre-commit-config.yaml now run on every commit)[/dim]\n"
            )
        else:
            console.print(
                "[yellow]   ⚠️ Could not install pre-commit hooks automatically[/yellow]\n"
                "[dim]   Install manually with: pip install pre-commit && pre-commit install[/dim]\n"
            )

        # --- Step 2: run doctor health check ---------------------------
        console.print("[blue]🏥 Running health check...[/blue]")

        # Import and run doctor (avoiding circular imports)
        from binder.cli.commands.doctor import DoctorCommand
        doctor = DoctorCommand(self.config_manager, self.chapter_discovery)
        health_ok = doctor.run_health_check()

        overall_ok = hooks_ok and health_ok
        if overall_ok:
            console.print("\n[green]✅ Environment setup complete![/green]")
            console.print("[dim]💡 Your system is healthy and ready for development[/dim]")
        else:
            console.print("\n[yellow]⚠️ Environment setup completed with issues[/yellow]")
            console.print("[dim]💡 Please review the output above[/dim]")

        # Show next steps
        next_steps = Panel(
            "[bold green]🚀 Next Steps:[/bold green]\n\n"
            "1. [cyan]./binder/binder list[/cyan] - See all available chapters\n"
            "2. [cyan]./binder/binder build intro --vol1[/cyan] - Build your first chapter\n"
            "3. [cyan]./binder/binder preview vol1/01_introduction[/cyan] - Start live development\n"
            "4. [cyan]./binder/binder help[/cyan] - Explore all commands",
            title="🎯 Getting Started",
            border_style="green"
        )
        console.print(next_steps)

        return overall_ok

    def _install_pre_commit_hooks(self) -> bool:
        """Run `pre-commit install` from the repo root.

        Returns True on success, False on failure. Does not raise — a
        missing `pre-commit` binary or a non-git working tree both
        result in a clean False return so the caller can surface a
        helpful install hint rather than crashing mid-setup.
        """
        import shutil
        import subprocess

        repo_root = self.config_manager.book_dir.parent
        if not (repo_root / ".pre-commit-config.yaml").is_file():
            console.print(
                f"[yellow]   No .pre-commit-config.yaml at {repo_root}; skipping.[/yellow]"
            )
            return False

        if not shutil.which("pre-commit"):
            console.print(
                "[yellow]   `pre-commit` not on PATH.[/yellow] "
                "[dim]Install it with `pip install pre-commit`.[/dim]"
            )
            return False

        # pre-commit refuses to install when `core.hooksPath` is
        # explicitly set (even to the default), to avoid surprising a
        # contributor who configured a custom hooks directory. That
        # turns into a confusing error message for someone running
        # setup — detect the case and surface a one-liner fix.
        try:
            probe = subprocess.run(
                ["git", "config", "--get", "core.hooksPath"],
                cwd=repo_root, capture_output=True, text=True, timeout=5,
            )
            if probe.returncode == 0 and probe.stdout.strip():
                console.print(
                    "[yellow]   core.hooksPath is set in this clone "
                    f"({probe.stdout.strip()}).[/yellow]"
                )
                console.print(
                    "[dim]   pre-commit refuses to install over an explicit "
                    "hooksPath. Unset it with:[/dim]"
                )
                console.print(
                    "     [cyan]git config --unset core.hooksPath[/cyan]"
                )
                console.print(
                    "[dim]   Then re-run `./binder/binder setup`.[/dim]"
                )
                return False
        except (subprocess.TimeoutExpired, OSError):
            # Probe failure is non-fatal — fall through to the install
            # attempt, which will surface any real error itself.
            pass

        try:
            result = subprocess.run(
                ["pre-commit", "install"],
                cwd=repo_root,
                capture_output=True,
                text=True,
                timeout=30,
            )
        except (subprocess.TimeoutExpired, OSError) as e:
            console.print(f"[red]   pre-commit install failed: {e}[/red]")
            return False

        if result.returncode != 0:
            # Print the first line of stderr for diagnosis without flooding.
            msg = (result.stderr or result.stdout or "").strip().splitlines()
            if msg:
                console.print(f"[red]   pre-commit install error: {msg[0]}[/red]")
            return False

        # Capture the "pre-commit installed at .git/hooks/pre-commit" line
        # when present, so the user sees confirmation.
        for line in (result.stdout or "").splitlines():
            line = line.strip()
            if line:
                console.print(f"[dim]   {line}[/dim]")
        return True

    def run_namespace(self, args) -> bool:
        """Handle `binder maintain ...` namespace commands."""
        if not args or args == ["help"]:
            self._print_fix_help()
            return True

        parser = argparse.ArgumentParser(
            prog="binder fix",
            description="Fix and manage book content",
            add_help=True,
        )
        parser.add_argument("topic", nargs="?", choices=["glossary", "images", "repo-health", "headers", "footnotes", "bib"])
        parser.add_argument("action", nargs="?")
        discovered_vols = discover_volumes(self.config_manager.book_dir)
        for v in discovered_vols:
            parser.add_argument(f"--{v}", action="store_true", help=f"Scope to {format_volume_display_name(v)}")
        parser.add_argument("--path", default=None, help="File or directory path")
        parser.add_argument("-f", "--file", action="append", default=[], help="Image file to process (repeatable)")
        parser.add_argument("--all", action="store_true", help="Process all matching images")
        parser.add_argument("--apply", action="store_true", help="Apply changes in-place")
        parser.add_argument("--quality", type=int, default=85, help="Compression quality (1-100)")
        parser.add_argument("--preserve-dimensions", action="store_true", help="Do not resize images")
        parser.add_argument("--smart-compression", action="store_true", help="Try quality first, resize only if still too large")
        parser.add_argument("--min-size-mb", type=int, default=1, help="Minimum size for --all image scan")
        parser.add_argument("--json", action="store_true", help="Emit JSON output for repo-health")
        parser.add_argument("--force", action="store_true", help="Skip interactive confirmations")
        parser.add_argument("--dry-run", action="store_true", help="Preview changes without modifying files")
        parser.add_argument("--backup", action="store_true", help="Create backup files before changes")
        parser.add_argument("--check", action="store_true", help="Check without modifying")

        try:
            ns = parser.parse_args(args)
        except SystemExit as exc:
            return parse_exit_ok(exc)

        if not ns.topic:
            self._print_fix_help()
            return True

        selected_volume = None
        for v in discovered_vols:
            if getattr(ns, v, False):
                selected_volume = v
                break

        if ns.topic == "glossary":
            if ns.action not in (None, "paths"):
                console.print("[red]❌ Supported action: fix glossary paths[/red]")
                return False
            return self._maintain_glossary_paths(volume=selected_volume)

        if ns.topic == "images":
            if ns.action not in (None, "compress"):
                console.print("[red]❌ Supported action: fix images compress[/red]")
                return False
            files = list(ns.file)
            if ns.all:
                files.extend(large_images(self.config_manager, ns.min_size_mb))
                files = sorted(set(files))
            return compress_images(
                self.config_manager,
                files=files,
                quality=ns.quality,
                apply=ns.apply,
                preserve_dimensions=ns.preserve_dimensions,
                smart_compression=ns.smart_compression,
            )

        if ns.topic == "repo-health":
            if ns.action not in (None, "check"):
                console.print("[red]❌ Supported action: fix repo-health [check][/red]")
                return False
            return self._maintain_repo_health(min_size_mb=ns.min_size_mb, json_output=ns.json)

        if ns.topic == "headers":
            valid_actions = ("add", "repair", "list", "remove")
            if ns.action not in valid_actions:
                console.print(f"[red]❌ Supported actions: {', '.join(valid_actions)}[/red]")
                return False
            root = self._resolve_content_path(ns.path, volume=selected_volume)
            return fix_section_ids(
                root=root,
                action=ns.action,
                force=ns.force,
                dry_run=ns.dry_run,
                backup=ns.backup,
            )

        if ns.topic == "footnotes":
            valid_actions = ("cleanup", "reorganize", "remove")
            if ns.action not in valid_actions:
                console.print(f"[red]❌ Supported actions: {', '.join(valid_actions)}[/red]")
                return False
            root = self._resolve_content_path(ns.path, volume=selected_volume)
            return fix_footnotes(
                root=root,
                action=ns.action,
                dry_run=ns.dry_run,
                backup=ns.backup,
            )

        if ns.topic == "bib":
            valid_actions = (None, "sync", "build", "check")
            if ns.action not in valid_actions:
                console.print("[red]❌ Supported actions: sync, check[/red]")
                return False
            check_only = ns.action == "check" or getattr(ns, "check", False) or ns.dry_run
            return self._maintain_volume_bib(volume=selected_volume, check_only=check_only)

        return False

    def _print_fix_help(self) -> None:
        """Print the `binder fix` namespace reference."""
        table = Table(show_header=True, header_style="bold cyan", box=None)
        table.add_column("Topic", style="cyan", width=16)
        table.add_column("Actions", style="yellow", width=26)
        table.add_column("Description", style="white", width=40)
        table.add_row("glossary", "paths", "Repair glossary path references")
        table.add_row("images", "compress", "Compress selected or all large images")
        table.add_row("repo-health", "check", "Report oversized/generated repository files")
        table.add_row("headers", "add, repair, list, remove", "Manage section IDs")
        table.add_row("footnotes", "cleanup, reorganize, remove", "Repair footnote layout")
        table.add_row("bib", "sync, check", "Sync/check dedicated volume bib (when configured)")
        console.print(Panel(table, title="binder fix <topic> <action>", border_style="cyan"))
        console.print("[dim]Examples:[/dim]")
        console.print("  [cyan]./binder/binder fix headers add --vol1 --dry-run[/cyan]")
        console.print("  [cyan]./binder/binder fix headers repair --path books/vol1/08_training/08_training.qmd[/cyan]")
        console.print("  [cyan]./binder/binder fix images compress --all --smart-compression --apply[/cyan]")
        console.print("  [cyan]./binder/binder fix repo-health --json[/cyan]")
        console.print("  [cyan]./binder/binder fix footnotes cleanup --vol1 --dry-run[/cyan]")
        console.print("  [cyan]./binder/binder bib normalize[/cyan]  [dim]# maintain shared books/references.bib (all volumes)[/dim]")
        console.print()

    @staticmethod
    def _dedicated_bib_volumes(script: Path) -> tuple[str, ...]:
        """Return the tuple of volumes declaring a dedicated bibliography in ``build_volume_bib.py``."""
        if not script.is_file():
            return ()
        spec = importlib.util.spec_from_file_location("_binder_build_volume_bib", script)
        if spec is None or spec.loader is None:
            return ()
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return tuple(getattr(mod, "DEDICATED", ()))

    def _maintain_volume_bib(self, volume: Optional[str], check_only: bool = False) -> bool:
        """Build or check a dedicated volume bibliography via ``build_volume_bib.py``.

        Reads ``DEDICATED`` dynamically from ``build_volume_bib.py`` so volume
        support never drifts from the script. Volumes sharing the unified
        ``books/references.bib`` (symlinked to ``bibs/references.bib``) receive
        an informative message pointing to ``binder bib`` commands.

        Args:
            volume: Target volume identifier ('vol1'..'vol4'), or None for all dedicated volumes.
            check_only: If True, check freshness without rewriting the bibliography file.

        Returns:
            True if the check or synchronization succeeded (exit code 0), False otherwise.
        """
        import sys as _sys
        repo_root = Path(__file__).resolve().parents[3]
        script = repo_root / "binder" / "tools" / "scripts" / "structure" / "build_volume_bib.py"
        if not script.exists():
            console.print(f"[red]❌ Script not found: {script}[/red]")
            return False

        supported_vols = self._dedicated_bib_volumes(script)
        if not supported_vols:
            if volume:
                disp_name = format_volume_display_name(volume)
                lead = f"{disp_name} ({volume}) uses the shared bibliography"
            else:
                lead = "All volumes (vol1–vol4) share the unified bibliography"
            console.print(
                f"[yellow]ℹ️  {lead} (books/references.bib -> bibs/references.bib).\n"
                "No volume currently maintains a dedicated references-<vol>.bib file.\n"
                "Use `./binder/binder bib normalize` or `./binder/binder check bib` to maintain and validate it.[/yellow]"
            )
            return False

        if volume is not None and volume not in supported_vols:
            disp_name = format_volume_display_name(volume)
            console.print(
                f"[yellow]ℹ️  {disp_name} ({volume}) uses the shared bibliography (books/references.bib -> bibs/references.bib).\n"
                f"Dedicated bibliography maintenance applies only to volumes with isolated bibliographies ({', '.join(supported_vols)}).[/yellow]"
            )
            return False

        cmd = [_sys.executable, str(script)]
        if volume is not None:
            cmd.append(volume)
        if check_only:
            cmd.append("--check")
        action_name = "Checking" if check_only else "Synchronizing"
        disp_name = format_volume_display_name(volume) if volume else f"dedicated ({', '.join(supported_vols)})"
        scope_label = f" ({volume})" if volume else ""
        console.print(f"[blue]📚 {action_name} {disp_name} bibliography{scope_label}...[/blue]")
        res = subprocess.run(cmd, cwd=repo_root, capture_output=True, text=True)
        if res.stdout:
            console.print(res.stdout.strip())
        if res.stderr:
            console.print(f"[yellow]{res.stderr.strip()}[/yellow]")
        if res.returncode == 0:
            status_text = "is current" if check_only else "updated successfully"
            console.print(f"[green]✓ {disp_name} bibliography {status_text}[/green]")
            return True
        else:
            console.print(f"[red]✗ {disp_name} bibliography verification failed (exit code {res.returncode})[/red]")
            return False

    def _resolve_content_path(self, path_arg, volume: Optional[str] = None, **kwargs) -> Path:
        """Resolve content path from argument, volume name, or book directory.

        Args:
            path_arg: Explicit path passed by the user, if any.
            volume: Optional volume name (e.g., 'vol1', 'vol4').
            **kwargs: Additional volume name flags.

        Returns:
            Resolved absolute Path to the target content directory.
        """
        if path_arg:
            p = Path(path_arg)
            return p if p.is_absolute() else (Path.cwd() / p).resolve()
        base = self.config_manager.book_dir
        if volume and (base / volume).is_dir():
            return base / volume
        for k, v in kwargs.items():
            if v and (base / k).is_dir():
                return base / k
        return base

# ------------------------------------------------------------------
    # Footnote maintenance  (ported from footnote_cleanup.py)
    # ------------------------------------------------------------------


    def _maintain_glossary_paths(self, volume: str = None) -> bool:
        """Show the canonical glossary source files."""
        book_dir = self.config_manager.book_dir
        volumes = [volume] if volume else discover_volumes(book_dir)
        console.print("[bold]Glossary source of truth[/bold]")
        console.print("The book renders glossary content directly from the volume QMD files.")
        console.print("Glossary JSON generation has been retired to avoid stale parallel sources.\n")

        all_ok = True
        for vol in volumes:
            candidates = [
                book_dir / vol / "backmatter" / "glossary" / "glossary.qmd",
                book_dir / vol / "glossary" / "glossary.qmd",
            ]
            path = next((p for p in candidates if p.exists()), candidates[0])
            label = format_volume_display_name(vol)
            if path.exists():
                console.print(f"[green]✓[/green] {label}: {path}")
            else:
                console.print(f"[red]✗[/red] {label}: missing {path}")
                all_ok = False

        return all_ok


    def _maintain_repo_health(self, min_size_mb: int = 5, json_output: bool = False) -> bool:
        """Run repository health checks (non-destructive)."""
        repo_root = self.config_manager.root_dir

        def run(cmd):
            """Run a git command in the repo root; return (succeeded, stripped stdout or stderr)."""
            result = subprocess.run(cmd, cwd=repo_root, capture_output=True, text=True)
            return result.returncode == 0, result.stdout.strip() if result.stdout else result.stderr.strip()

        ok_repo, _ = run(["git", "rev-parse", "--git-dir"])
        if not ok_repo:
            console.print("[red]❌ Not a git repository[/red]")
            return False

        stats = {}
        ok_count, count_out = run(["git", "count-objects", "-vH"])
        if ok_count:
            for line in count_out.splitlines():
                if ":" in line:
                    key, value = line.split(":", 1)
                    stats[key.strip()] = value.strip()

        tracked_ok, tracked_out = run(["git", "ls-files"])
        tracked_files = [line for line in tracked_out.splitlines() if line] if tracked_ok else []

        min_bytes = min_size_mb * 1024 * 1024
        large_files = []
        for rel in tracked_files:
            abs_path = repo_root / rel
            if abs_path.exists() and abs_path.is_file():
                size = abs_path.stat().st_size
                if size >= min_bytes:
                    large_files.append({"path": rel, "size_mb": size / (1024 * 1024)})

        size_groups = defaultdict(list)
        for rel in tracked_files:
            abs_path = repo_root / rel
            if abs_path.exists() and abs_path.is_file():
                size = abs_path.stat().st_size
                if size > 1024:
                    size_groups[size].append(rel)
        duplicate_groups = [
            {"size_mb": size / (1024 * 1024), "count": len(paths), "files": paths}
            for size, paths in size_groups.items()
            if len(paths) > 1
        ]
        duplicate_groups.sort(key=lambda item: item["size_mb"], reverse=True)

        payload = {
            "repo": str(repo_root),
            "stats": stats,
            "large_files_count": len(large_files),
            "large_files": sorted(large_files, key=lambda x: x["size_mb"], reverse=True)[:25],
            "duplicate_groups_count": len(duplicate_groups),
            "duplicate_groups": duplicate_groups[:15],
        }

        if json_output:
            print(json.dumps(payload, indent=2))
            return True

        stat_table = Table(show_header=True, header_style="bold cyan", box=None, title="Repository Stats")
        stat_table.add_column("Metric", style="cyan")
        stat_table.add_column("Value", style="white")
        for key in ("count", "size", "in-pack", "size-pack", "packs"):
            if key in stats:
                stat_table.add_row(key, stats[key])
        console.print(stat_table)

        console.print(f"[yellow]Large tracked files >={min_size_mb}MB:[/yellow] {len(large_files)}")
        if large_files:
            large_table = Table(show_header=True, header_style="bold yellow", box=None)
            large_table.add_column("Path", style="white")
            large_table.add_column("Size (MB)", style="yellow")
            for item in sorted(large_files, key=lambda x: x["size_mb"], reverse=True)[:10]:
                large_table.add_row(item["path"], f"{item['size_mb']:.2f}")
            console.print(large_table)

        console.print(f"[yellow]Potential duplicate groups (size heuristic):[/yellow] {len(duplicate_groups)}")
        if duplicate_groups:
            dup_table = Table(show_header=True, header_style="bold magenta", box=None)
            dup_table.add_column("Size (MB)", style="magenta")
            dup_table.add_column("Count", style="white")
            dup_table.add_column("Sample Files", style="dim")
            for item in duplicate_groups[:10]:
                sample = ", ".join(item["files"][:3])
                if len(item["files"]) > 3:
                    sample += f" (+{len(item['files']) - 3} more)"
                dup_table.add_row(f"{item['size_mb']:.2f}", str(item["count"]), sample)
            console.print(dup_table)

        return True
