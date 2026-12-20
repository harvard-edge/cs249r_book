#!/usr/bin/env python3
"""
MLSysBook CLI - Modular Entry Point

A refactored, modular command-line interface for building, previewing,
and managing the Machine Learning Systems textbook.
"""

import importlib
import os
import re
import sys
from pathlib import Path
from rich.console import Console
from rich.markup import escape as _rich_escape
from rich.table import Table
from rich.panel import Panel
from rich.text import Text

if __package__ in (None, ""):
    _cli_dir = Path(__file__).resolve().parent
    _shadow_dirs = {str(_cli_dir), str(_cli_dir.parent)}
    sys.path[:] = [p for p in sys.path if p not in _shadow_dirs]
    _repo_root = str(_cli_dir.parent.parent)
    if _repo_root not in sys.path:
        sys.path.insert(0, _repo_root)

from binder.cli.core.config import ConfigManager
from binder.cli.core.discovery import ChapterDiscovery
from binder.cli.core.errors import describe_exception, print_traceback

console = Console()


def _configure_texinputs(repo_root: Path | None = None) -> None:
    """Expose reusable TikZ figure assets to TeX via ``TEXINPUTS`` (idempotent)."""
    if repo_root is not None:
        assets = Path(repo_root).resolve() / "books" / "assets" / "tikz"
    else:
        default_assets = Path(__file__).resolve().parents[2] / "books" / "assets" / "tikz"
        assets = default_assets
        if not assets.is_dir():
            cwd = Path.cwd().resolve()
            for candidate in (cwd, *cwd.parents):
                candidate_assets = candidate / "books" / "assets" / "tikz"
                if candidate_assets.is_dir():
                    assets = candidate_assets
                    break
    entry = f"{assets}//"
    existing = os.environ.get("TEXINPUTS", "")
    parts = existing.split(os.pathsep) if existing else []
    if entry in parts:
        return
    # When TEXINPUTS is unset the trailing separator retains TeX's defaults.
    os.environ["TEXINPUTS"] = f"{entry}{os.pathsep}{existing}"


def _cmd(text: str) -> str:
    """Escape command examples before rendering in Rich tables."""
    return _rich_escape(text)


def _load_command_attr(module_name: str, attr_name: str):
    """Lazily import *attr_name* from ``binder.cli.commands.<module_name>``."""
    mod = importlib.import_module(f"binder.cli.commands.{module_name}")
    return getattr(mod, attr_name)


def _lazy_command(cache_attr: str, module_name: str, class_name: str, *, mode: str = "standard"):
    """Return a lazy, test-assignable property backed by *cache_attr*."""

    def getter(self):
        cmd = getattr(self, cache_attr, None)
        if cmd is None:
            cls = _load_command_attr(module_name, class_name)
            if mode == "build":
                cmd = cls(
                    self.config_manager,
                    self.chapter_discovery,
                    verbose=getattr(self, "verbose", False),
                    open_after=getattr(self, "open_after", False),
                )
            elif mode == "debug":
                cmd = cls(
                    self.config_manager,
                    self.chapter_discovery,
                    verbose=getattr(self, "verbose", False),
                )
            elif mode == "reset":
                cmd = cls(self.build_command)
            else:
                cmd = cls(self.config_manager, self.chapter_discovery)
            setattr(self, cache_attr, cmd)
        return cmd

    def setter(self, value):
        setattr(self, cache_attr, value)

    def deleter(self):
        if hasattr(self, cache_attr):
            delattr(self, cache_attr)

    return property(getter, setter, deleter)


class MLSysBookCLI:
    """Main CLI application class."""

    build_command = _lazy_command("_build_command", "build", "BuildCommand", mode="build")
    preview_command = _lazy_command("_preview_command", "preview", "PreviewCommand")
    doctor_command = _lazy_command("_doctor_command", "doctor", "DoctorCommand")
    clean_command = _lazy_command("_clean_command", "clean", "CleanCommand")
    maintenance_command = _lazy_command("_maintenance_command", "maintenance", "MaintenanceCommand")
    debug_command = _lazy_command("_debug_command", "debug", "DebugCommand", mode="debug")
    validate_command = _lazy_command("_validate_command", "validate", "ValidateCommand")
    format_command = _lazy_command("_format_command", "formatting", "FormatCommand")
    info_command = _lazy_command("_info_command", "info", "InfoCommand")
    bib_command = _lazy_command("_bib_command", "bib", "BibCommand")
    render_command = _lazy_command("_render_command", "render", "RenderCommand")
    headings_command = _lazy_command("_headings_command", "headings", "HeadingsCommand")
    layout_command = _lazy_command("_layout_command", "layout", "LayoutCommand")
    audit_command = _lazy_command("_audit_command", "audit", "AuditCommand")
    reset_command = _lazy_command("_reset_command", "reset", "ResetCommand", mode="reset")
    release_command = _lazy_command("_release_command", "release", "ReleaseCommand")

    def __init__(self, verbose: bool = False, open_after: bool = False):
        """Initialize the CLI with core configuration and lazy command properties.

        Args:
            verbose: If True, stream build output in real-time
            open_after: If True, open build output after successful build
        """
        self.verbose = verbose
        self.open_after = open_after

        # Initialize core components
        self.config_manager = ConfigManager(Path.cwd())
        self.root_dir = self.config_manager.root_dir
        self.chapter_discovery = ChapterDiscovery(self.config_manager.book_dir)

        # Command handlers are instantiated lazily on first property access.
        self._build_command = None
        self._preview_command = None
        self._doctor_command = None
        self._clean_command = None
        self._maintenance_command = None
        self._debug_command = None
        self._validate_command = None
        self._format_command = None
        self._info_command = None
        self._bib_command = None
        self._render_command = None
        self._headings_command = None
        self._layout_command = None
        self._audit_command = None
        self._reset_command = None
        self._release_command = None

    def show_banner(self):
        """Display the CLI banner."""
        banner = Panel(
            "[bold blue]📚 MLSysBook CLI (binder)[/bold blue]\n"
            "[dim]Build, preview, and check the textbook. "
            "Each command group takes `help`, e.g. ./binder/binder check help[/dim]",
            border_style="cyan"
        )
        console.print(banner)

    def show_help(self):
        """Display help information."""
        self.show_banner()

        # Fast Chapter Commands
        fast_table = Table(show_header=True, header_style="bold green", box=None)
        fast_table.add_column("Command", style="green", width=35)
        fast_table.add_column("Description", style="white", width=30)
        fast_table.add_column("Example", style="dim", width=30)

        fast_table.add_row(_cmd("build [fmt] [chapter[,ch2,...]]"), "Build HTML/PDF/EPUB by format", _cmd("./binder/binder build pdf intro --vol1"))
        fast_table.add_row(_cmd("build <fmt> <ch1,ch2> --volN --parallel [N]"), "Build chapters side by side in worktrees", _cmd("./binder/binder build pdf intro,training --vol1 --parallel"))
        fast_table.add_row(_cmd("build <fmt> --volN --each-chapter --parallel [N]"), "Build every chapter on its own", _cmd("./binder/binder build pdf --vol1 --each-chapter --parallel 4"))
        fast_table.add_row(_cmd("preview [chapter[,ch2,...]]"), "Start live dev server with hot reload", _cmd("./binder/binder preview vol1/01_introduction"))

        # Volume Commands
        vol_table = Table(show_header=True, header_style="bold magenta", box=None)
        vol_table.add_column("Command", style="magenta", width=35)
        vol_table.add_column("Description", style="white", width=30)
        vol_table.add_column("Example", style="dim", width=30)

        vol_table.add_row(_cmd("build html --vol1..--vol4"), "Build a volume website (I–IV)", _cmd("./binder/binder build html --vol1"))
        vol_table.add_row(_cmd("build pdf --vol1..--vol4"), "Build a volume as PDF (I–IV)", _cmd("./binder/binder build pdf --vol1"))
        vol_table.add_row(_cmd("build pdf --volN --no-cover"), "Omit the designed PDF cover", _cmd("./binder/binder build pdf --vol1 --no-cover"))
        vol_table.add_row(_cmd("build pdf --volN --print-marks"), "Add printer camera/trim marks", _cmd("./binder/binder build pdf --vol1 --print-marks"))
        vol_table.add_row(_cmd("build pdf --volN --layout"), "Build volume PDF, then plan layout fixes", _cmd("./binder/binder build pdf --vol1 --layout"))
        vol_table.add_row(_cmd("build epub --vol1..--vol4"), "Build a volume as EPUB (I–IV)", _cmd("./binder/binder build epub --vol1"))
        vol_table.add_row(_cmd("list --vol1..--vol4"), "List chapters in a volume (I–IV)", _cmd("./binder/binder list --vol1"))

        # Full Book Commands
        full_table = Table(show_header=True, header_style="bold blue", box=None)
        full_table.add_column("Command", style="blue", width=35)
        full_table.add_column("Description", style="white", width=30)
        full_table.add_column("Example", style="dim", width=30)

        full_table.add_row(_cmd("build"), "Build entire book as static HTML", _cmd("./binder/binder build"))
        full_table.add_row(_cmd("build html --all"), "Build every volume website, in turn", _cmd("./binder/binder build html --all"))
        full_table.add_row(_cmd("preview"), "Start live dev server for entire book", _cmd("./binder/binder preview"))
        full_table.add_row(_cmd("build pdf --all"), "Build every volume PDF, in turn", _cmd("./binder/binder build pdf --all"))
        full_table.add_row(_cmd("build epub --all"), "Build every volume EPUB, in turn", _cmd("./binder/binder build epub --all"))
        full_table.add_row(_cmd("build <fmt,...> --all --parallel [N]"), "Build volumes and formats side by side", _cmd("./binder/binder build html,pdf --all --parallel 4"))

        # Quality Commands
        quality_table = Table(show_header=True, header_style="bold yellow", box=None)
        quality_table.add_column("Command", style="yellow", width=38)
        quality_table.add_column("Description", style="white", width=30)
        quality_table.add_column("Example", style="dim", width=28)

        quality_table.add_row(_cmd("check <group> [--scope ...]"), "Run validation checks", _cmd("./binder/binder check refs"))
        quality_table.add_row(_cmd("check all"), "Run all validation checks", _cmd("./binder/binder check all --vol1"))
        quality_table.add_row(_cmd("check spelling"), "Spell check prose and TikZ", _cmd("./binder/binder check spelling"))
        quality_table.add_row(_cmd("check pdf --vol1..--vol4"), "Verify built PDF cross-refs", _cmd("./binder/binder check pdf --vol1"))
        quality_table.add_row(_cmd("check registry"), "Registry migration gates", _cmd("./binder/binder check registry"))
        quality_table.add_row(_cmd("audit chapter-pdf|html"), "Per-chapter build audit ledger", _cmd("./binder/binder audit chapter-pdf --vol1 training"))
        quality_table.add_row(_cmd("release [--vol1|--vol2|--vol3|--vol4]"), "Run release gate and emit structured report", _cmd("./binder/binder release --dry-run --json"))
        quality_table.add_row(_cmd("fix <topic> <action>"), "Fix/manage content", _cmd("./binder/binder fix headers add"))
        quality_table.add_row(_cmd("format <target>"), "Auto-format content", _cmd("./binder/binder format tables"))
        quality_table.add_row(_cmd("concepts build|check|refresh"), "Generate and validate chapter concept maps", _cmd("./binder/binder concepts build --vol1"))
        quality_table.add_row(_cmd("info stats [--by-chapter]"), "Book statistics (words, figs, ...)", _cmd("./binder/binder info stats --vol1"))
        quality_table.add_row(_cmd("info figures [--format csv]"), "Extract figure list", _cmd("./binder/binder info figures --vol1"))
        quality_table.add_row(_cmd("info concepts|headers|acronyms"), "Extract concepts, headers, acronyms", _cmd("./binder/binder info concepts --vol1"))
        quality_table.add_row(_cmd("bib mechanical|normalize|sync"), "Bibliography management", _cmd("./binder/binder bib sync --vol1"))
        quality_table.add_row(_cmd("headings check|dry-run|apply"), "Audit/fix heading capitalization", _cmd("./binder/binder headings check --vol1"))
        quality_table.add_row(_cmd("notation report|find|verify"), "Notation registry & concordance tools", _cmd('./binder/binder notation find "bandwidth"'))
        quality_table.add_row(_cmd("render plots [--vol1|chapter]"), "Render matplotlib plots to PNG gallery", _cmd("./binder/binder render plots --vol1"))
        quality_table.add_row(_cmd("layout --vol1..--vol4"), "Build/reuse PDF and emit auto-layout plan", _cmd("./binder/binder layout --vol1 --no-build"))
        quality_table.add_row(_cmd("layout chapter <name> --volN --aux <file>"), "Mapped isolated PDF component", _cmd("./binder/binder layout chapter ml_lifecycle --vol1 --aux full.aux"))
        quality_table.add_row(_cmd("layout check <pdf> [--threshold]"), "Flag PDF pages with excessive bottom whitespace", _cmd("./binder/binder layout check book.pdf"))
        quality_table.add_row(_cmd("layout tables --vol1..--vol4"), "Render table-only PDF audit/contact sheets", _cmd("./binder/binder layout tables --vol2"))

        # Management Commands
        mgmt_table = Table(show_header=True, header_style="bold blue", box=None)
        mgmt_table.add_column("Command", style="green", width=38)
        mgmt_table.add_column("Description", style="white", width=30)
        mgmt_table.add_column("Example", style="dim", width=28)

        mgmt_table.add_row(_cmd("debug <fmt> --volN [--parallel N]"), "Find failing chapter + section", _cmd("./binder/binder debug pdf --vol1 --parallel 4"))
        mgmt_table.add_row(_cmd("reset <fmt|all> [--vol1|--vol2|--vol3|--vol4]"), "Reset build YAML configs", _cmd("./binder/binder reset pdf --vol1"))
        mgmt_table.add_row(_cmd("clean [html|pdf|epub|artifacts]"), "Clean generated artifacts", _cmd("./binder/binder clean artifacts"))
        mgmt_table.add_row(_cmd("switch <format>"), "Switch active config", _cmd("./binder/binder switch pdf"))
        mgmt_table.add_row(_cmd("list"), "List available chapters", _cmd("./binder/binder list"))
        mgmt_table.add_row(_cmd("status"), "Show current config status", _cmd("./binder/binder status"))
        mgmt_table.add_row(_cmd("doctor"), "Run comprehensive health check", _cmd("./binder/binder doctor"))
        mgmt_table.add_row(_cmd("setup"), "Setup development environment", _cmd("./binder/binder setup"))
        mgmt_table.add_row(_cmd("help"), "Show this help", _cmd("./binder/binder help"))

        # Display tables
        console.print(Panel(fast_table, title="⚡ Fast Chapter Commands", border_style="green"))
        console.print(Panel(vol_table, title="📖 Volume Commands", border_style="magenta"))
        console.print(Panel(full_table, title="📚 Full Book Commands", border_style="blue"))
        console.print(Panel(quality_table, title="✅ Quality & Formatting", border_style="yellow"))
        console.print(Panel(mgmt_table, title="🔧 Management", border_style="cyan"))

        # Pro Tips
        examples = Text()
        examples.append("Examples:\n", style="bold magenta")
        examples.append("  ./binder/binder build pdf --vol1 ", style="cyan")
        examples.append("# Build Volume I as PDF\n", style="dim")
        examples.append("  ./binder/binder build pdf --vol2 ", style="cyan")
        examples.append("# Build Volume II as PDF\n", style="dim")
        examples.append("  ./binder/binder build pdf vol1/intro ", style="cyan")
        examples.append("# Build specific chapter (disambiguate with vol prefix)\n", style="dim")
        examples.append("  ./binder/binder build pdf --all ", style="cyan")
        examples.append("# Build every volume as PDF, one after another\n", style="dim")
        examples.append("  ./binder/binder build pdf --all --parallel 4 ", style="cyan")
        examples.append("# Build every volume at once, each in its own worktree\n", style="dim")
        examples.append("  ./binder/binder list --vol1 ", style="cyan")
        examples.append("# List only Volume I chapters\n", style="dim")

        console.print(Panel(examples, title="💡 Pro Tips", border_style="magenta"))

        # Global Options
        options_text = Text()
        options_text.append("🔧 Global Options:\n", style="bold yellow")
        options_text.append("  -v, --verbose  ", style="yellow")
        options_text.append("Stream build output in real-time\n", style="dim")
        options_text.append("  -o, --open     ", style="yellow")
        options_text.append("Open output after successful build\n", style="dim")
        options_text.append("  Example: ", style="dim")
        options_text.append("./binder/binder build pdf --vol1 -v -o", style="cyan")

        console.print(Panel(options_text, title="⚙️ Options", border_style="yellow"))

    def _parse_build_args(self, args):
        """Parse ``binder build`` arguments into format, scope, and target components."""
        return _load_command_attr("build", "parse_build_args")(args)

    @staticmethod
    def _extract_parallel_options(args):
        """Separate parallel-build flags from the rest of a ``build`` or ``debug`` argument list."""
        return _load_command_attr("build", "extract_parallel_options")(args)

    def _run_parallel_build(self, args, workers, keep_workspaces, each_chapter, json_output, status_console):
        """Run a ``binder build`` request with the worktree runner."""
        return _load_command_attr("build", "run_parallel_build")(
            self, args, workers, keep_workspaces, each_chapter, json_output, status_console
        )

    def handle_build_command(self, args):
        """Handle the unified build command."""
        return _load_command_attr("build", "handle_build_command")(
            self, args, active_console=console
        )

    def handle_preview_command(self, args):
        """Handle preview command to launch Quarto live dev server with hot reload.

        Args:
            args: CLI arguments (optional single chapter specification).

        Returns:
            True if dev server exited cleanly, False on error.
        """
        if args and args[0].lower() in ("help", "-h", "--help"):
            console.print("Usage: ./binder/binder preview [chapter]", markup=False)
            console.print("[dim]Examples:[/dim]")
            console.print("[dim]  ./binder/binder preview[/dim]")
            console.print("[dim]  ./binder/binder preview vol1/08_training[/dim]")
            return True

        self.config_manager.show_active_config()

        if len(args) < 1:
            # No target specified - preview entire book
            console.print("[blue]🌐 Starting preview for entire book...[/blue]")
            return self.preview_command.preview_full("html")
        else:
            # Chapter specified
            chapter = args[0]
            if ',' in chapter:
                console.print("[yellow]⚠️ Preview only supports single chapters, not multiple[/yellow]")
                console.print("[dim]💡 Use the first chapter from your list[/dim]")
                chapter = chapter.split(',')[0].strip()

            console.print(f"[blue]🌐 Starting preview for chapter: {chapter}[/blue]")
            return self.preview_command.preview_chapter(chapter)

    def handle_doctor_command(self, args):
        """Handle doctor health check command to verify dependencies and configuration.

        Args:
            args: CLI arguments.

        Returns:
            True if all required health checks passed, False otherwise.
        """
        if args and args[0].lower() in ("help", "-h", "--help"):
            console.print("Usage: ./binder/binder doctor", markup=False)
            console.print("[dim]Run comprehensive local tooling and repository health checks.[/dim]")
            return True
        return self.doctor_command.run_health_check()

    def handle_clean_command(self, args):
        """Handle clean command to remove generated build artifacts and caches.

        Args:
            args: Target format or scope ('html', 'pdf', 'epub', 'artifacts', 'workspaces', or empty for all).

        Returns:
            True on successful cleanup, False on error.
        """
        if args and args[0].lower() in ("help", "-h", "--help"):
            self.clean_command.print_help()
            return True
        if len(args) > 0:
            target = args[0].lower()
            if target in ["html", "pdf", "epub"]:
                return self.clean_command.clean_format(target)
            elif target == "artifacts":
                return self.clean_command.clean_artifacts()
            elif target == "workspaces":
                return self.clean_command.clean_workspaces()
            else:
                console.print(f"[red]❌ Unknown clean target: {target}[/red]")
                console.print("[yellow]💡 Available: html, pdf, epub, artifacts, workspaces[/yellow]")
                return False
        else:
            # Clean all
            return self.clean_command.clean_all()

    def handle_switch_command(self, args):
        """Handle switch command to swap active _quarto.yml and index.qmd configuration.

        Args:
            args: Target format ('html', 'pdf', 'epub').

        Returns:
            True on successful switch, False on error.
        """
        if args and args[0].lower() in ("help", "-h", "--help"):
            console.print("Usage: ./binder/binder switch <html|pdf|epub>", markup=False)
            return True
        if len(args) < 1:
            console.print("[red]❌ Usage: ./binder/binder switch <format>[/red]")
            console.print("[yellow]💡 Available formats: html, pdf, epub[/yellow]")
            return False

        format_type = args[0].lower()
        return self.maintenance_command.switch_format(format_type)

    def handle_setup_command(self, args):
        """Handle setup command to configure development environment and hooks.

        Args:
            args: CLI arguments.

        Returns:
            True on success, False on error.
        """
        if args and args[0].lower() in ("help", "-h", "--help"):
            console.print("Usage: ./binder/binder setup", markup=False)
            console.print("[dim]Install/setup local development dependencies and pre-commit hooks.[/dim]")
            return True
        return self.maintenance_command.setup_environment()

    def handle_hello_command(self, args):
        """Handle hello command.

        Args:
            args: CLI arguments.

        Returns:
            True.
        """
        return self.maintenance_command.show_hello()

    def handle_about_command(self, args):
        """Handle about command.

        Args:
            args: CLI arguments.

        Returns:
            True.
        """
        return self.maintenance_command.show_about()

    def handle_audit_command(self, args):
        """Handle audit command group for chapter-level build audits.

        Args:
            args: CLI arguments passed to AuditCommand.

        Returns:
            True if audit checks passed, False otherwise.
        """
        return self.audit_command.run(args)

    def handle_check_command(self, args):
        """Handle check (validation) command group.

        Args:
            args: CLI arguments passed to ValidateCommand.

        Returns:
            True if validation checks passed, False otherwise.
        """
        return self.validate_command.run(args)

    def handle_notation_command(self, args):
        """Notation tools: report, find, verify, concordance, assign, apply (binder/cli/checks/notation_strict.py).

        ./binder/binder notation report <files>        raw symbols per section, with candidates
        ./binder/binder notation report --json <files> the same as a work package
        ./binder/binder notation find "link bandwidth" search the registry by meaning
        ./binder/binder notation verify <REF> <files>  prove rendering is unchanged since REF
        ./binder/binder notation assign <glossary.json> <file>   exact edits from a chapter glossary
        ./binder/binder notation concordance <Macro> [--json]  every use of one macro, in context
        ./binder/binder notation apply <assignments.json> <file>
        """
        from binder.cli.checks import notation_strict as ns
        if not args or args[0] in ("help", "--help", "-h"):
            console.print(self.handle_notation_command.__doc__, markup=False)
            return True
        sub, rest = args[0], args[1:]
        if sub == "report":
            return ns.main(rest) == 0
        if sub == "find":
            return ns.main(["--find", " ".join(rest)]) == 0
        if sub == "verify" and rest:
            return ns.main(["--verify-rendering", rest[0], *rest[1:]]) == 0
        if sub == "concordance" and rest:
            return ns.main(["--concordance", *rest]) == 0
        if sub == "assign" and len(rest) == 2:
            return ns.main(["--assign", rest[0], rest[1]]) == 0
        if sub == "apply" and len(rest) == 2:
            return ns.main(["--apply", rest[0], rest[1]]) == 0
        if sub in ("report", "find", "verify", "concordance", "assign", "apply"):
            console.print(f"[red]❌ binder notation {_rich_escape(sub)}: wrong number of arguments[/red]")
        else:
            console.print(f"[red]❌ Unknown notation subcommand: {_rich_escape(sub)}[/red]")
        console.print(self.handle_notation_command.__doc__, markup=False)
        return False

    def handle_fix_command(self, args):
        """Handle fix (maintenance) namespace command.

        Args:
            args: CLI arguments passed to MaintenanceCommand.

        Returns:
            True if fix operations succeeded, False otherwise.
        """
        return self.maintenance_command.run_namespace(args)

    def handle_format_command(self, args):
        """Handle format command group for automated content formatting.

        Args:
            args: CLI arguments passed to FormatCommand.

        Returns:
            True on success, False on error.
        """
        return self.format_command.run(args)

    def handle_info_command(self, args):
        """Handle info command group (statistics, figures, concepts, acronyms).

        Args:
            args: CLI arguments passed to InfoCommand.

        Returns:
            True on success, False on error.
        """
        return self.info_command.run(args)

    def handle_bib_command(self, args):
        """Handle bib command group for bibliography management and verification.

        Args:
            args: CLI arguments passed to BibCommand.

        Returns:
            True on success, False on error.
        """
        return self.bib_command.run(args)

    def handle_render_command(self, args):
        """Handle render command group for figure and plot generation.

        Args:
            args: CLI arguments passed to RenderCommand.

        Returns:
            True on success, False on error.
        """
        return self.render_command.run(args)

    def handle_headings_command(self, args):
        """Handle headings command group for header formatting and capitalization.

        Args:
            args: CLI arguments passed to HeadingsCommand.

        Returns:
            True on success, False on error.
        """
        return self.headings_command.run(args)

    def handle_layout_command(self, args):
        """Handle layout command group for PDF layout analysis and geometry checks.

        Args:
            args: CLI arguments passed to LayoutCommand.

        Returns:
            True on success, False on error.
        """
        return self.layout_command.run(args)

    def handle_reset_command(self, args):
        """Handle reset command group to restore pristine YAML configuration files.

        Args:
            args: CLI arguments passed to ResetCommand.

        Returns:
            True on success, False on error.
        """
        return self.reset_command.run(args)

    def handle_release_command(self, args):
        """Handle release orchestration and release gate execution.

        Args:
            args: CLI arguments passed to ReleaseCommand.

        Returns:
            True on successful release verification, False otherwise.
        """
        return self.release_command.run(args)


    def handle_debug_command(self, args):
        """Handle debug command for pinpointing failing chapters and sections.

        Args:
            args: CLI arguments specifying format, volume, and optional chapter.

        Returns:
            True if debug run completed successfully, False otherwise.

        Usage:
            ./binder/binder debug pdf --vol1
            ./binder/binder debug pdf --vol1 --parallel 4
            ./binder/binder debug html --vol2 --chapter training
        """
        if args and args[0].lower() in ("help", "-h", "--help"):
            console.print("Usage: ./binder/binder debug <pdf|html|epub> --volN [--chapter <name>] [--parallel [N]] [--keep-workspaces]", markup=False)
            console.print("[dim]Builds each chapter on its own, then bisects failing chapters section by section. "
                          "Every build runs in a disposable git worktree, so your files are never edited.[/dim]")
            console.print("[dim]Examples:[/dim]")
            console.print("[dim]  ./binder/binder debug pdf --vol1[/dim]")
            console.print("[dim]  ./binder/binder debug pdf --vol1 --parallel 4[/dim]")
            console.print("[dim]  ./binder/binder debug html --vol2 --chapter training[/dim]")
            return True

        try:
            workers, keep_workspaces, each_chapter, args = self._extract_parallel_options(args)
        except ValueError as error:
            console.print(f"[red]❌ {_rich_escape(str(error))}[/red]")
            return False
        if each_chapter:
            console.print("[red]❌ --each-chapter belongs to `binder build`; debug always scans every chapter.[/red]")
            return False

        usage = "Usage: ./binder/binder debug <pdf|html|epub> --volN [--chapter <name>] [--parallel [N]] [--keep-workspaces]"
        format_type = None
        volume = None
        chapter = None

        i = 0
        while i < len(args):
            arg = args[i]
            m_vol = re.match(r"^--?(vol\d+)$", arg.lower())
            if m_vol:
                volume = m_vol.group(1)
            elif arg.lower() in ("--tinytorch", "tinytorch"):
                volume = "tinytorch"
            elif arg == "--chapter" and i + 1 < len(args):
                i += 1
                chapter = args[i]
            elif arg in ("pdf", "html", "epub") and format_type is None:
                format_type = arg
            else:
                console.print(f"[red]❌ binder debug: unknown argument '{_rich_escape(arg)}'[/red]")
                console.print(usage, markup=False)
                return False
            i += 1

        format_type = format_type or "pdf"
        if not volume:
            console.print("[red]❌ binder debug needs a volume (for example --vol1).[/red]")
            console.print(usage, markup=False)
            return False

        return self.debug_command.debug_build(
            format_type, volume, chapter, workers=workers or 1, keep_workspaces=keep_workspaces)

    def handle_list_command(self, args):
        """Handle list chapters command to display discovered chapters and metadata.

        Args:
            args: CLI arguments specifying optional volume filter.

        Returns:
            True on valid arguments, False on unknown or conflicting arguments.
        """
        usage = "Usage: ./binder/binder list [--vol1|--vol2|--vol3|--vol4|--volume VOL|--tinytorch]"
        if args and args[0].lower() in ("help", "-h", "--help"):
            console.print(usage, markup=False)
            return True

        volume = None
        i = 0
        while i < len(args):
            tok = args[i]
            lower = tok.lower()
            if lower in ("-h", "--help"):
                console.print(usage, markup=False)
                return True
            if lower == "--volume":
                if i + 1 >= len(args):
                    console.print("[red]❌ Missing value for --volume.[/red]")
                    console.print(usage, markup=False)
                    return False
                val = args[i + 1].lower()
                if not (re.match(r"^vol\d+$", val) or val == "tinytorch"):
                    console.print(f"[red]❌ Unknown volume: {_rich_escape(args[i + 1])}[/red]")
                    console.print(usage, markup=False)
                    return False
                if volume is not None and volume != val:
                    console.print(f"[red]❌ Multiple volumes specified: {volume}, {val}[/red]")
                    console.print(usage, markup=False)
                    return False
                volume = val
                i += 2
                continue
            m_vol = re.match(r"^--(vol\d+)$", lower) or re.match(r"^(vol\d+)$", lower)
            if m_vol:
                val = m_vol.group(1)
                if volume is not None and volume != val:
                    console.print(f"[red]❌ Multiple volumes specified: {volume}, {val}[/red]")
                    console.print(usage, markup=False)
                    return False
                volume = val
                i += 1
                continue
            if lower in ("--tinytorch", "tinytorch"):
                if volume is not None and volume != "tinytorch":
                    console.print(f"[red]❌ Multiple volumes specified: {volume}, tinytorch[/red]")
                    console.print(usage, markup=False)
                    return False
                volume = "tinytorch"
                i += 1
                continue
            console.print(f"[red]❌ Unknown argument: {_rich_escape(tok)}[/red]")
            console.print(usage, markup=False)
            return False

        self.chapter_discovery.show_chapters(volume=volume)
        return True

    def handle_status_command(self, args):
        """Handle status command to display current active configuration and index state.

        Args:
            args: CLI arguments.

        Returns:
            True.
        """
        if args and args[0].lower() in ("help", "-h", "--help"):
            console.print("Usage: ./binder/binder status", markup=False)
            return True
        console.print("[bold blue]📊 MLSysBook CLI Status[/bold blue]")
        console.print(f"[dim]Root directory: {self.root_dir}[/dim]")
        console.print(f"[dim]Book directory: {self.config_manager.book_dir}[/dim]")

        # Show config status
        self.config_manager.show_active_config()

        # Show chapter count
        chapters = self.chapter_discovery.get_all_chapters()
        console.print(f"[dim]Available chapters: {len(chapters)}[/dim]")

        return True

    def run(self, args):
        """Dispatch CLI command and arguments to the appropriate handler.

        Args:
            args: Full command line arguments excluding the script name.

        Returns:
            True if the executed command succeeded, False on failure or error.
        """
        if len(args) < 1:
            self.show_help()
            return True

        command = args[0].lower()
        command_args = args[1:]

        rich_help_commands = {
            "audit", "bib", "clean", "fix", "format", "headings", "info",
            "maintain", "render", "reset", "validate",
        }
        if command not in ("check", "validate") and command not in rich_help_commands and command_args == ["help"]:
            command_args = ["--help"]

        # Command mapping
        commands = {
            "build": self.handle_build_command,
            "preview": self.handle_preview_command,
            "clean": self.handle_clean_command,
            "debug": self.handle_debug_command,
            "switch": self.handle_switch_command,
            "list": self.handle_list_command,
            "status": self.handle_status_command,
            "doctor": self.handle_doctor_command,
            "audit": self.handle_audit_command,
            "check": self.handle_check_command,
            "fix": self.handle_fix_command,
            "format": self.handle_format_command,
            "info": self.handle_info_command,
            "concepts": lambda args: _load_command_attr("concepts", "run")(
                self.config_manager.root_dir, args
            ),
            "bib": self.handle_bib_command,
            "headings": self.handle_headings_command,
            "notation": self.handle_notation_command,
            "layout": self.handle_layout_command,
            "render": self.handle_render_command,
            "reset": self.handle_reset_command,
            "release": self.handle_release_command,
            "setup": self.handle_setup_command,
            "hello": self.handle_hello_command,
            "about": self.handle_about_command,
            # Aliases (backward compat)
            "validate": self.handle_check_command,
            "maintain": self.handle_fix_command,

            "help": lambda args: self.show_help() or True,
            "--help": lambda args: self.show_help() or True,
            "-h": lambda args: self.show_help() or True,
        }

        # Deprecated short aliases (hard-cut cleanup).
        deprecated_aliases = {
            "b": "build",
            "p": "preview",
            "l": "list",
            "s": "status",
            "d": "doctor",
            "h": "help",
        }
        if command in deprecated_aliases:
            full = deprecated_aliases[command]
            console.print(f"[red]❌ Alias '{command}' was removed.[/red]")
            console.print(f"[yellow]💡 Use: ./binder/binder {full} ...[/yellow]")
            return False

        if command in ("html", "pdf", "epub"):
            console.print(f"[red]Top-level '{command}' commands were removed.[/red]")
            console.print(f"[yellow]Build with: ./binder/binder build {command} ...[/yellow]")
            console.print(f"[yellow]Reset YAML with: ./binder/binder reset {command} [--vol1|--vol2|--vol3|--vol4][/yellow]")
            return False

        if command in commands:
            try:
                return commands[command](command_args)
            except KeyboardInterrupt:
                console.print(f"\n[yellow]Interrupted: ./binder/binder {_rich_escape(command)} stopped before finishing.[/yellow]")
                return False
            except Exception as e:
                # An exception reaching here is a binder bug or an unhandled
                # environment problem; show where it came from.
                print_traceback(e)
                console.print(f"[red]❌ ./binder/binder {_rich_escape(command)} failed with an unexpected error: "
                              f"{_rich_escape(describe_exception(e))}[/red]")
                console.print("[yellow]The traceback is on stderr. Run ./binder/binder doctor to check the "
                              "toolchain if the error names a missing program or module.[/yellow]")
                return False
        else:
            console.print(f"[red]❌ Unknown command: {command}[/red]")
            console.print("[yellow]💡 Use './binder/binder help' to see available commands[/yellow]")
            return False


GLOBAL_FLAG_COMMANDS = frozenset({"build", "preview", "debug", "render"})


def _extract_global_flags(raw_args):
    """Extract global -v/--verbose and -o/--open flags without stealing subcommand options.

    Leading flags before the command name are always parsed as global flags.
    Trailing/intermixed -v/--verbose/-o/--open flags are extracted only for
    commands that consume them (build, preview, debug, render), so subcommands
    such as ``check references -o report.md`` preserve their own flags.
    """
    verbose = False
    open_after = False
    args = list(raw_args)

    idx = 0
    while idx < len(args) and args[idx] in ("-v", "--verbose", "-o", "--open"):
        if args[idx] in ("-v", "--verbose"):
            verbose = True
        else:
            open_after = True
        idx += 1
    args = args[idx:]

    if args and args[0].lower() in GLOBAL_FLAG_COMMANDS:
        filtered = []
        for token in args:
            if token in ("-v", "--verbose"):
                verbose = True
            elif token in ("-o", "--open"):
                open_after = True
            else:
                filtered.append(token)
        args = filtered

    return verbose, open_after, args


def main():
    """Main CLI entry point: configures TEXINPUTS, parses global flags, and invokes MLSysBookCLI."""
    _configure_texinputs()
    verbose, open_after, args = _extract_global_flags(sys.argv[1:])

    cli = MLSysBookCLI(verbose=verbose, open_after=open_after)
    success = cli.run(args)
    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()
