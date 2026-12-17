"""
TinyTorch CLI Main Entry Point

A professional command-line interface with proper architecture:
- Clean separation of concerns
- Proper error handling
- Logging support
- Configuration management
- Extensible command system
"""

import argparse
import logging
import os
import shlex
import sys
from pathlib import Path
from typing import Dict, Type, Optional, List

# Fix encoding issues on Windows (emoji/unicode output).
# See: https://github.com/harvard-edge/cs249r_book/discussions/1145
#
# Setting PYTHONIOENCODING here has no effect: sys.stdout/sys.stderr are
# already constructed by the time this module executes, using whatever
# encoding the interpreter picked at startup (typically the console's
# legacy codepage, e.g. cp1252, not UTF-8). Reading the env var again
# after the fact changes nothing, so every emoji this CLI prints
# (banners, checkmarks, error icons) raised an unhandled
# UnicodeEncodeError and crashed with a raw traceback on most Windows
# terminals. Reconfiguring the already-open streams directly is the
# only way to actually fix the encoding for this process.
if sys.platform == "win32" or os.name == "nt":
    os.environ.setdefault("PYTHONIOENCODING", "utf-8")
    os.environ.setdefault("PYTHONUTF8", "1")
    for _stream in (sys.stdout, sys.stderr):
        if hasattr(_stream, "reconfigure"):
            _stream.reconfigure(encoding="utf-8", errors="replace")

# Set TINYTORCH_QUIET before any tinytorch imports to suppress autograd messages
os.environ['TINYTORCH_QUIET'] = '1'

from .core.config import CLIConfig
from .core.virtual_env_manager import get_venv_bin_dir, get_venv_path
from .core.console import get_console, print_banner, print_error, print_ascii_logo
from .core.exceptions import TinyTorchCLIError
from .core.theme import Theme
from rich.markup import escape
from rich.panel import Panel
from .commands.base import BaseCommand
from .commands.system import SystemCommand
from .commands.module import ModuleWorkflowCommand
from .commands.package import PackageCommand
from .commands.nbgrader import NBGraderCommand
from .commands.milestone import MilestoneCommand
from .commands.setup import SetupCommand
from .commands.benchmark import BenchmarkCommand
from .commands.community import CommunityCommand
from .commands.dev import DevCommand
from .commands.olympics import OlympicsCommand
from .commands.system.update import UpdateCommand

def _version_from_pyproject(pyproject_path: Path):
    """Return [project].version if this pyproject belongs to tinytorch, else None."""
    try:
        content = pyproject_path.read_text(encoding='utf-8')
    except (OSError, UnicodeDecodeError):
        return None
    section, name, version = None, None, None
    for raw in content.splitlines():
        line = raw.strip()
        if line.startswith("["):
            section = line.strip("[]").strip()
            continue
        if section != "project" or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key, value = key.strip(), value.strip().strip('"').strip("'")
        if key == "name":
            name = value
        elif key == "version":
            version = value
    return version if name == "tinytorch" and version else None


# Same resolution as tinytorch.__version__ so `tito --version` and the package agree.
def _get_version() -> str:
    """Return the TinyTorch version for `tito --version`.

    Order of precedence:
      1. ``pyproject.toml`` next to the package, when it belongs to the
         ``tinytorch`` project (a repo checkout / editable install -- the file
         is the source of truth and may be ahead of stale install metadata).
      2. ``importlib.metadata.version("tinytorch")`` (an installed wheel, which
         ships no pyproject.toml).
    """
    version = _version_from_pyproject(Path(__file__).parent.parent / "pyproject.toml")
    if version:
        return version
    try:
        from importlib.metadata import version as _dist_version, PackageNotFoundError
        try:
            return _dist_version("tinytorch")
        except PackageNotFoundError:
            pass
    except ImportError:
        pass
    return "unknown"

__version__ = _get_version()

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('tito-cli.log', encoding='utf-8'),
        logging.StreamHandler(sys.stderr)
    ]
)

logger = logging.getLogger(__name__)

class TinyTorchCLI:
    """Main CLI application class."""

    def __init__(self):
        """Initialize the CLI application."""
        self.config = CLIConfig.from_project_root()
        self.console = get_console()
        self._tito_dir = self.config.project_root / '.tito'
        # SINGLE SOURCE OF TRUTH: All valid commands registered here
        self.commands: Dict[str, Type[BaseCommand]] = {
            # Essential
            'setup': SetupCommand,
            'update': UpdateCommand,
            # Workflow (student-facing)
            'system': SystemCommand,
            'module': ModuleWorkflowCommand,
            # Developer tools
            'dev': DevCommand,
            'package': PackageCommand,
            'nbgrader': NBGraderCommand,
            # Progress tracking
            'milestone': MilestoneCommand,
            # Community
            'community': CommunityCommand,
            'benchmark': BenchmarkCommand,
            'olympics': OlympicsCommand,
        }

        # Command categorization for help display
        self.student_commands = ['module', 'milestone', 'community', 'benchmark', 'olympics']
        self.developer_commands = ['dev', 'system', 'package', 'nbgrader']

        # Welcome screen sections (used for both tito and tito --help)
        self.welcome_sections = {
            'quick_start': [
                (f'[{Theme.CAT_QUICKSTART}]tito setup[/{Theme.CAT_QUICKSTART}]', 'First-time setup (includes verification)'),
                (f'[{Theme.CAT_QUICKSTART}]tito module start 01[/{Theme.CAT_QUICKSTART}]', 'Start Module 01 (tensors)'),
                (f'[{Theme.CAT_QUICKSTART}]tito module complete 01[/{Theme.CAT_QUICKSTART}]', 'Test, export, and track progress'),
            ],
            'track_progress': [
                (f'[{Theme.CAT_PROGRESS}]tito module status[/{Theme.CAT_PROGRESS}]', 'View module progress'),
                (f'[{Theme.CAT_PROGRESS}]tito milestone status[/{Theme.CAT_PROGRESS}]', 'View unlocked capabilities'),
            ],
            'community': [
                (f'[{Theme.CAT_COMMUNITY}]tito community login[/{Theme.CAT_COMMUNITY}]', 'Log in to TinyTorch'),
                (f'[{Theme.CAT_COMMUNITY}]tito community logout[/{Theme.CAT_COMMUNITY}]', 'Log out of TinyTorch'),
            ],
            'help_docs': [
                (f'[{Theme.CAT_HELP}]tito system health[/{Theme.CAT_HELP}]', 'Check environment health'),
                (f'[{Theme.CAT_HELP}]tito --help[/{Theme.CAT_HELP}]', 'See all commands'),
            ]
        }

    def _generate_welcome_text(self) -> str:
        """Generate dynamic welcome text for interactive mode."""
        from rich.text import Text
        lines = []
        # Pad by visible width: the commands carry Rich markup tags of different
        # lengths, so padding the raw string misaligns the description column.
        width = max(Text.from_markup(cmd).cell_len
                    for section in self.welcome_sections.values() for cmd, _ in section)

        def pad(cmd: str) -> str:
            return " " * (width - Text.from_markup(cmd).cell_len)

        # Quick Start
        lines.append(f"[{Theme.SECTION}]Quick Start:[/{Theme.SECTION}]")
        for cmd, desc in self.welcome_sections['quick_start']:
            lines.append(f"  {cmd}{pad(cmd)} {desc}")

        # Track Progress
        lines.append(f"\n[{Theme.SECTION}]Track Progress:[/{Theme.SECTION}]")
        for cmd, desc in self.welcome_sections['track_progress']:
            lines.append(f"  {cmd}{pad(cmd)} {desc}")

        # Community
        lines.append(f"\n[{Theme.SECTION}]Community:[/{Theme.SECTION}]")
        for cmd, desc in self.welcome_sections['community']:
            lines.append(f"  {cmd}{pad(cmd)} {desc}")

        # Help & Docs
        lines.append(f"\n[{Theme.SECTION}]Help & Docs:[/{Theme.SECTION}]")
        for cmd, desc in self.welcome_sections['help_docs']:
            lines.append(f"  {cmd}{pad(cmd)} {desc}")

        return "\n".join(lines)

    def _is_first_run(self) -> bool:
        """Check if this is the first time running tito."""
        return not self._tito_dir.exists()

    def _mark_welcome_shown(self) -> None:
        """Mark that the welcome message has been shown by creating .tito/ folder."""
        self._tito_dir.mkdir(parents=True, exist_ok=True)

    def _show_first_run_welcome(self) -> None:
        """Show a one-time welcome message for new users."""
        if not self._is_first_run():
            return

        from rich import box

        welcome_text = f"""[{Theme.EMPHASIS}]🎓 LEARNING APPROACH[/{Theme.EMPHASIS}]

[bold]Don't just import Torch. Build it.[/bold]

The learning cycle for each module:
  [{Theme.SUCCESS}]1.[/{Theme.SUCCESS}] Start a module: [{Theme.INFO}]tito module start 01[/{Theme.INFO}]
  [{Theme.SUCCESS}]2.[/{Theme.SUCCESS}] Implement your code in the notebook ([{Theme.DIM}]# YOUR CODE HERE[/{Theme.DIM}])
  [{Theme.SUCCESS}]3.[/{Theme.SUCCESS}] Test, export, and record progress: [{Theme.INFO}]tito module complete 01[/{Theme.INFO}]

[{Theme.WARNING}]🐛 FEEDBACK:[/{Theme.WARNING}] Found an issue or have a suggestion?
   Discussions → [{Theme.INFO}]github.com/harvard-edge/cs249r_book/discussions[/{Theme.INFO}]"""

        self.console.print()
        self.console.print(Panel(
            welcome_text,
            title="[bold]Welcome to TinyTorch[/bold]",
            border_style=Theme.BORDER_WELCOME,
            box=box.ROUNDED
        ))
        self.console.print()

        # Mark as shown so it only appears once
        self._mark_welcome_shown()

    def _generate_epilog(self) -> str:
        """Generate dynamic epilog from registered commands."""
        lines = []

        # Student Commands section
        lines.append("Student Commands:")
        for cmd_name in self.student_commands:
            if cmd_name in self.commands:
                cmd = self.commands[cmd_name](self.config)
                # Simplify description for epilog (first sentence or shorter version)
                desc = cmd.description.split('.')[0].split('-')[0].strip()
                lines.append(f"  {cmd_name:<12} {desc}")
        lines.append("")

        # Developer Commands section
        lines.append("Developer Commands:")
        for cmd_name in self.developer_commands:
            if cmd_name in self.commands:
                cmd = self.commands[cmd_name](self.config)
                desc = cmd.description.split('.')[0].split('-')[0].strip()
                lines.append(f"  {cmd_name:<12} {desc}")
        lines.append("")

        # Quick Start section (strip Rich formatting for plain text)
        lines.append("Quick Start:")
        for cmd, desc in self.welcome_sections['quick_start']:
            # Remove Rich color tags for plain epilog
            plain_cmd = cmd.replace('[green]', '').replace('[/green]', '')
            lines.append(f"  {plain_cmd:<28} {desc}")

        return "\n".join(lines)

    def create_parser(self) -> argparse.ArgumentParser:
        """Create the main argument parser."""
        parser = argparse.ArgumentParser(
            prog="tito",
            description="Tiny🔥Torch CLI - Don't just import Torch. Build it.",
            formatter_class=argparse.RawDescriptionHelpFormatter,
            epilog=self._generate_epilog()
        )

        # Global options
        parser.add_argument(
            '--version',
            action='version',
            version=f'Tiny🔥Torch v{__version__}'
        )
        parser.add_argument(
            '--verbose', '-v',
            action='store_true',
            help='Enable verbose output'
        )
        parser.add_argument(
            '--no-color',
            action='store_true',
            help='Disable colored output'
        )

        # Subcommands
        subparsers = parser.add_subparsers(
            dest='command',
            help='Available commands',
            metavar='COMMAND'
        )

        # Add command parsers
        for command_name, command_class in self.commands.items():
            # Create temporary instance to get metadata
            temp_command = command_class(self.config)
            cmd_parser = subparsers.add_parser(
                command_name,
                help=temp_command.description,
                formatter_class=argparse.RawDescriptionHelpFormatter
            )
            temp_command.add_arguments(cmd_parser)

        return parser

    def validate_environment(self) -> bool:
        """Validate the environment and show issues if any."""
        issues = self.config.validate(get_venv_path())

        if issues:
            print_error(
                "Environment validation failed:\n" + "\n".join(f"  • {issue}" for issue in issues),
                "Environment Issues"
            )
            self.console.print("\n[dim]Run 'tito system health' for detailed diagnosis[/dim]")
            # Return True to allow command execution despite validation issues
            # This is temporary for development
            return True

        return True

    def _show_help(self) -> int:
        """Show custom Rich-formatted help."""
        from rich.table import Table

        # Show ASCII logo
        print_ascii_logo()

        # Create commands table
        table = Table(show_header=True, header_style=Theme.SECTION, box=None, padding=(0, 2))
        table.add_column("Command", style=Theme.COMMAND, width=15)
        table.add_column("Description", style=Theme.DIM)

        # Add all commands dynamically
        for cmd_name, cmd_class in self.commands.items():
            cmd = cmd_class(self.config)
            table.add_row(cmd_name, cmd.description)

        self.console.print()
        self.console.print(f"[{Theme.SECTION}]Tiny🔥Torch CLI[/{Theme.SECTION}] - Don't just import Torch. Build it.")
        self.console.print()
        self.console.print(f"[{Theme.EMPHASIS}]Usage:[/{Theme.EMPHASIS}] [{Theme.INFO}]tito[/{Theme.INFO}] [{Theme.OPTION}]COMMAND[/{Theme.OPTION}] [{Theme.DIM}][OPTIONS][/{Theme.DIM}]")
        self.console.print()
        self.console.print(f"[{Theme.SECTION}]Available Commands:[/{Theme.SECTION}]")
        self.console.print(table)
        self.console.print()
        self.console.print(self._generate_welcome_text())
        self.console.print()
        self.console.print(f"[{Theme.SECTION}]Global Options:[/{Theme.SECTION}]")
        self.console.print(f"  [{Theme.OPTION}]--help, -h[/{Theme.OPTION}]      Show this help message")
        self.console.print(f"  [{Theme.OPTION}]--version[/{Theme.OPTION}]       Show version number")
        self.console.print(f"  [{Theme.OPTION}]--verbose, -v[/{Theme.OPTION}]   Enable verbose output")
        self.console.print(f"  [{Theme.OPTION}]--no-color[/{Theme.OPTION}]      Disable colored output")
        self.console.print()

        return 0

    def _check_invalid_command(self, args: Optional[List[str]]) -> Optional[int]:
        """Check for invalid commands and provide a helpful error message.

        Returns exit code if handled, None to continue normal parsing.
        """
        if not args:
            return None

        first_arg = args[0]

        # Skip flags (--help, --version, etc.)
        if first_arg.startswith('-'):
            return None

        # Check if it's an invalid command
        if first_arg.lower() not in self.commands:
            from rich.panel import Panel

            self.console.print()
            self.console.print(Panel(
                f"[yellow]'{first_arg}' is not a valid command.[/yellow]\n\n"
                f"[dim]Run 'tito --help' to see all available commands.[/dim]",
                title="[bold]Command Not Found[/bold]",
                border_style="yellow"
            ))
            self.console.print()
            return 1

        return None

    def run(self, args: Optional[List[str]] = None) -> int:
        """Run the CLI application."""
        try:
            # Check for help flag before argparse to use Rich formatting
            if args and ('-h' in args or '--help' in args) and len(args) == 1:
                return self._show_help()

            # Check for invalid commands before argparse (cleaner error message)
            mistake_result = self._check_invalid_command(args)
            if mistake_result is not None:
                return mistake_result

            parser = self.create_parser()
            parsed_args = parser.parse_args(args)

            # Update config with global options
            if hasattr(parsed_args, 'verbose') and parsed_args.verbose:
                self.config.verbose = True
                logging.getLogger().setLevel(logging.DEBUG)

            if hasattr(parsed_args, 'no_color') and parsed_args.no_color:
                self.config.no_color = True

            # Guard against running outside a virtual environment unless explicitly allowed
            if parsed_args.command not in ['setup', None]:
                # Check both sys.prefix (traditional activation) and VIRTUAL_ENV (direnv/PATH-based)
                in_venv = sys.prefix != sys.base_prefix or bool(os.environ.get("VIRTUAL_ENV"))
                allow_system = os.environ.get("TITO_ALLOW_SYSTEM") == "1"
                if not in_venv and not allow_system:
                    venv = get_venv_path()  # honours VENV_PATH / .tinyrc
                    # Quoted for the shell (paths may have spaces), escaped for Rich ("[env]").
                    activate = escape(shlex.quote(str(get_venv_bin_dir(venv) / "activate")))
                    # One instruction per line: a long path must not wrap a command.
                    if venv.exists():
                        advice = ("Activate your project venv:\n"
                                  f"  source {activate}\n"
                                  "or set TITO_ALLOW_SYSTEM=1 to proceed at your own risk.")
                    else:
                        # Nothing to activate yet: the student skipped install/setup.
                        advice = (f"This project has no virtual environment yet ({escape(str(venv))}).\n"
                                  "Create it with: tito setup\n"
                                  f"then activate it:\n  source {activate}")
                    print_error(
                        "TinyTorch must run inside a virtual environment.\n" + advice,
                        "Virtual Environment Required"
                    )
                    return 1

            # Skip banner for machine-readable output (--json flag, module path)
            skip_banner = (
                (hasattr(parsed_args, 'json') and parsed_args.json) or
                (parsed_args.command == 'module' and
                 hasattr(parsed_args, 'module_command') and
                 parsed_args.module_command == 'path')
            )
            if parsed_args.command and not self.config.no_color and not skip_banner:
                print_banner()
                # Show first-run welcome (only once, ever)
                self._show_first_run_welcome()

            # Validate environment for most commands (skip for health)
            skip_validation = (
                parsed_args.command in [None, 'version', 'help'] or
                (parsed_args.command == 'system' and
                 hasattr(parsed_args, 'system_command') and
                 parsed_args.system_command == 'health')
            )
            if not skip_validation:
                if not self.validate_environment():
                    return 1

            # Handle no command
            if not parsed_args.command:
                # Show ASCII logo first
                is_first = self._is_first_run()
                print_ascii_logo(animate=is_first)

                # Show first-run welcome (only once, ever)
                self._show_first_run_welcome()

                # Generate dynamic welcome message
                self.console.print(Panel(
                    self._generate_welcome_text(),
                    title="Welcome to Tiny🔥Torch!",
                    border_style=Theme.BORDER_WELCOME
                ))
                return 0

            # Execute command
            if parsed_args.command in self.commands:
                command_class = self.commands[parsed_args.command]
                command = command_class(self.config)
                return command.execute(parsed_args)
            else:
                print_error(f"Unknown command: {parsed_args.command}")
                return 1

        except KeyboardInterrupt:
            self.console.print(f"\n[{Theme.WARNING}]Operation cancelled by user[/{Theme.WARNING}]")
            return 130
        except TinyTorchCLIError as e:
            logger.error(f"CLI error: {e}")
            print_error(str(e))
            return 1
        except Exception as e:
            logger.exception("Unexpected error in CLI")
            print_error(f"Unexpected error: {e}")
            return 1

def _enter_project_root(root: Path) -> None:
    """Run from the project root, as bin/tito always has.

    Students also run the installed `tito` from inside modules/NN_name/ (a
    Jupyter terminal opens there), and many commands build paths such as
    Path(".tito") or Path("src") relative to the cwd. Move only when the
    detected root really is a TinyTorch checkout. Done here, at the entry
    point, so building a TinyTorchCLI in-process never moves the caller.
    """
    if (root / "tito").is_dir() and (root / "src").is_dir() and Path.cwd() != root:
        os.chdir(root)


def main() -> int:
    """Main entry point for the CLI."""
    # A terminal that can't show emoji (e.g. Windows output redirected to a
    # cp1252 file) would otherwise crash tito on its first banner.
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(errors="replace")
        except (AttributeError, ValueError):
            pass
    cli = TinyTorchCLI()
    _enter_project_root(cli.config.project_root)
    return cli.run(sys.argv[1:])

if __name__ == "__main__":
    sys.exit(main())
