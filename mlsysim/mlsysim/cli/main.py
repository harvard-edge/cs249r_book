import codecs
import sys
from contextlib import contextmanager
from importlib import import_module

import typer
from typer.core import TyperGroup

from mlsysim import __version__
from mlsysim.cli.commands.zoo import zoo_main
from mlsysim.cli.commands.eval import evaluate_main
from mlsysim.cli.commands.serve import serve_main
from mlsysim.cli.commands.schema import schema_main
from mlsysim.cli.commands.optimize import optimize_app
from mlsysim.cli.commands.audit import audit_main
from mlsysim.cli.context import OUTPUT_FORMAT_HELP, validate_output_format
from mlsysim.cli.exceptions import ExitCode

# Typer exports BadParameter from its active Click implementation. Older Typer
# uses the click package, while newer versions vendor its exception classes.
UsageError = import_module(typer.BadParameter.__module__).UsageError


@contextmanager
def _bad_input_on_usage_error():
    # Keep Typer's usage message and reserve exit code 2 for capacity failures.
    try:
        yield
    except UsageError as exc:
        exc.show()
        raise typer.Exit(ExitCode.BAD_INPUT) from exc


class _CliGroup(TyperGroup):
    def parse_args(self, ctx, args):
        # Rich draws tables and diagnostics with Unicode box characters.
        for stream in (sys.stdout, sys.stderr):
            if stream.encoding and hasattr(stream, "reconfigure") and codecs.lookup(stream.encoding).name != "utf-8":
                stream.reconfigure(encoding="utf-8", errors="replace")
        with _bad_input_on_usage_error():
            return super().parse_args(ctx, args)

    def invoke(self, ctx):
        # Child-command parsing happens during invocation of the root group.
        with _bad_input_on_usage_error():
            return super().invoke(ctx)


app = typer.Typer(
    name="mlsysim",
    cls=_CliGroup,
    help="""
    **First-principles infrastructure modeling for machine learning systems.**

    Predicts performance, cost, and carbon footprint from hardware and
    workload specifications with reproducible, source-backed assumptions.
    """,
    no_args_is_help=True,
    add_completion=True,
    rich_markup_mode="markdown",
)

# Global state for machine-readable mode
state = {"output_format": "text"}

def _print_version(requested: bool):
    if requested:
        typer.echo(f"mlsysim {__version__}")
        raise typer.Exit()


@app.callback()
def main(ctx: typer.Context, version: bool = typer.Option(False, "--version", callback=_print_version, is_eager=True, help="Print the installed version and exit."), output: str = typer.Option("text", "--output", "-o", help=OUTPUT_FORMAT_HELP)):
    """Global configuration for the CLI."""
    state["output_format"] = validate_output_format(output)
    ctx.obj = {"output_format": state["output_format"]}

# Register modular sub-commands
app.command(name="zoo", help="Explore the built-in registries (The MLSys Zoo).")(zoo_main)
app.command(name="schema", help="Export the JSON Schema for the mlsys.yaml configuration file.")(schema_main)
app.command(name="eval", help="[Tier 1] Evaluate the analytical physics of an ML system (via YAML or CLI flags).")(evaluate_main)
app.command(name="serve", help="Evaluate LLM serving performance (prefill + decode).")(serve_main)
app.command(name="audit", help="Compare a registered reference device with the H100 for one workload.")(audit_main)
app.add_typer(optimize_app, name="optimize")

if __name__ == "__main__":
    app()
