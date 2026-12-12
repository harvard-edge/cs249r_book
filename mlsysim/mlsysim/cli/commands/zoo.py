import typer
from typing import Optional
from mlsysim.cli.context import OUTPUT_FORMAT_HELP, resolve_output_format
from mlsysim.cli.exceptions import ExitCode, exit_with_code, error_shield
from mlsysim.cli.renderers import print_json, render_zoo_table, zoo_rows
from mlsysim.hardware.registry import Hardware
from mlsysim.models.registry import Models

def zoo_main(
    ctx: typer.Context,
    category: str = typer.Argument(
        None, help="Category to explore: 'hardware' or 'models' (omit to list both)"
    ),
    output: Optional[str] = typer.Option(None, "--output", "-o", help=OUTPUT_FORMAT_HELP),
):
    """Explore the built-in registries (The MLSys Zoo)."""
    output_format = resolve_output_format(ctx, output, supported={"text", "json", "markdown"})

    with error_shield(output_format=output_format):
        registries = {}
        if category is None or category.lower() == "hardware":
            registries["hardware"] = Hardware.list(sort_by="compute.peak_flops", reverse=True)
        if category is None or category.lower() == "models":
            registries["models"] = Models.list(sort_by="parameters", reverse=True)
        if not registries:
            raise ValueError(f"Unknown zoo category: '{category}'. Valid options are 'hardware' or 'models'.")

        if output_format == "json":
            print_json({name: zoo_rows(name, items) for name, items in registries.items()})
        else:
            for name, items in registries.items():
                render_zoo_table(name, items, output_format)
    exit_with_code(ExitCode.SUCCESS)
