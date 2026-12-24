import typer
from pathlib import Path
from typing import Optional
import yaml
from mlsysim.cli.context import OUTPUT_FORMAT_HELP, resolve_output_format
from mlsysim.cli.schemas import MlsysPlanSchema
from mlsysim.cli.exceptions import ExitCode, exit_with_code, error_shield
from mlsysim.cli.renderers import print_error, render_optimization
from mlsysim.solvers import ParallelismOptimizer, BatchingOptimizer, PlacementOptimizer

optimize_app = typer.Typer(
    help="[Tier 3] Search the design space for optimal configurations.", 
    no_args_is_help=True,
    rich_markup_mode="markdown"
)


def _load_plan_schema(config_file: Path) -> MlsysPlanSchema:
    """Loads the optimization plan schema from the specified YAML configuration."""
    if not config_file.exists():
        raise ValueError(f"File not found: {config_file}")

    with open(config_file, "r") as f:
        raw_data = yaml.safe_load(f)

    if not isinstance(raw_data, dict):
        raise ValueError(f"Configuration file must contain a YAML mapping: {config_file}")

    return MlsysPlanSchema.model_validate(raw_data)


@optimize_app.command("parallelism")
def optimize_parallelism(
    ctx: typer.Context,
    config_file: Path = typer.Argument(..., help="Path to the mlsys.yaml configuration file"),
    output: Optional[str] = typer.Option(None, "--output", "-o", help=OUTPUT_FORMAT_HELP),
):
    """Find the optimal (TP, PP, DP) split to maximize MFU."""
    output_format = resolve_output_format(ctx, output, supported={"text", "json", "markdown", "html"})
    
    with error_shield(output_format=output_format):
        schema = _load_plan_schema(config_file)
        
        if schema.model_obj is None:
            raise ValueError("Parallelism optimization requires a resolved workload.")
        if schema.fleet_obj is None or schema.total_accelerators <= 1:
            raise ValueError("Parallelism optimization requires a fleet with total accelerators > 1.")
            
        optimizer = ParallelismOptimizer()
        result = optimizer.solve(
            model=schema.model_obj,
            fleet=schema.fleet_obj,
            batch_size=schema.workload.batch_size,
            seq_len=schema.workload.seq_len,
            precision=schema.hardware.precision,
            efficiency=schema.hardware.efficiency
        )
        
        render_optimization("3D Parallelism", result, output_format)
        
    exit_with_code(ExitCode.SUCCESS)

@optimize_app.command("batching")
def optimize_batching(
    ctx: typer.Context,
    config_file: Path = typer.Argument(..., help="Path to the mlsys.yaml configuration file"),
    sla_ms: float = typer.Option(..., "--sla-ms", help="P99 Latency SLA in milliseconds"),
    qps: float = typer.Option(..., "--qps", help="Arrival rate in Queries Per Second"),
    output: Optional[str] = typer.Option(None, "--output", "-o", help=OUTPUT_FORMAT_HELP),
):
    """Find the maximum safe batch size for a given latency SLA."""
    output_format = resolve_output_format(ctx, output, supported={"text", "json", "markdown", "html"})
    
    with error_shield(output_format=output_format):
        schema = _load_plan_schema(config_file)
        if schema.model_obj is None or schema.hardware_obj is None:
            raise ValueError("Batching optimization requires resolved workload and hardware.")
        
        optimizer = BatchingOptimizer()
        result = optimizer.solve(
            model=schema.model_obj,
            hardware=schema.hardware_obj,
            seq_len=schema.workload.seq_len,
            sla_latency_ms=sla_ms,
            arrival_rate_qps=qps,
            num_replicas=schema.total_accelerators,
            precision=schema.hardware.precision,
            efficiency=schema.hardware.efficiency
        )
        
        if not result.is_feasible:
            if output_format == "json":
                render_optimization("Batching vs. SLA", result, output_format)
            else:
                print_error("No feasible batch", "No tested batch fits memory and meets the requested P99 latency.", output_format)
            exit_with_code(ExitCode.SLA_FAIL)
        render_optimization("Batching vs. SLA", result, output_format)
        
    exit_with_code(ExitCode.SUCCESS)

@optimize_app.command("placement")
def optimize_placement(
    ctx: typer.Context,
    config_file: Path = typer.Argument(..., help="Path to the mlsys.yaml configuration file"),
    carbon_tax: float = typer.Option(100.0, "--carbon-tax", min=0.0, help="Carbon tax penalty in $/ton"),
    output: Optional[str] = typer.Option(None, "--output", "-o", help=OUTPUT_FORMAT_HELP),
):
    """Find the optimal datacenter region to minimize TCO and carbon footprint."""
    output_format = resolve_output_format(ctx, output, supported={"text", "json", "markdown", "html"})
    
    with error_shield(output_format=output_format):
        schema = _load_plan_schema(config_file)
        
        if schema.fleet_obj is None or schema.total_accelerators <= 1:
            raise ValueError("Placement optimization requires a fleet with total accelerators > 1.")
            
        duration = schema.ops.duration_days if schema.ops else 30.0
            
        optimizer = PlacementOptimizer()
        result = optimizer.solve(
            fleet=schema.fleet_obj,
            duration_days=duration,
            carbon_tax_per_ton=carbon_tax,
            mfu=schema.hardware.efficiency
        )
        
        render_optimization(f"Global Placement (Tax: ${carbon_tax}/ton)", result, output_format)
        
    exit_with_code(ExitCode.SUCCESS)
