import warnings

import typer
from pathlib import Path
from typing import List, Optional
import yaml
from mlsysim.cli.context import OUTPUT_FORMAT_HELP, resolve_output_format
from mlsysim.core.exceptions import SLAViolation
from mlsysim.core.loader import _UniqueKeyLoader
from mlsysim.cli.schemas import ConstraintsConfig, MlsysPlanSchema
from mlsysim.cli.exceptions import ExitCode, exit_with_code, error_shield
from mlsysim.cli.renderers import print_error, render_optimization
from mlsysim.engine.evaluation import SystemEvaluator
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
        raw_data = yaml.load(f, Loader=_UniqueKeyLoader)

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
            
        def metrics(layout: dict) -> dict[str, float]:
            return {
                "performance.step_latency": layout["step_time"].m_as("ms"),
                "performance.fleet_throughput": layout["throughput"].m_as("1/s"),
                "performance.mfu": layout["mfu"],
            }

        known = ("performance.step_latency", "performance.fleet_throughput", "performance.mfu")
        limits = schema.constraints or ConstraintsConfig()
        unchecked = [bound.metric for bound in limits.asserts if bound.metric not in known]
        if unchecked:
            warnings.warn(f"This search does not check {', '.join(unchecked)}; run 'mlsysim eval' on the plan.")
        checked = limits.model_copy(update={"asserts": [b for b in limits.asserts if b.metric in known]})

        def search(**options):
            return ParallelismOptimizer().solve(
                model=schema.model_obj,
                fleet=schema.fleet_obj,
                batch_size=schema.workload.batch_size,
                seq_len=schema.workload.seq_len,
                precision=schema.hardware.precision,
                efficiency=schema.hardware.efficiency,
                overlap_comm=False,  # as in 'mlsysim eval', so both commands report the same step time
                **options,
            )

        violations: list[str] = []
        try:
            result = search(accept=lambda layout: not checked.violations(metrics(layout)))
        except SLAViolation:
            # Show the best layout anyway, with the limits it misses.
            result = search()
            violations = checked.violations(metrics(result.top_candidates[0]))

        render_optimization("3D Parallelism", result, output_format, violations, objective_label="Best MFU (fraction of peak)")
        if violations:
            if output_format != "json":
                message = "\n".join(f"FAIL: {v}" for v in violations)
                print_error("No layout meets the plan", message, output_format)
            exit_with_code(ExitCode.SLA_FAIL)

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
                render_optimization("Batching vs. SLA", result, output_format, objective_label="Offered load at the best batch (tokens/s)")
            else:
                print_error("No feasible batch", "No tested batch fits memory and meets the requested P99 latency.", output_format)
            exit_with_code(ExitCode.SLA_FAIL)
        render_optimization("Batching vs. SLA", result, output_format, objective_label="Offered load at the best batch (tokens/s)")
        
    exit_with_code(ExitCode.SUCCESS)

@optimize_app.command("placement")
def optimize_placement(
    ctx: typer.Context,
    config_file: Path = typer.Argument(..., help="Path to the mlsys.yaml configuration file"),
    carbon_tax: float = typer.Option(100.0, "--carbon-tax", min=0.0, help="Carbon tax penalty in $/ton"),
    region: Optional[List[str]] = typer.Option(None, "--region", help="Grid to consider; repeat for several (default: every registered grid)"),
    output: Optional[str] = typer.Option(None, "--output", "-o", help=OUTPUT_FORMAT_HELP),
):
    """Find the datacenter region with the lowest total cost, including a carbon tax."""
    output_format = resolve_output_format(ctx, output, supported={"text", "json", "markdown", "html"})
    
    with error_shield(output_format=output_format):
        schema = _load_plan_schema(config_file)
        
        if schema.fleet_obj is None or schema.total_accelerators <= 1:
            raise ValueError("Placement optimization requires a fleet with total accelerators > 1.")
            
        duration = schema.ops.duration_days if schema.ops else 30.0

        # Power follows the utilization that the job reaches, not the efficiency of
        # one busy accelerator. 'mlsysim eval' bills the same way.
        mfu = schema.hardware.efficiency
        if schema.model_obj is not None:
            mfu = SystemEvaluator.evaluate(
                scenario_name=schema.name,
                model_obj=schema.model_obj,
                hardware_obj=schema.hardware_obj,
                batch_size=schema.workload.batch_size,
                precision=schema.hardware.precision,
                efficiency=schema.hardware.efficiency,
                fleet_obj=schema.fleet_obj,
                nodes=schema.total_accelerators,
                seq_len=schema.workload.seq_len,
            ).performance.metrics["mfu"]

        optimizer = PlacementOptimizer()
        result = optimizer.solve(
            fleet=schema.fleet_obj,
            duration_days=duration,
            carbon_tax_per_ton=carbon_tax,
            regions=region or None,
            mfu=mfu,
        )
        
        render_optimization(f"Global Placement (Tax: ${carbon_tax}/ton)", result, output_format, objective_label="Total cost with carbon tax (USD)")
        
    exit_with_code(ExitCode.SUCCESS)
