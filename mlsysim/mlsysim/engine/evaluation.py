"""Will a workload fit, how fast will it run, and what will the fleet cost?

Start with SystemEvaluator.evaluate to see which machine runs the step.
Each EvaluationLevel records a verdict and the numbers behind it. Read the
levels together in SystemEvaluation.scorecard or use to_dict for a table
with one row per configuration.
"""

import warnings

from pydantic import BaseModel, ConfigDict
from typing import Optional, Dict, Any

from ..core.units import resolve_precision

class EvaluationLevel(BaseModel):
    """A verdict, its explanation, and the metrics for one part of a scorecard."""
    level_name: str
    status: str = "PASS"
    summary: str
    metrics: Dict[str, Any] = {}


def _distributed_memory_level(profile, capacity) -> EvaluationLevel:
    footprint = profile.memory_footprint
    usage = f"{footprint.to('GB'):~.1f} / {capacity.to('GB'):~.1f} per accelerator"
    if profile.feasible:
        summary = f"Modeled training state fits ({usage}). Full distributed memory feasibility is unassessed."
    else:
        summary = f"OOM: modeled training state exceeds capacity ({usage})."
    return EvaluationLevel(
        level_name="Feasibility", status="SKIPPED" if profile.feasible else "FAIL", summary=summary,
        metrics={"memory_used_gb": footprint.m_as("GB"), "memory_capacity_gb": capacity.m_as("GB"),
                 "memory_utilization": (footprint / capacity).m_as("")},
    )

def format_metric(k: str, v: Any) -> str:
    """Attach the units used by the evaluators to human-readable results."""
    if not isinstance(v, (float, int)):
        return str(v)
    if k in {"mfu", "node_mfu", "scaling_efficiency", "memory_utilization"}:
        return f"{v:.1%}"
    units = {
        "latency": " ms", "step_latency": " ms", "comm_overhead": " ms",
        "throughput": " samples/s", "fleet_throughput": " samples/s",
        "memory_used_gb": " GB", "memory_capacity_gb": " GB",
        "capex": " USD", "energy_cost": " USD", "tco_usd": " USD",
        "carbon_footprint": " t CO₂e",
    }
    return f"{v:,.2f}{units.get(k, '')}"


class SystemEvaluation(BaseModel):
    """Feasibility, performance, and economics for one modeled configuration.

    SystemEvaluator.evaluate and Scenario.evaluate return this scorecard.
    Each level has a status, a summary, and a metrics dictionary.
    """
    model_config = ConfigDict(arbitrary_types_allowed=True)

    scenario_name: str
    """Display name of the evaluated configuration."""
    
    feasibility: EvaluationLevel
    """Capacity status for one accelerator. Overflow fails. A distributed fit leaves full fleet
    feasibility SKIPPED. Scenario.evaluate also tests any declared input data rate."""
    
    performance: EvaluationLevel
    """Batch or fleet-step latency (ms), throughput (samples/s), and utilization fractions.
    SystemEvaluator reports plain numbers. Scenario keeps units and compares the target only
    when it describes the timed work. A mismatch earns a warning."""
    
    macro: EvaluationLevel
    """Costs in USD over the modeled operating period. SystemEvaluator skips this level without a
    fleet and duration and reports carbon in metric tons. Scenario uses one year and reports
    carbon_kg in kilograms. SystemEvaluator includes maintenance in total cost but lists only
    capital and electricity separately. Without an accelerator price, EconomicsModel warns and
    counts only electricity. The cost level can still pass."""

    def scorecard(self) -> str:
        """Show each level’s status and summary, then expand only the performance metrics."""
        border = "═" * 60
        lines = [
            f"╔{border}╗",
            "║ MLSys·im SYSTEM EVALUATION",
            f"║ Scenario: {self.scenario_name}",
            f"╠{border}╣"
        ]
        
        levels = [
            ("Feasibility", self.feasibility),
            ("Performance", self.performance),
            ("Macro/Economics", self.macro)
        ]
        
        for idx, (name, level) in enumerate(levels):
            lines.append(f"║ Level {idx+1}: {name} [{level.status}]")
            lines.append(f"║ ↳ {level.summary}")
            if level is self.performance:
                lines += [f"║   {k.replace('_', ' ')}: {format_metric(k, v)}" for k, v in level.metrics.items()]
            
            if idx < 2:
                lines.append(f"╟{'-'*60}╢")
                
        lines.append(f"╚{border}╝")
        return "\n".join(lines)

    def to_dict(self) -> Dict[str, Any]:
        """Flattens the evaluation into a single-level dictionary for CSV/DataFrame export."""
        return {
            "scenario": self.scenario_name,
            "f_status": self.feasibility.status,
            "p_status": self.performance.status,
            "m_status": self.macro.status,
            **{f"f_{k}": v for k, v in self.feasibility.metrics.items()},
            **{f"p_{k}": v for k, v in self.performance.metrics.items()},
            **{f"m_{k}": v for k, v in self.macro.metrics.items()},
        }

    @property
    def passed_all(self) -> bool:
        """Check whether every scorecard level is passed or skipped.

        Returns
        -------
        bool
            True when every level has status PASS or SKIPPED; false for WARNING, FAIL, or any
        other status. True does not certify that feasibility was evaluated.

        Notes
        -----
        Equation: passed_all = all(level.status in {PASS, SKIPPED} for feasibility, performance,
        macro).

        Assumptions: Status strings use the scorecard conventions; each producer is responsible
        for the checks behind its status.

        Excludes: Recomputing model results, checking omitted constraints, or converting skipped
        feasibility into evidence of capacity.

        References
        ----------
        Derivation: This is the conjunction of the accepted status predicate across the three
        scorecard levels.

        Examples
        --------
        >>> level = EvaluationLevel(level_name="example", summary="not evaluated", status="SKIPPED")
        >>> report = SystemEvaluation(scenario_name="example", feasibility=level,
        ...     performance=level, macro=level)
        >>> report.passed_all
        True
        """
        return all(l.status in {"PASS", "SKIPPED"} for l in [self.feasibility, self.performance, self.macro])

class SystemEvaluator:
    """Memory fit, step performance, and optional fleet costs for one configuration.

    **The question.** Can the accelerator hold the workload whose speed we
    are quoting?

    **The method.** Compare the bytes that must stay on each accelerator
    with its capacity. A single device runs a forward pass. With a fleet and
    multiple nodes selected, the estimate covers a training step. Time spent
    exchanging gradients reduces the fraction of peak arithmetic the fleet
    delivers. That fraction also enters the power estimate when the caller
    supplies a fleet and an operating period.

    **A worked case.** ResNet50 on an H100 at fp16 and 0.5 efficiency passes
    the memory check with 0.051 GB of weights. A batch of 16 images takes
    0.275 ms and uses 48.2% of peak arithmetic throughput. With no fleet,
    the cost level reads SKIPPED.

    **How to read a pass.** Performance can pass even if a batch takes longer
    than your deadline. Compare the reported time with the deadline yourself.
    A distributed footprint that fits earns SKIPPED for feasibility because
    temporary buffers can still exhaust memory.
    """
    @staticmethod
    def evaluate(
        scenario_name: str,
        model_obj: Any,
        hardware_obj: Any,
        batch_size: int,
        precision: str,
        efficiency: float,
        fleet_obj: Optional[Any] = None,
        nodes: int = 1,
        duration_days: Optional[float] = None,
        seq_len: int = 2048,
    ) -> SystemEvaluation:
        """Compose performance and optional economics into a system scorecard.

        Parameters
        ----------
        scenario_name : str
            Display label carried into the result.
        model_obj : Any
            Workload registry object accepted by the selected solver.
        hardware_obj : Any
            Accelerator registry object used by the single-node path.
        batch_size : int
            Positive global samples or sequences per modeled step, as defined by the selected
            solver.
        precision : str
            Registered numerical precision such as fp16.
        efficiency : float
            Fraction of peak arithmetic throughput available, from 1e-9 through 1 inclusive.
        fleet_obj : Any, optional
            The fleet supplies the hardware and node count for distributed training. With
            duration_days it also supplies the fleet for costs, even for single-device
            inference.
        nodes : int, optional
            With a fleet, one selects single-device inference and any other value selects
            distributed training. Without a fleet the evaluator always uses one device.
        duration_days : float, optional
            Nonnegative operating period for the fleet. Zero days yields zero operating
            cost. Omitting this argument skips the economics calculation.
        seq_len : int, optional
            Tokens per training sequence for the distributed model. A single-device
            scorecard evaluates a forward step using the registered work per sample.

        Returns
        -------
        SystemEvaluation
            Feasibility and performance levels plus optional macro costs. Memory uses GB,
            latency ms, throughput 1/s, TCO USD, and carbon metric tons. Distributed memory
            feasibility and performance fail if the modeled per-accelerator
            footprint exceeds capacity. Otherwise full distributed feasibility
            is SKIPPED; performance PASS is not an SLA comparison.

        See Also
        --------
        mlsysim.engine.solvers.performance.SingleNodeModel.solve : Evaluate a single accelerator.
        mlsysim.engine.solvers.distributed.DistributedModel.solve : Evaluate distributed training.

        Notes
        -----
        Single-node memory utilization = footprint/capacity. Distributed effective MFU =
        ``node_mfu * scaling_efficiency``. Communication lengthens the step without adding
        useful arithmetic, so the fleet sustains only this fraction of peak throughput.
        EconomicsModel uses the reported MFU to estimate power. The scorecard divides carbon_kg
        by 1000 to report metric tons.

        Solver defaults apply, including TP=1 and PP=1 for the distributed path. The pipeline
        connects outputs by argument names; model and hardware must be compatible.

        The distributed check covers modeled training state on each accelerator.
        SLA thresholds, runtime workspaces, and custom ZeRO or accumulation settings
        are outside this scorecard. Solver exceptions propagate.

        Examples
        --------
        >>> from mlsysim import Models, Hardware
        >>> r = SystemEvaluator.evaluate("small", Models.Vision.ResNet50,
        ...     Hardware.Cloud.H100, 1, "fp16", 0.5)
        >>> r.feasibility.status == "PASS" and r.macro.status == "SKIPPED"
        True
        """
        
        from .solvers import SingleNodeModel, DistributedModel, EconomicsModel
        from .pipeline import Pipeline

        resolvers = []
        if nodes == 1 or fleet_obj is None:
            resolvers.append(SingleNodeModel())
            placement = {"hardware": hardware_obj}
        else:
            resolvers.append(DistributedModel())
            placement = {"fleet": fleet_obj, "tp_size": 1, "pp_size": 1}


        pipeline = Pipeline(resolvers, name=f"Eval_{scenario_name}")
        
        results = pipeline.run(
            model=model_obj,
            batch_size=batch_size,
            precision=precision,
            efficiency=efficiency,
            seq_len=seq_len,
            raise_errors=False,
            **placement,
        )

        if "SingleNodeModel" in results:
            profile = results["SingleNodeModel"]
            # A forward pass can fit even when generation would fill memory
            # with keys and values saved from earlier tokens.
            if seq_len and hasattr(model_obj, "get_kv_cache_size"):
                kv = model_obj.get_kv_cache_size(seq_len, batch_size, resolve_precision(precision)[1])
                if profile.feasible and profile.memory_footprint + kv > hardware_obj.memory.capacity:
                    warnings.warn(
                        f"This scorecard covers one forward pass and leaves out the KV cache. Generating text with "
                        f"batch {batch_size} and {seq_len} tokens of context needs another {kv.to('GB'):~.1f}, "
                        f"which does not fit. Use ServingModel or 'mlsysim serve'.",
                        stacklevel=2,
                    )
            feasibility = EvaluationLevel(
                level_name="Memory Feasibility",
                status="PASS" if profile.feasible else "FAIL",
                summary=f"{profile.memory_footprint.to('GB'):~.1f} / {hardware_obj.memory.capacity.to('GB'):~.1f} used",
                metrics={
                    "memory_used_gb": profile.memory_footprint.to('GB').magnitude,
                    "memory_capacity_gb": hardware_obj.memory.capacity.to('GB').magnitude,
                    "memory_utilization": (profile.memory_footprint / hardware_obj.memory.capacity).to_base_units().magnitude,
                }
            )
            performance = EvaluationLevel(
                level_name="Single Node Performance",
                status="PASS" if profile.feasible else "FAIL",
                summary=f"{profile.bottleneck} Bound" if profile.feasible else f"{profile.bottleneck} Bound (infeasible)",
                metrics={
                    "latency": profile.latency.m_as("ms"),
                    "throughput": profile.throughput.m_as("1/s"),
                    "mfu": profile.mfu
                }
            )
        elif "DistributedModel" in results:
            dist_res = results["DistributedModel"]
            # Communication and idle pipeline slots leave only a fraction
            # of each node’s useful arithmetic rate available to the fleet.
            effective_mfu = dist_res.node_profile.mfu * dist_res.scaling_efficiency
            feasibility = _distributed_memory_level(dist_res.node_profile, fleet_obj.node.accelerator.memory.capacity)
            performance_summary = f"Scaling Efficiency: {dist_res.scaling_efficiency:.1%}"
            if not dist_res.node_profile.feasible:
                performance_summary += " (offload estimate; modeled training state exceeds accelerator capacity)"
            performance = EvaluationLevel(
                level_name="Fleet Performance",
                status="PASS" if dist_res.node_profile.feasible else "FAIL",
                summary=performance_summary,
                metrics={
                    "step_latency": dist_res.step_latency_total.m_as("ms"),
                    "comm_overhead": dist_res.communication_latency.m_as("ms"),
                    "fleet_throughput": dist_res.effective_throughput.m_as("1/s"),
                    "mfu": effective_mfu,
                    "node_mfu": dist_res.node_profile.mfu,
                    "scaling_efficiency": dist_res.scaling_efficiency,
                }
            )
        else:
            raise RuntimeError("Pipeline failed to produce a valid performance model result.")

        macro = EvaluationLevel(level_name="Macro", status="SKIPPED", summary="No Ops config provided", metrics={})
        if fleet_obj is not None and duration_days is not None:
            # A distributed step includes time spent on communication and bubbles.
            # Use the same achieved MFU shown above to estimate dynamic power.
            econ_res = EconomicsModel().solve(fleet_obj, duration_days, mfu=performance.metrics["mfu"])
            macro = EvaluationLevel(
                level_name="Economics & Sustainability",
                status="PASS",
                summary=f"TCO: ${econ_res.tco_usd:,.0f}",
                metrics={
                    "tco_usd": econ_res.tco_usd,
                    "carbon_footprint": econ_res.carbon_footprint_kg / 1000.0,  # kg -> metric tons
                    "energy_cost": econ_res.opex_energy_usd,
                    "capex": econ_res.capex_usd
                }
            )

        return SystemEvaluation(
            scenario_name=scenario_name,
            feasibility=feasibility,
            performance=performance,
            macro=macro
        )
