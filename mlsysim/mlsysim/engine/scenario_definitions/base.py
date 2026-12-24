"""Start with ``BaseScenario`` to compare cases that differ in selected inputs. Read ``Scenario``
for a workload on a device or fleet, from memory and latency checks to annual operating costs.
"""


from __future__ import annotations
import warnings
from pydantic import BaseModel, ConfigDict, Field


class BaseScenario(BaseModel):
    """A comparison starts with a copy of a named scenario.

    Use ``variant`` to change selected inputs while keeping the others. A nested object still
    belongs to both cases, so editing it in place can change both.

    Notes
    -----
    Equation: each named replacement overrides the corresponding original field.

    Assumptions: A variant shares unchanged nested objects and does not revalidate replacement
    fields.

    Excludes: A variant is not a deep clone or a validation boundary.

    References
    ----------
    Derivation: Pydantic ``model_copy`` supplies the shallow update used by ``variant``.

    Examples
    --------
    >>> case = BaseScenario(name="original", description="stated inputs")
    >>> case.variant(name="comparison").name
    'comparison'
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    model_config = ConfigDict(arbitrary_types_allowed=True)

    name: str
    description: str

    def variant(self, **changes) -> "BaseScenario":
        """Return a shallow copy, raising ValueError for unknown field names.

        Equation: Pydantic ``model_copy(update=changes)`` after checking field
        names. Replacement values are not revalidated.
        """
        unknown = changes.keys() - type(self).model_fields.keys()
        if unknown:
            raise ValueError(f"Unknown {type(self).__name__} fields: {', '.join(sorted(unknown))}")
        return self.model_copy(update=changes)


def _usd_per_hour(rate) -> float:
    """A GPU-hour price as a plain number of dollars per hour."""
    return rate.to("USD/hour").magnitude


from typing import Optional, Union
from ...core.units import Q_
from ...core.types import Quantity
from ...models.types import Workload
from ...hardware.types import HardwareNode
from ...systems.types import Fleet
from ...core.exceptions import OOMError, SLAViolation
from ..evaluation import SystemEvaluation, EvaluationLevel, _distributed_memory_level
from mlsysim.core._rounding import at_most


class Scenario(BaseScenario):
    """A workload runs on an accelerator or a fleet.

    Use ``evaluate`` to check memory, data supply and latency alongside annual cost and
    emissions. A data stall can fail feasibility even when latency passes. A fleet uses a
    training step where a single device uses a forward pass.
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenarios"
    model_config = ConfigDict(arbitrary_types_allowed=True)

    name: str
    description: str
    application: Optional[str] = None  # product or domain label
    workload: Workload
    system: Union[Fleet, HardwareNode]

    # Constraints (SLAs)
    sla_latency: Optional[Quantity] = None  # time limit for the selected task
    target_scope: str = Field(default="profile", pattern="^(profile|training_step|ttft)$")
    target_accuracy: Optional[float] = None  # stored quality target, outside evaluate
    power_budget: Optional[Quantity] = None  # stored power limit, outside evaluate
    rate_substitution: Optional[str] = None  # alternate format for throughput lookup

    @property
    def is_distributed(self) -> bool:
        """Identify whether the scenario supplies a fleet object.

        Returns
        -------
        bool
            True for a Fleet system, false for a HardwareNode.

        Notes
        -----
        Equation: only a Fleet selects distributed execution.

        Assumptions: system satisfies the Scenario union type.
        Even a fleet with a single node selects the distributed branch.

        Excludes: inferring parallelism from accelerator count
        or predicting a speedup.

        References
        ----------
        Derivation: the system type selects DistributedModel or SingleNodeModel.

        Examples
        --------
        >>> from mlsysim import Scenario, Models, Hardware
        >>> scenario = Scenario(name='Example', description='Single device',
        ...                     workload=Models.Vision.ResNet50, system=Hardware.Cloud.H100)
        >>> scenario.is_distributed
        False
        """
        return isinstance(self.system, Fleet)

    def evaluate(self, batch_size: int = 1, precision: str = "fp16") -> SystemEvaluation:
        """Compose feasibility, performance, and annual accounting summaries.

        Parameters
        ----------
        batch_size : int, default: 1
            Positive batch count forwarded to the selected performance solver.
            Its work unit follows that solver: samples for generic single-node
            inference and the distributed solver's default training convention.
        precision : str, default: 'fp16'
            Registered weight format used for weight size and performance.

        Returns
        -------
        SystemEvaluation
            Three levels containing status, explanation, and metrics: weight/data
            feasibility, latency/SLA performance, and annual carbon/TCO estimates.
            The carbon_kg and tco_usd fields give kilograms and US dollars.
            A FAIL level does not stop later calculations. For a fleet, exceeding memory on one
            accelerator gives FAIL. A fit gives SKIPPED for memory because full distributed
            feasibility remains unassessed.
            WARNING indicates that the profile cannot assess the requested task.

        Notes
        -----
        Equation: modeled resident memory must fit and declared data supply must
        meet demand. Performance requires memory fit and satisfaction of any
        latency SLA for the same unit of work. Macro metrics come from EconomicsModel
        with duration_days=365 and its other default assumptions.

        Assumptions: a Fleet uses DistributedModel. A HardwareNode uses
        SingleNodeModel. A target scoped to the profile uses the corresponding
        training step or forward pass. For a fleet, the default distributed training profile
        provides the per-accelerator footprint. A known overflow fails the
        check. Full fleet feasibility is otherwise unassessed. For annual costs,
        the single-node branch constructs a single-node
        fleet with an Ethernet_10G fabric. Declared data_rate is checked through
        DataModel. Macro status is always PASS because it has no threshold here.

        Excludes: validation of target_accuracy or power_budget (stored fields
        not evaluated by this method), KV-aware serving capacity, allocator
        reserve, user-selected distributed sharding and gradient accumulation,
        and matching macro utilization to the performance result. Solver defaults
        must be reviewed before treating the combined scorecard as a deployment.

        References
        ----------
        Derivation: this orchestration method composes existing solver results
        and applies explicit comparisons to weight capacity, data supply, and
        latency. It does not introduce a new performance law. Annual economics
        is a separate default scenario rather than measured operating cost.

        Examples
        --------
        >>> from mlsysim import Scenario, Models, Hardware
        >>> scenario = Scenario(name='Example', description='Single device',
        ...                     workload=Models.Vision.ResNet50, system=Hardware.Cloud.H100)
        >>> result = scenario.evaluate()
        >>> result.feasibility.metrics['weight_size'] == scenario.workload.size_in_bytes('fp16')
        True
        >>> result.macro.status
        'PASS'
        """
        from ..solvers import DistributedModel, EconomicsModel

        # Check the footprint against memory on each accelerator.
        hardware = self.system.node.accelerator if self.is_distributed else self.system

        from ..solvers import DataModel

        weights = self.workload.size_in_bytes(precision=precision)

        data_status = "PASS"
        data_summary = ""
        if self.workload.data_rate:
            ds = DataModel().solve(self.workload.data_rate, hardware)
            if ds.is_stalled:
                data_status = "FAIL"
                data_summary = f" | Data Wall: Pipeline Stalled ({ds.utilization:.1f}x capacity)"
            else:
                data_summary = f" | Data Pipeline: OK ({ds.utilization * 100:.1f}%)"

        if self.is_distributed:
            solver = DistributedModel()
            with hardware.substituted_rate(precision, self.rate_substitution):
                perf = solver.solve(self.workload, self.system, batch_size=batch_size, precision=precision)
            mem_feasible = perf.node_profile.feasible
            l1 = _distributed_memory_level(perf.node_profile, hardware.memory.capacity)
            actual_latency = perf.step_latency_total
            throughput = perf.effective_throughput
            perf_metrics = {
                "latency": actual_latency,
                "throughput": throughput,
                "scaling_eff": perf.scaling_efficiency,
                "mfu": perf.node_profile.mfu * perf.scaling_efficiency,
                "node_mfu": perf.node_profile.mfu,
                "sla_latency": self.sla_latency,
            }
        else:
            from ..solvers import SingleNodeModel

            with hardware.substituted_rate(precision, self.rate_substitution):
                perf = SingleNodeModel().solve(self.workload, self.system, batch_size=batch_size, precision=precision)
            mem_feasible = perf.feasible
            unit = "MB" if weights < Q_("1 GB") else "GB"
            usage = f"{perf.memory_footprint.to(unit):.1f~P} / {hardware.memory.capacity.to(unit):.1f~P}"
            l1 = EvaluationLevel(
                level_name="Feasibility", status="PASS" if mem_feasible else "FAIL",
                summary=f"Model fits in memory ({usage})" if mem_feasible else f"OOM: {usage}",
            )
            actual_latency = perf.latency
            throughput = perf.throughput
            perf_metrics = {
                "latency": actual_latency,
                "throughput": throughput,
                "bottleneck": perf.bottleneck,
                "sla_latency": self.sla_latency,
            }

        l1.metrics.update(weight_size=weights, capacity=hardware.memory.capacity, data_stalled=data_status == "FAIL")
        l1.summary += data_summary
        if data_status == "FAIL":
            l1.status = "FAIL"

        profile_scope = "training_step" if self.is_distributed else "forward_pass"
        if self.target_scope in ("profile", profile_scope):
            meets_latency = self.sla_latency is None or at_most(actual_latency, self.sla_latency)
            p_status = "PASS" if mem_feasible and meets_latency else "FAIL"
            p_summary = f"Latency: {actual_latency:.2f~P} (Target: {self.sla_latency or 'N/A'})"
        else:
            # The profile times a different task. Keep its
            # reference metrics without treating them as evidence for the task.
            reference = profile_scope.replace("_", " ")
            perf_metrics.update(latency_scope=profile_scope, target_scope=self.target_scope)
            if l1.status != "FAIL":
                l1.status = "WARNING"
            l1.summary = f"Reference {reference} only. {l1.summary}. Task memory is unassessed."
            p_status = "WARNING"
            p_summary = f"Reference {reference} takes {actual_latency:.2f~P}. "
            if self.target_scope == "ttft":
                p_summary += "Time to first token (TTFT) is unassessed. Use ServingModel.solve with the prompt length."
            else:
                p_summary += (
                    "Training-step latency is unassessed. Use SingleNodeModel.solve "
                    "with is_training=True, sequence length and a fine-tuning strategy."
                )
        if not mem_feasible:
            p_summary += " (offload estimate; modeled footprint exceeds accelerator capacity)"
        l2 = EvaluationLevel(level_name="Performance", status=p_status, summary=p_summary, metrics=perf_metrics)

        # Annual accounting expects a fleet even for a standalone accelerator.
        if self.is_distributed:
            sim_fleet = self.system
        else:
            from ...systems.types import Node, Fleet
            from ...systems.registry import Fabrics

            dummy_node = Node(name="Standard", accelerator=hardware, accelerators_per_node=1, intra_node_bw="50 GB/s")
            sim_fleet = Fleet(name="SimFleet", node=dummy_node, count=1, fabric=Fabrics.Ethernet_10G)

        # EconomicsModel internally delegates to SustainabilityModel and merges
        # its results, so we only need one call (avoids computing energy twice).
        with warnings.catch_warnings():
            # A missing price is reported in the summary below.
            warnings.simplefilter("ignore", UserWarning)
            econ = EconomicsModel().solve(sim_fleet, duration_days=365)

        m_summary = f"Annual Carbon: {econ.carbon_footprint_kg:.1f} kg | TCO: ${econ.tco_usd:,.0f}"
        if econ.constraint_trace:
            m_summary += f" ({econ.constraint_trace[0]})"
        l3 = EvaluationLevel(
            level_name="Macro",
            status="PASS",
            summary=m_summary,
            metrics={"carbon_kg": econ.carbon_footprint_kg, "tco_usd": econ.tco_usd},
        )

        return SystemEvaluation(scenario_name=self.name, feasibility=l1, performance=l2, macro=l3)

    def validate(self, batch_size: int = 1, precision: str = "fp16") -> bool:
        """Raise when the scenario's implemented feasibility or latency check fails.

        Parameters
        ----------
        batch_size : int, default: 1
            Positive batch count forwarded unchanged to evaluate.
        precision : str, default: 'fp16'
            Registered numeric format forwarded unchanged to evaluate.

        Returns
        -------
        bool
            True when feasibility has no failure and performance passes for the requested
            latency scope. A fleet can return True with feasibility marked SKIPPED.

        Raises
        ------
        OOMError
            The first evaluation level fails, including a data-pipeline failure
            as well as an accelerator memory overflow in either profile.
        SLAViolation
            Performance fails after feasibility passes, for example on a latency miss.
        ValueError
            The generic profile cannot assess the requested unit of work.

        Notes
        -----
        Equation: validate requires a nonfailing feasibility level and a PASS
        performance level. Feasibility failures are raised first.

        Assumptions: evaluate defines the entire check scope. This method reruns
        that evaluation, including annual accounting, rather than using a cache.

        Excludes: checks for target_accuracy, power_budget, macro thresholds,
        KV residency, physical deployment safety, and validity of every modeling
        assumption. A passing result covers only the implemented comparisons.

        References
        ----------
        Derivation: translate the two evaluation statuses into exceptions in
        feasibility-first order. No new numerical calculation is performed beyond
        the delegated scenario evaluation.

        Examples
        --------
        >>> from mlsysim import Scenario, Models, Hardware
        >>> scenario = Scenario(name='Example', description='Single device',
        ...                     workload=Models.Vision.ResNet50, system=Hardware.Cloud.H100)
        >>> scenario.validate()
        True
        """
        eval_res = self.evaluate(batch_size=batch_size, precision=precision)

        if eval_res.feasibility.status == "FAIL":
            raise OOMError(f"Feasibility Failure: {eval_res.feasibility.summary}")

        if eval_res.performance.status == "FAIL":
            raise SLAViolation(f"Performance Failure: {eval_res.performance.summary}")
        if eval_res.performance.status == "WARNING":
            raise ValueError(eval_res.performance.summary)

        return True
