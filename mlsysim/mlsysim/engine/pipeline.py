"""How does one solver supply the inputs to the next?

Start with the example below. ScalingModel chooses a parameter count from a
training budget. SingleNodeModel needs a workload, so Pipeline builds one
from that count. Read Pipeline.explain for the declared inputs and outputs,
then Pipeline.run for the rules that pass values between stages.

Example
-------
>>> from mlsysim.engine.pipeline import Pipeline
>>> from mlsysim import Hardware, Q_
>>> from mlsysim.solvers import ScalingModel, SingleNodeModel
>>> pipe = Pipeline([ScalingModel(), SingleNodeModel()])
>>> result = pipe.run(compute_budget=Q_("1e18 flop"), hardware=Hardware.Cloud.A100)
>>> result["SingleNodeModel"].feasible
True
"""

from __future__ import annotations

import warnings
from typing import Any, Dict, List
from .solvers import BaseResolver
from .results import DistributedResult


class CompositionError(Exception):
    """Raised when two resolvers cannot be connected."""
    pass


class Pipeline:
    """The results of an ordered chain of solvers, indexed by solver class name.

    **The question.** Given a budget for training, will the resulting model
    fit on the accelerator chosen for inference?

    **The method.** Each solver sees the inputs whose names appear in its
    solve method. Its result fields join the inputs for later stages. If a
    stage supplies a new value under the same name, later stages see that
    value. The original results remain available by class name.

    **A worked case.** ScalingModel budgets 20 tokens per parameter and 6 FLOPs per parameter
    per token. Doubling the parameter count also doubles the token count, so the budget grows
    with the square of model size. The example’s 1e18 FLOPs buy 91,287,093 parameters after
    rounding. Pipeline builds a dense workload with a multiply and an add per weight. At 2 bytes
    per FP16 weight, SingleNodeModel reports 182.6 MB on the A100. Training also needs space for
    gradients and optimizer state.

    **What to check.** The pipeline matches names. It cannot tell whether a
    batch count means images or sequences. Check the meaning and units at
    each handoff, especially when a stage replaces a value you supplied.

    Parameters
    ----------
    resolvers : list[BaseResolver]
        Ordered list of models and solvers to execute.
    name : str, optional
        Human-readable pipeline name.
    """

    def __init__(self, resolvers: List[BaseResolver], name: str = "Pipeline"):
        if not resolvers:
            raise ValueError("Pipeline requires at least one resolver.")
        self.resolvers = resolvers
        self.name = name
        self.callbacks = []

    def register_callback(self, callback: Any):
        """Register an observer whose on_stage_end method receives each result."""
        self.callbacks.append(callback)

    def explain(self) -> str:
        """List stages and flag declared inputs missing from earlier outputs.

        The first stage takes inputs from the caller. Later checks use ``requires``, which can
        omit required arguments. Read each ``solve`` signature for the full list.
        """
        lines = [f"═══ {self.name} ═══", ""]

        from .walls import walls_for_resolver, Domain

        produced_concepts = set()

        for i, resolver in enumerate(self.resolvers):
            cls = resolver.__class__
            resolver_walls = walls_for_resolver(cls.__name__)
            tag = ", ".join(f"Wall {w.number}: {w.name}" for w in resolver_walls) or "?"
            produces_name = cls.produces.__name__ if cls.produces else "Any"

            lines.append(f"  Stage {i+1}: {cls.__name__}")
            lines.append(f"    walls:    {tag}")
            lines.append(f"    requires: {cls.requires}")
            lines.append(f"    produces: {produces_name}")

            missing = set(cls.requires) - produced_concepts
            if missing and i > 0:
                lines.append(f"    ⚠ needs {missing} — must be provided at run()")

            # Include names that run can supply even without a matching field.
            if cls.produces:
                produced_concepts.add(produces_name)
                if hasattr(cls.produces, "model_fields"):
                    produced_concepts.update(cls.produces.model_fields.keys())
                    if issubclass(cls.produces, DistributedResult):
                        produced_concepts.add("mfu")
                    if "optimal_parameters" in cls.produces.model_fields:
                        produced_concepts.update({"workload", "model"})

            if i < len(self.resolvers) - 1:
                lines.append(f"    {'│':>4}")

        lines.append("")
        lines.append(f"  Flow: {' → '.join(s.__class__.__name__ for s in self.resolvers)}")

        domain_order = list(Domain)
        covered = set()
        for resolver in self.resolvers:
            for w in walls_for_resolver(resolver.__class__.__name__):
                covered.add(w.domain)
        covered_names = [d.value for d in domain_order if d in covered]
        lines.append(f"  Domains covered: {', '.join(covered_names)}")

        lines.append("")
        return "\n".join(lines)

    def run(self, **kwargs) -> Dict[str, Any]:
        """Execute ordered solvers and expose their fields to later stages.

        Parameters
        ----------
        **kwargs : Any
            Inputs with the units required by each solver. Values are matched to solve parameter
            names. Earlier result fields overwrite same-named accumulated inputs for subsequent
            stages.

        Returns
        -------
        dict
            Original stage results keyed by resolver class name. Repeated instances of the same
            class overwrite that key, although each stage executes.

        Notes
        -----
        For stage i, inputs are the accumulated fields matching its solve signature; after
        solve, accumulated fields are updated from the result model. Stage order is the
        constructor order.

        Callers must match meanings and units. If you supply only ``model`` or only
        ``workload``, both names initially refer to it. Later result fields update their own
        names independently. A DistributedResult supplies fleet-wide MFU (replica MFU times
        scaling efficiency) as the mfu input to later stages. A ScalingResult can
        synthesize a Workload with forward work 2P FLOPs. A required absent
        duration_days defaults to 30.

        The caller chooses stage order and compatible units. Unknown keywords
        trigger a warning unless reserved by the pipeline. Missing arguments
        and solver or callback exceptions propagate. The pipeline does not
        undo callbacks or catch exceptions when given ``raise_errors=False``.

        Examples
        --------
        >>> from mlsysim import Q_
        >>> from mlsysim.solvers import FailureIntervalModel
        >>> result = Pipeline([FailureIntervalModel()]).run(component_mtbf=Q_(100,"h"),
        ...     n_components=10, run_duration=Q_(20,"h"))
        >>> result["FailureIntervalModel"].expected_failures
        2.0
        """
        import inspect
        from ..core.units import Q_
        from ..models.types import Workload

        accepted = {"workload", "model", "duration_days", "raise_errors"}
        for resolver in self.resolvers:
            accepted.update(inspect.signature(resolver.solve).parameters)
        unknown = sorted(set(kwargs) - accepted)
        if unknown:
            warnings.warn(f"{self.name} ignores {', '.join(unknown)}: no stage accepts it.", stacklevel=2)

        accumulated = dict(kwargs)
        if "workload" in accumulated and "model" not in accumulated:
            accumulated["model"] = accumulated["workload"]
        elif "model" in accumulated and "workload" not in accumulated:
            accumulated["workload"] = accumulated["model"]

        stage_results = {}

        for resolver in self.resolvers:
            cls = resolver.__class__
            sig = inspect.signature(resolver.solve)
            valid_kwargs = {}
            for param_name, param in sig.parameters.items():
                if param_name == "self":
                    continue
                if param_name in accumulated:
                    valid_kwargs[param_name] = accumulated[param_name]
                elif param_name == "duration_days" and param.default is inspect.Parameter.empty:
                    valid_kwargs["duration_days"] = accumulated.get("duration_days", 30.0)
                elif param.default is inspect.Parameter.empty:
                    # Let Python identify the missing argument in the solver call.
                    pass

            result = resolver.solve(**valid_kwargs)

            stage_name = cls.__name__
            stage_results[stage_name] = result

            for callback in self.callbacks:
                if hasattr(callback, "on_stage_end"):
                    callback.on_stage_end(stage_name=stage_name, result=result)

            result_type = type(result)
            if hasattr(result_type, "model_fields"):
                for field_name in result_type.model_fields:
                    accumulated[field_name] = getattr(result, field_name)
                if "optimal_parameters" in result_type.model_fields and "model" not in accumulated:
                    # Each dense weight contributes a multiply and an add.
                    synth = Workload(
                        name="ScalingOptimalWorkload",
                        architecture="Dense",
                        parameters=result.optimal_parameters,
                        inference_flops=2 * result.optimal_parameters.m_as("param") * Q_("1 flop"),
                    )
                    accumulated["model"] = synth
                    accumulated["workload"] = synth
                if isinstance(result, DistributedResult):
                    accumulated["mfu"] = result.node_profile.mfu * result.scaling_efficiency

        return stage_results

    def __repr__(self) -> str:
        resolvers_str = " → ".join(s.__class__.__name__ for s in self.resolvers)
        return f"Pipeline({resolvers_str})"

    def __len__(self) -> int:
        return len(self.resolvers)
