"""Which of the proposed designs performs best within the stated limits?

Start with DSE.search and its example. SearchSpace lists the choices for
each setting. A Constraint rules out a design even if it wins on speed or
cost. The Objective names the metric that orders the remaining designs.
"""

from typing import Dict, Any, List, Optional, Callable
from pydantic import BaseModel, Field
import itertools
from operator import itemgetter
import logging
import math
import re

from ..core.units import ureg

logger = logging.getLogger(__name__)


class SearchSpace(BaseModel):
    """
    Defines the dimensions and discrete bounds of the design space.
    Example: {"tp": [1, 2, 4, 8], "pp": [1, 2, 4], "batch_size": [16, 32, 64]}
    """

    parameters: Dict[str, List[Any]]


class Objective(BaseModel):
    """
    The target metric to optimize.
    Example: "minimize: macro.metrics.tco_usd"
    """

    direction: str = Field(pattern="^(minimize|maximize)$")
    metric: str


class Constraint(BaseModel):
    """
    A hard boundary the system must not cross.
    Example: "performance.metrics.latency_ms < 50" or, for a metric that carries
    a unit, "latency < 50 ms"
    """

    expression: str


class DSE:
    """The best configuration on a finite grid and its closest competitors by score.

    **The question.** Which batch delivers the most images per second while
    keeping each batch within a deadline?

    **The method.** Try every combination of the supplied choices. The caller
    supplies the scoring function. Reject designs that fail feasibility or miss a limit. Skip
    missing, Boolean and NaN scores. Infinite scores can win, so filter them in the evaluator if
    they signal failure. Rank by objective, keeping trial order for ties.

    **A worked case.** Use SystemEvaluator for ResNet50 on an H100 at fp16
    and 0.5 efficiency. Try batches of 1, 16, and 64. Maximize
    ``performance.metrics.throughput`` with ``performance.metrics.latency <= 1``.
    This scorecard reports milliseconds. Batch 64 takes 1.071 ms, so batch 16
    wins at 58,115 images per second.

    **What it leaves out.** A batch between the listed sizes could do better.
    The search also accepts SKIPPED feasibility. Check what the evaluator
    tested before treating the winning design as one that will fit.
    """

    def __init__(self, space: Dict[str, List[Any]], objective: str, constraints: Optional[List[str]] = None):
        self.space = SearchSpace(parameters=space)

        if ":" in objective:
            direction, metric = [part.strip() for part in objective.split(":", 1)]
        else:
            m = re.match(r"^\s*(minimize|maximize)\s*\((.+)\)\s*$", objective, flags=re.IGNORECASE)
            if m:
                direction, metric = m.group(1), m.group(2).strip()
            else:
                raise ValueError(f"Invalid objective format: '{objective}'.")

        if not metric:
            raise ValueError(f"Invalid objective format: '{objective}'.")
        self.objective = Objective(direction=direction.lower(), metric=metric)
        self.constraints = [Constraint(expression=c) for c in (constraints or [])]
        self._units: Dict[str, Any] = {}  # metric path -> unit of its first value in a search
        self._limit_units: Dict[str, Any] = {}

    @staticmethod
    def _lookup(evaluation: Any, metric_path: str) -> Any:
        """Follow a dotted path through dictionaries and attributes."""
        parts = metric_path.split(".")
        current = evaluation
        for part in parts:
            if isinstance(current, dict):
                if part not in current:
                    raise ValueError(f"Unknown metric path: {metric_path!r}")
                current = current[part]
            elif hasattr(current, part):
                current = getattr(current, part)
            else:
                raise ValueError(f"Unknown metric path: {metric_path!r}")
        return current

    def _limit_metric(self, evaluation: Any, metric_path: str, unit: Any) -> Optional[float]:
        """Return the number to hold against a constraint's threshold."""
        value = self._lookup(evaluation, metric_path)
        own = getattr(value, "units", None)
        if unit is not None:
            if own is None:
                raise ValueError(f"{metric_path} has no unit, but its constraint is in {unit}")
            value = value.to(unit).magnitude
        elif own is not None:
            # A bare 950 means 950 ms for one candidate and 950 s for the next.
            if own != self._limit_units.setdefault(metric_path, own):
                raise ValueError(
                    f"{metric_path} is in {own} for one candidate and {self._limit_units[metric_path]} for another; "
                    "write the unit in the constraint"
                )
            value = value.magnitude
        if value is None or isinstance(value, bool):
            return None
        return None if math.isnan(value := float(value)) else value

    def _extract_raw_metric(self, evaluation: Any, metric_path: str) -> Optional[float]:
        """Read a score by path. An unknown path raises even if other scores are usable."""
        current = self._lookup(evaluation, metric_path)
        if current is None or isinstance(current, bool):
            return None
        unit = getattr(current, "units", None)
        first = self._units.setdefault(metric_path, unit)
        if (unit is None) != (first is None):
            raise ValueError(f"{metric_path} has a unit for some candidates and none for others")
        try:
            # Rank 900 ms ahead of 1 s: hold each metric to its first unit.
            if unit is not None:
                current = current.to(first)
            val = getattr(current, "magnitude", current)
            if val is None or isinstance(val, bool):
                return None
            fval = float(val)
            return fval if not math.isnan(fval) else None
        except (ValueError, TypeError):
            return None

    def _get_metric_value(self, evaluation: Any, metric_path: str) -> float:
        """Helper to extract an objective metric value via dotted path."""
        raw = self._extract_raw_metric(evaluation, metric_path)
        if raw is None:
            return float("inf") if self.objective.direction == "minimize" else -float("inf")
        return raw

    @staticmethod
    def _passes_feasibility(result: Any) -> bool:
        """Honor feasibility in scorecard objects, nested dumps, and flat CSV rows."""
        if isinstance(result, dict):
            if "feasibility" not in result:
                return result.get("f_status", "PASS") in {"PASS", "SKIPPED"}
            level = result["feasibility"]
        elif hasattr(result, "feasibility"):
            level = result.feasibility
        else:
            return True
        status = level.get("status") if isinstance(level, dict) else getattr(level, "status", None)
        return status in {"PASS", "SKIPPED"}

    def search(self, evaluator_fn: Callable[[Dict[str, Any]], Any]) -> Dict[str, Any]:
        """Enumerate a finite design grid and rank accepted evaluations.

        Parameters
        ----------
        evaluator_fn : callable
            Function receiving one parameter dictionary and returning a result object or
            dictionary. Objective and constraint paths must resolve to comparable numeric
            scalars. Scores with units use the first such score’s unit. Limits use
            the unit written in the constraint when supplied.

        Returns
        -------
        dict
            Best parameters, scalar objective, original best result, and up to five ranked
            candidate records. Ties retain enumeration order; an empty accepted set raises
            ValueError.

        Notes
        -----
        Write the unit in a constraint on a metric that has one: ``latency <= 50 ms``.
        A bare threshold is read in the metric's own unit, and the search raises
        ValueError if candidates report that metric in different units.

        Candidates are the Cartesian product of the configured parameter lists. Retain passing
        constraints and feasibility status PASS or SKIPPED when present. Scorecard
        objects, their nested dictionaries, and their flat exports use the same
        feasibility rule. Sort objective magnitudes
        ascending for minimize and descending for maximize.

        Use quantities throughout a metric or plain numbers throughout. The search
        raises ValueError if a metric has a unit for only some candidates. Constraint
        expressions have the form ``<metric> <op> <number> [unit]``, separated by spaces.

        The method does not provide continuous optimization, uncertainty, or causal
        interpretation of rankings. Evaluator exceptions skip candidates; if no
        candidate succeeds, the first one is the cause of the ValueError. Malformed
        constraints, unsupported operators, and non-finite thresholds raise ValueError
        before any candidate is evaluated. Supported operators are <, >, <=, >=, and ==.
        An unknown objective or constraint metric path raises ValueError on the first
        feasible result where the search tries to read it and cannot find it.

        Examples
        --------
        >>> search = DSE({"x": [1, 2, 3]}, "minimize: cost", ["cost >= 4"])
        >>> result = search.search(lambda p: {"cost": p["x"] ** 2})
        >>> result["best_params"]
        {'x': 2}
        """
        # Validate the whole constraint set before evaluator exceptions can be skipped.
        parsed_constraints = []
        for constraint in self.constraints:
            parts = constraint.expression.split(maxsplit=3)
            if len(parts) < 3:
                raise ValueError(
                    f"Constraint expression must be '<metric> <op> <threshold> [unit]', got: {constraint.expression!r}"
                )
            metric_path, op, threshold_str = parts[:3]
            try:
                unit = ureg.Unit(parts[3]) if len(parts) == 4 else None
            except Exception as exc:
                raise ValueError(f"Constraint unit is not known: {parts[3]!r}") from exc
            if op not in {"<", ">", "<=", ">=", "=="}:
                raise ValueError(f"Unsupported constraint operator: {op!r}")
            try:
                threshold = float(threshold_str)
            except ValueError as exc:
                raise ValueError(f"Constraint threshold must be a finite number, got: {threshold_str!r}") from exc
            if not math.isfinite(threshold):
                raise ValueError(f"Constraint threshold must be a finite number, got: {threshold_str!r}")
            parsed_constraints.append((metric_path, op, threshold, unit))

        logger.info(f"Starting DSE Search: {self.objective.direction} {self.objective.metric}")

        keys = list(self.space.parameters.keys())
        values = list(self.space.parameters.values())
        logger.info("Space size: %d configurations", math.prod(map(len, values)))

        self._units, self._limit_units = {}, {}
        first_error = None
        top_candidates = []
        maximize = self.objective.direction == "maximize"
        for combo in itertools.product(*values):
            params = dict(zip(keys, combo))
            try:
                result = evaluator_fn(params)

                # Check feasibility if present (SKIPPED is allowed for distributed scorecards)
                if not self._passes_feasibility(result):
                    continue

            except Exception as e:
                logger.debug(f"Candidate {params} failed evaluation: {e}")
                first_error = first_error or e
                continue

            raw_obj = self._extract_raw_metric(result, self.objective.metric)
            if raw_obj is None:
                continue
            obj_val = raw_obj

            if self.constraints:
                skip = False
                for metric_path, op, threshold, unit in parsed_constraints:
                    val = self._limit_metric(result, metric_path, unit)
                    if val is None:
                        skip = True
                    # 350 ms converts to 0.35000000000000003 s, which still meets "<= 0.35 s".
                    # Only explicit units enable tolerance for rounding at the boundary.
                    elif val == threshold or (unit is not None and math.isclose(val, threshold, rel_tol=1e-12)):
                        skip = op in ("<", ">")
                    elif op == "==":
                        skip = True
                    else:
                        skip = (val > threshold) == op.startswith("<")
                    if skip:
                        break
                if skip:
                    continue

            # Only the first five records are returned. Stable sorting keeps
            # earlier grid points ahead of later ones with an equal objective.
            top_candidates.append({"params": params, "objective_value": obj_val, "result": result})
            top_candidates.sort(key=itemgetter("objective_value"), reverse=maximize)
            del top_candidates[5:]

        if not top_candidates:
            raise ValueError("No valid configurations found in the search space.") from first_error

        best = top_candidates[0]

        return {
            "best_params": best["params"],
            "best_objective": best["objective_value"],
            "best_result": best["result"],
            "top_candidates": top_candidates,
        }
