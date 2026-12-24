"""Which combination of settings costs least on a finite grid.

Read ``ExhaustiveBackend.compile`` for the ranges and spacing. Follow ``solve``
from the samples along each axis to the cost of each combination.
"""

import time
from typing import Any, Callable, List, Tuple
import numpy as np
from .protocol import OptimizerProtocol, OptimizationResult

class ExhaustiveBackend(OptimizerProtocol):
    """The lowest sampled cost and the coordinates that attain it.

    **The question.** Which of the settings we try gives the shortest run time?

    **The method.** Space samples evenly along each axis and try every combination.
    A jump in cost cannot hide a cheaper sampled point. Each extra axis multiplies
    both the work and the space for the cost array by ``grid_size``.

    **A worked case.** Let x workers split 16 seconds of work and spend x seconds
    coordinating. Sample 3 worker counts from 1 through 7. The middle point wins.
    With 4 workers the job takes 8.00 seconds, split equally between work and
    coordination.

    A narrow minimum can fall between samples. The solver treats every finite cost below the
    penalty threshold as feasible. Keep valid costs below that threshold and assign invalid
    settings at least that much.
    """

    def __init__(self):
        self.objective_fn: Callable = None
        self.ranges: List[Tuple[float, float]] = None
        self.grid_size: int = None

    def compile(self, objective_fn: Callable[[Any], float],
                ranges: List[Tuple[float, float]],
                grid_size: int = 100) -> Any:
        """Store an objective and uniform-grid configuration.

        Parameters
        ----------
        objective_fn : callable
            Objective to minimize; accepts a NumPy vector and returns a scalar cost.
        ranges : list of tuple of float
            Lower and upper coordinate bounds in the objective's input units.
        grid_size : int, optional
            Positive samples per coordinate; default 100.

        Returns
        -------
        ExhaustiveBackend
            This instance, with the supplied search configuration stored.

        Notes
        -----
        Grid coordinates will be linspace(lower, upper, grid_size).

        Callers supply a nonempty list of ordered finite ranges and use
        consistent objective units.

        Compilation stores the inputs without evaluating the objective or
        validating the complete grid.

        Examples
        --------
        >>> backend = ExhaustiveBackend()
        >>> backend.compile(lambda x: x[0]**2, [(0, 1)], 3) is backend
        True
        """
        self.objective_fn = objective_fn
        self.ranges = ranges
        self.grid_size = grid_size
        return self

    def solve(self, **kwargs) -> OptimizationResult:
        """Evaluate the grid and return its minimum objective value.

        Parameters
        ----------
        **kwargs : dict
            Accepted for protocol compatibility; currently ignored.

        Returns
        -------
        OptimizationResult
            Grid minimum in objective units, coordinates in input units, and elapsed milliseconds.

        Notes
        -----
        best = argmin(objective(x) for x in Cartesian_grid).

        Compile the backend before solving. Objective values must be ordered
        numbers. Feasibility requires a finite cost and the penalty test
        ``objective < 1e10``; it is not a separate constraint check.

        The selected point minimizes the sampled grid only. It need not be
        the minimum over the continuous domain, and constraints must be encoded
        in the objective by the caller.

        The first minimum wins a tie. With a finite minimum the search ignores NaNs. If costs
        contain only NaNs and positive infinity, the selected cost can be NaN. An all-NaN grid
        returns the first point as infeasible.

        Examples
        --------
        >>> result = ExhaustiveBackend().compile(lambda x: (x[0]-1)**2, [(0, 2)], 3).solve()
        >>> result.best_configuration["optimal_variable"]
        1.0
        """
        if not self.objective_fn:
            raise ValueError("Optimizer must be compiled before solving.")

        start_time = time.time()

        # A single axis needs no mesh, but the objective still expects a vector.
        if len(self.ranges) == 1:
            lo, hi = self.ranges[0]
            grid = np.linspace(lo, hi, self.grid_size)
            values = np.array([self.objective_fn(np.array([x])) for x in grid], dtype=float)
            best_idx = 0 if bool(np.all(np.isnan(values))) else int(np.nanargmin(values))
            best_val = float(grid[best_idx])
            optimal_obj = float(values[best_idx])
        else:
            axes = [np.linspace(lo, hi, self.grid_size) for lo, hi in self.ranges]
            mesh = np.meshgrid(*axes, indexing="ij")
            flat_points = np.column_stack([m.ravel() for m in mesh])
            values = np.array([self.objective_fn(pt) for pt in flat_points], dtype=float)
            best_idx = 0 if bool(np.all(np.isnan(values))) else int(np.nanargmin(values))
            best_val = [float(v) for v in flat_points[best_idx]]
            optimal_obj = float(values[best_idx])

        solve_time_ms = (time.time() - start_time) * 1000

        feasible = bool(np.isfinite(optimal_obj) and optimal_obj < 1e10)

        total_points = self.grid_size ** len(self.ranges)

        return OptimizationResult(
            feasible=feasible,
            optimal_value=optimal_obj,
            best_configuration={
                "optimal_variable": best_val[0] if isinstance(best_val, list) else best_val,
                "optimal_variables": best_val if isinstance(best_val, list) else [best_val],
            },
            metrics={"grid_points_evaluated": total_points},
            solver_name="numpy.exhaustive_grid",
            solve_time_ms=solve_time_ms,
        )
