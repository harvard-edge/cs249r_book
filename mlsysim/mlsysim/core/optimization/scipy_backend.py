"""Where a cost reaches a local minimum as a continuous setting varies.

Start with ``ScipyBackend.compile`` for the shape of the cost function.
Then read ``solve`` to see how constraints change the search method.
"""

import math
import time
from typing import Any, Callable, Optional, Tuple
import scipy.optimize
from .protocol import OptimizerProtocol, OptimizationResult

class ScipyBackend(OptimizerProtocol):
    """A candidate setting and its cost for a bounded continuous variable.

    **The question.** How much capacity should a job reserve to finish soonest?

    **The tension.** Sharing the work cuts compute time. Coordinating the workers
    takes longer as the group grows. For a cost with a single minimum,
    bounded scalar search tries intermediate
    allocations and narrows the interval around the lower costs.

    **A worked case.** Suppose a job takes 16 seconds of computation on a worker.
    With x worker equivalents from 1 through 7, allow ``16 / x`` seconds for computation
    and ``x`` seconds for coordination. The search finds 4.00 worker equivalents
    and 8.00 seconds in all. Near that point a small increase in capacity saves
    about as much compute time as it adds in coordination.

    **When to doubt it.** A switch in communication algorithms can make the cost
    jump. The search can miss a cheaper region beyond the jump. If workers must
    be whole, compare the allowed counts before choosing an allocation.
    """

    def __init__(self):
        self.objective_fn: Optional[Callable] = None
        self.bounds: Optional[Tuple[float, float]] = None
        self.constraints: list = []
        self.is_scalar = False

    def compile(self, objective_fn: Callable[[float], float], bounds: Tuple[float, float], constraints: list = None, is_scalar: bool = False) -> Any:
        """Store a single-variable objective and constraint configuration.

        Parameters
        ----------
        objective_fn : callable
            Cost to minimize. With ``is_scalar``, the objective and constraint functions
            receive a float even in constrained mode. Otherwise they receive an array
            with one element.
        bounds : tuple of float
            Ordered lower and upper bounds in the variable's units.
        constraints : list, optional
            SciPy constraint dictionaries, or None for no constraints. In scalar mode, capture
            extra parameters in a closure because the wrapper cannot forward ``args``. The
            constraint function receives a scalar, but its Jacobian still receives an array.
        is_scalar : bool, optional
            Select bounded scalar minimization when unconstrained; default False.

        Returns
        -------
        ScipyBackend
            This instance with the supplied configuration stored.

        Notes
        -----
        Compilation stores the supplied configuration without evaluating the
        objective. A missing constraint list becomes an empty list.

        The objective returns comparable finite scalar costs near the search region.

        The interface supports one optimization variable and does not perform
        automatic unit conversion.

        Examples
        --------
        >>> backend = ScipyBackend()
        >>> backend.compile(lambda x: x*x, (0, 1), is_scalar=True) is backend
        True
        """
        self.objective_fn = objective_fn
        self.bounds = bounds
        self.constraints = constraints or []
        self.is_scalar = is_scalar
        return self

    def solve(self, **kwargs) -> OptimizationResult:
        """Dispatch the configured objective to a SciPy minimizer.

        Parameters
        ----------
        **kwargs : dict
            Accepted for protocol compatibility; currently ignored.

        Returns
        -------
        OptimizationResult
            Candidate and cost in caller units, feasibility flag, and elapsed milliseconds.

        Notes
        -----
        Unconstrained scalar mode uses bounded minimization. Other calls use
        SLSQP when constraints are present or L-BFGS-B otherwise. SLSQP chooses a step
        by fitting a local quadratic cost and approximating the constraints with lines.
        L-BFGS-B uses recent changes in slope to estimate curvature and keeps the search
        within the bounds.

        Compile the backend before solving. Array-based modes start at the
        lower bound. The ``feasible`` flag requires both
        SciPy success and a finite cost. It does not check physical capacity.

        General objectives have no global-optimality guarantee. Integer
        constraints are unsupported, and keyword arguments are not forwarded
        to SciPy.

        Examples
        --------
        >>> result = ScipyBackend().compile(lambda x: (x-1)**2, (0, 2), is_scalar=True).solve()
        >>> abs(result.best_configuration["optimal_variable"] - 1) < 1e-5
        True
        """
        if not self.objective_fn:
            raise ValueError("Optimizer must be compiled with an objective function before solving.")

        start_time = time.time()

        if self.is_scalar and not self.constraints:
            res = scipy.optimize.minimize_scalar(
                self.objective_fn,
                bounds=self.bounds,
                method='bounded'
            )
            method = 'bounded'
        else:
            method = 'SLSQP' if self.constraints else 'L-BFGS-B'
            initial_guess = [self.bounds[0]]
            objective = (
                (lambda arr: self.objective_fn(float(arr[0])))
                if self.is_scalar
                else self.objective_fn
            )
            # Bind each function now so the wrappers do not all call the last one.
            wrapped_constraints = [
                {
                    **c,
                    "fun": (lambda arr, _f=c["fun"]: _f(float(arr[0]))) if self.is_scalar else c["fun"],
                }
                for c in self.constraints
            ]
            res = scipy.optimize.minimize(
                objective,
                initial_guess,
                method=method,
                bounds=[self.bounds],
                constraints=wrapped_constraints,
            )

        solve_time_ms = (time.time() - start_time) * 1000
        best_val = float(res.x[0]) if hasattr(res.x, '__len__') else float(res.x)
        optimal_val = float(res.fun)

        msg = getattr(res, "message", "Success" if res.success else "Failed")
        nit = getattr(res, "nit", 0)

        return OptimizationResult(
            feasible=bool(res.success and math.isfinite(optimal_val)),
            optimal_value=optimal_val,
            best_configuration={"optimal_variable": best_val},
            metrics={"scipy_iterations": nit, "message": str(msg)},
            solver_name=f"scipy.optimize ({method})",
            solve_time_ms=solve_time_ms
        )
