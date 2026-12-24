"""Which optimizer to use for a given set of choices.

Start with ``OptimizationRegistry.get_backend``. It creates a solver on demand, so a grid
search runs without SciPy or OR-Tools. Choose by what you can pass to ``compile``.

- ``continuous`` takes an objective and bounds for a single variable. SciPy can skip much
  of the interval but may miss a better minimum if the curve has several valleys.
- ``discrete`` takes a function that builds an OR-Tools model with integer variables and
  constraints. A time limit can leave a feasible choice without proof that it is best.
- ``exhaustive`` takes an objective and coordinate ranges. It checks every grid point,
  so adding an axis multiplies the work. A better choice can lie between points.
"""

from .protocol import OptimizerProtocol


def _load_scipy_backend():
    """Return the SciPy backend class for the registry to instantiate."""
    try:
        from .scipy_backend import ScipyBackend
        return ScipyBackend
    except ImportError:
        raise ImportError(
            "SciPy is required for continuous optimization. "
            "Install it with: pip install mlsysim[opt]"
        )


def _load_ortools_backend():
    """Return the Google OR-Tools backend class for the registry to instantiate."""
    try:
        from .ortools_backend import ORToolsDiscreteBackend
        return ORToolsDiscreteBackend
    except ImportError:
        raise ImportError(
            "OR-Tools is required for discrete optimization. "
            "Install it with: pip install mlsysim[opt]"
        )


def _load_exhaustive_backend():
    """Return the grid search backend class for the registry to instantiate."""
    from .exhaustive_backend import ExhaustiveBackend
    return ExhaustiveBackend


class OptimizationRegistry:
    """A fresh optimizer for the search method the caller selects."""
    _backend_loaders = {
        "continuous": _load_scipy_backend,
        "discrete": _load_ortools_backend,
        "exhaustive": _load_exhaustive_backend,
    }

    @classmethod
    def get_backend(cls, mathematical_class: str) -> OptimizerProtocol:
        """
        Return an initialized backend ready for ``compile``.
        
        Args:
            mathematical_class: 'continuous' (for SciPy), 'discrete' (for OR-Tools),
                                or 'exhaustive' (for a NumPy grid search)
        """
        if mathematical_class not in cls._backend_loaders:
            raise ValueError(f"Unknown optimization class: {mathematical_class}. Valid options: {list(cls._backend_loaders.keys())}")
        
        backend_class = cls._backend_loaders[mathematical_class]()
        return backend_class()
