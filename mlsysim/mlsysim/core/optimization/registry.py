"""Which optimizer to use for a given set of choices.

Start with ``OptimizationRegistry.get_backend``. Choose ``continuous`` for a bounded
variable, ``discrete`` for integer constraints, or ``exhaustive`` to compare points
on a grid. Each loader imports its solver on request so a grid search can run
without SciPy or OR-Tools.
"""

from .protocol import OptimizerProtocol


def _load_scipy_backend():
    """Lazy-loads the SciPy optimization backend."""
    try:
        from .scipy_backend import ScipyBackend
        return ScipyBackend
    except ImportError:
        raise ImportError(
            "SciPy is required for continuous optimization. "
            "Install it with: pip install mlsysim[opt]"
        )


def _load_ortools_backend():
    """Lazy-loads the Google OR-Tools optimization backend."""
    try:
        from .ortools_backend import ORToolsDiscreteBackend
        return ORToolsDiscreteBackend
    except ImportError:
        raise ImportError(
            "OR-Tools is required for discrete optimization. "
            "Install it with: pip install mlsysim[opt]"
        )


def _load_exhaustive_backend():
    """Lazy-loads the Exhaustive grid-search optimization backend."""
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
