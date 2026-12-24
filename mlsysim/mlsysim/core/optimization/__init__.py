"""How to choose a search method and read its answer.

Start with ``OptimizerProtocol`` for the steps every backend shares.
``OptimizationRegistry`` selects a backend for continuous optimization,
discrete optimization, or exhaustive search. Each returns an
``OptimizationResult``, so callers can check feasibility the same way.

Python can import the result and protocol without loading the registry.
The registry in turn waits to import a backend until a caller requests it.
"""

from .protocol import OptimizerProtocol, OptimizationResult

__all__ = [
    "OptimizerProtocol",
    "OptimizationResult",
    "OptimizationRegistry",
]


def __getattr__(name):
    if name == "OptimizationRegistry":
        from .registry import OptimizationRegistry
        return OptimizationRegistry
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
