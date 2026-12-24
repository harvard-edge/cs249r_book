"""What a search reports about the design it found.

Start with ``OptimizationResult`` to read the answer. ``OptimizerProtocol``
describes how a backend prepares and runs the search.
"""

from typing import Protocol, Any, Dict
from pydantic import BaseModel

class OptimizationResult(BaseModel):
    """The chosen settings, their score, and the cost of the search.

    Read ``feasible`` first. If it is false, the backend has no solution
    to recommend. That alone does not prove that every design fails.

    For a feasible result, ``best_configuration`` gives the settings and
    ``optimal_value`` gives their score. A search can reach its time limit
    with a feasible design before it proves that the design is best.

    If the goal is to minimize request latency, the score tells you how
    long a request takes. ``solve_time_ms`` tells you how long the optimizer
    spent searching for the design.
    """
    feasible: bool
    optimal_value: float
    best_configuration: Dict[str, Any]
    metrics: Dict[str, Any]
    solver_name: str
    solve_time_ms: float

class OptimizerProtocol(Protocol):
    """The operations a backend provides to prepare and run a search.

    Call ``compile`` with the inputs the backend expects, then call ``solve``
    on the same instance. A grid search needs settings to try and a
    function to score them. A continuous search can take bounds and choose
    which values to try as it runs.
    """
    
    def compile(self, *args: Any, **kwargs: Any) -> Any:
        """Prepare the problem in the form this backend uses."""
        ...
        
    def solve(self, **kwargs) -> OptimizationResult:
        """Run the compiled search and check ``feasible`` before using the settings.

        A backend can return a configuration even when it rejects the score.
        """
        ...
