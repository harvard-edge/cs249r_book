"""How a caller discovers what an analytical component accepts and returns.

Start with BaseResolver.schema to see what a notebook can learn before running a calculation.
The remaining classes identify the direction of the calculation. A model predicts an outcome,
a solver works back from an outcome, and an optimizer chooses among designs.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict, Optional, Type

from ..results import SolverResult

class BaseResolver(ABC):
    """The inputs, result type and role a calculation declares to its callers.

    **The question.** How can a notebook describe a calculation without running it?

    The class supplies ``requires`` and ``produces``. Its parent class identifies its role.
    The schema looks up the resource limits it addresses by class name in ``engine/walls.py``.
    The declarations can omit optional settings. Read the concrete ``solve`` signature for the
    full argument list and defaults.
    """
    requires: tuple = ()
    produces: Optional[Type[SolverResult]] = None

    @abstractmethod
    def solve(self, *args, **kwargs) -> Any:
        """Run the calculation defined by the subclass."""
        pass

    @classmethod
    def schema(cls) -> dict:
        """Return a machine-readable summary of this resolver's interface.

        Call this on the class before constructing a resolver.

        Returns
        -------
        dict
            Keys: ``resolver`` (class name), ``type`` ('model', 'solver',
            'optimizer', or 'unknown'), ``walls`` (the taxonomy walls this resolver
            addresses, from ``engine/walls.py``), ``requires`` (declared
            input names), and ``produces`` (result class name, or 'Any').
        """
        from ..walls import walls_for_resolver
        wall_info = [
            {"number": w.number, "name": w.name, "domain": w.domain.value}
            for w in walls_for_resolver(cls.__name__)
        ]
        return {
            "resolver": cls.__name__,
            "type": cls.resolver_type(),
            "walls": wall_info,
            "requires": cls.requires,
            "produces": cls.produces.__name__ if cls.produces else "Any",
        }

    @classmethod
    def resolver_type(cls) -> str:
        if issubclass(cls, ForwardModel): return "model"
        if issubclass(cls, BaseSolver): return "solver"
        if issubclass(cls, BaseOptimizer): return "optimizer"
        return "unknown"

    _fallacies: Dict[str, str] = {}

    @classmethod
    def fallacies(cls) -> Dict[str, str]:
        """Return common fallacies and pitfalls for this solver.

        Following the Hennessy & Patterson tradition, each solver declares
        the misconceptions students most commonly hold about its domain.
        Call ``solver.fallacies()`` in notebooks for pedagogical discussion.
        """
        return cls._fallacies

class ForwardModel(BaseResolver):
    """The predicted outcome for a specified system and workload.

    **The question.** How will this design perform under the stated load?

    The subclass takes the design as given and computes its consequences. Comparing designs
    requires separate evaluations. This class only identifies the calculation as a model.
    """
    pass

class BaseSolver(BaseResolver):
    """The requirements behind a target or the cause of a performance limit.

    **The question.** What would have to change to reach the target?

    A subclass can work backward from a deadline to the bandwidth it requires, or estimate
    how much a bandwidth change would help. Several designs may meet the same target.
    The solver role alone gives no guarantee of a unique answer.
    """
    pass

class BaseOptimizer(BaseResolver):
    """A design selected for an objective under stated constraints.

    **The question.** Which feasible design best serves the objective?

    A subclass defines what to vary, which limits rule out a candidate and how to compare
    the remaining choices. A search that samples only part of the design space can miss a
    better choice. Check the subclass for the search strategy.
    """
    pass

__all__ = ["BaseResolver", "ForwardModel", "BaseSolver", "BaseOptimizer"]
