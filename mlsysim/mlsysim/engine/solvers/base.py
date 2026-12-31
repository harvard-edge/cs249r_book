"""How a caller discovers what an analytical component accepts and returns.

Start with BaseResolver.schema to see what a notebook can learn before running a calculation.
The remaining classes identify the direction of the calculation. A model predicts an outcome,
a solver works back from an outcome, and an optimizer chooses among designs.
"""

from __future__ import annotations

import functools
import inspect
import re
from abc import ABC, abstractmethod
from numbers import Real
from typing import Any, Dict, Optional, Type

import numpy as np

from ..results import SolverResult

_WHOLE_NUMBER = re.compile(r"(typing\.)?(Optional\[int\]|int|int \| None|None \| int)")


def _number_kinds(solve) -> list:
    """Name and kind ("whole", "number", or None) of each argument after self, from its annotation."""
    kinds = []
    for name, parameter in list(inspect.signature(solve).parameters.items())[1:]:
        annotation = parameter.annotation
        text = annotation.__name__ if isinstance(annotation, type) else str(annotation)
        if _WHOLE_NUMBER.fullmatch(text):
            kind = "whole"
        elif re.search(r"\b(int|float|Quantity)\b", text) and not re.search(r"\b(bool|Any)\b", text):
            kind = "number"
        else:
            kind = None
        kinds.append((name, kind))
    return kinds


def _check_number(name: str, kind: str, value) -> None:
    """Refuse what Python would silently compute with: True as 1, NaN, and part of a count."""
    number = getattr(value, "magnitude", value)
    if isinstance(number, (bool, np.bool_)):
        raise ValueError(f"{name} must be a number, got {value}")
    if isinstance(number, Real):
        if number != number:
            raise ValueError(f"{name} must be finite, got {value}")
        if kind == "whole" and number % 1 != 0:
            raise ValueError(f"{name} must be a whole number, got {value}")


def _checks_numbers(solve):
    """Check the numeric arguments of ``solve`` before it runs.

    This adds one stack frame, so a warning raised in ``solve`` needs ``stacklevel=3`` to name
    the caller's line.
    """
    kinds = _number_kinds(solve)
    by_name = {name: kind for name, kind in kinds if kind}

    @functools.wraps(solve)
    def checked(self, *args, **kwargs):
        for (name, kind), value in zip(kinds, args):
            if kind:
                _check_number(name, kind, value)
        for name, value in kwargs.items():
            if name in by_name:
                _check_number(name, by_name[name], value)
        return solve(self, *args, **kwargs)

    return checked


class BaseResolver(ABC):
    """The inputs, result type and role a calculation declares to its callers.

    **The question.** How can a notebook describe a calculation without running it?

    The class supplies ``requires`` and ``produces``. Its parent class identifies its role.
    The schema looks up the resource limits it addresses by class name in ``engine/walls.py``.
    The schema describes the calculation without validating calls. ``solve`` itself refuses True,
    NaN, and a fraction of a count, using its annotations. Even required inputs can be missing or
    named differently. Read the subclass’s ``solve`` signature for arguments and
    defaults.
    """
    requires: tuple = ()
    produces: Optional[Type[SolverResult]] = None

    def __init_subclass__(cls, **kwargs):
        """Every subclass checks its numeric arguments, so none has to remember to."""
        super().__init_subclass__(**kwargs)
        if "solve" in cls.__dict__:
            cls.solve = _checks_numbers(cls.solve)

    @abstractmethod
    def solve(self, *args, **kwargs) -> Any:
        """Run the subclass calculation. The subclass defines the arguments and result type."""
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

        Subclasses can pair common misconceptions with explanations. By default the dictionary is
        empty.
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
