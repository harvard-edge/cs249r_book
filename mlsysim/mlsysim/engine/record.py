"""Save a calculation with everything needed to repeat it.

A result by itself answers "how fast?" but not "for which model, on which
device, under which assumptions?" A record keeps the question beside the
answer. Registry entries are stored whole, with their specifications and
sources, so a record still means the same thing after the registry changes.
"""

from __future__ import annotations

import importlib
import inspect
import json
import math
import warnings
from enum import Enum
from typing import Any, Dict

from pydantic import BaseModel

from ..core.types import serialize_quantity

__all__ = ["record_solve", "replay_record"]


def _pack(value: Any) -> Any:
    """Return a JSON value that ``_unpack`` can turn back into ``value``."""
    if hasattr(value, "tolist") and not hasattr(value, "units"):  # NumPy scalars and arrays
        value = value.tolist()
    if isinstance(value, Enum):
        value = value.value
    if isinstance(value, BaseModel):
        kind = type(value)
        if kind.__module__.split(".")[0] != "mlsysim":
            raise TypeError(f"{kind.__qualname__} is defined outside mlsysim, so a record could not rebuild it.")
        return {"type": f"{kind.__module__}:{kind.__qualname__}", "value": json.loads(value.model_dump_json())}
    if hasattr(value, "magnitude") and hasattr(value, "units"):
        return {"type": "quantity", "value": str(value)}
    if isinstance(value, (list, tuple)):
        return [_pack(item) for item in value]
    if isinstance(value, dict):
        return {"type": "dict", "value": {key: _pack(item) for key, item in value.items()}}
    if isinstance(value, float) and not math.isfinite(value):  # JSON has no infinity
        return {"type": "float", "value": str(value)}
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    raise TypeError(f"A record cannot hold a {type(value).__name__}.")


def _readable(value: Any) -> Any:
    """Return a result as plain JSON values, with infinity and NaN as text."""
    if isinstance(value, BaseModel):
        kind = type(value)
        return {name: _readable(getattr(value, name)) for name in (*kind.model_fields, *kind.model_computed_fields)}
    if isinstance(value, dict):
        return {str(key): _readable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_readable(item) for item in value]
    if hasattr(value, "magnitude") and hasattr(value, "units"):
        return serialize_quantity(value)
    if hasattr(value, "tolist"):
        return _readable(value.tolist())
    if isinstance(value, Enum):
        return _readable(value.value)
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    return value if value is None or isinstance(value, (bool, int, float, str)) else str(value)


def _unpack(value: Any) -> Any:
    if isinstance(value, list):
        return [_unpack(item) for item in value]
    if not isinstance(value, dict):
        return value
    kind, content = value["type"], value["value"]
    if kind == "dict":
        return {key: _unpack(item) for key, item in content.items()}
    if kind == "float":
        return float(content)
    if kind == "quantity":
        from ..core.units import Q_

        return Q_(content)
    module, name = kind.split(":")
    # A record is data from a file. Only this package's own models may be built.
    if module.split(".")[0] != "mlsysim":
        raise ValueError(f"A record can only hold mlsysim types; found {kind}.")
    model = getattr(importlib.import_module(module), name)
    if not (isinstance(model, type) and issubclass(model, BaseModel)):
        raise ValueError(f"{kind} is not an mlsysim data type.")
    return model.model_validate(content)


def record_solve(solver: Any, **inputs: Any) -> Dict[str, Any]:
    """Run a solver and return its result with the inputs that produced it.

    Parameters
    ----------
    solver : BaseResolver
        An instance from ``mlsysim.solvers``.
    **inputs : Any
        Keyword arguments for ``solver.solve``. Defaults that are not given are
        filled in and recorded, because a later release may change them.

    Returns
    -------
    dict
        A JSON-ready dictionary with ``mlsysim_version``, ``solver``, ``inputs``,
        ``warnings``, and ``result``. Hardware and model entries include their
        specifications and sources. ``warnings`` lists substitutions such as a
        precision that ran at another format's rate. JSON has no infinity, so
        ``result`` writes it as the text ``"inf"``, and an undefined value as ``"nan"``.

    Examples
    --------
    >>> from mlsysim import Hardware, Models
    >>> from mlsysim.solvers import ServingModel
    >>> saved = record_solve(ServingModel(), model=Models.Language.Llama3_8B,
    ...     hardware=Hardware.Cloud.H100, seq_len=2048)
    >>> saved["inputs"]["precision"], saved["inputs"]["hardware"]["value"]["name"]
    ('fp16', 'NVIDIA H100')
    >>> replay_record(saved).ttft.to("ms") == ServingModel().solve(
    ...     Models.Language.Llama3_8B, Hardware.Cloud.H100, seq_len=2048).ttft.to("ms")
    True
    """
    from .. import __version__

    call = inspect.signature(solver.solve).bind(**inputs)
    call.apply_defaults()
    with warnings.catch_warnings(record=True) as raised:
        warnings.simplefilter("always")
        result = solver.solve(*call.args, **call.kwargs)
    notes = list(dict.fromkeys(str(item.message) for item in raised))
    for note in notes:
        warnings.warn(note, stacklevel=2)
    return {
        "mlsysim_version": __version__,
        "solver": type(solver).__name__,
        "inputs": {name: _pack(value) for name, value in call.arguments.items()},
        "warnings": notes,
        "result": _readable(result),
    }


def replay_record(record: Dict[str, Any]) -> Any:
    """Run a saved calculation again with the installed version of mlsysim.

    Parameters
    ----------
    record : dict
        A dictionary from ``record_solve``, or the same data loaded from JSON.

    Returns
    -------
    SolverResult
        The new result. Compare it with ``record["result"]`` to see whether an
        upgrade changed the answer. The inputs come from the record, so a
        difference comes from the equations and not from a registry update.
    """
    from .. import solvers

    solver = getattr(solvers, record["solver"], None) if record["solver"] in solvers.__all__ else None
    if solver is None:
        raise ValueError(f"mlsysim.solvers has no {record['solver']}.")
    call = inspect.signature(solver().solve).bind(**{k: _unpack(v) for k, v in record["inputs"].items()})
    return solver().solve(*call.args, **call.kwargs)
