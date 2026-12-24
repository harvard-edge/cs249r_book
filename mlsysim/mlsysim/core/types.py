"""How a registry field becomes a quantity a solver can use.

Start with ``Quantity``. Pydantic calls ``validate_quantity`` on input and
``serialize_quantity`` on output. Parsing a rate tells us its units, but the
field determines which rate belongs there. ``require_dimensionality`` checks
the physical dimension. ``require_unit_families`` distinguishes data from counts even though
Pint treats both as dimensionless. Tokens and parameters belong to the same count family, so the
caller must distinguish them.
``Metadata`` records where the entry came from.
"""

from typing import Any, Annotated, Optional
import pint
from pydantic import AfterValidator, PlainSerializer, BaseModel, ConfigDict
from .units import Q_
from .provenance import Provenance

def validate_quantity(v: Any) -> Q_:
    """Parse a quantity, treating a bare number as dimensionless."""
    if isinstance(v, Q_):
        return v
    if isinstance(v, (int, float, str)):
        try:
            return Q_(v)
        except pint.OffsetUnitCalculusError:
            # Pint before 0.26 reads "53 degree_Celsius" as a product and rejects it.
            number, _, unit = v.strip().partition(" ")
            return Q_(float(number), unit)
        except Exception as e:
            raise ValueError(f"Could not parse Quantity from {v}: {e}")
    raise ValueError(f"Expected Quantity, got {type(v)}")

def serialize_unit(unit) -> str:
    """Return a parseable unit expression without rounding fractional powers.

    Pint's display formatters can round an exponent such as one third or use
    Unicode superscripts that older supported parsers misread. Serialize the
    canonical unit names and full stored exponent representations directly.
    Negative powers remain explicit; an empty unit product is dimensionless.
    """
    terms = [name if power == 1 else f"{name} ** {power!r}"
             for name, power in sorted(unit._units.items())]
    return " * ".join(terms) or "dimensionless"


def serialize_quantity(v: Q_) -> str:
    """Serialize a scalar quantity with machine-readable units.

    Magnitude and unit exponents retain their stored precision. Human-readable
    formatting remains the responsibility of presentation helpers.
    """
    return f"{v.magnitude} {serialize_unit(v.units)}"


def require_dimensionality(v: Any, expected_unit, field_name: str, *, match_root_units: bool = False):
    """Parse a value as a Quantity and validate its physical dimension.

    This catches obvious unit errors such as watts in a latency field. Note
    that ``flop`` carries its own ``[flop]`` base dimension, whereas ``byte``,
    ``count``, ``param``, ``token``, and currency units remain dimensionless
    aliases in Pint. Set match_root_units to retain the signed powers of
    dimensionless root units, such as bit or count, in the comparison.
    """
    if v is None:
        return None
    q = validate_quantity(v)
    if not q.check(expected_unit):
        raise ValueError(
            f"{field_name} must have units compatible with "
            f"{expected_unit.dimensionality}; got {q.units}"
        )
    if match_root_units and q.to_root_units().units != (1 * expected_unit).to_root_units().units:
        raise ValueError(f"{field_name} must have units compatible with {expected_unit}; got {q.units}")
    return q


# Pint represents byte, count, parameter, token, and currency units as
# dimensionless aliases (while flop carries its own [flop] base dimension).
# MLSysIM treats those aliases as distinct modeling families so registry typos
# fail before reaching solver math.
_DATA_UNIT_NAMES = {
    "B",
    "KB", "MB", "GB", "TB", "PB",
    "KiB", "MiB", "GiB", "TiB",
    "Gbps",
}
_OP_UNIT_NAMES = {
    "OPS", "KOPS", "MOPS", "GOPS", "TOPS",
    "KFLOPs", "MFLOPs", "GFLOP", "GFLOPs", "TFLOP", "TFLOPs",
    "PFLOPs", "EFLOP", "EFLOPs", "ZFLOPs",
    "count",
}
_COUNT_UNIT_NAMES = {
    "count",
    "param", "Kparam", "Mparam", "Bparam", "Tparam",
    "token", "Ktoken", "Mtoken", "Btoken", "Ttoken",
}
_CURRENCY_UNIT_NAMES = {"dollar", "USD", "EUR"}


def _unit_names(q: Q_) -> set[str]:
    return set(q.units._units)


def _has_unit_family(q: Q_, family: str) -> bool:
    names = _unit_names(q)
    lowered = {name.lower() for name in names}
    if family == "data":
        return bool(names & _DATA_UNIT_NAMES) or any("byte" in name or "bit" in name for name in lowered)
    if family == "operation":
        return bool(names & _OP_UNIT_NAMES) or any("flop" in name or "ops" in name for name in lowered)
    if family == "count":
        return bool(names & _COUNT_UNIT_NAMES)
    if family == "currency":
        return bool(names & _CURRENCY_UNIT_NAMES)
    raise ValueError(f"Unknown unit family: {family}")


def require_unit_families(v: Any, expected_unit, field_name: str, families: tuple[str, ...]):
    """Validate dimension first, then require explicit semantic unit families."""
    q = require_dimensionality(v, expected_unit, field_name, match_root_units=True)
    if q is None:
        return None
    if not _unit_names(q):
        required = ", ".join(families)
        raise ValueError(f"{field_name} must include explicit {required} units; got a bare number")
    # A compound unit must name every required family, as in dollars per byte.
    missing = [family for family in families if not _has_unit_family(q, family)]
    if missing:
        required = ", ".join(families)
        raise ValueError(f"{field_name} must use {required} units; got {q.units}")
    return q


def require_unit_family(v: Any, expected_unit, field_name: str, family: str):
    return require_unit_families(v, expected_unit, field_name, (family,))

Quantity = Annotated[
    Any,
    AfterValidator(validate_quantity),
    PlainSerializer(serialize_quantity, return_type=str)
]

class Metadata(BaseModel):
    """Provenance for registry entries (hardware, models, fabrics)."""

    model_config = ConfigDict(extra="forbid")

    provenance: Optional[Provenance] = None
    description: Optional[str] = None
    last_verified: Optional[str] = None  # YYYY-MM-DD
    version: Optional[str] = None

    @property
    def source_label(self) -> Optional[str]:
        """Return ``provenance.ref``, or ``None`` when provenance is absent."""
        if self.provenance is not None:
            return self.provenance.ref
        return None
