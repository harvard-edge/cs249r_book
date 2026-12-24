"""How simulations share units and trace their inputs.

Start with ``Q_`` in ``units``. It pairs a number with a unit from the shared
registry ``ureg``. Dividing memory capacity by bandwidth then gives a time,
even when the capacity and the transfer rate use different byte units.

Read ``types`` for model inputs and ``provenance`` for where values come from.
The simulation itself lives in ``mlsysim.engine``.

Import ``Hardware`` from ``mlsysim`` or ``mlsysim.hardware.registry``. Importing
it here risks a circular import while Python sets up the core package.
"""

from . import units
from .units import ureg, Q_
