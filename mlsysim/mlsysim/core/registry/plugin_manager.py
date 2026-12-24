"""How a simulation finds an extension by name.

Start with ``Registry.get``. An installed package can advertise a name and
the Python object it points to in its metadata. Python calls this an entry
point. Each registry below reads a separate group of entry points, so a
device and a solver can share a name.
"""

import logging
from typing import Dict, Any, TypeVar
import importlib.metadata

logger = logging.getLogger(__name__)

T = TypeVar('T')

class Registry:
    """A lookup table for local objects and installed plugins in the same group.

    The first call to ``get`` or ``all`` loads the whole group. Looking up a
    single device can therefore import several packages. Later calls read
    the table directly, even if some imports failed.

    The last registration wins. A plugin can replace a local entry on the
    first lookup. To give a local entry priority, call ``all`` before
    ``register``.
    """
    def __init__(self, entry_point_group: str):
        self._group = entry_point_group
        self._items: Dict[str, Any] = {}
        self._loaded = False

    def _load_plugins(self):
        """Try each plugin in the group and log failures so the rest can load."""
        if self._loaded:
            return
        
        try:
            eps = importlib.metadata.entry_points(group=self._group)
            for ep in eps:
                try:
                    plugin = ep.load()
                    self.register(ep.name, plugin)
                    logger.debug(f"Loaded plugin '{ep.name}' into '{self._group}' registry.")
                except Exception as e:
                    logger.error(f"Failed to load plugin '{ep.name}' for group '{self._group}': {e}")
        except Exception as e:
            logger.debug(f"No entry points found for {self._group}: {e}")
            
        self._loaded = True

    def register(self, name: str, item: Any):
        """Store the item under this name without triggering discovery."""
        self._items[name] = item

    def get(self, name: str) -> Any:
        """Look up a name or raise ``KeyError`` with the available names."""
        self._load_plugins()
        if name not in self._items:
            raise KeyError(f"Item '{name}' not found in registry '{self._group}'. Available: {list(self._items.keys())}")
        return self._items[name]

    def all(self) -> Dict[str, Any]:
        """Return a shallow copy. Editing its keys leaves the registry intact."""
        self._load_plugins()
        return self._items.copy()

hardware_registry = Registry("mlsysim.hardware")
model_registry = Registry("mlsysim.models")
constants_registry = Registry("mlsysim.constants")
solver_registry = Registry("mlsysim.solvers")
