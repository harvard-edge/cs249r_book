"""How to compare entries from different branches of a registry.

Start with ``Registry.list``. It collects entries from nested classes before
sorting them, so devices in different groups can appear side by side.
For entries registered at run time, this module also exposes ``PluginRegistry``
and the hardware, model, and constants registries.
"""

from typing import ClassVar, List, Any, Optional

from .plugin_manager import hardware_registry, model_registry, constants_registry
from .plugin_manager import Registry as PluginRegistry


class Registry:
    """A tree of named entries that can be read as a single list."""

    __registry_list_exclude__: ClassVar[frozenset[str]] = frozenset()

    @classmethod
    def list(cls, sort_by: Optional[str] = None, reverse: bool = False) -> List[Any]:
        """
        Collect public entries from nested registries and optionally sort by a dotted path.

        Skip callables and excluded names. Aliases contribute one entry, while
        distinct objects with equal values remain separate.

        For example, ``memory.bandwidth`` selects the bandwidth inside each memory
        record. Quantities are compared in base units when conversion succeeds.
        Missing attributes and ``None`` use numeric zero. Check for gaps before
        ranking devices. Sorting text with missing values can raise ``TypeError``
        because Python cannot order strings and numbers.
        """
        items: List[Any] = []
        for attr_name in dir(cls):
            if attr_name.startswith("_") or attr_name == "list" or attr_name in cls.__registry_list_exclude__:
                continue

            attr = getattr(cls, attr_name)

            if isinstance(attr, type) and issubclass(attr, Registry):
                items.extend(attr.list())
                continue

            if callable(attr):
                continue

            items.append(attr)

        # Names can refer to the same device. Equal specs alone do not imply identity.
        seen_ids = set()
        unique_items = []
        for item in items:
            if id(item) not in seen_ids:
                seen_ids.add(id(item))
                unique_items.append(item)
        items = unique_items

        if sort_by:
            def normalize_sort_value(val):
                if val is None:
                    return 0
                if hasattr(val, "to_base_units"):
                    try:
                        return val.to_base_units().magnitude
                    except Exception:
                        pass
                return getattr(val, "magnitude", val)

            def get_deep_attr(obj, path):
                parts = path.split('.')
                val = obj
                for p in parts:
                    val = getattr(val, p, 0)
                return normalize_sort_value(val)

            items.sort(key=lambda x: get_deep_attr(x, sort_by), reverse=reverse)

        return items


__all__ = [
    "hardware_registry", "model_registry", "constants_registry",
    "PluginRegistry", "Registry",
]
