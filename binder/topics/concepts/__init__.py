"""Checks for the concept maps, which say what each chapter owns.

See ``README.md`` for the list of rules.
"""

from binder.topics.concepts import maps, order

CHECKS = (
    maps.CHECK,
    order.CHECK,
)
