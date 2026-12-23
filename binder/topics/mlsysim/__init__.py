"""Checks that the book's numbers come from MLSysIM, and that MLSysIM's own values hold.

See ``README.md`` for the list of rules.
"""

from binder.topics.mlsysim import (
    anchors,
    appendix,
    drift_table,
    physics,
    pins,
    sources,
    tests,
)

CHECKS = (
    # check registry
    sources.CHECK,
    tests.CHECK,
    appendix.CHECK,
    anchors.CHECK,
    drift_table.CHECK,
    pins.CHECK,
    # check units
    physics.CHECK,
)
