"""Binder itself: its commands, its commit hooks, and what may be in its folder."""

from binder.topics.selfcheck import boundary, commands, entry_points, hooks

CHECKS = (commands.CHECK, entry_points.CHECK, hooks.CHECK, boundary.CHECK)
