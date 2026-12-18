"""Shared fixtures for the mlsysim test suite.

Only fixtures that tests actually request live here. Most tests build their
hardware, model, and fleet objects inline from the registries, which keeps
each test readable on its own. Add a fixture here only once two or more test
files would share it. (2026-12-10: 32 unused fixtures were removed.)
"""

import pytest

from mlsysim.engine.solvers import ServingModel, SingleNodeModel

# Solvers are stateless, so session scope is safe.


@pytest.fixture(scope="session")
def single_node_solver():
    return SingleNodeModel()


@pytest.fixture(scope="session")
def serving_solver():
    return ServingModel()
