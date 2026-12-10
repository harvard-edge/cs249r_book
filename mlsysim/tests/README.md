# Finding and running tests

Run commands below from the `mlsysim/` directory after installing the development
requirements described in [CONTRIBUTING.md](../CONTRIBUTING.md).

```sh
python -m pytest tests
```

New tests should be named for the behavior they protect. Many existing files
are not: 61 are named after a lab module (`test_v1_13_*`), an audit,
or a review campaign (`test_audit_*`, `*_boundaries`). Their filenames stay put
for now because pre-commit hooks, binder checks, and the paper's integrity
receipt reference test paths. A scenario often combines several domains; its
test belongs with the behavior being checked rather than the textbook volume
that happens to use it.

`make test-smoke` and `make test-empirical` select the `smoke` and `empirical`
markers. The default run, and every CI job, runs the whole directory.

| Question | Start here |
| --- | --- |
| Does a physical equation obey units and limiting cases? | `test_formulas.py`, `test_quantity_formulas.py`, `test_robotics_physics.py`, `test_drivetrain_physics.py` |
| Are hardware specs within physical bounds? | `test_physics_bounds.py` |
| Does a calculation give an independently derived answer? | `test_known_answers.py` (closed forms that a mutation audit found unpinned), `test_formulas.py` known-answer classes |
| Does the model land inside published benchmark results? | `test_empirical.py` |
| Do engine and solver calculations agree with independent accounting? | `test_engine.py`, `test_shared_accounting.py`, `test_release_accounting.py`, `test_accounting_input_domains.py` |
| Do named scenarios preserve their expected calculations? | `test_calculation_scenarios.py`, `test_scenario_contract_repairs.py` |
| Has any pinned output changed? | `test_golden_regressions.py` (snapshots of current output: they detect change, not correctness) |
| Are registry values, units, and provenance consistent? | `test_registry_loader_contract.py`, `test_registry_no_duplicate_specs.py`, `test_schema_units.py`, domain-specific `test_*_registry.py` files |
| Are equations, assumptions, and examples documented? | `scripts/check_modeling_docs.py` (the contract over every calculation); `test_modeling_documentation.py` tests the checker itself |
| Do lab experiments reproduce their reported results? | `test_v1_*.py`, `test_v2_*.py`, `test_v4_*.py` and related lab-module files |
| Does the command line behave as documented? | `test_cli_contract.py` |
| Can readers find the public API in the generated website? | `test_scenario_api_reference.py`, `test_public_api_guide.py` |
| Does a change affect published calculations or consumers? | `test_paper_integrity.py`, `test_downstream_impact.py`, `test_lego_unit_invariants.py` |

For a focused documentation check:

```sh
python -m pytest tests/test_modeling_documentation.py
python scripts/check_modeling_docs.py
```

The documentation checker discovers classes in `engine/scenario_definitions/`
and calculated result properties in `engine/result_types/` recursively. It reads
physical source definitions, including package initializers and base classes.
Compatibility imports in `scenario_types.py` and `results.py` do not duplicate
coverage; definitions still living in either file remain covered. Historical
`__module__` values used for serialization do not determine discovery.

For a focused numerical check, select the relevant behavior tests rather than
running only the documentation examples:

```sh
python -m pytest tests/test_physics_bounds.py tests/test_quantity_formulas.py
python -m pytest tests/test_calculation_scenarios.py tests/test_shared_accounting.py
```

Passing examples verifies that documented calls run as written. It does not
establish that an approximation fits measured hardware. Scientific validation,
release accounting, and downstream prose checks have separate responsibilities.
Most tests build hardware, model, and fleet objects inline from the registries.
`conftest.py` holds only fixtures that tests request (two solver instances);
add one there only once two or more files would share it.
