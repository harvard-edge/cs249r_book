# Finding and running tests

Run commands below from the `mlsysim/` directory after installing the development
requirements described in [CONTRIBUTING.md](../CONTRIBUTING.md).

```sh
python -m pytest tests
```

Tests live in one directory per question they answer. Put a new test in the
directory whose question it answers and name the file for the behavior it
protects, not for the audit, review, or lab revision that prompted it.

| Directory | Question it answers | Start with |
| --- | --- | --- |
| `units/` | Do quantities keep their units, byte widths, and formatting? | `test_fmt.py`, `test_lego_unit_invariants.py`, `test_schema_units.py` |
| `physics/` | Does each equation obey units, limiting cases, and independent accounting? | `test_formulas.py`, `test_quantity_formulas.py`, `test_physical_contracts.py`, `test_shared_accounting.py` |
| `cli/` | Does the command line behave the same on every terminal? | `test_output_encoding.py` |
| `registry/` | Are specs sourced, unique, and within physical bounds? | `test_registry_loader_contract.py`, `test_physics_bounds.py`, `test_provenance.py`, `test_provenance_audit.py` |
| `solvers/` | Does each solver give the independently derived answer? | `test_known_answers.py`, `test_solver_suite.py`, `test_engine.py`, `test_release_accounting.py` |
| `scenarios/` | Do named scenarios preserve their calculations and result types? | `test_calculation_scenarios.py`, `test_scenario_contract_repairs.py` |
| `optimization/` | Do the design-space search backends agree and honor constraints? | `test_dse_constraints.py`, `test_exhaustive_backend.py` |
| `notation/` | Is the notation registry consistent? | `test_notation_invariants.py` |
| `interfaces/` | Do the CLI and plotting helpers behave as documented? | `test_cli_contract.py` |
| `docs/` | Do documented examples run, and is every calculation documented? | `test_modeling_documentation.py`, `test_examples.py` |
| `consumers/` | Does a change break the textbook cells that print these numbers? | `test_vol4_lego_cells.py`, `test_downstream_impact.py` |
| `paper/` | Are the paper's numbers and measured-energy tables reproducible? | `test_paper_integrity.py` |
| `validation/` | Does the model land inside published benchmark results? | `test_empirical.py`, `test_calibration_report.py` |
| `labs/` | Do the lab experiments and the lab state ledger behave as the labs claim? | `vol1/` to `vol4/` hold per-lab replays; shared lab instruments sit at the top |

`solvers/test_golden_regressions.py` holds snapshots of current output. They
detect change, not correctness; a known answer belongs in `test_known_answers.py`.
`physics/test_known_answers_<module>.py` and `solvers/test_known_answers_<module>.py`
hold one hand-derived case per function; look there first for the tests of a module.

`make test-smoke` and `make test-empirical` select the `smoke` and `empirical`
markers. The default run, and every CI job, runs the whole tree. The MLSysIM
validate workflow also runs every textbook Python cell headlessly
(`scripts/downstream_impact.py snapshot`), so a solver change that breaks a
chapter's `check()` guard fails CI.

For a focused documentation check:

```sh
python -m pytest tests/docs/test_modeling_documentation.py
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
python -m pytest tests/registry/test_physics_bounds.py tests/physics/test_quantity_formulas.py
python -m pytest tests/scenarios/test_calculation_scenarios.py tests/physics/test_shared_accounting.py
```

Passing examples verifies that documented calls run as written. It does not
establish that an approximation fits measured hardware. Scientific validation,
release accounting, and downstream prose checks have separate responsibilities.
Most tests build hardware, model, and fleet objects inline from the registries.
`conftest.py` holds only fixtures that tests request (two solver instances);
add one there only once two or more files would share it.
