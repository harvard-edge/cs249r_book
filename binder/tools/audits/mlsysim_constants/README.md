# MLSysIM constants audit YAMLs (historical)

These files record the **2025–2026 constants → registry migration** audit for each
chapter: which LEGO cells used flat `mlsysim.core.units` symbols and where they
should source values after migration.

**Current source of truth:**

| Concern | Location |
|---------|----------|
| Hardware specs | `mlsysim/mlsysim/hardware/registry.py` → `Hardware.*` |
| Model workloads | `mlsysim/mlsysim/models/registry.py` → `Models.*` |
| Datasets | `mlsysim/mlsysim/datasets/registry.py` → `Datasets.*` |
| Fabrics / topology | `mlsysim/mlsysim/systems/registry.py` → `Systems.*` |
| Cited appendix scalars | `mlsysim/mlsysim/literature/registry.py` → `Literature.*` |
| Reliability / orchestration | `mlsysim/mlsysim/systems/` → `Systems.Reliability.*`, `Systems.Orchestration` |
| MLOps thresholds | `mlsysim/mlsysim/ops/` → `Ops.Monitoring.*` |
| Solver/engine defaults | `mlsysim/mlsysim/engine/calibration.py` → `mlsysim.engine.calibration.*` |
| Economics | `mlsysim/mlsysim/infrastructure/pricing.py` → `Infrastructure.Pricing.*` |
| Physics / units only | `mlsysim/mlsysim/core/units.py`, `mlsysim/mlsysim/physics/` |
| Symbol → replacement map | `binder/tools/audit/migrate_constants_to_registry.py` |
| Live manifest | `binder/tools/audit/artifacts/registry_migration_manifest.json` |

Regenerate `target_source` fields after map changes:

```bash
python3 binder/tools/audit/refresh_mlsysim_constants_yamls.py
python3 binder/tools/audit/refresh_mlsysim_constants_yamls.py --finalize
```

Verify appendix assumption-table LEGO cells against live registries:

```bash
python3 binder/tools/audit/generate_appendix_constants.py --verify
```

End-to-end migration build check:

```bash
python3 binder/tools/audit/check_registry_migration_build.py
```

Pre-commit gates: `mlsysim-check-registry-gates`, `book-check-registry-sources`.
