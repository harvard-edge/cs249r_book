"""Read workbench data from the installed MLSysIM registries."""

import json
import sys

from mlsysim import Hardware, Infrastructure, Models, Systems


def keyed_rows(registry):
    # Older zoo JSON omits the key and category. Match the published registry
    # attributes to list() entries by identity, including category aliases.
    items = registry.list()
    keys = {}
    for category, group in vars(registry).items():
        if category.startswith("_") or not isinstance(group, type):
            continue
        for key, entry in vars(group).items():
            if not key.startswith("_"):
                keys.setdefault(id(entry), (category, key))

    rows = []
    for item in items:
        category, key = keys[id(item)]
        row = {"key": key, "category": category, "name": item.name}
        if registry is Hardware:
            row.update(flops=str(item.compute.peak_flops), bandwidth=str(item.memory.bandwidth))
        else:
            row.update(architecture=item.architecture, parameters=str(item.parameters) if item.parameters is not None else None)
        rows.append(row)
    return rows


def context_registries():
    return {
        "systems": [
            {"name": fleet.name, "detail": f"{fleet.total_accelerators} accelerators, {fleet.fabric.name}"}
            for fleet in Systems.Clusters.list()
        ],
        "infra": [
            {"name": grid.name, "detail": f"PUE {grid.pue:g}, {grid.carbon_intensity_g_kwh:g} gCO₂e/kWh"}
            for grid in Infrastructure.Grids.list()
        ],
    }


if __name__ == "__main__":
    if sys.argv[1] == "zoo":
        print(json.dumps({"hardware": keyed_rows(Hardware), "models": keyed_rows(Models)}))
    else:
        print(json.dumps(context_registries()))
