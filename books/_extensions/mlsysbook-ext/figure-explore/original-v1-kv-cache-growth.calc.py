#!/usr/bin/env python3
"""Print the serving chapter's cache inputs or check the Explore player's copy.

Run with --check after changing the model, weight precision or H100 budget.
The plot uses decimal gigabytes, including for capacity after loading weights.
"""

import argparse
import json
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[3] / "mlsysim"))

from mlsysim import Scenarios  # noqa: E402
from mlsysim.core.units import GB, byte  # noqa: E402


def payload():
    """Use the same GQA geometry and workspace policy as the chapter plot."""
    result = Scenarios.Llama3_70BInt4KvBudgetH100.result
    return {
        "bytes_per_token_per_request": result.kv_per_token.to(byte).magnitude,
        "cache_budget_gb": result.kv_budget.to(GB).magnitude,
        "decimal_gb_bytes": (1 * GB).to(byte).magnitude,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Compare the embedded inputs with MLSysIM")
    args = parser.parse_args()
    expected = payload()
    if not args.check:
        print(json.dumps(expected))
        return
    script = HERE / "original-v1-kv-cache-growth.js"
    match = re.search(r"const inputs\s*=\s*({[^}]*});", script.read_text(encoding="utf-8"))
    if not match or json.loads(match.group(1)) != expected:
        raise SystemExit(f"{script.name} needs the chapter inputs {json.dumps(expected)}")
    print(f"{script.name} inputs match MLSysIM")


if __name__ == "__main__":
    main()
