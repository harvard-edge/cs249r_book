#!/usr/bin/env python3
"""Run the paper's seven validation anchors and check the ones that must hold exactly.

The anchor configurations live in ``paper_scenarios.py`` and are the same ones
``generate_paper_values.py`` turns into the paper's macros, so this check and
the paper cannot disagree about what was run.

B1 and B3 retain configured relative-error regression gates; these protect the
selected calibrated scenarios, not a general accuracy guarantee. B4 reports an
accounting comparison. B2 reports a weight-only bound alongside an unmatched
request-average metric and has no decode-error gate. B2b compares the same kind
of bound with a TTFT-excluded ITL and checks only that the bound holds: every
16-bit weight-read floor must lie below its measured ITL. The script also checks
accounting identities, layout recovery, and memory feasibility.

Run from the mlsysim project root (the directory holding the ``mlsysim``
package)::

    python paper/scripts/validate_anchors.py
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import paper_scenarios as ps  # noqa: E402

# Gated checks: ("relative", r) passes when |pred - rep| / rep <= r; ("exact", None)
# requires an exact match.
# B1 and B3 retain scenario-specific regression tolerances;
# B5 is an identity the paper states to better than 1%;
# B6 is an identity up to the rounding of the published 552 t;
# B7 requires exact recovery of Meta's TP and PP layout.
GATES = {
    "B1": ("relative", 0.10),
    "B3": ("relative", 0.10),
    "B5": ("relative", 0.01),
    "B6": ("relative", 0.005),
    "B7": ("exact", None),
}


def main() -> int:
    warnings.simplefilter("ignore")
    rows: list[tuple[str, str, str, str, str, str]] = []
    failures: list[str] = []
    notes: list[str] = []

    def reported_row(key, label, pred_txt, rep_txt, rel_error):
        rows.append((key, label, pred_txt, rep_txt, f"{rel_error:.1%}", "REPORT"))

    def gated_row(key, label, pred_txt, rep_txt, rel_error, *, memory_failure=None):
        _, tol = GATES[key]
        ok = rel_error <= tol and memory_failure is None
        rows.append((key, label, pred_txt, rep_txt, f"{rel_error:.1%} (gate {tol:.1%})", "PASS" if ok else "FAIL"))
        if memory_failure is not None:
            failures.append(memory_failure)
        if rel_error > tol:
            failures.append(f"{key}: relative error {rel_error:.1%} exceeds {tol:.1%}")

    try:
        a1 = ps.anchor_one()
        gated_row("B1", "ResNet-50 8x A100 (img/s)", f"{a1['node']:,.0f}", f"{a1['reported']:,}", a1["rel_error"],
                  memory_failure=None if a1["feasible"] else "B1: ResNet-50 training at batch 256 does not fit on one A100")

        a2 = ps.anchor_two()
        rows.append(("B2", f"Llama-2 70B TP={a2['tp']} weight floor", f"{a2['floor_ms']:.2f} ms", "request average only", "metric mismatch; no ITL error", "INFO"))

        a2i = ps.anchor_two_itl()  # raises if any floor is not below its measured ITL
        pri = a2i["primary"]
        rows.append(("B2b", f"Llama-3.3 70B TP={pri['tp']} weight floor", f"{pri['floor_ms']:.2f} ms",
                     f"{pri['itl_ms']:.2f} ms ITL", f"bound holds ({pri['gap_frac']:.1%} below)", "PASS"))
        sweep = ", ".join(f"{q['gpu']} TP={q['tp']} {q['gap_frac']:.0%} ({q['residual_ms']:.1f} ms)"
                          for q in a2i["sweep"].values())
        notes.append(f"B2b: {len(a2i['points'])} 16-bit NIM rows all lie above their floors; "
                     f"gap below ITL in NIM {a2i['later']['version']} at 1000/1000 tokens: {sweep}.")

        a3 = ps.anchor_three()
        gated_row("B3", "Llama 3 405B 16K H100 MFU", f"{a3['mfu']:.1%}", f"{a3['reported']:.1%}", a3["rel_error"],
                  memory_failure=None if a3["feasible"] else "B3: the modeled Llama 3 layout does not fit in H100 memory")
        capacity_gb = ps.Hardware.Cloud.H100.memory.capacity.m_as("GB")
        fit = "fits" if a3["feasible"] else "exceeds"
        notes.append(f"B3: modeled footprint {a3['memory_gb']:.1f} GB {fit} the {capacity_gb:.1f} GB "
                     "registry capacity; observed peak memory is unavailable.")

        a4 = ps.anchor_four()
        reported_row("B4", "PaLM-540B 6,144 TPU v4 MFU", f"{a4['mfu']:.1%}", f"{a4['reported']:.1%}", a4["rel_error"])
        if not a4["feasible"]:
            failures.append(f"B4: PaLM's layout needs {a4['memory_gb']:.1f} GB per TPU v4 and does not fit")

        a5 = ps.anchor_five()
        gated_row("B5", "Chinchilla P* (params)", f"{a5['p_star'] / 1e9:.2f}B", f"{a5['reported'] / 1e9:.0f}B", a5["rel_error"])

        a6 = ps.anchor_six()
        gated_row("B6", "GPT-3 carbon (t CO2)", f"{a6['tonnes']:.1f}", f"{a6['reported']}", a6["rel_error"])

        a7 = ps.anchor_seven(a3["fleet"])
        cfg = a7["result"].best_config
        ok = a7["match"]
        rows.append(("B7", "Llama 3 405B parallelism", f"TP={cfg['tp']} PP={cfg['pp']} DP={cfg['dp']}",
                     f"TP={a7['reported_tp']} PP={a7['reported_pp']}", "exact TP, PP", "PASS" if ok else "FAIL"))
        if not ok:
            failures.append(f"B7: optimizer chose {cfg}, expected TP={a7['reported_tp']} PP={a7['reported_pp']}")
    except Exception as exc:  # any solver error is a failed check
        print(f"validate_benchmarks: solver raised {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1

    header = ("Benchmark", "Scenario", "Predicted", "Reported", "Error", "Status")
    widths = [max(len(r[i]) for r in rows + [header]) for i in range(6)]
    print("  ".join(h.ljust(w) for h, w in zip(header, widths)))
    print("  ".join("-" * w for w in widths))
    for r in rows:
        print("  ".join(c.ljust(w) for c, w in zip(r, widths)))
    for n in notes:
        print(f"note: {n}")
    if failures:
        print(f"\n{len(failures)} benchmark check(s) failed:", file=sys.stderr)
        for f in failures:
            print(f"  - {f}", file=sys.stderr)
        return 1
    print("\nGated benchmarks pass; reported errors are listed above.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
