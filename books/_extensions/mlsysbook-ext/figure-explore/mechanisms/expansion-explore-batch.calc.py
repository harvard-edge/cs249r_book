#!/usr/bin/env python3
"""Companion calculations for the 8 expansion step-through Explore modules.

Computes every derived quantity in code from mlsysim scenarios and closed-form
laws so all player narration, readouts, and controls carry reproducible receipts.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[5]
for rel in ("books/shared/python", "mlsysim/src", "mlsysim"):
    p = str(ROOT / rel)
    if p not in sys.path:
        sys.path.insert(0, p)

from mlsysim import Scenarios  # noqa: E402
from mlsysim.core.units import (  # noqa: E402
    BYTES_FP32,
    BYTES_FP64,
    BYTES_INT32,
    byte,
    megabyte,
    microsecond,
    ms,
    pJ,
    second,
)


def _mag(val, unit=None) -> float:
    if hasattr(val, "to") and unit is not None:
        return float(val.to(unit).magnitude)
    if hasattr(val, "magnitude"):
        return float(val.magnitude)
    return float(val)


def compute_all() -> dict:
    # 1. Vol I Ch04: DataLoader Choke Point (Scenarios.ResNet50A100InputFeed)
    dl = Scenarios.ResNet50A100InputFeed
    per_worker = float(dl.worker_rate.magnitude)
    host_cap = float(dl.host_decode_cap.magnitude)
    gpu_1x = float(dl.sustained_rate.magnitude)
    gpu_2x = 2.0 * gpu_1x
    workers_1x = []
    for w in range(1, 17):
        cpu_supply = min(w * per_worker, host_cap)
        delivered_1x = min(cpu_supply, gpu_1x)
        delivered_2x = min(cpu_supply, gpu_2x)
        workers_1x.append(
            {
                "workers": w,
                "cpu_supply": round(cpu_supply, 1),
                "delivered_1x": round(delivered_1x, 1),
                "util_1x_pct": round(100.0 * delivered_1x / gpu_1x, 1),
                "delivered_2x": round(delivered_2x, 1),
                "util_2x_pct": round(100.0 * delivered_2x / gpu_2x, 1),
            }
        )

    # 2. Vol I Ch15: Censored-Label Feedback (Scenarios.CreditServiceBiasFeedback)
    bf = Scenarios.CreditServiceBiasFeedback
    delta0_pp = round(float(bf.launch_gap), 2)
    gate_pp = round(float(bf.gate), 2)
    alpha_amp = round(float(bf.factor), 2)
    alpha_damp = round(float(bf.sampled_factor), 2)
    quarters = []
    for k in range(0, 9):
        amp_pp = round(delta0_pp * (alpha_amp ** k), 2)
        damp_pp = round(delta0_pp * (alpha_damp ** k), 2)
        quarters.append(
            {
                "quarter": k,
                "approved_only_pp": amp_pp,
                "marginal_sampled_pp": damp_pp,
                "breaches_gate": amp_pp > gate_pp,
            }
        )

    # 3. Vol II Ch03: RoCE Congestion Cascade (Scenarios.IncastSuperPodUnit)
    inc = Scenarios.IncastSuperPodUnit
    inc_res = inc.result
    senders = int(inc.n_senders)
    buf_mb = round(float(inc.buffer.to(megabyte).magnitude), 2)
    rtt_us = round(float(inc.feedback_rtt.to(microsecond).magnitude), 2)
    fill_time_us = round(float(inc_res.overflow_time.to(microsecond).magnitude), 2)
    drain_time_us = round(float(inc_res.drain_time.to(microsecond).magnitude), 2)
    offered_tbps = round(float(inc_res.offered_load.to(megabyte / microsecond).magnitude) / 1000.0, 2)
    net_fill_rate_mb_us = round(float(inc_res.net_fill_rate.to(megabyte / microsecond).magnitude), 2)
    pause_cells = 6
    total_cells = 10
    pause_mb = round(buf_mb * pause_cells / total_cells, 2)
    pause_time_us = round(pause_mb / net_fill_rate_mb_us, 2)
    bdp_kb = round(float(inc_res.bandwidth_delay_product.to(byte).magnitude) / 1000.0, 1)

    # 4. Vol II Ch15: Prefill vs Decode Energy (Scenarios.BatchOneDecodeWeightEnergy)
    de = Scenarios.BatchOneDecodeWeightEnergy
    de_res = de.result
    w_fetch_pj = round(float(de_res.movement_energy.to(pJ).magnitude), 1)
    alu_pj = round(float(de_res.compute_energy.to(pJ).magnitude), 1)
    b_star = int(round(float(de_res.balance_batch)))
    batches = {}
    for b in (1, 4, 8, 16):
        w_per_tok = round(w_fetch_pj / b, 2)
        tot_per_tok = round(w_per_tok + alu_pj, 2)
        batches[str(b)] = {
            "weight_pj_per_tok": w_per_tok,
            "alu_pj_per_tok": alu_pj,
            "total_pj_per_tok": tot_per_tok,
            "weight_share_pct": round(100.0 * w_per_tok / tot_per_tok, 1),
        }

    # 5. Vol III Ch12: Scoped Circuit Breakers (chapter trip rule & drawn SVG bar scale)
    bar_px = [20, 40, 80, 140, 140]
    px_per_sec = 4
    cooldowns_s = [px // px_per_sec for px in bar_px]

    # 6. Vol III Ch19: Model Cascade Flowchart (Scenarios.CodeEditThreeTierCascade)
    cc = Scenarios.CodeEditThreeTierCascade
    cc_res = cc.result
    total_tasks = int(cc.tasks)
    cascade_total_usd = round(float(cc_res.spend), 2)
    cascade_accepted = int(round(float(cc_res.accepted)))
    cascade_cost_per_acc = round(float(cc_res.per_accepted), 5)
    frontier_cost_per_acc = round(float(cc_res.direct_per_accepted), 5)
    cost_ratio = round(float(cc_res.direct_ratio), 2)
    mean_lat_s = round(_mag(cc_res.mean_time, second), 3)
    full_esc_lat_s = round(_mag(cc_res.all_tiers_time, second), 2)

    # 7. Vol IV Ch04: Hardware E-Stop & Dual-Channel STO (24 V rail, 2 channels)
    estop = {
        "control_rail_v": 24,
        "channels": 2,
        "torque_sto_active_nm": 0.0,
    }

    # 8. Vol IV Ch10: Intent Lease Lifecycle (ConveyorMugIntentLeaseExpiry & Cadence)
    le = Scenarios.ConveyorMugIntentLeaseExpiry
    le_res = le.result
    lc_res = Scenarios.ConveyorMugIntentCadence.result
    frame_bytes = int(
        0x50
        + 7 * BYTES_FP64.to(byte).magnitude
        + 6 * BYTES_FP32.to(byte).magnitude
        + 6 * BYTES_FP32.to(byte).magnitude
        + BYTES_INT32.to(byte).magnitude
        + BYTES_INT32.to(byte).magnitude
    )
    untracked_lease_ms = round(_mag(le_res.expiry_untracked, ms), 1)
    tracked_horizon_ms = round(_mag(lc_res.tracked_horizon, ms), 1)
    tracked_cap_ms = round(_mag(le_res.expiry_tracked, ms), 1)
    tracked_stop_deadline_ms = round(_mag(le_res.stopping_deadline, ms), 1)
    stop_onset_ms = round(_mag(lc_res.stop_onset, ms), 1)
    corner_norm_sq = round(3.0 * ((10.0 / 15.0) ** 2), 4)

    return {
        "vol1_dataloader": {
            "per_worker_imgs": per_worker,
            "gpu_1x_imgs": gpu_1x,
            "gpu_2x_imgs": gpu_2x,
            "host_cap_imgs": host_cap,
            "workers": workers_1x,
        },
        "vol1_credit_feedback": {
            "delta0_pp": delta0_pp,
            "gate_pp": gate_pp,
            "alpha_approved_only": alpha_amp,
            "alpha_marginal_sampled": alpha_damp,
            "quarters": quarters,
        },
        "vol2_congestion_cascade": {
            "senders": senders,
            "offered_tbps": offered_tbps,
            "buffer_mb": buf_mb,
            "pause_mb": pause_mb,
            "net_fill_mb_per_us": net_fill_rate_mb_us,
            "pause_time_us": pause_time_us,
            "fill_time_us": fill_time_us,
            "rtt_us": rtt_us,
            "drain_time_us": drain_time_us,
            "single_path_bdp_kb": bdp_kb,
        },
        "vol2_prefill_decode_energy": {
            "weight_fetch_pj": w_fetch_pj,
            "alu_pj": alu_pj,
            "crossover_batch": b_star,
            "batches": batches,
        },
        "vol3_circuit_breakers": {
            "n_min": 10,
            "r_trip_pct": 50,
            "bar_widths_px": bar_px,
            "cooldowns_s": cooldowns_s,
        },
        "vol3_model_cascade": {
            "tasks": total_tasks,
            "cascade_total_usd": cascade_total_usd,
            "cascade_accepted": cascade_accepted,
            "cascade_cost_per_accepted": cascade_cost_per_acc,
            "direct_frontier_cost_per_accepted": frontier_cost_per_acc,
            "cost_saving_ratio": cost_ratio,
            "mean_latency_s": mean_lat_s,
            "full_escalation_latency_s": full_esc_lat_s,
        },
        "vol4_estop": estop,
        "vol4_intent_lease": {
            "wire_frame_bytes": frame_bytes,
            "untracked_lease_ms": untracked_lease_ms,
            "tracked_horizon_ms": tracked_horizon_ms,
            "tracked_cap_ms": tracked_cap_ms,
            "tracked_stopping_deadline_ms": tracked_stop_deadline_ms,
            "stop_onset_ms": stop_onset_ms,
            "corner_norm_sq": corner_norm_sq,
        },
    }


def main() -> None:
    data = compute_all()
    assert data["vol1_dataloader"]["workers"][8]["delivered_1x"] == 3200.0
    assert data["vol1_dataloader"]["workers"][9]["cpu_supply"] == 3500.0
    assert data["vol1_credit_feedback"]["quarters"][6]["approved_only_pp"] == 5.31
    assert data["vol1_credit_feedback"]["quarters"][6]["marginal_sampled_pp"] == 1.59
    assert data["vol2_congestion_cascade"]["senders"] == 63
    assert data["vol2_congestion_cascade"]["buffer_mb"] == 4.0
    assert data["vol2_congestion_cascade"]["fill_time_us"] == 1.29
    assert data["vol2_congestion_cascade"]["pause_time_us"] == 0.77
    assert data["vol2_prefill_decode_energy"]["crossover_batch"] == 16
    assert data["vol2_prefill_decode_energy"]["batches"]["1"]["weight_share_pct"] == 94.1
    assert data["vol3_circuit_breakers"]["cooldowns_s"] == [5, 10, 20, 35, 35]
    assert data["vol3_model_cascade"]["cost_saving_ratio"] == 6.3
    assert data["vol4_intent_lease"]["wire_frame_bytes"] == 192
    assert data["vol4_intent_lease"]["untracked_lease_ms"] == 60.0
    assert data["vol4_intent_lease"]["tracked_horizon_ms"] == 219.1
    assert data["vol4_intent_lease"]["tracked_cap_ms"] == 100.0
    assert data["vol4_intent_lease"]["corner_norm_sq"] == 1.3333
    if "--check" in sys.argv:
        print("expansion-explore-batch.calc.py: OK")
        return
    print(json.dumps(data, indent=2))


if __name__ == "__main__":
    main()
