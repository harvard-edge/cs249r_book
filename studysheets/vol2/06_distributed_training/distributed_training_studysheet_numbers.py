"""Numbers for the Distributed Training study sheet (Volume II, Chapter 6).

Every value the sheet prints is computed here from mlsysim, as in the chapter's LEGO cells,
and written as \\setnum{key}{value} to distributed_training_studysheet_numbers.tex next to this file.
Inputs the sheet chooses for its own examples and questions are marked ASSUMED.
Units: GB is decimal. Accelerator HBM is the registry capacity, 80 GiB = 85.9 GB; every fit and headroom
calculation is judged against that physical byte value. Link rates quoted in Gb/s are
bits and are converted to GB/s (bytes) here.
"""
import math
from pathlib import Path

from mlsysim import ReferenceStats
from mlsysim.core.units import BYTES_FP16, GB, GiB, byte, param
from mlsysim.engine.scenarios import Scenarios
from mlsysim.solvers import DistributedModel


def c(x):
    return f"{x:,.0f}"


def numbers() -> dict:
    n = {}
    adam = ReferenceStats.MixedPrecisionAdam
    b_state = adam.TrainingStateBytesPerParameter.to(byte / param).magnitude      # 16
    b_opt = adam.OptimizerStateBytesPerParameter.to(byte / param).magnitude       # 12
    b_half = BYTES_FP16.to(byte).magnitude                                         # 2 (weights; gradients)
    assert b_half + b_half + b_opt == b_state
    n.update(statebytes=f"{b_state:.0f}", optbytes=f"{b_opt:.0f}", halfbytes=f"{b_half:.0f}",
             gradoptbytes=f"{b_half + b_opt:.0f}", weightgradbytes=f"{2 * b_half:.0f}")

    # ---- Bandwidth tiers (chapter: TensorParallelBandwidth / BandwidthFeasibilityNapkin)
    tpl = Scenarios.Gpt3TensorParallelLayerTp8
    nvl = tpl.links["NVLink"].to("GB/s").magnitude                    # 450 GB/s per direction
    ndr = tpl.links["InfiniBand NDR"].to("GB/s").magnitude            # 400 Gb/s = 50 GB/s
    n.update(nvlink=f"{nvl:.0f}", ndr=f"{ndr:.0f}",
             linkratio=f"{nvl / ndr:.0f}")

    # ---- Front picture: ZeRO stages for the chapter's 7B model on 64 GPUs (Scenarios.Llama2_7B_ZeroStages64)
    z7 = Scenarios.Llama2_7B_ZeroStages64
    st = {k: v.to(GB).magnitude for k, v in z7.result.stage_state.items()}
    _cap = Scenarios.DenseLLMPretrainingStep.fleet.node.accelerator.memory.capacity      # 80 GiB (H100)
    hbm_label = _cap.to(GB).magnitude                                                     # 85.9 GB, the budget
    n.update(zgpus=c(z7.n_devices), zparams=f"{z7.workload.parameters.to('Bparam').magnitude:.0f}",
             zddp=f"{st['DDP']:.0f}", zone=f"{st['ZeRO-1']:.1f}", ztwo=f"{st['ZeRO-2']:.1f}", zthree=f"{st['ZeRO-3']:.2f}",
             hbm=f"{hbm_label:.1f}", hbmgib=f"{_cap.to(GiB).magnitude:.0f}", zthreemult=f"{z7.result.traffic_multiple['ZeRO-3']:.1f}")
    # bar lengths in pt: 112 GB -> 150 pt
    scale = 150.0 / st["DDP"]
    n.update(xddp=f"{st['DDP'] * scale:.1f}", xone=f"{st['ZeRO-1'] * scale:.1f}", xtwo=f"{st['ZeRO-2'] * scale:.1f}",
             xthree=f"{max(st['ZeRO-3'] * scale, 1.2):.1f}", xhbm=f"{hbm_label * scale:.1f}")
    # the stage formulas on the front reproduce the registry's stage totals
    P7, N7 = z7.workload.parameters.magnitude, z7.n_devices
    assert abs(P7 * (2 * b_half + b_opt / N7) / 1e9 - st["ZeRO-1"]) < 1e-6
    assert abs(P7 * (b_half + (b_half + b_opt) / N7) / 1e9 - st["ZeRO-2"]) < 1e-6
    assert abs(P7 * b_state / N7 / 1e9 - st["ZeRO-3"]) < 1e-6

    # ---- Worked example: the chapter's reference job, configuration D (Scenarios.DenseLLMPretrainingStep)
    step = Scenarios.DenseLLMPretrainingStep
    r = step.result
    tp, pp, dp = step.tensor_parallel, step.pipeline_depth, step.data_parallel
    P = step.replica.workload.parameters.magnitude
    state_total = P * b_state / 1e9                                         # 2,800 GB
    per_gpu = state_total / (tp * pp)                                      # 43.75 GB
    assert abs(per_gpu - step.state_per_gpu.to(GB).magnitude) < 1e-9
    m_d = step.microbatches_per_replica                                    # 96
    assert m_d == step.global_batch_sequences // dp
    t_comp = r.node_profile.latency.to("s").magnitude                      # per-GPU computation
    t_tp = r.tp_communication_latency.to("s").magnitude
    t_dp = r.dp_communication_latency.to("s").magnitude
    t_bub = r.pipeline_bubble_latency.to("s").magnitude
    t_step = r.step_latency_total.to("s").magnitude
    t_dp_exposed = t_step - t_comp - t_tp - t_bub
    overlap = 1 - t_dp_exposed / t_dp
    assert abs(t_bub - (t_comp + t_tp) * (pp - 1) / m_d) < 1e-6                       # idle = busy x (p-1)/m
    assert abs(r.bubble_fraction - (pp - 1) / (m_d + pp - 1)) < 1e-12
    n.update(refparams=f"{P / 1e9:.0f}", refgpus=c(step.fleet.total_accelerators),
             reftp=c(tp), refpp=c(pp), refdp=c(dp),
             statetotal=c(state_total), refstate=f"{per_gpu:.2f}",
             refhead=f"{float(f'{hbm_label:.1f}') - per_gpu:.2f}", batch=c(step.global_batch_sequences), refmicro=c(m_d),
             refppminus=c(pp - 1), refbubble=f"{r.bubble_fraction * 100:.1f}",
             tcomp=f"{t_comp:.2f}", ttp=f"{t_tp:.2f}", tdp=f"{t_dp:.3f}", tdpexp=f"{t_dp_exposed:.2f}",
             overlap=f"{overlap * 100:.1f}", overlapfrac=f"{overlap:.3f}",
             tbub=f"{t_bub:.2f}", tstep=f"{t_step:.2f}",
             refeta=f"{r.scaling_efficiency * 100:.0f}")
    assert abs(float(f"{t_comp:.2f}") + float(f"{t_tp:.2f}") + float(f"{t_dp_exposed:.2f}") + float(f"{t_bub:.2f}") - float(f"{t_step:.2f}")) < 0.011
    # printed exposed DP reproduces from the printed reduction time and the printed overlap
    assert abs(t_dp * (1 - overlap) - t_dp_exposed) < 1e-9
    assert round(float(n["tdp"]) * (1 - float(n["overlapfrac"])), 2) == float(n["tdpexp"])
    # step bar on the back, scaled to 160 pt for the modeled step
    sc = 160.0 / t_step
    xa = t_comp * sc
    xb = xa + t_tp * sc
    xc = xb + t_dp_exposed * sc
    xd = xc + t_bub * sc
    n.update(barcomp=f"{xa:.1f}", bartp=f"{xb:.1f}", bardp=f"{xc:.1f}", barbub=f"{xd:.1f}")

    # ---- Your turn: configuration C of the chapter (TP 8, PP 4, DP 32) with ZeRO-1 over its DP group
    pp_c = 4
    dp_c = step.fleet.total_accelerators // (tp * pp_c)
    m_c = step.global_batch_sequences // dp_c
    c_per = state_total / (tp * pp_c)                                       # 87.5 GB
    wg = P * 2 * b_half / 1e9 / (tp * pp_c)                                 # weights + gradients per GPU
    opt = P * b_opt / 1e9 / (tp * pp_c * dp_c)                              # optimizer state shard
    c_bub = (pp_c - 1) / (m_c + pp_c - 1)
    n.update(cpp=c(pp_c), cdp=c(dp_c), cmicro=c(m_c), cstate=f"{c_per:.1f}", cmodel=c(tp * pp_c),
             cwg=f"{wg:.2f}", copt=f"{opt:.2f}", czero=f"{wg + opt:.2f}", cbubble=f"{c_bub * 100:.1f}",
             cppminus=c(pp_c - 1), cbubbleden=c(m_c + pp_c - 1), cbub=f"{(t_comp + t_tp) * (pp_c - 1) / m_c:.2f}")
    # The chapter's solver call for configuration C with ZeRO-1: every input of the reference step except the layout.
    rc = DistributedModel().solve(
        step.replica.workload, step.fleet, batch_size=step.global_batch_sequences, precision=step.precision,
        efficiency=step.local_efficiency, tp_size=tp, pp_size=pp_c, microbatch_count=m_c,
        overlap_comm=step.overlap_comm, seq_len=step.context_length, zero_stage=1)
    c_step = rc.step_latency_total.to("s").magnitude
    c_exposed = c_step - t_comp - t_tp - rc.pipeline_bubble_latency.to("s").magnitude
    assert abs(rc.node_profile.latency.to("s").magnitude - t_comp) < 1e-6
    assert abs(rc.tp_communication_latency.to("s").magnitude - t_tp) < 1e-6
    n.update(cgrow=f"{c_exposed - t_dp_exposed:.2f}",
             cshrink=f"{t_bub - rc.pipeline_bubble_latency.to('s').magnitude:.2f}", cgap=f"{c_step - t_step:.2f}", cexposed=f"{c_exposed:.2f}")
    # the printed exposed and bubble times reproduce the printed gap
    assert round(float(n["cexposed"]) - float(n["tdpexp"]) - (float(n["tbub"]) - float(n["cbub"])), 2) == float(n["cgap"])
    assert round(float(n["cexposed"]) - float(n["tdpexp"]), 2) == float(n["cgrow"])
    assert round(float(n["tbub"]) - float(n["cbub"]), 2) == float(n["cshrink"])
    assert round(float(n["cgrow"]) - float(n["cshrink"]), 2) == float(n["cgap"])
    # the printed state per GPU reproduces the printed ZeRO-1 parts
    assert f"{c_per * 2 * b_half / b_state:.2f}" == n["cwg"] and f"{c_per * b_opt / b_state / dp_c:.2f}" == n["copt"]
    assert c_per > hbm_label and wg + opt < hbm_label and per_gpu < hbm_label and st['DDP'] > hbm_label

    # ---- Mistake 1: GPT-2 data parallelism, one NVLink node vs four nodes on 10 Gb Ethernet
    one, four = Scenarios.Gpt2DataParallelOneNode, Scenarios.Gpt2DataParallelFourNodes10GbE
    r1, r4 = one.result, four.result
    eth = four.inter_bandwidth.to("GB/s").magnitude                         # 10 Gb/s = 1.25 GB/s
    ring = 2 * (four.nodes - 1) / four.nodes
    assert abs(ring * r4.gradient_bytes.to(GB).magnitude - r4.inter_bytes.to(GB).magnitude) < 1e-9
    n.update(gptgrad=f"{r4.gradient_bytes.to(GB).magnitude:.0f}", gptgpus=c(r4.n_devices), gptnodes=c(four.nodes), gptsmall=c(r1.n_devices),
             ethgbit=f"{four.inter_bandwidth.to('Gbps').magnitude:.0f}", ethbytes=f"{eth:.2f}",
             gptring=f"{r4.inter_bytes.to(GB).magnitude:.2f}", gptinter=f"{r4.inter_time.to('s').magnitude:.2f}",
             gptcomp=f"{r4.compute_time.to('s').magnitude:.1f}",
             gptspone=f"{r1.speedup:.1f}", gptspfour=f"{r4.speedup:.1f}")

    # ---- Mistake 2: ZeRO-3 of the 175B model over 64 GPUs regathers every layer (Scenarios.Gpt3Zero3On64)
    z3 = Scenarios.Gpt3Zero3On64
    gt = z3.result.gather_time.to("s").magnitude
    n.update(fsgpus=c(z3.n_devices), fsstate=f"{z3.result.stage_state['ZeRO-3'].to(GB).magnitude:.2f}",
             fstraffic=c(z3.result.gather_traffic.to(GB).magnitude),
             fstime=f"{gt:.1f}", fsratio=f"{gt / t_comp:.1f}")

    # ---- Q1: ASSUMED 13B model, 32-GPU data-parallel group, 80 GB GPUs, at least 20 GB kept for activations
    q1p, q1n, q1keep = 13e9, 32, 20.0
    ddp = q1p * b_state / 1e9
    z1 = q1p * (2 * b_half + b_opt / q1n) / 1e9
    assert ddp > hbm_label and hbm_label - z1 >= q1keep
    n.update(qoneparams=f"{q1p / 1e9:.0f}", qonegpus=c(q1n), qonekeep=f"{q1keep:.0f}", qoneddp=c(ddp),
             qoneone=f"{z1:.1f}", qoneleft=f"{hbm_label - z1:.1f}")

    # ---- Q2: TP across two nodes for one GPT-3 layer (chapter's Gpt3TensorParallelLayerTp8 numbers)
    tr = tpl.result
    t_nv = tr.transfer_times["NVLink"].to("ms").magnitude
    t_ib = tr.transfer_times["InfiniBand NDR"].to("ms").magnitude
    assert abs(t_ib / t_nv - nvl / ndr) < 1e-9
    n.update(qtwocomp=f"{tr.compute_time.to('ms').magnitude:.2f}", qtwonv=f"{t_nv:.2f}", qtwoib=f"{t_ib:.1f}",
             qtwoover=f"{t_ib / tr.compute_time.to('ms').magnitude:.1f}")

    # ---- Q3: ASSUMED 2,048 workers, each late on 0.1 percent of steps (chapter's StragglerFreeStep1K logic)
    q3n, q3p = 2048, 0.001
    clean = (1 - q3p) ** q3n
    n.update(qthreen=c(q3n), qthreep=f"{q3p * 100:.1f}", qthreeontime=f"{1 - q3p:.3f}", qthreeclean=f"{clean * 100:.0f}",
             qthreelate=f"{(1 - clean) * 100:.0f}")

    # ---- Q4: ASSUMED pilot trace tr(Sigma) = 2.4e6, |grad|^2 = 200; local batch 16; 4,096 workers proposed
    tr_sig, gn2, b_loc, q4n = 2.4e6, 200.0, 16, 4096
    bcrit = tr_sig / gn2
    glob = q4n * b_loc
    n.update(qfourtrace=f"{tr_sig / 1e6:.1f}", qfournorm=f"{gn2:.0f}", qfourlocal=c(b_loc), qfourn=c(q4n),
             qfourcrit=c(bcrit), qfouruseful=c(bcrit / b_loc), qfourglobal=c(glob), qfourmult=f"{glob / bcrit:.1f}")
    return n


if __name__ == "__main__":
    out = Path(__file__).with_suffix(".tex")
    out.write_text("% generated by " + Path(__file__).name + "; do not edit\n"
                   + "".join(f"\\setnum{{{k}}}{{{v}}}\n" for k, v in numbers().items()))
    print(out)
