"""Numbers for the Conclusion study sheet (Volume I, Chapter 16).

Every value the sheet prints is computed here from mlsysim, as in the chapter's LEGO cells,
and written as \\setnum{key}{value} to conclusion_studysheet_numbers.tex next to this file.
Values the chapter states in prose are loaded from the same scenario objects where one exists.
Inputs the sheet chooses for its own questions are marked ASSUMED.
"""
from pathlib import Path

from mlsysim import Hardware, Literature, Models
from mlsysim.fmt import fmt_word
from mlsysim.core.units import BYTES_FP16
from mlsysim.engine.scenarios import Scenarios as SC


def g(x, nd=3):
    return f"{x:.{nd}g}"


def c(x):
    return f"{x:,.0f}"


def numbers() -> dict:
    n = {}

    # ---- Worked example: Llama 2 70B batch-one decode on two H100s (chapter: Physical deliverability)
    ll = SC.Llama2_70B_DecodeTwoH100
    shards = ll.tp_size
    d = ll.result
    w_gb = (d.weight_bytes * shards).to("GB").magnitude            # total FP16 weights read per token
    flop_g = (d.flops_per_step * shards).to("GFLOP").magnitude      # two FLOPs per parameter
    bw = ll.hardware.memory.bandwidth.to("TB/s").magnitude * shards
    peak = ll.hardware.compute.peak_flops.to("TFLOP/s").magnitude * shards
    t_mem = d.memory_time.to("ms").magnitude
    t_cmp = d.compute_time.to("ms").magnitude
    ridge = peak / bw
    intensity = flop_g / w_gb                                       # FLOP per byte
    n["fppword"] = fmt_word(Literature.Chinchilla.DecodeConstant)
    n.update(llparams=f"{ll.workload.parameters.to('param').magnitude / 1e9:.0f}", llshards=c(shards),
             llgb=f"{w_gb:.0f}", llgflop=f"{flop_g:.0f}", llbw=f"{bw:.1f}", llpeak=c(peak),
             lltmem=f"{t_mem:.1f}", lltcmp=f"{t_cmp:.3f}", llratio=f"{d.bound_ratio:.0f}",
             ridge=f"{ridge:.0f}", llint=f"{intensity:.0f}",
             fpp=f"{flop_g / w_gb * BYTES_FP16.to('byte').magnitude:.0f}", bpp=f"{BYTES_FP16.to('byte').magnitude:.0f}")
    # printed result reproduces from printed inputs
    assert abs(w_gb / bw - t_mem) / t_mem < 0.01 and abs(flop_g / peak - t_cmp) / t_cmp < 0.01

    # ---- Your turn: GPT-2 XL batch-one FP16 decode on one H100 (chapter: conclusion-voice-request-trace)
    gx = SC.Gpt2XlFp16DecodeOnH100
    r = gx.result
    g_gb = r.weight_bytes.to("GB").magnitude
    g_gflop = r.flops_per_step.to("GFLOP").magnitude
    g_bw = gx.hardware.memory.bandwidth.to("TB/s").magnitude
    g_peak = gx.hardware.compute.peak_flops.to("TFLOP/s").magnitude
    n.update(gxparams=f"{gx.workload.parameters.to('param').magnitude / 1e9:.1f}", gxgb=f"{g_gb:.0f}",
             gxgflop=f"{g_gflop:.0f}", gxbw=f"{g_bw:.2f}", gxpeak=c(g_peak),
             gxtmem=f"{r.memory_time.to('ms').magnitude:.3f}", gxtcmp=f"{r.compute_time.to('ms').magnitude:.5f}",
             gxridge=f"{g_peak / g_bw:.0f}",
             scale=f"{(ll.workload.parameters / gx.workload.parameters).to('').magnitude:.0f}")

    # ---- Energy-movement ratio (chapter: conclusion-energy-movement-math)
    dram = Hardware.Tech.Memory.DRAM.energy_per_access.to("pJ").magnitude
    fp32 = Hardware.Tech.Op.FlopFp32.energy.to("pJ/flop").magnitude
    fp16 = Hardware.Tech.Op.FlopFp16.energy.to("pJ/flop").magnitude
    n.update(elow=f"{dram / fp32:.0f}", ehigh=f"{dram / fp16:.0f}",
             edram=f"{dram:.0f}", efpthirtytwo=f"{fp32:.1f}", efpsixteen=f"{fp16:.1f}")
    assert round(round(dram) / round(fp32, 1)) == round(dram / fp32) and round(round(dram) / round(fp16, 1)) == round(dram / fp16)

    # one DRAM access moves this many bits (chapter: energy-movement row of the principles table)
    access = Hardware.Tech.Memory.DRAM.energy_per_access / Hardware.Tech.Memory.DRAM.energy_per_byte
    n["drambits"] = f"{access.to('bit').magnitude:.0f}"

    # ---- Q4: arithmetic energy per DRAM access for two programs, from the printed FP32 energy
    ops_a, ops_b = 20, 400                                               # ASSUMED
    e_a, e_b = ops_a * round(fp32, 1), ops_b * round(fp32, 1)
    assert e_a < dram < e_b                                             # movement dominates A, arithmetic B
    n.update(qeopsa=c(ops_a), qeopsb=c(ops_b), qeenga=c(e_a), qeengb=c(e_b))

    # ---- Mistake: Amdahl pitfall (chapter: conclusion-amdahl-pitfall)
    am = SC.HostPreprocessingRequestPath
    frac = am.result.stage_fraction
    n.update(amlocal=f"{am.speedup:.0f}", amfrac=f"{frac * 100:.0f}", amserial=f"{(1 - frac) * 100:.0f}",
             amfracf=f"{frac:.1f}", amserialf=f"{1 - frac:.1f}",
             amsys=f"{am.result.overall_speedup:.1f}")

    # ---- Mistake: one accuracy metric. Chapter prose constants (Fallacies section; no mlsysim scenario backs them)
    n.update(fleetdrop="4", slo="100", accA="95", latA="500", accB="93", latB="50")

    # ---- Q1: DLRM tables against one H100 (chapter: conclusion-voice-request-trace)
    h100 = Hardware.Cloud.H100
    n.update(dlrmgb=f"{Models.Recommendation.DLRM.model_size.to('GB').magnitude:.0f}",
             gpugib=f"{h100.memory.capacity.to('GiB').magnitude:.0f}",
             gpugb=f"{h100.memory.capacity.to('GB').magnitude:.0f}")

    # ---- Q2: composed request critical path (ASSUMED stage times, ms)
    retr, plan, tool_a, tool_b, gen, ver, orch, deadline = 40, 120, 150, 90, 400, 60, 30, 1000
    path = retr + plan + max(tool_a, tool_b) + gen + ver + orch
    n.update(q2retr=c(retr), q2plan=c(plan), q2ta=c(tool_a), q2tb=c(tool_b), q2gen=c(gen), q2ver=c(ver),
             q2orch=c(orch), q2dead=c(deadline), q2path=c(path), q2slack=c(deadline - path),
             q2seq=c(retr + plan + tool_a + tool_b + gen + ver + orch))
    return n


if __name__ == "__main__":
    out = Path(__file__).with_suffix(".tex")
    out.write_text("% generated by " + Path(__file__).name + "; do not edit\n"
                   + "".join(f"\\setnum{{{k}}}{{{v}}}\n" for k, v in numbers().items()))
    print(out)
