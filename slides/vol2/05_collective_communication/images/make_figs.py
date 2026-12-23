#!/usr/bin/env python3
"""Data plots and diagrams for Lecture 5 (Collective Communication), Volume II.

Every number a figure prints or plots comes from calcs.py, which reads it from
MLSysIM (registry values, Literature, and Scenarios.*); the list below names
the source of each figure. Derived and illustrative values say so on the slide.
  - Horovod hook and trace: slides/vol2/05_collective_communication/images/data/horovod_scaling_128gpu.csv and
    HorovodTimelineTrace, Literature.Communication.Horovod* (Sergeev and Del
    Balso 2018; bar heights and phase edges read from the paper's figures).
  - Traffic map: table 1 (Sec. 5.3). Contracts: Sec. 5.4 and figure 2.
  - Critical size alpha*beta per interconnect: Scenarios.CriticalSizeByInterconnect
    (table 4); bucket chunks: Scenarios.DdpBucketRingNdr (Napkin Math 5.1).
  - Scoreboard: Scenarios.GradientBufferAllReduceNdr (parameter server, simple
    tree, ring) and Scenarios.HierarchicalAllReduce8x8DgxH100.
  - Rounds: ring 2(N-1), tree 2 log2 N, marked at the reference cluster.
  - Crossover: Scenarios.RingVsTreeSmallBuffer; curves are MLSysIM's ring and
    tree time models (Napkin Math 5.3).
  - Bandwidth per GPU: H100 NVLink per direction and the NDR port (Sec. 5.7.1).
  - Hierarchical phases: Scenarios.HierarchicalAllReduce8x8DgxH100 (Napkin Math 5.4).
  - MoE dispatch: Scenarios.MoeDispatch8Gpu64Experts (Napkin Math 5.5, 5.6).
  - Compression: Scenarios.CompressionPayback8x (Napkin Math 5.7) and
    Scenarios.Int8CompressionRun (Sec. 5.9.5).
  - 1-bit Adam: Literature.Communication.OneBitAdam* (Tang et al. 2021).
  - Overlap: Scenarios.OverlapBudget7B64Gpu and its ideal-bucket variant
    (Napkin Math 5.9, Sec. 5.10.4).

Run from this folder: python3 make_figs.py
"""
from mlsysim.core.series_loader import load_series
import mlsysim
_NUMS = {'hvd_gpus': 128.0, 'hvd_gbe': 25.0, 'hvd_eff_pct': 88.0, 'hvd_base_eff_pct': 50.0, 'hvd_ideal_incv3': 17000.0, 'hvd_tf_incv3': 9000.0, 'hvd_hv_incv3': 15000.0, 'hvd_tf_incv3_pct': 53.0, 'hvd_hv_incv3_pct': 88.0, 'hvd_ideal_resnet': 15000.0, 'hvd_tf_resnet': 6200.0, 'hvd_hv_resnet': 13200.0, 'hvd_tf_resnet_pct': 41.0, 'hvd_hv_resnet_pct': 88.0, 'hvd_fusion_pct': 65.0, 'hvd_fusion_mb': 64.0, 'hvd_rdma_lo_pct': 3.0, 'hvd_rdma_hi_pct': 4.0, 'hvd_rdma_vgg_pct': 30.0, 'hvd_t0_ms': 18500.0, 'hvd_ar_start': 163.5, 'hvd_ar_end': 347.6, 'hvd_ar_ms': 184.0, 'hvd_negotiate_ms': 131.0, 'hvd_span_ms': 325.0, 'hvd_nccl_ms': 19.0, 'hvd_nccl_pct': 6.0, 'hvd_fast_ms': 115.0, 'ib_gbs': 50.0, 'nvlink_gbs': 450.0, 'nvlink_bidir_gbs': 900.0, 'nvlink_ib_ratio': 9.0, 'alpha_us': 1.5, 'gpus_per_node': 8.0, 'buf_gb': 1.0, 'grp_gpus': 64.0, 'ref_n': 1024.0, 'run_steps': 100000.0, 'grad70_params_b': 70.0, 'grad70_gb': 140.0, 'bf16_bytes': 2.0, 'fsdp_layers': 32.0, 'fsdp_calls': 96.0, 'nstar_nvlink_kb': 675.0, 'nstar_nvlink_mb': 0.7, 'nstar_pcie_kb': 224.0, 'nstar_roce_kb': 93.7, 'nstar_hdr_kb': 87.5, 'nstar_ndr_kb': 75.0, 'bucket_mb': 25.0, 'bkt_n_small': 64.0, 'bkt_n_large': 1024.0, 'bkt_chunk_small_kb': 390.6, 'bkt_rounds_small': 126.0, 'bkt_bytes_small_ms': 1.0, 'bkt_total_small_ms': 1.2, 'bkt_chunk_large_kb': 24.4, 'bkt_rounds_large': 2046.0, 'bkt_bytes_large_ms': 1.0, 'bkt_total_large_ms': 4.1, 'bkt_chunk_large_kb0': 24.0, 'bkt_round_small_us': 9.3, 'bkt_ratio': 3.5, 'bkt_knee_ratio': 333.0, 'fuse_count': 100.0, 'fuse_msg_kb': 4.0, 'fuse_total_kb': 400.0, 'fuse_sep_us': 150.0, 'fuse_fused_us': 9.5, 'fuse_speedup': 16.0, 'ps_gb': 64.0, 'ps_ms': 1280.0, 'ring_bytes_ms': 39.4, 'tree_bytes_ms': 240.0, 'ps_ring_ratio': 32.5, 'ps_half_n': 32.0, 'tree_transfers_grp': 12.0, 'tv00': 1.0, 'tv01': 5.0, 'tv02': 3.0, 'tv03': 7.0, 'tv10': 2.0, 'tv11': 6.0, 'tv12': 4.0, 'tv13': 8.0, 'tv20': 3.0, 'tv21': 7.0, 'tv22': 5.0, 'tv23': 9.0, 'tv30': 4.0, 'tv31': 8.0, 'tv32': 6.0, 'tv33': 10.0, 'tsum0': 10.0, 'tsum1': 26.0, 'tsum2': 18.0, 'tsum3': 34.0, 'rs1_g0': 17.0, 'rs1_g1': 3.0, 'rs1_g2': 13.0, 'rs1_g3': 11.0, 'rs2_g0': 14.0, 'rs2_g1': 25.0, 'rs2_g2': 6.0, 'rs2_g3': 21.0, 'rs3_g0': 26.0, 'rs3_g1': 18.0, 'rs3_g2': 34.0, 'rs3_g3': 10.0, 'ag1_g0': 10.0, 'ag1_g1': 26.0, 'ag1_g2': 18.0, 'ag1_g3': 34.0, 'ag2_g0': 34.0, 'ag2_g1': 10.0, 'ag2_g2': 26.0, 'ag2_g3': 18.0, 'ag3_g0': 18.0, 'ag3_g1': 34.0, 'ag3_g2': 10.0, 'ag3_g3': 26.0, 'trace_steps': 6.0, 'est_n': 64.0, 'est_n_minus1': 63.0, 'est_factor': 1.96875, 'est_bytes_ms': 5512.5, 'est_rounds': 126.0, 'est_startup_ms': 0.2, 'est_total_s': 5.5, 'est_startup_pct': 0.0034, 'est_saved_s': 2.76, 'est_saved_gpuh': 4900.0, 'ring_rounds_large': 2046.0, 'tree_rounds_large': 20.0, 'round_ratio': 100.0, 'ref_cross_mb': 7.7, 'rt_n': 64.0, 'rt_m_mb': 1.0, 'rt_alpha_us': 10.0, 'rt_beta_gbs': 10.0, 'rt_ring_rounds': 126.0, 'rt_tree_rounds': 12.0, 'rt_ring_lat_us': 1260.0, 'rt_tree_lat_us': 120.0, 'rt_ring_bw_us': 196.9, 'rt_tree_bw_us': 1200.0, 'rt_ring_total_us': 1456.9, 'rt_ring_total_us0': 1457.0, 'rt_tree_total_us': 1320.0, 'rt_margin_pct': 9.0, 'rt_cross_mb': 1.1, 'rt_cross_exact_mb': 1.14, 'hier_nodes': 8.0, 'hier_gpus': 64.0, 'hier_intra_mb': 875.0, 'hier_rs_ms': 1.94, 'hier_shard_mb': 125.0, 'hier_inter_ms': 4.4, 'hier_total_ms': 8.3, 'hier_flat_ms': 40.0, 'hier_speedup': 4.8, 'ref_params_b': 175.0, 'ref_grad_gb': 350.0, 'ref_flat_s': 14.0, 'ref_hier_s': 3.1, 'moe_gpus': 8.0, 'moe_experts': 64.0, 'moe_experts_per_gpu': 8.0, 'moe_tokens_per_gpu': 512.0, 'moe_pair_tokens': 64.0, 'moe_peers': 7.0, 'moe_hidden': 2048.0, 'moe_token_kb': 4.096, 'moe_sent_mb': 1.84, 'moe_rx_us': 36.7, 'moe_naive_gbs': 350.0, 'moe_skew': 1.5, 'moe_uniform_tokens': 448.0, 'moe_hot_tokens': 672.0, 'moe_hot_mb': 2.75, 'moe_hot_us': 55.1, 'cp_comm_ms': 40.0, 'cp_ratio': 8.0, 'cp_xfer_ms': 5.0, 'cp_codec_ms': 2.0, 'cp_total_ms': 7.0, 'cp_speedup': 5.7, 'cp_fast_ms': 1.0, 'enc_fp16': 2.0, 'enc_int8': 4.0, 'enc_topk': 50.0, 'enc_topk_pct': 1.0, 'enc_1bit': 32.0, 'cr_steps': 100000.0, 'cr_steps_c': 110000.0, 'cr_compute_ms': 300.0, 'cr_ratio': 4.0, 'cr_penalty_pct': 10.0, 'cr_slow_comm_ms': 200.0, 'cr_slow_step_ms': 500.0, 'cr_slow_base_s': 50000.0, 'cr_slow_comp_s': 38500.0, 'cr_fast_comm_ms': 30.0, 'cr_fast_step_ms': 330.0, 'cr_fast_base_s': 33000.0, 'cr_fast_comp_s': 33825.0, 'cr_slow_comm_c_ms': 50.0, 'cr_slow_step_c_ms': 350.0, 'cr_fast_saved_ms': 22.5, 'cr_fast_step_c_ms': 307.5, 'cr_slow_gain_pct': 23.0, 'cr_fast_loss_pct': 2.5, 'ef_g1': 0.4, 'ef_s1': 0.4, 'ef_v1': 0.0, 'ef_n1': 0.4, 'ef_g2': 0.3, 'ef_s2': 0.7, 'ef_v2': 1.0, 'ef_n2': -0.3, 'ef_e2': 0.4, 'ef_g3': 0.2, 'ef_s3': -0.1, 'ef_v3': 0.0, 'ef_n3': -0.1, 'ef_e3': -0.3, 'ef_g4': 0.4, 'ef_s4': 0.3, 'ef_v4': 0.0, 'ef_n4': 0.3, 'ef_e4': -0.1, 'ef_g5': 0.3, 'ef_s5': 0.6, 'ef_v5': 1.0, 'ef_n5': -0.4, 'ef_e5': 0.3, 'ef_e1': 0.0, 'ef_naive': 0.0, 'ef_true': 1.6, 'ef_sent': 2.0, 'ef_final': -0.4, 'efc_g': 0.3, 'oba_volume': 5.0, 'oba_bert': 3.3, 'oba_squad': 2.9, 'oba_gpus': 256.0, 'ov_params_b': 7.0, 'ov_layers': 32.0, 'ov_layers_minus1': 31.0, 'ov_gpus': 64.0, 'ov_bucket_mb': 100.0, 'ov_bucket_ms': 3.0, 'ov_bwd_ms': 15.0, 'ov_comm_ms': 27.0, 'ov_total_bwd_ms': 480.0, 'ov_seq_ms': 1344.0, 'ov_exposed_ms': 12.0, 'ov_overlap_ms': 879.0, 'ov_savings_pct': 34.6, 'ov_ideal_bucket_ms': 0.85, 'ov_ideal_layer_ms': 7.6, 'ov_fast_ms': 487.6}
import sys
from pathlib import Path
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / 'assets' / 'kit'))
import slideplot as sp
from mlsysim.core.series_loader import load_series
from mlsysim import Literature
from mlsysim.physics import calc_ring_allreduce_time, calc_tree_allreduce_time
import sys as _sys; from pathlib import Path as _Path; _sys.path.insert(0, str(_Path(__file__).resolve().parents[3] / "mlsysim"))
from mlsysim.core.units import Q_
plt = sp.plt
C = dict(sp.C)
C.update({'c1': '#1F407A', 'c1_l': '#EAF1F8', 'c2': '#d97706', 'c2_l': '#fef3c7', 'c2_t': '#b45309', 'c3': '#7c3aed', 'c3_l': '#f3e8ff', 'ok': '#16a34a', 'ok_l': '#dcfce7', 'bad': '#dc2626', 'bad_l': '#fee2e2', 'frame': '#94a3b8', 'frame_l': '#f8fafc'})
sp.C.update(C)
out = Path(__file__).parent

def label(ax, x, y, text, color, shown=True, **kw):
    """Text drawn in every step (invisible until shown) so the bounding box,
    and so the slide position, never changes between steps."""
    kw.setdefault('fontsize', 12)
    kw.setdefault('fontweight', 'bold')
    return ax.text(x, y, text, color=color, alpha=1.0 if shown else 0.0, **kw)

def blank(size):
    fig, ax = plt.subplots(figsize=size)
    ax.set_axis_off()
    return (fig, ax)

def horovod(k, col=False):
    models = ['Inception V3', 'ResNet-101']
    keys = ['incv3', 'resnet']
    ideal = [_NUMS[f'hvd_ideal_{k}'] for k in keys]
    tf = [_NUMS[f'hvd_tf_{k}'] for k in keys]
    hv = [_NUMS[f'hvd_hv_{k}'] for k in keys]
    fig, ax = plt.subplots(figsize=(3.5, 2.6) if col else (5.8, 2.0))
    w = 0.34
    for i in range(2):
        ax.bar(i - w / 2, ideal[i], w, facecolor='none', edgecolor=C['text'], lw=1.6, ls='--')
        ax.bar(i + w / 2, ideal[i], w, facecolor='none', edgecolor=C['text'], lw=1.6, ls='--')
        ax.bar(i - w / 2, tf[i], w, color=C['bad'], alpha=1.0 if k >= 2 else 0.0)
        ax.bar(i + w / 2, hv[i], w, color=C['c2'], alpha=1.0 if k >= 3 else 0.0)
        label(ax, i - w / 2, tf[i] + 500, f"{ {0: '53', 1: '41'}[i]}%", C['bad'], k >= 2, ha='center', fontsize=13)
        label(ax, i + w / 2, hv[i] - 750, f"{ {0: '88', 1: '88'}[i]}%", 'white', k >= 3, ha='center', va='top', fontsize=12.5)
        label(ax, i, ideal[i] + 1000, f"ideal { {0: '17,000', 1: '15,000'}[i]}", C['text'], True, ha='center', va='bottom', fontsize=11, fontweight='normal')
    if col:
        label(ax, -0.55, 23500, 'TensorFlow', C['bad'], k >= 2, fontsize=12)
        label(ax, 0.55, 23500, 'Horovod', C['c2_t'], k >= 3, fontsize=12)
    else:
        label(ax, 1.62, 11000, 'distributed\nTensorFlow', C['bad'], k >= 2, fontsize=12, va='center')
        label(ax, 1.62, 5000, 'Horovod\n(ring AllReduce)', C['c2_t'], k >= 3, fontsize=12, va='center')
    ax.set_xticks([0, 1])
    ax.set_xticklabels(models, fontsize=12, fontweight='bold')
    ax.set_xlim(-0.6, 1.6 if col else 2.35)
    ax.set_ylim(0, 25500 if col else 19500)
    ax.set_ylabel('Images per second')
    ax.set_yticks([0, 5000, 10000, 15000])
    ax.set_yticklabels(['0', '5,000', '10,000', '15,000'])
    ax.grid(axis='y', color=C['grid'], lw=0.6)
    ax.set_axisbelow(True)
    sp.save(fig, out / ('horovod_col.svg' if col else f'horovod_step{k}.svg'))

def traffic(k):
    rows = [('Data parallel', 'AllReduce', 'bandwidth'), ('Fully sharded (FSDP)', 'AllGather +\nReduceScatter', 'bandwidth, many calls'), ('Tensor parallel', 'AllReduce', 'critical path, in node'), ('Pipeline', 'Send / Recv', 'latency'), ('Mixture of experts', 'AllToAll', 'skew, narrowest cut')]
    fig, ax = blank((5.8, 2.1))
    ax.set_xlim(-2.0, 12.4)
    ax.set_ylim(-0.5, 5.6)
    heads = [(-2.0, 'Split'), (4.4, 'Primitive'), (8.7, 'Limited by')]
    for j, (x, h) in enumerate(heads):
        label(ax, x, 5.15, h, C['neutral'], j == 0 or k > j, fontsize=12)
    for i, (sname, prim, bind) in enumerate(rows):
        y = 4.0 - i * 1.0
        label(ax, -2.0, y, sname, C['c1'], True, fontsize=12, va='center')
        a = 1.0 if k >= 2 else 0.0
        ax.annotate('', xy=(4.3, y), xytext=(3.75, y), arrowprops=dict(arrowstyle='-|>', color=C['c2'], lw=1.8, alpha=a))
        label(ax, 4.4, y, prim, C['c2_t'], k >= 2, fontsize=12, va='center', linespacing=0.95)
        label(ax, 8.7, y, bind, C['text'], k >= 3, fontsize=11, va='center', fontweight='normal')
    sp.save(fig, out / f'traffic_step{k}.svg')
RANK = ['#c7d7ee', '#fde3b0', '#cdeed7', '#e7d9fb']
RANK_T = ['#1F407A', '#b45309', '#15803d', '#6d28d9']

def cell(ax, x, y, fill, text='', tcolor=None, a=1.0, w=0.3, h=0.26, fs=10):
    ax.add_patch(Rectangle((x, y), w, h, facecolor=fill, edgecolor='#475569', lw=0.8, alpha=a))
    if text:
        ax.text(x + w / 2, y + h / 2, text, ha='center', va='center', fontsize=fs, fontweight='bold', color=tcolor or C['text'], alpha=a)

def contracts(k):
    names = ['AllReduce', 'AllGather', 'ReduceScatter', 'AllToAll']
    fig, ax = blank((5.8, 2.35))
    ax.set_xlim(-0.95, 8.1)
    ax.set_ylim(-2.45, 1.75)
    for r in range(4):
        ax.text(-0.15, 1.13 - r * 0.3, f'R{r}', ha='right', va='center', fontsize=11, fontweight='bold', color=C['neutral'])
        ax.text(-0.15, -0.95 - r * 0.3, f'R{r}', ha='right', va='center', fontsize=11, fontweight='bold', color=C['neutral'])
    ax.text(-0.75, 0.68, 'before', fontsize=11, color=C['neutral'], va='center', ha='center', rotation=90)
    ax.text(-0.75, -1.4, 'after', fontsize=11, color=C['neutral'], va='center', ha='center', rotation=90)
    for p, name in enumerate(names):
        x0 = p * 2.05
        a = 1.0 if p < k else 0.0
        ax.text(x0 + 0.6, 1.62, name, ha='center', va='center', fontsize=11, fontweight='bold', color=C['c2_t'], alpha=a)
        for r in range(4):
            yb = 1.0 - r * 0.3
            ya = -1.08 - r * 0.3
            for c in range(4):
                x = x0 + c * 0.3
                if name == 'AllReduce':
                    cell(ax, x, yb, RANK[r], a=a)
                    cell(ax, x, ya, '#94a3b8', 'Σ', 'white', a=a)
                elif name == 'AllGather':
                    if c == r:
                        cell(ax, x, yb, RANK[r], a=a)
                    cell(ax, x, ya, RANK[c], a=a)
                elif name == 'ReduceScatter':
                    cell(ax, x, yb, RANK[r], a=a)
                    if c == r:
                        cell(ax, x, ya, '#94a3b8', f'Σ{r}', 'white', a=a, fs=8)
                else:
                    cell(ax, x, yb, RANK[r], f'{c}', RANK_T[r], a=a)
                    cell(ax, x, ya, RANK[c], f'{r}', RANK_T[c], a=a)
        ax.annotate('', xy=(x0 + 0.6, -0.27), xytext=(x0 + 0.6, 0.0), arrowprops=dict(arrowstyle='-|>', color=C['c2'], lw=2, alpha=a))
    sp.save(fig, out / f'contracts_step{k}.svg')

def chunk(k):
    rows = [('NVLink 4.0', 'nstar_nvlink_kb'), ('PCIe Gen5', 'nstar_pcie_kb'), ('Ethernet RoCE', 'nstar_roce_kb'), ('InfiniBand HDR', 'nstar_hdr_kb'), ('InfiniBand NDR', 'nstar_ndr_kb')]
    fig, ax = plt.subplots(figsize=(5.8, 2.6))
    n = len(rows)
    for i, (nm, key) in enumerate(rows):
        y = n - 1 - i
        v = {'nstar_nvlink_kb': 675.0, 'nstar_pcie_kb': 224.0, 'nstar_roce_kb': 93.7, 'nstar_hdr_kb': 87.5, 'nstar_ndr_kb': 75.0}[key]
        ax.barh(y, v, color=C['c2'], height=0.6)
        ax.text(-0.02, y, nm, transform=ax.get_yaxis_transform(), ha='right', va='center', fontsize=12, fontweight='bold', color=C['text'])
        xl = v * 0.93
        for line_x in (390.6, 24.4):
            if xl / 2.2 < line_x < xl:
                xl = line_x * 0.93
        ax.text(xl, y, f"{ {'nstar_nvlink_kb': '675', 'nstar_pcie_kb': '224', 'nstar_roce_kb': '93.7', 'nstar_hdr_kb': '87.5', 'nstar_ndr_kb': '75'}[key]} KB", va='center', ha='right', fontsize=11, fontweight='bold', color='white')
    a = 1.0 if k >= 2 else 0.0
    for x, txt, ck in [(390.6, '64 ranks:\n390.6 KB chunk', 'ok'), (24.4, '1,024 ranks:\n24.4 KB chunk', 'bad')]:
        ax.axvline(x, color=C[ck], lw=2, ls='--', alpha=a)
        ax.text(x * 1.06, n - 0.35, txt, color=C[ck], fontsize=11, fontweight='bold', va='bottom', ha='left', alpha=a)
    ax.set_xscale('log')
    ax.set_xlim(8, 6000)
    ax.set_ylim(-0.6, n + 0.9)
    ax.set_yticks([])
    ax.spines['left'].set_visible(False)
    ax.set_xticks([10, 100, 1000])
    ax.set_xticklabels(['10 KB', '100 KB', '1 MB'])
    ax.set_xlabel('Critical size $n^* = \\alpha\\beta$ (bytes where startup = transfer)')
    ax.grid(axis='x', color=C['grid'], lw=0.6)
    ax.set_axisbelow(True)
    sp.save(fig, out / f'chunk_step{k}.svg')

def scoreboard():
    rows = [('Parameter server', 1280.0, 'bad', '1,280 ms (derived)'), ('Simple tree', 240.0, 'neutral', '240 ms'), ('Flat ring', 39.4, 'c2', '39.4 ms'), ('Hierarchical', 8.3, 'ok', '8.3 ms')]
    sp.hbars_steps(str(out / 'scoreboard'), rows, 'ms', log=True, xlabel='Time for one 1 GB AllReduce, 64 GPUs (ms, log scale)', size=(5.8, 2.3))

def rounds():
    n_ref = int(1024.0)
    N = np.arange(2, n_ref + 1)
    fig, ax = plt.subplots(figsize=(5.8, 2.15))
    ax.plot(N, 2 * (N - 1), color=C['c2'], lw=3)
    ax.plot(N, 2 * np.log2(N), color=C['c1'], lw=3)
    ax.text(120, 1500, 'ring: 2(N−1)', color=C['c2_t'], fontsize=13, fontweight='bold')
    ax.text(560, 170, 'tree: 2 log₂ N', color=C['c1'], fontsize=13, fontweight='bold')
    ax.plot([n_ref], [2046.0], 'o', color=C['c2'], ms=9)
    ax.plot([n_ref], [20.0], 'o', color=C['c1'], ms=9)
    ax.text(1000, 2046.0, '2,046 ', ha='right', va='center', fontsize=12, fontweight='bold', color=C['c2_t'])
    ax.text(1000, 120, '20 ', ha='right', va='bottom', fontsize=12, fontweight='bold', color=C['c1'])
    ax.set_xlim(0, 1100)
    ax.set_ylim(0, 2300)
    ax.set_xlabel('Ranks N')
    ax.set_ylabel('Startup rounds')
    ax.set_xticks([0, 256, 512, 768, n_ref])
    ax.grid(color=C['grid'], lw=0.6)
    ax.set_axisbelow(True)
    sp.save(fig, out / 'rounds.svg')

def crossover():
    N, a, b = (64, Q_(10, 'µs'), Q_(10, 'GB / s'))
    M = np.logspace(3, 8, 300)
    ring = np.array([calc_ring_allreduce_time(Q_(x, 'byte'), N, b, a).to('second').magnitude for x in M])
    tree = np.array([calc_tree_allreduce_time(Q_(x, 'byte'), N, b, a).to('second').magnitude for x in M])
    mx = 1136448.598
    fig, ax = plt.subplots(figsize=(4.3, 2.7))
    ax.plot(M, ring * 1000000.0, color=C['c2'], lw=3)
    ax.plot(M, tree * 1000000.0, color=C['c1'], lw=3)
    ax.axvline(mx, color=C['neutral'], lw=1.4, ls='--')
    ax.text(mx * 1.25, 130, 'crossover\n≈ 1.1 MB', color=C['neutral'], fontsize=12.5, fontweight='bold', va='bottom')
    ax.text(2000.0, 2000.0, 'ring', color=C['c2_t'], fontsize=13, fontweight='bold')
    ax.text(15000.0, 300, 'tree', color=C['c1'], fontsize=13, fontweight='bold')
    ax.text(16000000.0, 48000.0, 'tree', color=C['c1'], fontsize=13, fontweight='bold', ha='right', va='bottom')
    ax.text(45000000.0, 2400.0, 'ring', color=C['c2_t'], fontsize=13, fontweight='bold', ha='center', va='top')
    m_b = 1000000.0
    ax.plot([m_b], [1456.9], 'o', color=C['c2'], ms=8)
    ax.plot([m_b], [1320.0], 'o', color=C['c1'], ms=8)
    ax.text(1300.0, 8000.0, '1 MB: ring 1,457 μs\n          tree 1,320 μs', ha='left', fontsize=12.5, fontweight='bold', color=C['text'])
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlim(1000.0, 100000000.0)
    ax.set_ylim(80, 200000.0)
    ax.set_xticks([1000.0, 10000.0, 100000.0, 1000000.0, 10000000.0, 100000000.0])
    ax.set_xticklabels(['1 KB', '10 KB', '100 KB', '1 MB', '10 MB', '100 MB'])
    ax.set_yticks([100, 1000, 10000, 100000])
    ax.set_yticklabels(['0.1 ms', '1 ms', '10 ms', '100 ms'])
    ax.minorticks_off()
    ax.set_xlabel('Buffer size M', fontsize=13)
    ax.tick_params(labelsize=12.5)
    ax.set_ylabel('Modeled time', fontsize=13)
    ax.grid(color=C['grid'], lw=0.6)
    ax.set_axisbelow(True)
    sp.save(fig, out / 'crossover.svg')

def bw_tiers():
    fig, ax = plt.subplots(figsize=(2.9, 2.3))
    nv, ib = (450.0, 50.0)
    ax.bar([0, 1], [nv, ib], color=[C['c2'], C['c1']], width=0.62)
    ax.text(0, nv + 15, '450', ha='center', fontsize=14, fontweight='bold', color=C['c2_t'])
    ax.text(1, ib + 15, '50', ha='center', fontsize=14, fontweight='bold', color=C['c1'])
    ax.set_xticks([0, 1])
    ax.set_xticklabels(['NVLink\nin node', 'InfiniBand\nport'], fontsize=12, fontweight='bold')
    ax.set_ylim(0, 540)
    ax.set_yticks([0, 200, 400])
    ax.set_ylabel('GB/s per GPU,\none direction', fontsize=11)
    ax.grid(axis='y', color=C['grid'], lw=0.6)
    ax.set_axisbelow(True)
    sp.save(fig, out / 'bw_tiers.svg')

def hier(k):
    fig, ax = blank((5.8, 2.3))
    ax.set_xlim(-0.2, 10.4)
    ax.set_ylim(-0.35, 4.3)
    nodes, gpus = (4, 4)
    for n in range(nodes):
        x0 = n * 1.6
        ax.add_patch(FancyBboxPatch((x0, 0), 1.25, 3.55, boxstyle='round,pad=0.02,rounding_size=0.08', facecolor=C['frame_l'], edgecolor=C['frame'], lw=1.2))
        ax.text(x0 + 0.62, 3.85, f'node {n}', ha='center', fontsize=11, fontweight='bold', color=C['neutral'])
        for g in range(gpus):
            y = 2.75 - g * 0.85
            ax.add_patch(Rectangle((x0 + 0.08, y), 0.98, 0.55, facecolor=C['c1_l'], edgecolor=C['c1'], lw=1.2))
            ax.text(x0 + 0.57, y + 0.27, f'GPU {g}', ha='center', va='center', fontsize=9.5, fontweight='bold', color=C['c1'])
        ax.plot([x0 + 1.17, x0 + 1.17], [0.3, 3.2], color=C['c2'], lw=3.5, alpha=1.0 if k in (1, 3) else 0.25 if k == 2 else 0)
    for g in range(gpus):
        y = 2.75 - g * 0.85 + 0.27
        ax.plot([1.1, 3 * 1.6 + 0.15], [y, y], color=C['c2'], lw=2.4, alpha=1.0 if k == 2 else 0.2 if k == 3 else 0.0, zorder=0)
    texts = ['1  ReduceScatter, NVLink\n   each GPU keeps one shard: 1.94 ms', '2  AllReduce of the shard,\n   InfiniBand, one ring per\n   GPU position: 4.40 ms', '3  AllGather, NVLink: 1.94 ms']
    for i, t in enumerate(texts):
        label(ax, 6.55, (3.5, 2.35, 0.75)[i], t, C['c2_t'] if k == i + 1 else C['neutral'], k >= i + 1, fontsize=11, va='top')
    sp.save(fig, out / f'hier_step{k}.svg')

def a2a_matrix():
    fig, ax = plt.subplots(figsize=(2.95, 3.05))
    n = int(8.0)
    for s in range(n):
        for d in range(n):
            local = s == d
            if s == 0:
                if local:
                    fc, ec, tc, lw = '#cbd5e1', '#475569', '#1e293b', 1.6
                else:
                    fc, ec, tc, lw = C['c2'], 'white', 'white', 1.5
                ax.add_patch(Rectangle((d, n - 1 - s), 1, 1, facecolor=fc, edgecolor=ec, lw=lw, zorder=3))
                ax.text(d + 0.5, n - 0.5 - s, '64', ha='center', va='center', fontsize=9.5, color=tc, fontweight='bold', zorder=4)
            else:
                fc = C['neutral_l'] if local else C['c2_l']
                tc = C['neutral'] if local else C['c2_t']
                ax.add_patch(Rectangle((d, n - 1 - s), 1, 1, facecolor=fc, edgecolor='white', lw=1.5, alpha=0.42))
                ax.text(d + 0.5, n - 0.5 - s, '64', ha='center', va='center', fontsize=8.5, color=tc, alpha=0.55)
    # Outline GPU 0's 7 remote cells so the factor 7 stands out immediately
    ax.add_patch(Rectangle((1, n - 1), 7, 1, facecolor='none', edgecolor=C['c2_t'], lw=2.2, zorder=5))
    # Compact legend directly below the matrix
    ax.add_patch(Rectangle((0.0, -0.78), 0.52, 0.45, facecolor='#cbd5e1', edgecolor='#475569', lw=1.2, clip_on=False))
    ax.text(0.68, -0.56, '1 local (kept)', ha='left', va='center', fontsize=9.0, fontweight='bold', color='#334155')
    ax.add_patch(Rectangle((4.10, -0.78), 0.52, 0.45, facecolor=C['c2'], edgecolor=C['c2_t'], lw=1.2, clip_on=False))
    ax.text(4.78, -0.56, '7 remote sends', ha='left', va='center', fontsize=9.0, fontweight='bold', color=C['c2_t'])
    ax.set_xlim(-0.05, n + 0.05)
    ax.set_ylim(-1.05, n + 0.05)
    ax.set_xticks(np.arange(n) + 0.5)
    ax.set_xticklabels([str(i) for i in range(n)], fontsize=10.5)
    ax.set_yticks(np.arange(n) + 0.5)
    ax.set_yticklabels([str(i) for i in range(n)][::-1], fontsize=10.5)
    # Emphasize row 0 tick label
    ax.get_yticklabels()[-1].set_fontweight('bold')
    ax.get_yticklabels()[-1].set_color(C['c2_t'])
    ax.xaxis.tick_top()
    ax.xaxis.set_label_position('top')
    ax.set_xlabel('Receiving GPU', fontsize=11.5)
    ax.set_ylabel('Sending GPU (row 0 highlighted)', fontsize=10.8)
    ax.tick_params(length=0)
    for s in ['left', 'bottom', 'top', 'right']:
        ax.spines[s].set_visible(False)
    sp.save(fig, out / 'a2a_matrix.svg')

def a2a_hot(k):
    rows = [('Uniform receiver', 36.7, 'c2', '36.7 μs  (1.84 MB)'), ('Hot receiver, 1.5×', 55.1, 'bad', '55.1 μs  (2.75 MB)')]
    fig, ax = plt.subplots(figsize=(5.8, 1.15))
    for i, (nm, v, ck, txt) in enumerate(rows):
        y = 1 - i
        ax.barh(y, v, color=C[ck], height=0.55, alpha=1.0 if i < k else 0.0)
        ax.text(-1, y, nm, ha='right', va='center', fontsize=12, fontweight='bold', color=C['text'])
        label(ax, v + 1, y, txt, C['c2_t'] if i == 0 else C['bad'], i < k, fontsize=12, va='center')
    ax.set_xlim(0, 95)
    ax.set_ylim(-0.6, 1.6)
    ax.set_yticks([])
    ax.spines['left'].set_visible(False)
    ax.set_xlabel('Receive bound on dispatch at 50 GB/s (μs)')
    sp.save(fig, out / f'a2a_hot_step{k}.svg')

def payback():
    fig, ax = plt.subplots(figsize=(5.8, 1.35))
    comm, xfer, codec = (40.0, 5.0, 2.0)
    ax.barh(1, comm, color=C['c2'], height=0.55)
    ax.text(comm + 0.8, 1, '40 ms uncompressed', va='center', fontsize=12, fontweight='bold', color=C['c2_t'])
    ax.barh(0, xfer, color=C['c2'], height=0.55)
    ax.barh(0, codec, left=xfer, color=C['c1'], height=0.55)
    ax.text(7.0 + 0.8, 0, '5 ms transfer + 2 ms encode = 7 ms', va='center', fontsize=12, fontweight='bold', color=C['ok'])
    ax.set_xlim(0, 62)
    ax.set_ylim(-0.6, 1.6)
    ax.set_yticks([])
    ax.spines['left'].set_visible(False)
    ax.set_xlabel('ms per synchronization (8× effective, assumed)')
    sp.save(fig, out / 'payback.svg')

def runlevel(k):
    fig, ax = plt.subplots(figsize=(5.8, 1.95))
    groups = ['Slow network\n200 ms comm per step', 'Fast network\n30 ms comm per step']
    base = [50000.0, 33000.0]
    comp = [38500.0, 33825.0]
    base_t = ['50,000', '33,000']
    comp_t = ['38,500', '33,825']
    w = 0.34
    for i in range(2):
        ax.bar(i - w / 2, base[i], w, color=C['neutral'])
        ax.text(i - w / 2, base[i] + 900, f'{base_t[i]} s', ha='center', fontsize=11, fontweight='bold', color=C['neutral'])
        a = 1.0 if k >= 2 and i == 0 or (k >= 3 and i == 1) else 0.0
        ax.bar(i + w / 2, comp[i], w, color=C['ok'] if i == 0 else C['bad'], alpha=a)
        label(ax, i + w / 2, comp[i] + 900, f'{comp_t[i]} s', C['ok'] if i == 0 else C['bad'], a > 0, ha='center', fontsize=11)
    label(ax, 0.0, 60500, 'compressed: 23% faster', C['ok'], k >= 2, ha='center', fontsize=12)
    label(ax, 1.0, 60500, '2.5% slower', C['bad'], k >= 3, ha='center', fontsize=12)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(groups, fontsize=11)
    ax.set_ylim(0, 66000)
    ax.set_xlim(-0.6, 1.6)
    ax.set_ylabel('Time to target (s)')
    ax.set_yticks([0, 20000, 40000])
    ax.set_yticklabels(['0', '20,000', '40,000'])
    ax.grid(axis='y', color=C['grid'], lw=0.6)
    ax.set_axisbelow(True)
    sp.save(fig, out / f'runlevel_step{k}.svg')

def onebit():
    rows = [('Communication volume', 5.0, 'c2', 'up to 5× less'), ('BERT-Large pretraining', 3.3, 'ok', 'up to 3.3× throughput'), ('SQuAD fine-tuning', 2.9, 'ok', 'up to 2.9× throughput')]
    sp.hbars(str(out / 'onebit.svg'), rows, '', log=False, xlabel='1-bit Adam against uncompressed Adam, up to 256 GPUs', size=(5.8, 1.8))

def overlap(k):
    L, tb = (int(32.0), 15.0)
    tc, t_bwd, t_fast = (27.0, 480.0, 7.6)
    fig, ax = plt.subplots(figsize=(5.8, 2.35))
    rows = []
    seq_comm = [(t_bwd + i * tc, tc) for i in range(L)]
    ov_comm = [(tb + i * tc, tc) for i in range(L)]
    fast_comm = [(tb * (i + 1), t_fast) for i in range(L)]
    sets = [('Sequential', seq_comm, 'ov_seq_ms', 1), ('Overlapped', ov_comm, 'ov_overlap_ms', 2), ('Overlapped,\nfaster buckets', fast_comm, 'ov_fast_ms', 3)]
    for j, (nm, comm, end_key, step) in enumerate(sets):
        end = {0: 1344.0, 1: 879.0, 2: 487.6}[j]
        y = 2 - j
        a = 1.0 if k >= step else 0.0
        for i in range(L):
            ax.add_patch(Rectangle((i * tb, y + 0.05), tb, 0.33, facecolor=C['c1'], edgecolor='white', lw=0.4, alpha=a))
        for s, w in comm:
            ax.add_patch(Rectangle((s, y - 0.38), w, 0.33, facecolor=C['c2'], edgecolor='white', lw=0.4, alpha=a))
        ax.text(-20, y, nm, ha='right', va='center', fontsize=11, fontweight='bold', color=C['text'], alpha=a)
        ax.text(end + 20, y - 0.2, f"{ {0: '1,344', 1: '879', 2: '487.6'}[j]} ms", va='center', fontsize=12, fontweight='bold', color=[C['bad'], C['c2_t'], C['ok']][j], alpha=a)
    ax.text(240, 2.6, 'backward, 15 ms per layer', ha='center', fontsize=11, color=C['c1'], fontweight='bold')
    ax.text(910, 2.2, 'reduction, 27 ms per layer', ha='center', va='center', fontsize=11, color=C['c2_t'], fontweight='bold')
    label(ax, 1090, -0.18, '9 buckets × 0.85 ms\n= 7.6 ms per layer', C['ok'], k >= 3, ha='center', va='center', fontsize=10.2)
    ax.set_xlim(0, 1550)
    ax.set_ylim(-0.6, 2.9)
    ax.set_yticks([])
    ax.spines['left'].set_visible(False)
    ax.set_xlabel('ms, one backward pass plus its reductions (7B model, 64 GPUs)')
    sp.save(fig, out / f'overlap_step{k}.svg')

def ring_allreduce_steps():
    """4-step Ring AllReduce matching Example 5.1 and Explore fig-ring-allreduce."""
    # Example 5.1 initial vectors on GPU 0..3 for chunks a, b, c, d:
    # GPU 0: [1,5,3,7], GPU 1: [2,6,4,8], GPU 2: [3,7,5,9], GPU 3: [4,8,6,10]
    # True sums: a=10, b=26, c=18, d=34
    states = {
        1: {
            'phase': 'Start',
            'sent': '0 sent per GPU',
            'cap': 'Each GPU splits its vector into 4 chunks (a to d); sum = [10, 26, 18, 34].',
            'cells': [
                [('1', 'base'), ('5', 'base'), ('3', 'base'), ('7', 'base')],
                [('2', 'base'), ('6', 'base'), ('4', 'base'), ('8', 'base')],
                [('3', 'base'), ('7', 'base'), ('5', 'base'), ('9', 'base')],
                [('4', 'base'), ('8', 'base'), ('6', 'base'), ('10', 'base')],
            ],
            'arrows': False,
        },
        2: {
            'phase': 'Steps 1-2',
            'sent': '0.50M per GPU',
            'cap': 'ReduceScatter: partial sums move clockwise and grow (chunk a: 1, then 3, then 6).',
            'cells': [
                [('1', 'dim'), ('5', 'dim'), ('14', 'part'), ('17', 'part')],
                [('3', 'part'), ('6', 'dim'), ('4', 'dim'), ('25', 'part')],
                [('6', 'part'), ('13', 'part'), ('5', 'dim'), ('9', 'dim')],
                [('4', 'dim'), ('21', 'part'), ('11', 'part'), ('10', 'dim')],
            ],
            'arrows': 'amber',
        },
        3: {
            'phase': 'Step 3',
            'sent': '0.75M per GPU',
            'cap': 'ReduceScatter ends: each GPU owns one finished sum (green).',
            'cells': [
                [('1', 'dim'), ('26', 'done'), ('14', 'dim'), ('17', 'dim')],
                [('3', 'dim'), ('6', 'dim'), ('18', 'done'), ('25', 'dim')],
                [('6', 'dim'), ('13', 'dim'), ('5', 'dim'), ('34', 'done')],
                [('10', 'done'), ('21', 'dim'), ('11', 'dim'), ('10', 'dim')],
            ],
            'arrows': 'amber',
        },
        4: {
            'phase': 'Steps 4-6',
            'sent': '1.50M per GPU',
            'cap': 'AllGather passes the finished sums around until every GPU holds all four.',
            'cells': [
                [('10', 'done'), ('26', 'done'), ('18', 'done'), ('34', 'done')],
                [('10', 'done'), ('26', 'done'), ('18', 'done'), ('34', 'done')],
                [('10', 'done'), ('26', 'done'), ('18', 'done'), ('34', 'done')],
                [('10', 'done'), ('26', 'done'), ('18', 'done'), ('34', 'done')],
            ],
            'arrows': 'green',
        },
    }
    fills = {
        'base': ('#EAF1F8', '#1F407A', '#14294E'),
        'dim': ('#f8fafc', '#cbd5e1', '#94a3b8'),
        'part': ('#fef3c7', '#d97706', '#b45309'),
        'done': ('#dcfce7', '#16a34a', '#15803d'),
    }
    for k, st in states.items():
        w, h = 940, 355
        items = []
        # Left ring diagram (center 168, 162, wide enough for center label)
        cx, cy = 168, 162
        nodes = [(cx, cy - 104, 'GPU 0'), (cx + 114, cy, 'GPU 1'), (cx, cy + 104, 'GPU 2'), (cx - 114, cy, 'GPU 3')]
        acol = '#d97706' if st['arrows'] == 'amber' else '#16a34a' if st['arrows'] == 'green' else '#94a3b8'
        arcs = [
            (f'M {cx + 48},{cy - 96} Q {cx + 112},{cy - 86} {cx + 114},{cy - 28}'),
            (f'M {cx + 114},{cy + 28} Q {cx + 112},{cy + 86} {cx + 48},{cy + 96}'),
            (f'M {cx - 48},{cy + 96} Q {cx - 112},{cy + 86} {cx - 114},{cy + 28}'),
            (f'M {cx - 114},{cy - 28} Q {cx - 112},{cy - 86} {cx - 48},{cy - 96}'),
        ]
        for d in arcs:
            items.append(f'<path d="{d}" fill="none" stroke="{acol}" stroke-width="3.5" marker-end="url(#arr)"/>')
        for nx, ny, lab in nodes:
            items.append(f'<rect x="{nx - 42}" y="{ny - 21}" width="84" height="42" rx="7" fill="#EAF1F8" stroke="#1F407A" stroke-width="2.2"/>')
            items.append(f'<text x="{nx}" y="{ny + 7}" font-size="20" font-weight="bold" fill="#14294E" text-anchor="middle">{lab}</text>')
        items.append(f'<text x="{cx}" y="{cy - 4}" font-size="20" font-weight="bold" fill="{acol if st["arrows"] else "#475569"}" text-anchor="middle">{st["phase"]}</text>')
        items.append(f'<text x="{cx}" y="{cy + 22}" font-size="17" font-weight="bold" fill="#475569" text-anchor="middle">{st["sent"]}</text>')
        # Right 4x4 chunk matrix
        gx0, gy0 = 430, 56
        cw, ch, gap = 112, 48, 8
        for ci, chlab in enumerate(['chunk a', 'chunk b', 'chunk c', 'chunk d']):
            items.append(f'<text x="{gx0 + ci * (cw + gap) + cw / 2}" y="38" font-size="21" font-weight="bold" fill="#475569" text-anchor="middle">{chlab}</text>')
        for ri in range(4):
            y = gy0 + ri * (ch + gap)
            items.append(f'<text x="{gx0 - 16}" y="{y + 31}" font-size="21" font-weight="bold" fill="#1F407A" text-anchor="end">GPU {ri}</text>')
            for ci in range(4):
                val, kind = st['cells'][ri][ci]
                fc, ec, tc = fills[kind]
                x = gx0 + ci * (cw + gap)
                sw = '3' if kind in ('part', 'done') else '1.6'
                items.append(f'<rect x="{x}" y="{y}" width="{cw}" height="{ch}" rx="6" fill="{fc}" stroke="{ec}" stroke-width="{sw}"/>')
                items.append(f'<text x="{x + cw / 2}" y="{y + 32}" font-size="22" font-weight="bold" fill="{tc}" text-anchor="middle">{val}</text>')
        # Legend strip + bottom summary
        items.append(f'<text x="470" y="335" font-size="21" font-weight="bold" fill="#0f172a" text-anchor="middle">{st["cap"].replace(">", "&gt;")}</text>')
        svg = (
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" font-family="Helvetica, Arial, sans-serif">\n'
            f'<defs><marker id="arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">'
            f'<path d="M0,0 L10,5 L0,10 z" fill="{acol}"/></marker></defs>\n'
            f'<rect width="{w}" height="{h}" fill="white"/>\n'
            + '\n'.join(items) + '\n</svg>\n'
        )
        (out / f'ring_allreduce_step{k}.svg').write_text(svg)

def errfb_steps():
    """3-step residual sawtooth for the Sec. 5.9.3 trace (error feedback)."""
    steps = np.array([1, 2, 3, 4, 5])
    res = np.array([0.4, -0.3, -0.1, 0.3, -0.4])
    sent = np.array([0.0, 1.0, 0.0, 0.0, 1.0])
    # Offsets chosen clear of both the polyline and the threshold/box
    pos = [
        (0.86, 0.38, 'right', 'center'),   # step 1: +0.4 left of dot
        (2.00, -0.46, 'center', 'top'),    # step 2: -0.3 below trough
        (3.14, -0.24, 'left', 'top'),      # step 3: -0.1 below-right
        (3.84, 0.33, 'right', 'center'),   # step 4: +0.3 left of peak, below 0.5
        (5.16, -0.38, 'left', 'center'),   # step 5: -0.4 right of dot, clear of box
    ]
    for k in (1, 2, 3):
        fig, ax = plt.subplots(figsize=(3.9, 2.65))
        ax.axhline(0.0, color=C['neutral'], lw=1.0)
        ax.axhline(0.5, color=C['ok'], lw=1.4, ls='--')
        ax.text(3.45, 0.57, 'threshold 0.5', ha='center', va='bottom', fontsize=10.5, fontweight='bold', color=C['ok'])
        n_show = 1 if k == 1 else 5
        ax.plot(steps[:n_show], res[:n_show], '-o', color=C['c1'], lw=2.5, ms=8, zorder=4)
        for i in range(n_show):
            if sent[i] > 0:
                ax.bar(steps[i], sent[i], width=0.34, color=C['ok_l'], edgecolor=C['ok'], lw=1.8, zorder=2)
                ax.text(steps[i], 1.04, 'sent 1', ha='center', va='bottom', fontsize=10.5, fontweight='bold', color=C['ok'])
            px, py, ha_, va_ = pos[i]
            ax.text(px, py, f'{res[i]:+.1f}', ha=ha_, va=va_, fontsize=10.5, fontweight='bold', color=C['c1'])
        if k >= 3:
            ax.text(3.0, -1.04, 'True 1.6 = Sent 2.0 + Res (-0.4)\nNaive (no residual): 0.0', ha='center', va='center', fontsize=10.0, fontweight='bold', color=C['text'], bbox=dict(facecolor='#f8fafc', edgecolor=C['c1'], boxstyle='round,pad=0.30'))
        ax.set_xlim(0.32, 5.78)
        ax.set_ylim(-1.38, 1.28)
        ax.set_xticks([1, 2, 3, 4, 5])
        ax.set_yticks([-0.5, 0.0, 0.5, 1.0])
        ax.set_xlabel('Step', fontsize=11.5)
        ax.set_ylabel('Residual e / Sent v', fontsize=11.5)
        ax.tick_params(labelsize=10.5)
        ax.grid(axis='y', color=C['grid'], lw=0.6)
        sp.save(fig, out / f'errfb_step{k}.svg')

def recall_ab_strip():
    """Compact visual anchor for F6 Recall: alpha-beta message model & DGX H100 tiers."""
    fig, ax = blank((5.8, 1.15))
    fig.subplots_adjust(0, 0, 1, 1)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 2.2)
    # Left box: alpha + n/beta breakdown
    ax.add_patch(FancyBboxPatch((0.1, 0.2), 4.6, 1.75, boxstyle='round,pad=0.02,rounding_size=0.12', fc=C['c1_l'], ec=C['c1'], lw=1.6))
    ax.text(2.4, 1.62, 'One message of n bytes', ha='center', va='center', fontsize=13.5, fontweight='bold', color=C['c1'])
    ax.add_patch(Rectangle((0.35, 0.42), 1.1, 0.78, fc=C['c2'], ec='white', lw=1.2))
    ax.text(0.90, 0.81, 'α\n1.5 μs', ha='center', va='center', fontsize=12.5, fontweight='bold', color='white', linespacing=0.92)
    ax.add_patch(Rectangle((1.48, 0.42), 2.95, 0.78, fc=C['c1'], ec='white', lw=1.2))
    ax.text(2.96, 0.81, 'n / β  (transfer)', ha='center', va='center', fontsize=12.5, fontweight='bold', color='white')
    # Right box: NVLink vs NDR bandwidth bars
    ax.add_patch(FancyBboxPatch((5.0, 0.2), 4.9, 1.75, boxstyle='round,pad=0.02,rounding_size=0.12', fc=C['frame_l'], ec=C['frame'], lw=1.4))
    ax.text(7.45, 1.62, 'β per GPU, one direction', ha='center', va='center', fontsize=13, fontweight='bold', color=C['text'])
    ax.add_patch(Rectangle((5.25, 0.96), 3.1, 0.38, fc=C['c2'], ec='none'))
    ax.text(5.35, 1.15, 'NVLink, in node', ha='left', va='center', fontsize=12, fontweight='bold', color='white')
    ax.text(8.42, 1.15, '450 GB/s', ha='left', va='center', fontsize=12.5, fontweight='bold', color=C['c2_t'])
    ax.add_patch(Rectangle((5.25, 0.42), 0.35, 0.38, fc=C['c1'], ec='none'))
    ax.text(5.72, 0.61, 'InfiniBand, across: 50 GB/s', ha='left', va='center', fontsize=12, fontweight='bold', color=C['c1'])
    sp.save(fig, out / 'recall_ab_strip.svg')

def rs_ag_strip():
    """Compact schematic for F10: AllReduce = ReduceScatter + AllGather."""
    fig, ax = blank((5.8, 1.0))
    fig.subplots_adjust(0, 0, 1, 1)
    ax.set_xlim(0, 11.4)
    ax.set_ylim(0, 1.85)
    boxes = [
        (0.1, 2.7, 'Full tensors\non N ranks', C['c1_l'], C['c1']),
        (4.15, 3.0, 'ReduceScatter\nkeep 1/N of sum', C['c2_l'], C['c2_t']),
        (8.45, 2.85, 'AllGather\nall hold the sum', C['ok_l'], C['ok']),
    ]
    for x, w, txt, fc, ec in boxes:
        ax.add_patch(FancyBboxPatch((x, 0.18), w, 1.48, boxstyle='round,pad=0.02,rounding_size=0.12', fc=fc, ec=ec, lw=1.8))
        ax.text(x + w / 2, 0.92, txt, ha='center', va='center', fontsize=13, fontweight='bold', color=ec, linespacing=1.12)
    ax.annotate('', xy=(4.05, 0.92), xytext=(2.9, 0.92), arrowprops=dict(arrowstyle='-|>', color=C['c2'], lw=2.4))
    ax.text(3.48, 1.32, '≈ M', ha='center', va='center', fontsize=12.5, fontweight='bold', color=C['c2_t'])
    ax.annotate('', xy=(8.35, 0.92), xytext=(7.25, 0.92), arrowprops=dict(arrowstyle='-|>', color=C['ok'], lw=2.4))
    ax.text(7.80, 1.32, '≈ M', ha='center', va='center', fontsize=12.5, fontweight='bold', color=C['ok'])
    sp.save(fig, out / 'rs_ag_strip.svg')

def rails():
    """Aligned ranks use eight NICs; misplaced ranks share one (Sec. 5.7.4)."""
    fig, ax = blank((5.8, 2.65))
    fig.subplots_adjust(0, 0, 1, 1)
    ax.set_xlim(0, 11.6)
    ax.set_ylim(0.0, 5.3)
    panels = [(0.2, 'Aligned ranks', 'ok', 'ok_l', lambda g: g, '8 rings on 8 NICs'),
              (6.4, 'Misplaced ranks', 'bad', 'bad_l', lambda g: 0, '8 rings on 1 NIC: 1/8 the bandwidth')]
    for x0, head, ck, cl, to, cap in panels:
        ax.text(x0 + 2.5, 5.05, head, ha='center', va='center', fontsize=13, fontweight='bold', color=C[ck])
        for g in range(8):
            y = 4.4 - g * 0.5
            used = g in {to(i) for i in range(8)}
            ax.add_patch(Rectangle((x0, y - 0.2), 1.45, 0.4, fc=C['c1_l'], ec=C['c1'], lw=1.2))
            ax.text(x0 + 0.72, y, f'GPU {g}', ha='center', va='center', fontsize=11, fontweight='bold', color=C['c1'])
            ax.add_patch(Rectangle((x0 + 3.55, y - 0.2), 1.45, 0.4, fc=C[cl] if used else C['frame_l'], ec=C[ck] if used else C['frame'], lw=1.2))
            ax.text(x0 + 4.27, y, f'NIC {g}', ha='center', va='center', fontsize=11, fontweight='bold', color=C[ck] if used else C['frame'])
            ax.annotate('', xy=(x0 + 3.5, 4.4 - to(g) * 0.5), xytext=(x0 + 1.5, y), arrowprops=dict(arrowstyle='-|>', color=C[ck], lw=1.8, shrinkA=0, shrinkB=0))
        ax.text(x0 + 2.5, 0.25, cap, ha='center', va='center', fontsize=12, fontweight='bold', color=C[ck])
    sp.save(fig, out / 'rails.svg')

def horovod_trace_steps():
    trace = load_series('slides/vol2/05_collective_communication/images/data/horovod_timeline_trace.csv').entries
    fast = [(r['phase'], r['start_ms'], r['end_ms']) for r in trace if r['tensors'] == '0-1']
    slow = [(r['phase'], r['start_ms'], r['end_ms']) for r in trace if r['tensors'] == '2-4']
    color = {'negotiate': C['c3'], 'wait': C['neutral_l'], 'schedule': C['c3_l'], 'NCCL': C['c2'], 'copy': C['c2']}
    for k in (1, 2):
        fig, ax = plt.subplots(figsize=(4.0, 2.75))
        for row in range(5):
            y = 4 - row
            for name, a, b in fast if row < 2 else slow:
                show = k >= 2 or name not in ('NCCL', 'copy')
                ax.barh(y, b - a, left=a, height=0.62, color=color[name], edgecolor='white', lw=0.6, alpha=1.0 if show else 0.0)
            ax.text(-6, y, f'T{row}', ha='right', va='center', fontsize=13.5, fontweight='bold')
        span = (163.5, 347.6)
        ax.plot(span, [-1.35, -1.35], color=C['text'], lw=1.4)
        for x in span:
            ax.plot([x, x], [-1.45, -1.25], color=C['text'], lw=1.4)
        ax.text(255.5, -1.55, 'AllReduce 184 ms', ha='center', va='top', fontsize=13)
        ax.text(84, -0.45, 'negotiate 131 ms', ha='center', va='top', fontsize=13, fontweight='bold', color=C['c3'])
        ax.text(225, 2.75, 'wait (~175 ms)', ha='center', va='bottom', fontsize=12.5, fontweight='bold', color=C['neutral'])
        label(ax, 358, -0.45, 'NCCL 19 ms (6%)', C['c2_t'], k >= 2, ha='right', va='top', fontsize=13)
        label(ax, 144, 4, 'NCCL', C['c2_t'], k >= 2, ha='left', va='center', fontsize=13)
        ax.set_xlim(0, 362)
        ax.set_ylim(-2.35, 4.55)
        ax.set_yticks([])
        ax.spines['left'].set_visible(False)
        ax.set_xticks([0, 100, 200, 300])
        ax.tick_params(axis='x', labelsize=12.5)
        ax.set_xlabel('Trace time (ms after 18,500 ms)', fontsize=13)
        sp.save(fig, out / f'horovod_trace_step{k}.svg')
    # Wide vector banner replacing low-res horovod-timeline.png on synthesis slide
    fig, ax = plt.subplots(figsize=(6.2, 1.32))
    for row in range(5):
        y = 4 - row
        for name, a, b in fast if row < 2 else slow:
            ax.barh(y, b - a, left=a, height=0.68, color=color[name], edgecolor='white', lw=0.6)
    ax.text(-8, 2, 'Five gradient\ntensors', ha='right', va='center', fontsize=12.5, fontweight='bold', color=C['text'])
    ax.text(78, -1.25, 'negotiate: 131 ms', ha='center', va='center', fontsize=13.5, fontweight='bold', color=C['c3'])
    ax.text(208, -1.25, 'wait: ~175 ms', ha='center', va='center', fontsize=13.5, fontweight='bold', color=C['neutral'])
    ax.text(342, -1.25, 'NCCL: 19 ms (6%)', ha='center', va='center', fontsize=13.5, fontweight='bold', color=C['c2_t'])
    ax.set_xlim(0, 385)
    ax.set_ylim(-2.0, 4.55)
    ax.set_yticks([])
    ax.set_xticks([0, 100, 200, 300])
    ax.set_xticklabels(['0 ms', '100 ms', '200 ms', '300 ms'], fontsize=13)
    ax.spines['left'].set_visible(False)
    sp.save(fig, out / 'horovod_trace_banner.svg')
if __name__ == '__main__':
    horovod_trace_steps()
    ring_allreduce_steps()
    errfb_steps()
    for k in (1, 2, 3):
        horovod(k)
        traffic(k)
        hier(k)
        runlevel(k)
        overlap(k)
    for k in (1, 2, 3, 4):
        contracts(k)
    for k in (1, 2):
        chunk(k)
        a2a_hot(k)
    scoreboard()
    horovod(3, col=True)
    rounds()
    crossover()
    bw_tiers()
    a2a_matrix()
    payback()
    onebit()
    recall_ab_strip()
    rs_ag_strip()
    rails()
    print('figures written to', out)
