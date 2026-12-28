"""How much of a machine's peak arithmetic rate becomes useful work?

Start with ``dTime``. It divides the work by the rate the devices sustain together.
When that rate is hard to estimate, look at where the devices spend their time.

- On a device, ``calc_bottleneck`` compares arithmetic with memory traffic.
- Across devices, scaling depends on how much work can run in parallel and how much
  coordination each added device requires. The slowdown functions account for stalls.
- In a pipeline, stages wait for work to arrive. With 4 balanced stages and 9 microbatches
  per step, ``calc_pipeline_bubble`` gives 25% idle time without interleaving.

Use ``calc_effective_flops`` to combine losses that come from different sources.
If the utilization already includes pipeline stalls, counting them again understates the rate.
Use ``calc_pareto_frontier`` to compare designs when both cost and performance matter.
"""

from __future__ import annotations

import math

from mlsysim.core.units import ureg
from mlsysim.core._validation import validate_positive, validate_at_least, validate_range, validate_nonnegative


def dTime(total_ops, num_devices, peak_flops_per_device, efficiency_eta):
    """Estimate execution time from total work and effective fleet throughput.

    The devices share the work, so their rates add. Efficiency discounts the peak rate for the
    time the fleet spends waiting or doing work outside the operation count.

    Parameters
    ----------
    total_ops : Quantity
        Nonnegative total floating-point operation count.
    num_devices : int
        Number of identical accelerators, at least one.
    peak_flops_per_device : Quantity
        Positive peak computation rate per device in FLOP/s-compatible units.
    efficiency_eta : float
        Achieved fraction of aggregate peak throughput, in (0, 1].

    Returns
    -------
    Quantity
        Modeled execution duration in seconds.

    Notes
    -----
    Equation: T = C / (N F_peak eta).

    Assumptions: The workload is divisible across identical devices; eta already includes
    the utilization losses the caller intends to model.

    Excludes: Separate memory, communication, and recovery terms; add these explicitly or
    incorporate them consistently into eta.

    References
    ----------
    Derivation: Aggregate useful computation rate is N F_peak eta; divide the required work C by
    that rate.

    Examples
    --------
    >>> from mlsysim.core.units import Q_
    >>> dTime(Q_(8, "flop"), 2, Q_(4, "flop/s"), 0.5) == Q_(2, "s")
    True
    """
    validate_nonnegative(total_ops, "total_ops")
    validate_at_least(num_devices, 1, "num_devices")
    validate_positive(peak_flops_per_device, "peak_flops_per_device")
    validate_range(efficiency_eta, 0.0, 1.0, "efficiency_eta")
    validate_positive(efficiency_eta, "efficiency_eta")
    effective_throughput = num_devices * peak_flops_per_device * efficiency_eta
    duration = total_ops / effective_throughput
    return duration.to(ureg.second)


calc_training_time = dTime


def calc_amdahls_speedup(p, s):
    """Calculate speedup when one fraction of execution is accelerated.

    Divide the affected time by the speedup factor. A factor below one makes that part
    slower. Even an unlimited speedup leaves the rest of the run unchanged.

    Parameters
    ----------
    p : float
        Fraction of original elapsed time affected by the improvement, in [0, 1].
    s : float
        Positive speedup of the affected fraction; positive infinity removes its time
        entirely.

    Returns
    -------
    float
        Overall dimensionless speedup; infinity when all original time is removed.

    Notes
    -----
    Equation: S = 1 / [(1 - p) + p/s].

    Assumptions: The original work and unaffected elapsed time remain fixed.

    Excludes: New overhead, workload growth, and a changing accelerated fraction.

    References
    ----------
    Amdahl (1967), "Validity of the single processor approach to achieving
    large scale computing capabilities." https://doi.org/10.1145/1465482.1465560
    (bibliography key: amdahl1967).

    Derivation: Normalize original elapsed time to one, retain 1-p, and divide the affected p by s.
    This is Amdahl's fixed-work speedup relation.

    Amdahl's paper makes the argument in prose and prints no formula. The formula in this form
    appears in Gustafson (1988), "Reevaluating Amdahl's Law," Communications of the ACM
    31(5):532-533, http://www.johngustafson.net/pubs/pub13/amdahl.pdf, first equation, page 532
    (bibliography key: gustafson1988).

    Examples
    --------
    >>> calc_amdahls_speedup(0.5, float("inf"))
    2.0
    """
    validate_range(p, 0.0, 1.0, "p (parallel fraction)")
    if s == math.inf:
        return math.inf if p == 1.0 else 1 / (1 - p)
    validate_positive(s, "s (speedup factor)")
    return 1 / ((1 - p) + (p / s))


def calc_partial_slowdown_stretch(stall_fraction, slowdown):
    """Calculate elapsed-time growth when one task fraction slows.

    A busy memory bus can stretch a load while leaving arithmetic unchanged. Weight the slowdown
    by the time the task originally spent waiting for those loads.

    Parameters
    ----------
    stall_fraction : float
        Fraction of unloaded elapsed time exposed to the slowdown, in [0, 1].
    slowdown : float
        Multiplicative duration increase for that fraction, at least one.

    Returns
    -------
    float
        Loaded duration divided by unloaded duration.

    Notes
    -----
    Equation: stretch = (1 - f) + f S.

    Assumptions: The affected fraction f is measured in the unloaded task and remains fixed.

    Excludes: Changes in work, additional interference paths, and queueing beyond the
    supplied slowdown.

    References
    ----------
    Amdahl (1967), "Validity of the single processor approach to achieving
    large scale computing capabilities." https://doi.org/10.1145/1465482.1465560
    (bibliography key: amdahl1967).

    Derivation: Apply the fixed-fraction time decomposition of Amdahl's law, with a slowdown rather
    than a speedup.

    Amdahl's paper does not state this relation. Putting a slowdown in place of the speedup in
    his fixed-fraction split is this package's step.

    Examples
    --------
    >>> calc_partial_slowdown_stretch(0.5, 3) == (1 - 0.5) + 0.5 * 3
    True
    """
    validate_range(stall_fraction, 0.0, 1.0, "stall_fraction")
    validate_at_least(slowdown, 1.0, "slowdown")
    return (1.0 - stall_fraction) + stall_fraction * slowdown


def calc_stall_share_breakeven(allowed_stretch, slowdown):
    """Find the largest slowed task fraction within a duration budget.

    The budget allows some extra time beyond the original run. Divide that allowance by the
    extra delay per unit of affected time to find how much of the run can slow down.

    Parameters
    ----------
    allowed_stretch : float
        Maximum total duration divided by unloaded duration, at least one.
    slowdown : float
        Duration multiplier for the affected portion, at least one.

    Returns
    -------
    float
        Largest admissible affected fraction, capped at one.

    Notes
    -----
    Equation: f_max = min(1, (allowed_stretch - 1) / (slowdown - 1)); f_max = 1 when
    slowdown = 1.

    Assumptions: The allowed duration is no smaller than the unloaded duration.

    Excludes: Time-varying interference and uncertainty in the baseline duration.

    References
    ----------
    Derivation: Solve 1 + f(S - 1) <= allowed_stretch for f and cap the physical fraction at one.

    This inverts ``calc_partial_slowdown_stretch``, which rests on the fixed-fraction split of
    Amdahl (1967), "Validity of the single processor approach to achieving large scale computing
    capabilities." https://doi.org/10.1145/1465482.1465560 (bibliography key: amdahl1967). The
    inversion has no separate published source; it is this package's.

    Examples
    --------
    >>> calc_stall_share_breakeven(2, 3) == (2 - 1) / (3 - 1)
    True
    """
    validate_at_least(allowed_stretch, 1.0, "allowed_stretch")
    validate_at_least(slowdown, 1.0, "slowdown")
    if slowdown == 1.0:
        return 1.0
    return min(1.0, (allowed_stretch - 1.0) / (slowdown - 1.0))


def calc_strong_scaling_speedup(num_devices, communication_fraction):
    """Estimate fixed-work scaling with a nonparallel time fraction.

    Adding devices divides the arithmetic among them. The communication takes just as long as
    before, so it accounts for a growing share of the shorter run.

    Parameters
    ----------
    num_devices : int
        Participating device count, at least one.
    communication_fraction : float
        Fraction of baseline time modeled as nonparallel communication, in [0, 1].

    Returns
    -------
    float
        Dimensionless speedup relative to one device.

    Notes
    -----
    Equation: S(N) = N / [1 + (N - 1) f].

    Assumptions: Communication takes the same absolute time at every device count.
    The remaining work scales perfectly.

    Excludes: Topology-dependent communication growth, overlap changes, and load imbalance.

    References
    ----------
    Derivation: Rewrite Amdahl's 1 / [f + (1-f)/N] by multiplying numerator and denominator by N.

    Gustafson (1988), "Reevaluating Amdahl's Law," Communications of the ACM 31(5):532-533,
    http://www.johngustafson.net/pubs/pub13/amdahl.pdf, first equation, page 532
    (bibliography key: gustafson1988). Amdahl (1967), "Validity of the single processor approach
    to achieving large scale computing capabilities." https://doi.org/10.1145/1465482.1465560
    (bibliography key: amdahl1967) makes the argument in prose only.

    Examples
    --------
    >>> calc_strong_scaling_speedup(4, 0.0)
    4.0
    """
    validate_at_least(num_devices, 1, "num_devices")
    validate_range(communication_fraction, 0.0, 1.0, "communication_fraction")
    return num_devices / (1 + (num_devices - 1) * communication_fraction)


def calc_universal_scalability_law(n, sigma, kappa):
    """Evaluate capacity under serialization and pairwise coordination costs.

    Devices queue for shared resources and may also need to coordinate with every peer. The
    number of possible sender and receiver pairs grows faster than the device count, so adding
    devices can reduce throughput.

    Parameters
    ----------
    n : int or float
        Dimensionless concurrency, at least one.
    sigma : float
        Serialization/contention parameter in [0, 1].
    kappa : float
        Nonnegative pairwise-coordination coefficient.

    Returns
    -------
    float
        Relative capacity C(n), normalized to one at n = 1.

    Notes
    -----
    Equation: C(n) = n / [1 + sigma(n - 1) + kappa n(n - 1)].

    Assumptions: sigma and kappa are supplied workload parameters, not hardware constants.

    Excludes: A fit or independent validation of the parameters and explicit queueing
    dynamics.

    References
    ----------
    Gunther (2008), "A General Theory of Computational Scalability Based on
    Rational Functions." https://arxiv.org/abs/0808.1431
    (bibliography key: gunther2008general).

    Derivation: The Universal Scalability Law starts with one unit of time on a single
    device. Serialization adds a cost proportional to n - 1 and coordination adds a cost
    proportional to n(n - 1). Divide the device count by this total relative time.

    Examples
    --------
    >>> calc_universal_scalability_law(4, 0.0, 0.0)
    4.0
    """
    validate_at_least(n, 1, "n")
    validate_range(sigma, 0.0, 1.0, "sigma")
    validate_nonnegative(kappa, "kappa")
    denom = 1.0 + sigma * (n - 1) + kappa * n * (n - 1)
    if denom <= 0.0:
        return 0.0
    return float(n / denom)


def calc_usl_optimal_concurrency(sigma, kappa):
    """Locate the peak of the continuous scalability curve.

    At an interior peak, extra coordination cancels the gain from another device.
    Compare feasible counts on either side. If the peak falls below one, use one device.
    With no coordination cost the function returns infinity even when all work is serial
    and every count gives the same capacity.

    Parameters
    ----------
    sigma : float
        Serialization parameter in [0, 1].
    kappa : float
        Nonnegative pairwise-coordination coefficient.

    Returns
    -------
    float
        Continuous stationary concurrency, not rounded or clamped to a realizable device
        count; infinity for kappa = 0 and one for sigma = 1 with positive kappa.

    Notes
    -----
    Equation: N_star = sqrt((1 - sigma) / kappa) for kappa > 0 and sigma < 1.

    Assumptions: The continuous USL model applies with fixed coefficients. Values below one
    require boundary handling by the caller.

    Excludes: Integer search, capacity constraints, and an empirical fit of USL
    coefficients.

    References
    ----------
    Gunther (2008), "A General Theory of Computational Scalability Based on
    Rational Functions." https://arxiv.org/abs/0808.1431
    (bibliography key: gunther2008general).

    Derivation: Set the derivative of n/[``1+sigma(n-1)+kappa*n*(n-1)``] to zero. Its numerator is
    ``1-sigma-kappa*n**2``.

    Examples
    --------
    >>> calc_usl_optimal_concurrency(0.0, 0.25)
    2.0
    """
    import math

    validate_range(sigma, 0.0, 1.0, "sigma")
    validate_nonnegative(kappa, "kappa")
    if kappa == 0.0:
        return float("inf")
    if sigma >= 1.0:
        return 1.0
    return float(math.sqrt((1.0 - sigma) / kappa))


def calc_bottleneck(ops, model_bytes, device_flops, device_bw):
    """Compare compute and memory-transfer times for a workload.

    The chip can fetch data for the next operation while it computes on data already in hand.
    Even with perfect overlap, the work cannot finish until the slower resource finishes.
    Reusing data raises the work per byte and can shift the limit to arithmetic.

    Parameters
    ----------
    ops : Quantity
        Nonnegative workload operation count in FLOPs.
    model_bytes : Quantity
        Nonnegative total traffic in bytes; this argument represents traffic, not
        necessarily model storage alone.
    device_flops : Quantity
        Positive available computation rate in FLOP/s.
    device_bw : Quantity
        Positive available memory bandwidth in byte/s.

    Returns
    -------
    dict
        ``compute_ms`` and ``memory_ms`` give times in milliseconds. ``bottleneck`` names the
        slower resource (Compute or Memory). ``ratio`` divides the longer time by the shorter
        time. ``intensity`` gives FLOPs per byte.

    Notes
    -----
    Equation: T_compute = C/F; T_memory = M/BW; intensity = C/M.

    Assumptions: Compute and memory are independent ceilings; ties are labeled Compute.
    A single zero time gives an infinite ratio. Two zero times give a ratio of one.
    With no bytes, intensity is infinite for positive work and zero for no work.

    Excludes: Dispatch overhead, communication, nonideal overlap, and any traffic omitted
    from model_bytes.

    References
    ----------
    Williams et al. (2009), "Roofline: An Insightful Visual Performance Model for Multicore
    Architectures." https://doi.org/10.1145/1498765.1498785 (bibliography key: williams2009).

    The technical report version, UCB/EECS-2008-134,
    https://www2.eecs.berkeley.edu/Pubs/TechRpts/2008/EECS-2008-134.pdf, defines operational
    intensity and the minimum of the compute and memory ceilings in Section 3.

    Examples
    --------
    >>> from mlsysim.core.units import Q_
    >>> result = calc_bottleneck(Q_(2, "flop"), Q_(4, "byte"), Q_(2, "flop/s"), Q_(2, "byte/s"))
    >>> result["bottleneck"]
    'Memory'
    """
    from ._units import _ensure_unit

    ops_q = _ensure_unit(ops, ureg.flop, "ops")
    bytes_q = _ensure_unit(model_bytes, ureg.byte, "model_bytes")
    flops_q = _ensure_unit(device_flops, ureg.flop / ureg.second, "device_flops")
    bw_q = _ensure_unit(device_bw, ureg.byte / ureg.second, "device_bw")

    ops_val = ops_q.magnitude
    bytes_val = bytes_q.magnitude
    if ops_val < 0 or math.isnan(ops_val):
        raise ValueError(f"ops must be non-negative, got {ops}")
    if bytes_val < 0 or math.isnan(bytes_val):
        raise ValueError(f"model_bytes must be non-negative, got {model_bytes}")
    if flops_q.magnitude <= 0 or math.isnan(flops_q.magnitude):
        raise ValueError(f"device_flops must be positive, got {device_flops}")
    if bw_q.magnitude <= 0 or math.isnan(bw_q.magnitude):
        raise ValueError(f"device_bw must be positive, got {device_bw}")

    if bytes_val < 1e-15:
        intensity_val = float("inf") if ops_val >= 1e-15 else 0.0
    elif ops_val < 1e-15:
        intensity_val = 0.0
    else:
        intensity_val = (ops_q / bytes_q).to("flop/byte").magnitude

    compute_time = ops_q / flops_q
    memory_time = bytes_q / bw_q
    t_comp_ms = compute_time.m_as(ureg.millisecond)
    t_mem_ms = memory_time.m_as(ureg.millisecond)

    # Treat negligible times as zero before dividing. Two zeros count as a tie.
    if t_comp_ms < 1e-15 and t_mem_ms < 1e-15:
        return {
            "compute_ms": 0.0,
            "memory_ms": 0.0,
            "bottleneck": "Compute",
            "ratio": 1.0,
            "intensity": intensity_val,
        }

    if t_comp_ms < 1e-15:
        return {
            "compute_ms": 0.0,
            "memory_ms": t_mem_ms,
            "bottleneck": "Memory",
            "ratio": float("inf"),
            "intensity": intensity_val,
        }

    if t_mem_ms < 1e-15:
        return {
            "compute_ms": t_comp_ms,
            "memory_ms": 0.0,
            "bottleneck": "Compute",
            "ratio": float("inf"),
            "intensity": intensity_val,
        }

    # At the roofline ridge the times tie. Assign that boundary to Compute.
    is_memory_bound = t_mem_ms > t_comp_ms
    ratio = t_mem_ms / t_comp_ms if is_memory_bound else t_comp_ms / t_mem_ms
    return {
        "compute_ms": t_comp_ms,
        "memory_ms": t_mem_ms,
        "bottleneck": "Memory" if is_memory_bound else "Compute",
        "ratio": ratio,
        "intensity": intensity_val,
    }


def calc_critical_batch_tradeoff(batch_size: float, critical_batch_size: float) -> tuple[float, float]:
    """Compare the steps and samples needed to reach a fixed training target.

    Larger batches reduce the number of updates but increase the total number of
    examples processed. At the critical batch both costs double their minima.

    Parameters
    ----------
    batch_size, critical_batch_size : float
        Positive batch sizes in the same units.

    Returns
    -------
    tuple of float
        Steps relative to minimum steps, then samples relative to minimum samples.

    Notes
    -----
    Equation: S/S_min = 1 + B_crit/B and E/E_min = 1 + B/B_crit.

    Assumptions: A fixed batch B and a critical batch B_crit fitted for the
    same target performance.

    Excludes: Changing batch schedules, hardware throughput and communication time.

    References
    ----------
    McCandlish et al. (2018), An Empirical Model of Large-Batch Training,
    https://arxiv.org/abs/1812.06162, Eqs. (2.11) and (2.12).
    Substitute E = B S and B_crit = E_min/S_min into the trade-off curve.

    Examples
    --------
    >>> calc_critical_batch_tradeoff(64, 128)
    (3.0, 1.5)
    """
    validate_positive(batch_size, "batch_size")
    validate_positive(critical_batch_size, "critical_batch_size")
    return 1.0 + critical_batch_size / batch_size, 1.0 + batch_size / critical_batch_size


def calc_pipeline_bubble(n_stages, n_microbatches, v_stages=1):
    """Estimate the fill-and-drain fraction of a balanced pipeline.

    A microbatch is a piece of the training batch. The last stage waits for the first
    piece to reach it. The first stage runs out of work
    while the last microbatch is still moving downstream. Interleaving splits the work into
    shorter pieces so less time goes to filling and draining the pipeline.

    Parameters
    ----------
    n_stages : int
        Positive physical pipeline-stage count.
    n_microbatches : int
        Positive microbatch count per training step. With multiple stages and interleaving,
        supply at least as many microbatches as physical stages.
    v_stages : int, optional
        Positive virtual-stage factor; default one represents no interleaving.

    Returns
    -------
    float
        Dimensionless idle fraction in [0, 1).

    Notes
    -----
    Equation: bubble = (p - 1) / (v m + p - 1).

    Assumptions: Stages have equal duration; virtual stages reduce the fill/drain penalty
    according to the stated schedule approximation.

    Excludes: Stage imbalance, communication stalls, runtime scheduling details, and
    activation feasibility.

    This function returns idle time over total time. For v = 1 that is the GPipe
    form, (K - 1)/(M + K - 1). Megatron-LM defines the bubble time fraction as idle time over
    ideal time, x = (p - 1)/(v m). To convert, returned = x/(1 + x) and
    x = returned/(1 - returned). For p = 4 and m = 8 this function returns 0.2727 and the
    Megatron-LM definition gives 0.3750.

    References
    ----------
    Derivation: Count p-1 fill/drain slots against ``v*m`` useful slots in the balanced pipeline
    approximation. The virtual-stage substitution summarizes interleaving; it is not an event-level
    schedule simulation.

    Huang et al. (2019), "GPipe: Efficient Training of Giant Neural Networks using Pipeline
    Parallelism," NeurIPS 2019, https://arxiv.org/abs/1811.06965, Section 2.3
    (bibliography key: huang2019gpipe). Narayanan et al. (2021), "Efficient Large-Scale Language
    Model Training on GPU Clusters Using Megatron-LM," SC21, https://arxiv.org/abs/2104.04473,
    Section 2.2.1 and, for interleaving, Section 2.2.2 (bibliography key: narayanan2021).

    Examples
    --------
    >>> calc_pipeline_bubble(1, 4)
    0.0
    >>> calc_pipeline_bubble(4, 8, 2) < calc_pipeline_bubble(4, 8)
    True
    """
    validate_at_least(n_stages, 1, "n_stages")
    validate_at_least(n_microbatches, 1, "n_microbatches")
    validate_at_least(v_stages, 1, "v_stages")
    if n_stages > 1 and v_stages > 1 and n_microbatches < n_stages:
        raise ValueError(
            f"Interleaved 1F1B schedule (v_stages={v_stages} > 1) requires "
            f"n_microbatches ({n_microbatches}) >= n_stages ({n_stages})."
        )
    return (n_stages - 1) / (v_stages * n_microbatches + n_stages - 1)


def calc_effective_flops(peak_flops, mfu, scaling_eff, goodput_ratio):
    """Apply utilization, scaling, and goodput factors to peak rate.

    Each factor keeps a share of the work that survived the preceding loss. For example, a
    restart can erase progress even while the devices ran close to peak speed.

    Parameters
    ----------
    peak_flops : Quantity or float
        Positive computation rate; bare values are interpreted as FLOP/s.
    mfu : float
        Model FLOP utilization factor in [0, 1].
    scaling_eff : float
        Additional distributed scaling factor in [0, 1].
    goodput_ratio : float
        Fraction of elapsed time contributing useful progress, in [0, 1].

    Returns
    -------
    Quantity
        Effective useful computation rate in FLOP/s.

    Notes
    -----
    Equation: F_effective = F_peak * mfu * scaling_eff * goodput_ratio.

    Assumptions: Factors describe distinct losses; the caller must avoid charging a loss twice.
    In particular, mfu must be a single-device value. PaLM defines model FLOPs utilization as
    observed tokens per second over the theoretical maximum of the whole system at peak FLOPs,
    so a published fleet value already contains multi-device scaling losses, and multiplying it
    by scaling_eff counts those losses twice.

    Excludes: Estimating the factors, phase-dependent utilization, and changing workload
    intensity.

    This is a modeling choice of this package, not a published result.

    References
    ----------
    Derivation: Apply successive dimensionless useful-work fractions to the same baseline rate; the
    product is valid only when the factors do not duplicate losses.

    The definition of model FLOPs utilization, not this product, is from Chowdhery et al.
    (2022), "PaLM: Scaling Language Modeling with Pathways," https://arxiv.org/abs/2204.02311,
    Section 4.1 and Appendix B (bibliography key: chowdhery2022palm). The three-factor product
    is this package's.

    Examples
    --------
    >>> from mlsysim.core.units import Q_
    >>> calc_effective_flops(Q_(8, "flop/s"), 0.5, 0.5, 1.0) == Q_(2, "flop/s")
    True
    """
    from ._units import _ensure_unit

    validate_range(mfu, 0.0, 1.0, "mfu")
    validate_range(scaling_eff, 0.0, 1.0, "scaling_eff")
    validate_range(goodput_ratio, 0.0, 1.0, "goodput_ratio")
    pf = _ensure_unit(peak_flops, ureg.flop / ureg.second, "peak_flops")
    validate_positive(pf, "peak_flops")
    return (pf * mfu * scaling_eff * goodput_ratio).to(ureg.flop / ureg.second)


def calc_pareto_frontier(points):
    """Return indices of points undominated in cost and value.

    Parameters
    ----------
    points : sequence of tuple of float
        Pairs (cost, value), with lower cost and higher value preferred. Each axis must use
        a consistent unit.

    Returns
    -------
    list of int
        Original indices of nondominated points. Duplicates survive if neither is dominated.

    Notes
    -----
    Equation: Point i is excluded if some j has cost_j <= cost_i and value_j >= value_i,
    with at least one strict inequality.

    Assumptions: Both objectives are deterministic and directly comparable within their
    axes.

    Excludes: Uncertainty, scalar preference weights, and constraints beyond the two axes.

    References
    ----------
    Derivation: Apply the definition of Pareto dominance pairwise to every input point.

    Examples
    --------
    >>> calc_pareto_frontier([(1, 2), (2, 1), (2, 3)])
    [0, 2]
    """
    keep = []
    for i, (c, v) in enumerate(points):
        if not any((c2 <= c and v2 >= v) and (c2 < c or v2 > v) for c2, v2 in points):
            keep.append(i)
    return keep
