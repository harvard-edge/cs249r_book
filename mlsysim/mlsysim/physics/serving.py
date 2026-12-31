"""How many requests a server can keep up with and how long users wait.

Start with ``calc_littles_law_occupancy``. Every request occupies space for as long as
it stays in the system. A delay can fill memory even while the processor sits idle.

Trace where a request spends time and what it holds while it waits.

- In line, ``calc_queue_latency_mmc`` gives wait percentiles for a shared queue.
  The single-server helpers show how uneven arrivals and service times affect the mean.
- In a batch, ``calc_batch_knee`` shows when the work per request starts to dominate.
  Formation delay is time spent waiting for the batch to fill. Padding wastes work
  on the extra positions added to bring shorter sequences up to the longest length.
- During generation, ``calc_speculative_expected_tokens`` counts progress per round.
  ``calc_speculative_round_speedup`` compares that progress with the cost of drafting.
- During a pause, ``calc_residency_factor`` gives the factor by which slot occupancy time grows.
"""

from __future__ import annotations

import math
from collections.abc import Iterable

from mlsysim.core.units import ureg
from mlsysim.core._rounding import at_most
from mlsysim.core._validation import validate_at_least, validate_count, validate_nonnegative, validate_positive

from ._units import _ensure_unit


def calc_queue_latency_mmc(arrival_rate_hz, service_rate_hz, num_servers):
    """Calculate M/M/c utilization and queue-wait percentiles.

    An arrival waits only if every replica is busy. The chance of finding them all busy sets how
    many requests wait at all. Spare service capacity sets how fast the tail of that wait falls.

    Parameters
    ----------
    arrival_rate_hz : Quantity or float
        Nonnegative request arrival rate lambda; bare numbers mean Hz.
    service_rate_hz : Quantity or float
        Positive completion rate mu per replica; bare numbers mean Hz.
    num_servers : int
        Positive replica count c, at least one.

    Returns
    -------
    tuple
        Utilization, capped at one, and the median and P99 queue waits in seconds. A queue
        at or above capacity, up to rounding error, waits forever.

    Notes
    -----
    Equation: rho = lambda/(c mu); P(W > t) = ErlangC(c, rho) exp[-c mu (1-rho)t]. The
    returned waits invert this tail at tail probabilities 0.5 and 0.01.

    Assumptions: Poisson arrivals, independent exponential service, identical replicas,
    and a shared first-come queue. Stable operation requires lambda < c mu.

    Excludes: Service duration in the returned waits, batching, admission limits,
    heterogeneous replicas, and burst correlations.

    Erlang B gives the probability that all servers are busy when excess arrivals
    are turned away. With all servers busy, arrivals occur at rho times the
    departure rate. Each longer line is therefore rho times as likely as the
    line with one fewer request. Summing this geometric tail scales
    the all-busy weight by 1/(1-rho). Normalizing it against the unchanged weights
    for idle servers gives Erlang C. At or above capacity there is no steady state,
    so the function returns infinite waits.
    A zero service rate is outside the input domain.

    References
    ----------
    Adan, I. and Resing, J. (2015), Queueing Systems (lecture notes, Eindhoven University of
    Technology, 26 March 2015).. Section 5.1, Eq. (5.1), and Section 5.3, p. 46, final waiting-time
    tail. Invert the unconditional tail only for quantiles above the probability mass at zero wait.
    Otherwise the wait is zero. Harchol-Balter (2013) not opened.
    https://www.win.tue.nl/~iadan/queueing.pdf

    Examples
    --------
    >>> rho, median, tail = calc_queue_latency_mmc(1, 2, 1)
    >>> rho == 0.5 and median.magnitude == 0 and tail.magnitude > 0
    True
    """
    lam = _ensure_unit(arrival_rate_hz, ureg.hertz, "arrival_rate_hz").magnitude
    mu = _ensure_unit(service_rate_hz, ureg.hertz, "service_rate_hz").magnitude
    validate_nonnegative(lam, "arrival_rate_hz")
    validate_positive(mu, "service_rate_hz")
    validate_at_least(num_servers, 1, "num_servers")
    c = int(num_servers)
    if isinstance(num_servers, bool) or c != num_servers:
        raise ValueError("num_servers must be a positive integer")

    if lam == 0.0:
        return 0.0, 0.0 * ureg.second, 0.0 * ureg.second

    # At capacity there is no spare service time to clear a burst.
    capacity = c * mu
    if at_most(capacity, lam):
        return 1.0, float("inf") * ureg.second, float("inf") * ureg.second

    offered = lam / mu
    rho = offered / c if math.isinf(capacity) else lam / capacity
    # Subtract the two rates directly. Near saturation, reconstructing their
    # difference from a rounded utilization can materially change a tail wait.
    if math.isinf(capacity):
        spare_fraction = 1 - rho
    else:
        spare_fraction = (capacity - lam) / capacity

    blocking = 1.0  # With no servers a loss system blocks every arrival.
    for servers in range(1, c + 1):
        busy = offered * blocking
        blocking = busy / (servers + busy)
    p_wait = blocking / (spare_fraction + rho * blocking)

    def wait_for_tail(tail_mass):
        # Enough arrivals start immediately to put this percentile at zero.
        if p_wait <= tail_mass:
            return 0.0
        log_ratio = math.log(p_wait / tail_mass)
        if math.isinf(capacity):
            # Dividing by the per-server rate first preserves subnormal waits.
            return (log_ratio / c) / (mu - lam / c)
        return log_ratio / (capacity - lam)

    p50_wait = wait_for_tail(0.5)
    p99_wait = wait_for_tail(0.01)
    return rho, p50_wait * ureg.second, p99_wait * ureg.second


def calc_mg1_wait_ratio(utilization, service_cv):
    """Calculate mean M/G/1 queue wait relative to mean service time.

    An arrival is more likely to land during a long job. Weighting each duration
    by its length gives a mean of E[S²]/E[S] for the job in service. In units
    of mean service time this is ``1 + Cs**2``, where Cs is the service time
    standard deviation divided by its mean.
    The arrival sees half of that duration left and finds the server busy a fraction
    rho of the time. It also waits for the jobs already in line. By Little's law,
    their mean work is rho times the mean wait, giving the denominator 1-rho.

    Parameters
    ----------
    utilization : float
        Nonnegative busy fraction rho; values at or above one return infinity.
    service_cv : float
        Nonnegative dimensionless coefficient of variation of service duration.

    Returns
    -------
    float
        Mean waiting time divided by mean service time; dimensionless.

    Notes
    -----
    Equation: ``Wq/E[S] = rho * (1 + Cs**2) / (2 * (1-rho))``.

    Assumptions: Poisson arrivals, one first-come server, independent service times
    with finite second moment.

    Excludes: Tail percentiles, correlated service, finite queue capacity, and multiple
    servers.

    This is the Pollaczek-Khinchine mean-value formula, divided by the mean service time.

    References
    ----------
    Adan, I. and Resing, J. (2015), Queueing Systems (lecture notes, Eindhoven University of
    Technology, 26 March 2015).. Section 7.6, p. 70, Eqs. (7.14) and (7.16). Substitute mean
    residual service time into mean waiting time and divide by mean service time. Harchol-Balter
    (2013) not opened.
    https://www.win.tue.nl/~iadan/queueing.pdf

    Examples
    --------
    >>> calc_mg1_wait_ratio(0.5, 1) == 1
    True
    >>> calc_mg1_wait_ratio(0.5, 0) < calc_mg1_wait_ratio(0.5, 1)
    True
    """
    rho = float(utilization)
    cv = float(service_cv)
    if rho < 0 or cv < 0:
        raise ValueError("utilization and service_cv must be nonnegative")
    if rho >= 1:
        return float("inf")
    return rho / (1 - rho) * (1 + cv * cv) / 2


# --- Serving at scale: occupancy, batching, speculation -----


def calc_littles_law_occupancy(arrival_rate, time_in_system):
    """Calculate mean occupancy from arrival rate and residence time.

    Each arrival contributes its entire stay to the total time that requests spend in the
    system. Dividing that total by the observation time gives the average number present.

    Parameters
    ----------
    arrival_rate : Quantity or float
        Nonnegative mean arrival rate in units reciprocal to time_in_system.
    time_in_system : Quantity or float
        Nonnegative mean total residence duration, including waiting and service.

    Returns
    -------
    Quantity or float
        Mean resident request count; units follow the product of the inputs.

    Notes
    -----
    Equation: L = lambda W.

    Assumptions: A stable system and consistently defined boundaries for arrivals,
    occupancy, and residence.

    Excludes: Tail occupancy, burst reserves, and admission guarantees.

    References
    ----------
    Little (1961), A Proof for the Queuing Formula: L = lambda W.
    https://doi.org/10.1287/opre.9.3.383 (bibliography key: little1961).

    Examples
    --------
    >>> calc_littles_law_occupancy(2 / ureg.second, 3 * ureg.second).dimensionless
    True
    """
    prod = arrival_rate * time_in_system
    if isinstance(prod, ureg.Quantity) and prod.dimensionless:
        return prod.to(ureg.dimensionless)
    return prod


def calc_batch_knee(fixed_time, per_request_time):
    """Calculate where variable batch work equals fixed work.

    Requests share the time to launch a batch. At the knee, the batch spends as long doing work
    that grows with the request count as it spends on the shared cost.

    Parameters
    ----------
    fixed_time : Quantity
        Nonnegative fixed duration per batch.
    per_request_time : Quantity
        Positive incremental duration per request; compatible time units.

    Returns
    -------
    float
        Continuous batch-size knee; an integer scheduler may need rounding.

    Notes
    -----
    Equation: Bknee = t0/treq. With positive startup time, throughput B/(t0+B treq)
    reaches half its ceiling here. With no startup cost, every positive batch reaches
    the ceiling.

    Assumptions: Batch service duration is affine in batch size with fixed
    coefficients.

    Excludes: Queueing, capacity limits, nonlinear kernels, and discrete batch-size
    rounding.

    References
    ----------
    Derivation: equate the fixed term t0 and variable term B treq in the
    affine batch-service model and solve for B.

    Examples
    --------
    >>> calc_batch_knee(4 * ureg.ms, 2 * ureg.ms) == 2
    True
    """
    return (fixed_time / per_request_time).to("").magnitude


def calc_batch_throughput_share(batch_size, fixed_time, per_request_time) -> float:
    """Calculate batch throughput as a fraction of its affine-model ceiling.

    As the batch grows, each request pays a smaller share of the startup time. The work that
    each request brings sets the limiting rate.

    Parameters
    ----------
    batch_size : int or float
        Nonnegative request count B, with a positive total service duration.
    fixed_time : Quantity
        Nonnegative fixed per-batch duration t0.
    per_request_time : Quantity
        Positive incremental duration treq per request.

    Returns
    -------
    float
        Dimensionless share of the ceiling throughput 1/treq.

    Notes
    -----
    Equation: share = B treq / (t0 + B treq).

    Assumptions: The same affine service model holds across batch sizes.

    Excludes: Queue formation, memory-capacity limits, and changes in per-request
    execution efficiency.

    References
    ----------
    Derivation: divide B/(t0+B treq) by its large-batch limit 1/treq.

    Examples
    --------
    >>> calc_batch_throughput_share(2, 4 * ureg.ms, 2 * ureg.ms) == 0.5
    True
    """
    work = batch_size * per_request_time
    return (work / (fixed_time + work)).to("").magnitude


def calc_prefix_hit_rate(requests: Iterable[tuple[int, int]]) -> float:
    """Measure the fraction of input tokens served from cached prefixes.

    A long request contributes more tokens to the denominator than a short one.

    Parameters
    ----------
    requests : iterable of tuple of int
        Each pair gives input tokens and reused prefix tokens, in that order.
        Counts must be nonnegative and total input must be positive.

    Returns
    -------
    float
        Token-weighted hit fraction in [0, 1].

    Notes
    -----
    Equation: sum(reused tokens) / sum(input tokens).

    Assumptions: Each input position counts once per request and a reused
    prefix is part of that request's input.

    Excludes: Generated tokens, cache storage costs and latency savings.

    References
    ----------
    Definition: vLLM, Automatic Prefix Caching, token hits divided by token queries.
    https://docs.vllm.ai/en/stable/features/automatic_prefix_caching/

    Examples
    --------
    >>> calc_prefix_hit_rate([(10, 10), (90, 0)])
    0.1
    """
    total_input = total_reused = 0
    for input_tokens, reused_tokens in requests:
        validate_count(input_tokens, "input_tokens", minimum=0)
        validate_count(reused_tokens, "reused_tokens", minimum=0)
        if reused_tokens > input_tokens:
            raise ValueError("reused_tokens cannot exceed input_tokens")
        total_input += int(input_tokens)
        total_reused += int(reused_tokens)
    validate_positive(total_input, "total input tokens")
    return total_reused / total_input


def calc_padding_waste_fraction(lengths) -> float:
    """Calculate idle slot share when a batch waits for its longest member.

    Picture a row for each request and a column for each time step. The longest row sets the
    width of the rectangle. Empty cells at the ends of shorter rows count as waste.

    Parameters
    ----------
    lengths : iterable of float
        Nonempty sequence of nonnegative lengths in common units with a positive maximum.

    Returns
    -------
    float
        Dimensionless fraction of reserved slot-time unused.

    Notes
    -----
    Equation: waste = 1 - sum(L)/(n max(L)).

    Assumptions: Each member reserves one slot until the longest member finishes, and
    length is proportional to slot occupancy.

    Excludes: Continuous replacement, variable work per token, and non-slot resource
    bottlenecks.

    This is a modeling choice of this package, not a published result.

    References
    ----------
    Derivation: useful slot-time is sum(L), while fixed-membership reservation
    consumes n max(L). Divide the unused difference by the reservation.

    Examples
    --------
    >>> calc_padding_waste_fraction([2, 2]) == 0
    True
    >>> calc_padding_waste_fraction([1, 2]) > 0
    True
    """
    lengths = [float(x) for x in lengths]
    if not lengths or any(x < 0 for x in lengths) or max(lengths) <= 0:
        raise ValueError("lengths must be nonempty, nonnegative, and have a positive maximum")
    return 1 - (sum(lengths) / len(lengths)) / max(lengths)


def calc_speculative_expected_tokens(acceptance: float, draft_length: int) -> float:
    """Calculate expected emitted tokens per speculative round.

    A proposed token survives only if the target accepts it and every proposal before it. The
    target also supplies a correction at the first rejection or a bonus after a perfect draft.

    Parameters
    ----------
    acceptance : float
        Independent per-token acceptance probability alpha in [0, 1].
    draft_length : int
        Nonnegative number K of draft proposals; caller must supply an integer count.

    Returns
    -------
    float
        Expected total emitted tokens, including the target bonus or correction token.

    Notes
    -----
    Equation: Sum the survival probabilities alpha^i for i from 0 through K.
    At perfect acceptance all K proposals and the bonus token are emitted.

    Assumptions: Identical independent acceptance probabilities; verification stops at
    the first rejected draft, and the target supplies one additional token.

    Excludes: Context-dependent acceptance, verification compute, draft cost, and
    output quality.

    References
    ----------
    Leviathan, Kalman, and Matias (2023), Fast Inference from Transformers
    via Speculative Decoding. https://proceedings.mlr.press/v202/leviathan23a.html,
    Section 3.1, Eq. (1) (bibliography key: leviathan2023fast).

    Examples
    --------
    >>> calc_speculative_expected_tokens(0, 4) == 1
    True
    >>> calc_speculative_expected_tokens(0.5, 4) > calc_speculative_expected_tokens(0.5, 2)
    True
    """
    if isinstance(acceptance, bool):
        raise ValueError(f"acceptance must be a number, got {acceptance}")
    a = float(acceptance)
    if not 0 <= a <= 1:
        raise ValueError("acceptance must be in [0, 1]")
    validate_count(draft_length, "draft_length", minimum=0)
    if a == 1:
        return float(draft_length + 1)
    if a == 0 or draft_length == 0:
        return 1.0
    # Evaluate the geometric sum without subtracting nearly equal powers.
    return -math.expm1((draft_length + 1) * math.log(a)) / (1 - a)


# --- Residence time and turn rate --------------------------


def calc_littles_law_rate(occupied_slots, residence_time):
    """Calculate average turnover rate from occupied slots and residence time.

    Over a long run, the occupied slot time equals the number of turns times their mean
    duration. At the same average occupancy, longer turns mean fewer completions per second.

    Parameters
    ----------
    occupied_slots : Quantity or float
        Nonnegative mean count L of occupied slots.
    residence_time : Quantity or float
        Positive mean duration W for which each turn holds a slot.

    Returns
    -------
    Quantity or float
        Average turnover rate L/W, reciprocal to the residence-time unit.

    Notes
    -----
    Equation: lambda = L/W.

    Assumptions: Stable operation and a common definition of a turn across slot and
    duration measurements.

    Excludes: Peak throughput, tail delays, and idle capacity not represented by
    occupied_slots.

    References
    ----------
    Little (1961), A Proof for the Queuing Formula: L = lambda W.
    https://doi.org/10.1287/opre.9.3.383 (bibliography key: little1961).

    Examples
    --------
    >>> calc_littles_law_rate(6, 3 * ureg.second) == 2 / ureg.second
    True
    """
    return occupied_slots / residence_time


def calc_residency_factor(generation_time, wait_time) -> float:
    """Calculate how retaining state during a wait expands residence time.

    A request waiting for a tool can keep its cached keys and values in memory. The processor
    can do other work, but another request cannot use that slot.

    Parameters
    ----------
    generation_time : Quantity
        Positive active generation duration.
    wait_time : Quantity
        Nonnegative additional duration for which state retains its slot.

    Returns
    -------
    float
        Residence time divided by generation time. At constant mean occupancy,
        divide the generation-only turnover rate by this factor.

    Notes
    -----
    Equation: factor = (Tgen + Twait)/Tgen.

    Assumptions: Generation and waiting are sequential, and both reserve the same slot.

    Excludes: Releasing state during waits, overlapping work, and different memory
    sizes across phases.

    References
    ----------
    Derivation: compare total reserved duration Tgen+Twait with generation-only
    duration Tgen; Little's law converts this to the inverse turnover ratio.

    Examples
    --------
    >>> calc_residency_factor(2 * ureg.second, 0 * ureg.second) == 1
    True
    """
    return ((generation_time + wait_time) / generation_time).to("").magnitude


# --- One-server queueing and batch formation ---------------


def calc_mm1_time_in_system(service_time, utilization):
    """Calculate mean M/M/1 residence time including service.

    A request waits for the jobs ahead of it. With exponential service, even the job
    already running has a full mean service time left on average. As utilization rises,
    arrivals find more jobs ahead of them.

    Parameters
    ----------
    service_time : Quantity or float
        Positive mean service duration S; output preserves its unit.
    utilization : float
        Dimensionless busy fraction rho in [0, 1).

    Returns
    -------
    Quantity or float
        Mean total residence time, in the service-time unit.

    Notes
    -----
    Equation: W = S/(1-rho).

    Assumptions: One first-come server, Poisson arrivals, independent exponential
    service, and steady state.

    Excludes: Finite buffer loss, nonexponential service, and tail percentiles.

    References
    ----------
    Harchol-Balter (2013), Performance Modeling and Design of Computer
    Systems: Queueing Theory in Action.
    https://www.cs.cmu.edu/~harchol/PerformanceModeling/book.html
    (bibliography key: harchol-balter2013).

    Examples
    --------
    >>> calc_mm1_time_in_system(2 * ureg.ms, 0) == 2 * ureg.ms
    True
    """
    rho = float(utilization)
    if not 0 <= rho < 1:
        raise ValueError("utilization must be in [0, 1)")
    return service_time / (1 - rho)


def calc_exponential_quantile_factor(quantile: float) -> float:
    """Calculate an exponential quantile relative to its mean.

    The fraction still waiting falls exponentially with elapsed time. Taking the logarithm of
    that remaining fraction gives the delay in units of the mean, with the sign reversed.

    Parameters
    ----------
    quantile : float
        Cumulative probability q in [0, 1).

    Returns
    -------
    float
        Dimensionless quantile-to-mean ratio.

    Notes
    -----
    Equation: kq = -log(1-q).

    Assumptions: An exponential distribution with positive finite mean.

    Excludes: Other service-time distributions and mixtures with a point mass at zero.

    References
    ----------
    Derivation: invert F(t)=1-exp(-t/mean) at F(t)=q, then divide by mean.

    Examples
    --------
    >>> calc_exponential_quantile_factor(0) == 0
    True
    >>> calc_exponential_quantile_factor(0.99) > calc_exponential_quantile_factor(0.5)
    True
    """
    q = float(quantile)
    if not 0 <= q < 1:
        raise ValueError("quantile must be in [0, 1)")
    return math.log(1 / (1 - q))


def calc_mm1_max_utilization(service_time, tail_budget, tail_factor: float) -> float:
    """Calculate the utilization ceiling implied by an M/M/1 tail budget.

    The deadline must cover both queueing and service. A tighter deadline requires more idle
    capacity to absorb bursts.

    Parameters
    ----------
    service_time : Quantity
        Positive mean service duration S.
    tail_budget : Quantity
        Positive allowed tail duration T, in compatible units.
    tail_factor : float
        Positive tail-to-mean multiplier k, normally from the exponential quantile.

    Returns
    -------
    float
        Unclamped dimensionless ceiling. A negative result means even idle service
        misses the budget.

    Notes
    -----
    Equation: rho_max = 1 - k S/T.

    Assumptions: M/M/1 response time is exponential, and the tail factor matches the
    chosen quantile.

    Excludes: Admission enforcement, finite buffers, or nonexponential latency tails.

    References
    ----------
    Derivation: rearrange k S/(1-rho) <= T for rho. The underlying M/M/1
    mean is documented in calc_mm1_time_in_system.

    Examples
    --------
    >>> calc_mm1_max_utilization(2 * ureg.ms, 2 * ureg.ms, 1) == 0
    True
    """
    return 1 - (tail_factor * service_time / tail_budget).to("").magnitude


def calc_batch_formation_wait(batch_size: int, arrival_rate):
    """Calculate mean delay while a fixed-size batch fills.

    The first request waits for every other member to arrive. The last waits no time at all.
    Averaging over arrival positions gives half the expected fill time.

    Parameters
    ----------
    batch_size : int
        Positive batch count B; no timeout or partial-batch release.
    arrival_rate : Quantity or float
        Positive stationary arrival rate lambda; output has reciprocal-rate units.

    Returns
    -------
    Quantity or float
        Mean formation delay, excluding execution and downstream queueing.

    Notes
    -----
    Equation: Wform = (B-1)/(2 lambda).

    Assumptions: Average interarrival gap is 1/lambda and each request position within
    a batch is equally represented.

    Excludes: Arrival bursts correlated with batch position, timeouts, priorities, and
    execution delay.

    References
    ----------
    Derivation: batch positions wait for B-1, B-2, ..., 0 subsequent arrivals;
    averaging those counts and multiplying by the mean gap gives the formula.

    Examples
    --------
    >>> calc_batch_formation_wait(1, 2 / ureg.second) == 0 * ureg.second
    True
    """
    return (batch_size - 1) / (2 * arrival_rate)


# --- Queue variability and speculative rounds ---


def calc_kingman_wait_ratio(utilization: float, arrival_scv: float, service_scv: float) -> float:
    """Approximate mean G/G/1 wait relative to mean service time.

    Closely spaced arrivals can build a queue even when jobs take equal time. Long jobs can do
    the same even when arrivals are regular. Kingman averages the relative variances of both
    intervals and scales by the ratio of busy time to idle time.

    Parameters
    ----------
    utilization : float
        Busy fraction rho in [0, 1).
    arrival_scv : float
        Nonnegative squared coefficient of variation of interarrival gaps.
    service_scv : float
        Nonnegative squared coefficient of variation of service durations.

    Returns
    -------
    float
        Dimensionless approximate mean-wait to mean-service ratio.

    Notes
    -----
    Equation: ``Wq/E[S] ≈ ((Ca**2 + Cs**2)/2) * rho/(1-rho)``.

    Assumptions: A single first-come server with independent renewal arrivals and
    service durations; the approximation is motivated by heavy traffic.

    Excludes: Tail percentiles, correlated service/arrivals, finite buffers, and
    multiple-server routing.

    References
    ----------
    Kingman (1961), The Single Server Queue in Heavy Traffic.
    https://doi.org/10.1017/S0305004100036094
    (bibliography key: kingman1961single).

    Examples
    --------
    >>> calc_kingman_wait_ratio(0.5, 1, 1) == calc_mg1_wait_ratio(0.5, 1)
    True
    """
    rho = float(utilization)
    if not 0 <= rho < 1:
        raise ValueError("utilization must be in [0, 1)")
    if arrival_scv < 0 or service_scv < 0:
        raise ValueError("squared coefficients of variation must be nonnegative")
    variability = (arrival_scv + service_scv) / 2
    return variability * rho / (1 - rho)


def calc_speculative_round_speedup(accepted_per_round: float, draft_length: int, draft_cost_ratio: float) -> float:
    """Calculate a speculative-round decode speedup under fixed step costs.

    The target emits an extra token even when it rejects the draft. If you start with
    ``calc_speculative_expected_tokens``, subtract that token before passing the accepted count.
    Every draft step costs time, including those whose tokens are discarded.

    Parameters
    ----------
    accepted_per_round : float
        Nonnegative mean number m of accepted draft tokens, excluding the target token.
    draft_length : int
        Nonnegative number gamma of draft steps per round.
    draft_cost_ratio : float
        Nonnegative draft-step duration divided by one target-step duration.

    Returns
    -------
    float
        Dimensionless time-per-token speedup against serial target-only decoding.

    Notes
    -----
    Equation: speedup = (m+1)/(gamma r + 1).

    Assumptions: Draft steps execute serially and one target verification costs one
    target step regardless of gamma; one target token is always emitted.

    Excludes: Verification compute growth, KV-cache memory, communication, and changing
    context or acceptance.

    References
    ----------
    Leviathan, Kalman, and Matias (2023), Fast Inference from Transformers
    via Speculative Decoding. https://proceedings.mlr.press/v202/leviathan23a.html,
    Section 3.3, Theorem 3.8 (bibliography key: leviathan2023fast).

    Examples
    --------
    >>> calc_speculative_round_speedup(0, 0, 0) == 1
    True
    >>> calc_speculative_round_speedup(1, 4, 1) < 1
    True
    """
    if accepted_per_round < 0 or draft_length < 0 or draft_cost_ratio < 0:
        raise ValueError("inputs must be nonnegative")
    if accepted_per_round > draft_length:
        raise ValueError("accepted_per_round cannot exceed draft_length")
    return (accepted_per_round + 1) / (draft_length * draft_cost_ratio + 1)
