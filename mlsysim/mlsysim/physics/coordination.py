"""When extra workers shorten a job and when they repeat each other's mistakes.

Start with ``calc_partition_elapsed``. Splitting the work saves time only on the part that
workers can do at once. For dependent tasks, ``calc_earliest_schedule`` gives start and finish
times. Trace a critical path backward from a last finisher by following predecessors that
finish just as the next task starts.

Workers can also interfere with each other. The delivery counts compare ways to exchange
messages. The write probabilities describe workers that choose files without consulting
each other. For a vote, start with calc_binomial_tail and compare it with the beta mixture.
A hard input can fool many voters together, even if they never exchange a message.
"""

from __future__ import annotations

from graphlib import CycleError, TopologicalSorter
import math
from numbers import Integral
from sys import float_info


from mlsysim.core._optional import import_scipy

def calc_partition_elapsed(workers: int, parallel_fraction: float, overhead_per_extra_worker: float) -> float:
    """Estimate partition elapsed time relative to serial execution.

    Each new worker takes a smaller share of the parallel work but adds the same coordination
    time. Eventually the overhead can exceed the time saved.

    Parameters
    ----------
    workers : int
        Number N of workers, at least one.
    parallel_fraction : float
        Fraction p of serial work that divides evenly, between zero and one.
    overhead_per_extra_worker : float
        Nonnegative coordination cost c per added worker, divided by serial time.

    Returns
    -------
    float
        Dimensionless elapsed-time ratio T(N) / T(1).

    Notes
    -----
    Equation: T(N)/T(1) = (1-p) + p/N + c(N-1). The serial remainder,
    parallel work, and coordination cost add. With sigma = 1-p and kappa = c,
    this is the reciprocal of universal-scalability-law capacity.

    Assumptions: fixed total work, equal partitions, and linear added-worker
    coordination cost. Input ranges are caller preconditions.

    Excludes: load imbalance, communication overlap, and worker heterogeneity.
    The overhead coefficient is an input assumption, not a fitted prediction.

    References
    ----------
    Derivation: split normalized serial work into a serial share 1-p and
    N equal shares of p; add the stipulated overhead for N-1 added workers.

    Examples
    --------
    >>> calc_partition_elapsed(2, 1.0, 0.0)
    0.5
    """
    return (1 - parallel_fraction) + parallel_fraction / workers + overhead_per_extra_worker * (workers - 1)


def calc_full_mesh_deliveries(workers: int) -> int:
    """Count directed deliveries in one full-mesh exchange.

    Each worker sends to every peer. A reply travels in the opposite direction and counts
    separately.

    Parameters
    ----------
    workers : int
        Nonnegative number N of participants.

    Returns
    -------
    int
        Number of directed message deliveries, excluding self-deliveries.

    Notes
    -----
    Equation: deliveries = N(N-1).

    Assumptions: every participant sends exactly one message to every other
    participant. The caller supplies a nonnegative count.

    Excludes: acknowledgments, retries, broadcasts, and message byte sizes.

    References
    ----------
    Derivation: each of N senders has N-1 distinct recipients; count ordered
    sender-recipient pairs.

    Examples
    --------
    >>> calc_full_mesh_deliveries(3)
    6
    """
    return workers * (workers - 1)


def calc_supervisor_deliveries(workers: int) -> int:
    """Count deliveries in one supervisor request-and-receipt round.

    The supervisor collects each result directly. Workers need no copies of their peers'
    results.

    Parameters
    ----------
    workers : int
        Nonnegative number N of workers, excluding the supervisor.

    Returns
    -------
    int
        Count of request and receipt deliveries.

    Notes
    -----
    Equation: deliveries = 2N.

    Assumptions: the supervisor sends one envelope to each worker and receives
    one receipt from each. The caller supplies a nonnegative count.

    Excludes: worker-to-worker messages, retries, and message byte sizes.

    References
    ----------
    Derivation: add N outbound envelopes and N inbound receipts.

    Examples
    --------
    >>> calc_supervisor_deliveries(3)
    6
    """
    return 2 * workers


def calc_earliest_schedule(durations, predecessors):
    """Compute earliest starts and finishes for an acyclic dependency graph.

    A task can start when its last input arrives. Earlier inputs can arrive in parallel, so
    adding their finish times would count the same waiting time more than once.

    Parameters
    ----------
    durations : mapping
        Node identifiers mapped to nonnegative durations. All durations must
        use compatible time units; bare numbers share one caller-selected unit.
    predecessors : mapping
        Node identifiers mapped to iterables of predecessor identifiers.
        Every referenced predecessor must occur in durations. Missing entries
        denote nodes without predecessors.

    Returns
    -------
    start : dict
        Earliest starts in input order. A task with dependencies uses the time unit of the
        predecessor that finishes last.
    finish : dict
        Earliest finishes in input order. Convert to a common unit before comparing magnitudes.

    Raises
    ------
    ValueError
        If a dependency path contains a cycle.
    KeyError
        If a referenced predecessor is absent from durations.

    Notes
    -----
    Equation: start(v) = max(finish(u) for predecessors u), with zero for a
    source node; finish(v) = start(v) + duration(v). The latest finish is the
    makespan and equals the duration of the critical path.

    Assumptions: unlimited execution slots, deterministic nonnegative durations,
    and all predecessor results available at their finish times.

    Excludes: resource contention, transfer delays, preemption, and scheduling
    policy. This is a dependency-only lower bound for resource-limited execution.

    References
    ----------
    Derivation: a node can begin after its last predecessor finishes. Applying
    that recurrence in dependency order yields the earliest feasible schedule.

    Examples
    --------
    >>> calc_earliest_schedule({'read': 2, 'write': 3}, {'write': ['read']})
    ({'read': 0, 'write': 2}, {'read': 2, 'write': 5})
    """
    start, finish = {}, {}
    parents = {n: tuple(predecessors.get(n, ())) for n in durations}
    try:
        order = list(TopologicalSorter(parents).static_order())
    except CycleError as error:
        raise ValueError(f"dependency graph has a cycle through {error.args[1][0]!r}") from None
    for node in order:
        ready = max((finish[p] for p in parents[node]), default=0 * durations[node])
        start[node] = ready
        finish[node] = ready + durations[node]
    return {n: start[n] for n in durations}, {n: finish[n] for n in durations}


def calc_disjoint_writes(workers: int, files: int, writes_per_worker: int) -> float:
    """Calculate the probability that uniform write sets are disjoint.

    Suppose the workers so far have touched different files. The next worker must draw its
    entire set from the files they left untouched.

    Parameters
    ----------
    workers : int
        Number N of independent workers, at least one.
    files : int
        Positive number F of available files.
    writes_per_worker : int
        Number w of distinct files chosen by each worker, with 0 <= w <= F.
        If N*w exceeds F, disjoint placement is impossible and probability is zero.

    Returns
    -------
    float
        Dimensionless probability that all worker write sets are pairwise disjoint.

    Notes
    -----
    Equation: product over k=1,...,N-1 of C(F-kw,w)/C(F,w).
    Worker k+1 must avoid the kw files already selected by earlier workers.

    Assumptions: each worker independently chooses a uniformly distributed
    w-element subset; selections within a worker are without replacement.
    Counts must be integers in the documented ranges.

    Excludes: hot-file skew, coordinated partitioning, and write ordering.

    References
    ----------
    Derivation: condition each successive worker on all earlier write sets
    being disjoint, count allowed subsets, and multiply conditional probabilities.

    Examples
    --------
    >>> calc_disjoint_writes(2, 4, 1)
    0.75
    """
    for name, value, minimum in (("workers", workers, 1), ("files", files, 1),
                                 ("writes_per_worker", writes_per_worker, 0)):
        if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
            raise ValueError(f"{name} must be an integer >= {minimum}")
    if writes_per_worker > files:
        raise ValueError("writes_per_worker cannot exceed files")
    if workers * writes_per_worker > files:
        return 0.0

    disjoint = 1.0
    for earlier in range(1, workers):
        disjoint *= math.comb(files - earlier * writes_per_worker, writes_per_worker) / math.comb(
            files, writes_per_worker
        )
    return disjoint


def calc_disjoint_writes_approx(workers: int, files: int, writes_per_worker: int) -> float:
    """Approximate disjoint write-set probability in the sparse regime.

    Count the overlaps expected across pairs of workers. When overlaps are rare, a Poisson model
    gives the chance of seeing none. It can still give a positive answer when there are too few
    files for disjoint sets.

    Parameters
    ----------
    workers : int
        Number N of workers, at least one.
    files : int
        Positive number F of available files.
    writes_per_worker : int
        Nonnegative number w of distinct files selected per worker, at most F.

    Returns
    -------
    float
        Dimensionless approximate probability of no cross-worker collision.

    Notes
    -----
    Equation: probability approximately ``exp(-N(N-1)w**2/(2F))``.

    Assumptions: independent uniform file selection and sparse collisions,
    so a Poisson approximation to the number of pairwise collisions is useful.

    Excludes: hot-file skew and higher-order dependence among collisions.
    It need not match the exact probability near capacity; use
    calc_disjoint_writes for its supported exact-combinatorial domain.

    References
    ----------
    Derivation: Each file a worker selects has probability w/F of appearing in another
    worker's set. Each pair therefore shares ``w**2/F`` files on average. Sum over N(N-1)/2
    pairs and use that mean in a Poisson model to estimate the probability of no collisions.

    Examples
    --------
    >>> round(calc_disjoint_writes_approx(2, 100, 1), 6)
    0.99005
    """
    return math.exp(-workers * (workers - 1) * writes_per_worker**2 / (2 * files))


def calc_binomial_tail(trials: int, probability: float, at_least: int) -> float:
    """Calculate a binomial upper-tail probability by summing masses.

    For a vote, count how many voters make an error. Any count at or above the decision
    threshold gives the same outcome, so their probabilities add.

    Parameters
    ----------
    trials : int
        Nonnegative number n of independent trials.
    probability : float
        Common success probability p, between zero and one.
    at_least : int
        Inclusive success threshold k, from zero through n+1.

    Returns
    -------
    float
        Dimensionless probability of at least k successes.

    Notes
    -----
    Equation: P(X >= k) = sum from j=k to n of ``C(n,j) p**j (1-p)**(n-j)``.
    A threshold of n+1 produces an empty sum, which is zero.

    Assumptions: independent Bernoulli trials with a common fixed probability.
    Valid input ranges are caller preconditions.

    Excludes: correlated or unequal-probability trials. Small masses are
    evaluated in log space when a power could underflow before multiplication.

    References
    ----------
    Derivation: there are C(n,j) success-position subsets for j successes;
    each has probability ``p**j(1-p)**(n-j)``. Sum the disjoint events at or above k.

    Examples
    --------
    >>> calc_binomial_tail(2, 0.5, 1)
    0.75
    """
    if trials < 0:
        raise ValueError(f"trials must be nonnegative, got {trials}")
    if not 0.0 <= probability <= 1.0:
        raise ValueError(f"probability must be in [0, 1], got {probability}")
    if at_least <= 0:
        return 1.0
    if at_least > trials:
        return 0.0
    if probability == 0.0:
        return 0.0
    if probability == 1.0:
        return 1.0
    log_p = math.log(probability)
    log_q = math.log1p(-probability)
    # Use logs when a coefficient could overflow or a power could underflow.
    if trials <= 1020 and trials * min(log_p, log_q) >= math.log(float_info.min):
        q = 1.0 - probability
        total = math.fsum(
            math.comb(trials, k) * (probability ** k) * (q ** (trials - k))
            for k in range(at_least, trials + 1)
        )
    else:
        log_n = math.lgamma(trials + 1)
        total = math.fsum(
            math.exp(log_n - math.lgamma(k + 1) - math.lgamma(trials - k + 1) + k * log_p + (trials - k) * log_q)
            for k in range(at_least, trials + 1)
        )
    return min(1.0, total)


def _validate_beta_mixture(mean: float, correlation: float):
    if not 0.0 < mean < 1.0:
        raise ValueError(f"mean must be in (0, 1), got {mean}")
    if not 0.0 < correlation < 1.0:
        raise ValueError(f"correlation must be in (0, 1), got {correlation}")


def calc_beta_mixture_shape(mean: float, correlation: float):
    """Recover beta shape parameters from Bernoulli mean and correlation.

    Think of the propensity as the chance of an error on a particular input. Greater variation
    across inputs makes voters agree more often on which inputs to miss.

    Parameters
    ----------
    mean : float
        Marginal success probability mu, greater than zero and less than one.
    correlation : float
        Intraclass correlation rho, greater than zero and less than one.

    Returns
    -------
    a : float
        Positive dimensionless first beta shape parameter.
    b : float
        Positive dimensionless second beta shape parameter.

    Notes
    -----
    Equation: a = mu(1/rho-1) and b = (1-mu)(1/rho-1).

    Assumptions: Bernoulli outcomes share one beta-distributed propensity and
    are independent conditional on that propensity. Input ranges are caller
    preconditions; independent trials require the rho -> 0 limiting model.

    Excludes: negative correlation, deterministic propensities at the domain
    boundaries, and estimation uncertainty in the supplied mean and correlation.

    References
    ----------
    Derivation: a beta mixture has mean a/(a+b) and Bernoulli intraclass
    correlation 1/(a+b+1). Solve these two equations for a and b.

    Examples
    --------
    >>> calc_beta_mixture_shape(0.5, 0.5)
    (0.5, 0.5)
    """
    _validate_beta_mixture(mean, correlation)
    return mean * (1 - correlation) / correlation, (1 - mean) * (1 - correlation) / correlation


def calc_beta_binomial_pmf(trials: int, mean: float, correlation: float) -> list:
    """Calculate beta-binomial masses for a correlated Bernoulli panel.

    Easy inputs raise every voter's chance of success. Hard inputs lower it. With multiple
    voters, unanimous successes and unanimous failures become more likely than they would
    be for independent voters with the same mean.

    Parameters
    ----------
    trials : int
        Nonnegative number n of Bernoulli outcomes.
    mean : float
        Marginal success probability, greater than zero and less than one.
    correlation : float
        Pairwise intraclass correlation, greater than zero and less than one.

    Returns
    -------
    list of float
        Dimensionless masses ordered by success count k=0,...,n.

    Notes
    -----
    Equation: P(X=k) = C(n,k) B(k+a,n-k+b)/B(a,b), where a and b come from
    calc_beta_mixture_shape. Neighboring masses are evaluated by their ratio.

    Assumptions: draw one propensity per panel from the beta law, then sample
    conditionally independent outcomes using that same propensity. Input
    ranges are caller preconditions.

    Excludes: arbitrary dependence structures and uncertainty in fitted mixture
    parameters.

    References
    ----------
    R-INLA, Beta-binomial likelihood. Page 1, Parametrisation and Link-function. The shared beta
    propensity gives the beta-binomial mass and pairwise correlation rho = 1/(alpha+beta+1).
    https://inla.r-inla-download.org/r-inla.org/doc/likelihood/betabinomial.pdf#page=1

    Gelman et al. (2013), Bayesian Data Analysis, 3rd ed., Appendix A, Table A.2, pp. 580 and 581,
    gives the mass function.
    http://www.stat.columbia.edu/~gelman/book/BDA3.pdf

    Examples
    --------
    >>> [round(p, 6) for p in calc_beta_binomial_pmf(2, 0.5, 0.5)]
    [0.375, 0.25, 0.375]
    """
    if trials < 0:
        raise ValueError(f"trials must be nonnegative, got {trials}")
    _validate_beta_mixture(mean, correlation)

    def log_shape_term(fraction, count):
        # log(rho * (shape + count)); rho cancels between adjacent masses.
        if count == 0:
            return math.log(fraction) + math.log1p(-correlation)
        return math.log(fraction * (1 - correlation) + count * correlation)

    # P(k+1)/P(k) = (n-k)/(k+1) * (a+k)/(b+n-k-1).
    log_weights = [0.0]
    for k in range(trials):
        log_ratio = (math.log((trials - k) / (k + 1))
                     + log_shape_term(mean, k) - log_shape_term(1 - mean, trials - k - 1))
        log_weights.append(log_weights[-1] + log_ratio)
    # Scaling every mass by the same factor keeps the largest exponential at unity.
    peak = max(log_weights)
    weights = [math.exp(value - peak) for value in log_weights]
    total = math.fsum(weights)
    return [weight / total for weight in weights]


def calc_beta_tail(mean: float, correlation: float, threshold: float) -> float:
    """Calculate beta propensity mass above a threshold.

    With enough voters the fraction making an error settles near the error probability for that
    input. Adding voters cannot rescue inputs whose error probability exceeds the threshold in
    this limit.

    Parameters
    ----------
    mean : float
        Mean propensity, greater than zero and less than one.
    correlation : float
        Bernoulli intraclass correlation, greater than zero and less than one.
    threshold : float
        Propensity threshold between zero and one.

    Returns
    -------
    float
        Dimensionless beta probability mass above the threshold.

    Raises
    ------
    ArithmeticError
        If the beta evaluation exceeds floating-point range and neither the tail
        bound nor the centered approximation establishes the stated accuracy.

    Notes
    -----
    Equation: P(theta > t) = 1 - I_t(a,b), where I is the regularized
    incomplete beta function and shapes come from calc_beta_mixture_shape.

    Assumptions: one beta-distributed propensity is shared by all conditionally
    independent members of a panel. As the panel grows, its success share
    converges to that propensity. If success denotes an error and t=1/2, the
    returned mass is the limiting majority-error probability.

    Excludes: finite-panel voting corrections, arbitrary correlations, and
    parameter-estimation uncertainty. SciPy is required at call time.

    For an out-of-range beta evaluation, a centered normal approximation is
    used only if both shapes are at least 1e24. Its absolute probability
    error is below 2e-12. An exact endpoint is also returned when a Chernoff
    bound proves the smaller tail rounds to zero.

    References
    ----------
    Derivation: integrate the beta density above t, or subtract its cumulative
    mass I_t(a,b) from one. The conditional law of large numbers gives the
    infinite-panel interpretation. For the normal limit, write the beta
    variate as G_a/(G_a+G_b) for independent unit-scale gamma variates. Its
    upper tail is the chance that (1-t)G_a - t G_b is positive. Split each
    gamma into independent gammas of shape at most one. Their third absolute
    centered moments are at most three times their variances by Cauchy-Schwarz
    and the gamma fourth moment. The independent-sum Berry–Esseen bound with
    constant 0.56 is therefore at most 1.68/sqrt(min(a,b)).

    Shevtsova (2013), general independent-summand constant:
    https://www.mathnet.ru/eng/ia252

    Examples
    --------
    >>> round(calc_beta_tail(0.5, 0.5, 0.5), 6)
    0.5
    """
    betaincc = import_scipy("special").betaincc

    a, b = calc_beta_mixture_shape(mean, correlation)
    if not 0 <= threshold <= 1:
        raise ValueError("threshold must be in [0, 1]")
    if threshold == 0 or threshold == 1:
        return 1.0 - threshold
    if mean == threshold == 0.5:
        return 0.5
    if math.isfinite(a + b) and min(a, b) < 1e24:
        result = float(betaincc(a, b, threshold))
        if math.isfinite(result) and 0.0 <= result <= 1.0:
            return result

    # Chernoff's bound for the gamma difference is exp(-s D(mean || t)),
    # where s=a+b. Pinsker gives D >= 2*(mean-t)**2; exp(-800) rounds to 0.
    inv_sqrt_shape_sum = math.sqrt(correlation) / math.sqrt(1 - correlation)
    delta = mean - threshold
    if abs(delta) / inv_sqrt_shape_sum >= 20:
        return float(delta > 0)
    if min(a, b) < 1e24:
        raise ArithmeticError("Beta tail exceeds numerical range at the requested threshold and shape asymmetry")
    sigma = math.hypot((1 - threshold) * math.sqrt(mean), threshold * math.sqrt(1 - mean))
    z = (delta / sigma) / inv_sqrt_shape_sum
    return 0.5 * math.erfc(-z / math.sqrt(2))
