"""What does a tool call cost when the caller has to wait or try again?

Start with ``calc_timeout_probability``. Silence can mean that the request never
arrived or that the tool finished and its reply went missing. Only the latter can
leave the caller about to repeat work that already took effect.

The other functions count pending polls, compare tool descriptions and adapters,
and track what happens when many callers retry together. Retry limits set the
amount of work, random delays spread it over time, and worker and queue limits
determine how much of a burst the service accepts.
"""


from mlsysim.core._validation import validate_positive
from mlsysim.core._rounding import ceil_count


def calc_timeout_probability(request_loss: float, reply_loss: float) -> float:
    """Return timeout probability for independently lost request and reply.

    The caller sees success only if both messages arrive. Subtracting that probability from
    certainty counts each failed exchange once.

    Parameters
    ----------
    request_loss : float
        Probability that a request is lost; between zero and one.
    reply_loss : float
        Probability of losing the reply given that the request arrived, between zero and one.

    Returns
    -------
    float
        Probability of a timeout on one attempt.

    Notes
    -----
    Equation: P(timeout) = ``1 - (1 - request_loss) * (1 - reply_loss)``.

    Assumptions: Delivery succeeds only if both messages arrive; message losses are independent.

    Excludes: Finite timeout thresholds, delayed arrival, server failures, and retries.

    References
    ----------
    Derivation: Take the complement of joint request-and-reply delivery under independence.

    Examples
    --------
    >>> calc_timeout_probability(0.0, 0.5) == 0.5
    True
    """
    return 1 - (1 - request_loss) * (1 - reply_loss)


def calc_blind_retry_duplicate_probability(request_loss: float, reply_loss: float) -> float:
    """Return the unconditional probability of a duplicate effect after one retry.

    Both requests must reach the tool and the first reply must disappear. The second reply can
    also disappear without undoing either effect.

    Parameters
    ----------
    request_loss : float
        Loss probability of each request transmission; between zero and one.
    reply_loss : float
        Loss probability of the original reply; between zero and one.

    Returns
    -------
    float
        Probability that the original and retry both execute the effect.

    Notes
    -----
    Equation: P(duplicate) = ``(1 - request_loss) * reply_loss * (1 - request_loss)``.

    Assumptions: A timeout triggers one blind retry. Both requests have the same loss
    probability. Retry delivery is independent of the first request and its reply.
    Lost messages never arrive later.

    Excludes: Deduplication, idempotent effects, delayed messages, and further retries.

    References
    ----------
    Derivation: Multiply the probabilities of original delivery, lost original reply, and retry
    delivery.

    Examples
    --------
    >>> calc_blind_retry_duplicate_probability(0.0, 0.5) == 0.5
    True
    >>> calc_blind_retry_duplicate_probability(1.0, 0.5) == 0.0
    True
    """
    return (1 - request_loss) * reply_loss * (1 - request_loss)


def calc_pending_polls(job_duration, poll_interval) -> int:
    """Count polling calls that occur strictly before job completion.

    The first poll comes after a full interval. The poll that first sees completion no longer
    counts as pending, even when it lands exactly at the finish.

    Parameters
    ----------
    job_duration : Quantity
        Positive duration of the job, with time units.
    poll_interval : Quantity
        Positive interval between polls, with compatible time units.

    Returns
    -------
    int
        Number of polls returning a pending status strictly before completion.

    Notes
    -----
    Equation: pending = ceil(job_duration / poll_interval) - 1.

    Assumptions: Polling starts one interval after dispatch; a poll at completion sees a completed
    result.

    Excludes: The final status-query call that retrieves completion, polling latency, timer jitter,
    adaptive intervals, and zero-duration jobs.

    References
    ----------
    Derivation: Count positive interval multiples strictly below the completion time.

    Examples
    --------
    >>> from mlsysim.core.units import Q_
    >>> calc_pending_polls(Q_("3 s"), Q_("1 s")) == 2
    True
    """
    validate_positive(job_duration, "job_duration")
    validate_positive(poll_interval, "poll_interval")
    ratio = (job_duration / poll_interval).to("").magnitude
    # Round near-integer ratios consistently so a poll at completion is never pending.
    return max(0, ceil_count(ratio) - 1)


def calc_polling_calls(job_duration, poll_interval) -> int:
    """Count all incremental model-directed status-query calls avoided by runtime detection.

    Includes both the ``ceil(T / dt) - 1`` checks that return "still running" and the final
    model-directed ``check_status`` call at ``ceil(T / dt) * dt`` that retrieves completion;
    excludes the shared initial dispatch call and the shared post-completion decision call.

    Parameters
    ----------
    job_duration : Quantity
        Positive duration of the job, with time units.
    poll_interval : Quantity
        Positive interval between polls, with compatible time units.

    Returns
    -------
    int
        Total incremental model-directed status calls (``ceil(job_duration / poll_interval)``).

    Notes
    -----
    Equation: polls = ceil(job_duration / poll_interval).

    Assumptions: Polling starts one interval after dispatch and continues until a status query
    observes completion; event-driven runtime detection avoids all status-query model calls.

    Excludes: The shared dispatch call, the shared post-completion decision call, polling latency,
    and timer jitter.

    References
    ----------
    Derivation: The first poll at or after completion is ``k = ceil(job_duration / poll_interval)``;
    all ``k`` status-query model invocations are eliminated when the runtime monitors completion.

    Examples
    --------
    >>> from mlsysim.core.units import Q_
    >>> calc_polling_calls(Q_("3 s"), Q_("1 s")) == 3
    True
    >>> calc_polling_calls(Q_("3 s"), Q_("5 s")) == 1
    True
    """
    validate_positive(job_duration, "job_duration")
    validate_positive(poll_interval, "poll_interval")
    ratio = (job_duration / poll_interval).to("").magnitude
    return max(1, ceil_count(ratio))


def calc_selection_break_even(selection_overhead: float, descriptor_tokens: float) -> float:
    """Return the number of descriptors that offsets tool-selection overhead.

    Selection spends tokens to shorten the list sent to the model. Each description left out
    saves its full token cost.

    Parameters
    ----------
    selection_overhead : float
        Nonnegative token overhead of selecting tools.
    descriptor_tokens : float
        Positive serialized token count per omitted tool descriptor.

    Returns
    -------
    float
        Omitted-descriptor count at equal token cost; savings require a larger count.

    Notes
    -----
    Equation: break_even = selection_overhead / descriptor_tokens.

    Assumptions: Descriptor sizes are uniform and selection overhead is paid once per request.

    Excludes: Selection accuracy, invocation latency, heterogeneous descriptor sizes, and integer
    rounding.

    References
    ----------
    Derivation: Solve ``omitted_count*descriptor_tokens`` = selection_overhead for omitted_count.

    Examples
    --------
    >>> calc_selection_break_even(100, 20) == 100 / 20
    True
    """
    return selection_overhead / descriptor_tokens


def calc_integration_adapters(hosts: int, services: int):
    """Count pairwise and shared-protocol integration adapters.

    With a common protocol, a new service needs its own adapter. Every host can then use its
    existing adapter to reach it.

    Parameters
    ----------
    hosts : int
        Number of client hosts; nonnegative.
    services : int
        Number of services reached by every host; nonnegative.

    Returns
    -------
    tuple
        Pairwise adapter count and shared-protocol endpoint adapter count.

    Notes
    -----
    Equation: pairwise = ``hosts*services``; shared = hosts + services.

    Assumptions: Every host connects to every service; each protocol endpoint needs one adapter.

    Excludes: Adapter complexity, protocol gateways, compatibility testing, and partial
    connectivity.

    References
    ----------
    Derivation: Count edges in a complete bipartite integration graph, then count its endpoint
    adapters.

    Examples
    --------
    >>> calc_integration_adapters(2, 3) == (2 * 3, 2 + 3)
    True
    """
    return hosts * services, hosts + services


def calc_layered_retry_attempts(attempts_per_layer: int, layers: int) -> int:
    """Count downstream attempts under nested retry allowances.

    Each outer attempt starts a fresh set of inner attempts. If failures persist, the
    allowances multiply across layers.

    Parameters
    ----------
    attempts_per_layer : int
        Attempts allowed per invocation at each layer, including the initial attempt; positive.
    layers : int
        Number of independently retrying layers; nonnegative.

    Returns
    -------
    int
        Worst-case downstream attempt count for one logical operation.

    Notes
    -----
    Equation: attempts = attempts_per_layer ** layers.

    Assumptions: Every attempt fails and exhausts all lower-layer allowances before an outer retry.

    Excludes: Early success, shared retry budgets, deadlines, and deduplication.

    References
    ----------
    Derivation: Multiply equal allowances across each nested layer of the retry tree.

    Examples
    --------
    >>> calc_layered_retry_attempts(3, 2) == 3 * 3
    True
    """
    return attempts_per_layer**layers


def calc_jitter_expected_arrivals(retries: float, window, jitter_span) -> float:
    """Estimate retries arriving inside a uniform-jitter window.

    Each caller picks a random retry time. The chance of landing in the observation window
    equals the fraction of the delay range it covers.

    Parameters
    ----------
    retries : float
        Nonnegative number of independently jittered retries.
    window : Quantity or float
        Window duration from zero to jitter_span. Supply both durations as time quantities
        or both as bare numbers in the same unit.
    jitter_span : Quantity or float
        Positive width of the uniform retry-time distribution.

    Returns
    -------
    float
        Expected retry count in the specified window.

    Notes
    -----
    Equation: E[arrivals] = ``retries*window/jitter_span``.

    Assumptions: The window lies entirely inside the uniform jitter support; float durations share
    one unit.

    Excludes: Realized burst size, nonuniform jitter, dependence, and windows outside the support.

    Even a short window of positive width can contain every retry. The expected count
    alone cannot tell you how much capacity a burst needs.

    References
    ----------
    Derivation: Multiply retry count by the fraction of uniform timing mass within the observation
    window.

    Examples
    --------
    >>> calc_jitter_expected_arrivals(10, 1, 2) == 10 / 2
    True
    """
    ratio = retries * window / jitter_span
    return float(ratio.to("").magnitude) if hasattr(ratio, "to") else float(ratio)


def calc_bulkhead_admission(arrivals: int, workers: int, worker_cap: int, queue_cap: int):
    """Partition a burst into active, queued, and rejected calls.

    A slow dependency can tie up only its share of the workers. Waiting calls occupy queue
    slots, leaving the other workers free for unrelated requests.

    Parameters
    ----------
    arrivals : int
        Number of calls arriving in one burst; nonnegative.
    workers : int
        Total worker count; nonnegative.
    worker_cap : int
        Maximum workers allocated to this dependency; nonnegative.
    queue_cap : int
        Queue slots that hold calls without occupying workers; nonnegative.

    Returns
    -------
    tuple
        Occupied workers, queued calls, rejected calls, and remaining free workers.

    Notes
    -----
    Equation: occupied = min(arrivals, worker_cap, workers); queued = min(arrivals - occupied,
    queue_cap).

    Assumptions: All workers and queue slots start free. Each active call occupies one
    worker, and no call finishes during admission.

    Excludes: Service duration, queue waiting time, cancellations, and future arrivals.

    References
    ----------
    Derivation: Allocate the worker budget first, then queue capacity, and reject the unallocated
    remainder; subtract occupied workers from total workers.

    Examples
    --------
    >>> occupied, queued, rejected, free = calc_bulkhead_admission(8, 4, 2, 3)
    >>> occupied + queued + rejected == 8 and occupied + free == 4
    True
    """
    occupied = min(arrivals, worker_cap, workers)
    queued = min(arrivals - occupied, queue_cap)
    rejected = arrivals - occupied - queued
    return occupied, queued, rejected, workers - occupied
