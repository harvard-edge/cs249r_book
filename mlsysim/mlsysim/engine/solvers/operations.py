"""How can operators diagnose a slow task and limit failures during a release?

Start with SpanCriticalPathModel to read a timing trace. TraceRetentionModel estimates the
space needed to keep traces for diagnosis. SequentialCanaryModel uses task outcomes to
estimate how many tasks a trial release exposes to a regression.
"""

from __future__ import annotations

import math

from typing import Mapping, Sequence

from ..results import SequentialCanaryResult, SpanCriticalPathResult, TraceRetentionResult
from .base import ForwardModel
from ...core.types import Quantity
from ...physics.agents import calc_cleanup_critical_path
from ...physics.statistics import calc_sprt_boundaries, calc_sprt_expected_samples, calc_sprt_increments
from mlsysim.core._rounding import ceil_count


def _ratio(q) -> float:
    return float(q.to("").magnitude) if hasattr(q, "to") else float(q)


class SpanCriticalPathModel(ForwardModel):
    """
    How much sooner a task finishes when selected operations get faster.

    **The question.** Which operation actually holds up the result?

    A span records the start and end of an operation. Parallel spans share clock time, so
    adding their lengths can overcount. The longest chain of dependent work gives a lower
    bound on elapsed time. For each span, keep the observed gap after its last prerequisite
    finishes. Recompute finish times with the new durations. A different branch may now finish
    last.

    **A worked case.** The isolated span below shrinks from 2 s to 1 s, saving the full 1 s. A
    parallel branch could hide that saving.

    The gap can include scheduling delays. If shorter work also frees a busy worker, the gap
    itself may change.
    """
    requires = ()
    produces = SpanCriticalPathResult

    def solve(self, intervals: Mapping[str, Sequence[Quantity]], depends_on: Mapping[str, Sequence[str]],
              intervention: Mapping[str, Quantity]) -> SpanCriticalPathResult:
        """Explain elapsed time using dependent spans and a duration intervention.

        Parameters
        ----------
        intervals : mapping of str to sequence of Quantity
            Nonempty mapping from span names to (start, end) times on a shared clock; end must
            not precede start.
        depends_on : mapping of str to sequence of str
            Acyclic predecessor graph using known span names; observed starts must respect
            dependencies.
        intervention : mapping of str to Quantity
            Replacement nonnegative durations for selected spans; omitted spans keep their
            observed duration.

        Returns
        -------
        SpanCriticalPathResult
            Sum of span durations, dependency critical path, observed elapsed time, unexplained
            gap, intervened elapsed time, and saving in seconds; changed_critical lists the
            limiting span chain.

        See Also
        --------
        mlsysim.physics.agents.calc_cleanup_critical_path : Find the longest chain.

        Notes
        -----
        Equation: path[k] = duration[k] + max(path[p] for predecessors p); gap[k] = start[k] -
        max(end[p], default=global_start); changed_finish[k] = max(changed_finish[p], default=0)
        + gap[k] + new_duration[k].

        Assumptions: Observed predecessor waits remain fixed after intervention; durations
        change without altering the dependency graph.

        Excludes: Resource contention, new dependencies, and causal effects of an intervention
        on other spans. The result is an accounting counterfactual, not a measured speedup.

        References
        ----------
        Derivation: The longest-path recurrence counts overlapping branches once on the
        completion path. Retaining each observed dependency gap isolates the stated duration
        change.

        Examples
        --------
        >>> from mlsysim import Q_
        >>> r = SpanCriticalPathModel().solve({"a": (Q_(0,"s"), Q_(2,"s"))}, {}, {"a": Q_(1,"s")})
        >>> r.saving == Q_(1, "s")
        True
        """
        start = {k: iv[0] for k, iv in intervals.items()}
        end = {k: iv[1] for k, iv in intervals.items()}
        dur = {k: end[k] - start[k] for k in intervals}
        t0 = min(start.values())
        elapsed = max(end.values()) - t0
        leaf_sum = sum(dur.values(), 0 * elapsed)
        path = calc_cleanup_critical_path(dur, depends_on)
        # Preserve the gap after the last dependency, even if a different one finishes last.
        wait = {k: start[k] - max((end[d] for d in depends_on.get(k, ())), default=t0) for k in intervals}
        new_dur = {k: intervention.get(k, dur[k]) for k in intervals}
        finish, via = {}, {}

        def _finish(k):
            if k not in finish:
                preds = list(depends_on.get(k, ()))
                ready = max((_finish(d) for d in preds), default=0 * elapsed)
                via[k] = max(preds, key=lambda d: finish[d].to("s").magnitude) if preds else None
                finish[k] = ready + wait[k] + new_dur[k]
            return finish[k]

        changed = max(_finish(k) for k in intervals)
        last = max(finish, key=lambda k: finish[k].to("s").magnitude)
        chain = []
        while last is not None:
            chain.append(last)
            last = via[last]
        return SpanCriticalPathResult(
            leaf_sum=leaf_sum.to("s"), critical_path=path.to("s"), elapsed=elapsed.to("s"),
            unexplained=(elapsed - path).to("s"), changed_elapsed=changed.to("s"),
            saving=(elapsed - changed).to("s"), changed_critical=chain[::-1])


class TraceRetentionModel(ForwardModel):
    """
    Trace storage and diagnostic coverage under different sampling policies.

    **The question.** How many failure traces survive a cut in storage?

    Head sampling decides when a task starts, so it discards the same fraction of failures as
    ordinary tasks on average. Waiting for the verdict lets the collector keep every failure
    and unresolved task. Those traces set a storage floor. Each extra ordinary trace provides
    a control for comparison.

    **A worked case.** With a full cohort of 10 MB and equally sized traces, head sampling in
    the example keeps 5 traces per cohort on average, including 1 failure. Waiting for
    verdicts keeps just 3 traces and covers every failure and unresolved task.

    The model assigns every trace the same size. Failures that trigger long retries can raise
    the storage floor.
    """
    requires = ()
    produces = TraceRetentionResult

    def solve(self, failed: float, unresolved: float, ordinary: float, cohort_period: Quantity,
              trace_size: Quantity, window: Quantity, head_probability: float,
              control_probability: float, control_step: float) -> TraceRetentionResult:
        """Compare trace storage under full, head, and verdict-aware selection.

        Parameters
        ----------
        failed : float
            Nonnegative failed-trial count per cohort.
        unresolved : float
            Nonnegative unresolved-trial count per cohort; disjoint from failed.
        ordinary : float
            Nonnegative ordinary-trial count per cohort; disjoint from both other classes.
        cohort_period : Quantity
            Positive duration of one cohort.
        trace_size : Quantity
            Bytes per trace body. Use a positive size when the tail policy retains traces.
        window : Quantity
            Retention duration. Use a positive window when the tail policy retains traces.
        head_probability : float
            Probability in [0, 1] of keeping a trial independently of verdict.
        control_probability : float
            Probability in [0, 1] of retaining an ordinary control under tail selection.
        control_step : float
            Nonnegative increment in control probability used for marginal storage accounting.

        Returns
        -------
        TraceRetentionResult
            Expected retained counts, storage volumes in GB, full-to-tail ratio,
            verdict-required storage floor, and volume for control_step.
            The ratio requires positive tail volume.

        Notes
        -----
        Equation: trials = failed + unresolved + ordinary; head_count = trials *
        head_probability; tail_count = failed + unresolved + ordinary * control_probability;
        volume = count * window/cohort_period * trace_size.

        Assumptions: Disjoint verdict classes, identical body size, stationary cohort rates, and
        positive tail volume for the reported ratio.

        Excludes: Trace compression, indexing metadata, variable body sizes, and verdict errors.

        References
        ----------
        Derivation: Expected sampled counts are population counts times retention probabilities.
        Storage is expected count times body size across the number of cohorts in the retention
        window.

        Examples
        --------
        >>> from mlsysim import Q_
        >>> r = TraceRetentionModel().solve(2, 1, 7, Q_(1,"day"), Q_(1,"MB"),
        ...     Q_(1,"day"), 0.5, 0.0, 0.1)
        >>> r.tail_count == 3 and r.tail_volume == r.floor_volume
        True
        """
        periods = _ratio(window / cohort_period)
        trials = failed + unresolved + ordinary
        head_count = trials * head_probability
        tail_control = ordinary * control_probability
        tail_count = failed + unresolved + tail_control

        def _vol(count):
            return (count * periods * trace_size).to("GB")

        full, tail = _vol(trials), _vol(tail_count)
        return TraceRetentionResult(
            head_count=head_count, head_failed=failed * head_probability,
            head_unresolved=unresolved * head_probability, tail_control=tail_control,
            tail_count=tail_count, full_volume=full, head_volume=_vol(head_count), tail_volume=tail,
            full_over_tail=_ratio(full / tail) if tail_count else math.inf, floor_volume=_vol(failed + unresolved),
            per_point_volume=_vol(ordinary * control_step))


class SequentialCanaryModel(ForwardModel):
    """
    Expected decision time and excess failures for a trial release.

    **The question.** How long will a drop in acceptance take to detect, and how many extra task
    failures should we expect by then?

    Each verdict shifts the evidence toward the release that better predicts it. A failure
    favors degradation and a success favors the baseline. Wald's sequential test stops when
    the accumulated log likelihood ratio crosses either boundary. Divide the expected evidence
    at stopping by the average change per verdict under degradation to estimate the labels
    needed.

    **A worked case.** At 10 candidate tasks per hour, the test needs about 53.51 labels on
    average. Admitting those tasks takes 5.35 hours. Waiting for their verdicts brings the
    estimate to 6.35 hours.

    Sending less traffic slows admission but reduces the number still awaiting labels at a
    decision. The estimate ignores how far the last verdict crosses a boundary. Large jumps
    can make the approximation inaccurate.
    """
    requires = ()
    produces = SequentialCanaryResult

    def solve(self, p_base: float, p_degraded: float, alpha: float, beta: float, arrival_rate: Quantity,
              fraction: float, label_delay: Quantity) -> SequentialCanaryResult:
        """Estimate a sequential canary decision budget under a degraded hypothesis.

        Parameters
        ----------
        p_base : float
            Baseline acceptance probability in the open interval (0, 1).
        p_degraded : float
            Degraded acceptance probability in the open interval (0, p_base).
        alpha : float
            False-hold probability target in the open interval (0, 1).
        beta : float
            Missed-degradation probability target in the open interval (0, 1); alpha + beta
            must be below one.
        arrival_rate : Quantity
            Positive eligible-task arrival rate in inverse time.
        fraction : float
            Candidate exposure fraction in (0, 1].
        label_delay : Quantity
            Nonnegative fixed delay between task admission and label availability.

        Returns
        -------
        SequentialCanaryResult
            Log-likelihood increments and thresholds, expected labeled-task count, candidate
            rate, admission/decision time in hours, pending labels, and expected excess
            failures.

        See Also
        --------
        mlsysim.physics.statistics.calc_sprt_boundaries : Set log-likelihood stopping boundaries.
        mlsysim.physics.statistics.calc_sprt_expected_samples : Estimate labels needed.

        Notes
        -----
        Equation: success_step = log(p_degraded/p_base); failure_step =
        log((1-p_degraded)/(1-p_base)); drift is their degraded-probability weighted mean.
        Expected samples = ``((1-beta)*upper + beta*lower)/drift``. Admission time is
        ``expected_samples/(arrival_rate*fraction)``.

        Assumptions: Independent Bernoulli verdicts, fixed simple hypotheses, steady task
        arrivals, and Wald's no-overshoot expected-stopping approximation.

        Excludes: Threshold overshoot corrections, correlated verdicts, time-varying acceptance,
        and queueing in the labeling service. No trial labels are generated by this solver.

        References
        ----------
        Derivation: Each verdict adds log evidence for degradation. Ignoring overshoot, a hold is
        about ``(1-beta)/alpha`` times as likely under degradation as under the baseline. For
        release the ratio is ``beta/(1-alpha)``. Their logs give the stopping boundaries. Divide
        mean terminal evidence by mean evidence per verdict for the label count. Add pending tasks
        to the label count. Multiply that total by the drop in acceptance for extra failures.

        Examples
        --------
        >>> from mlsysim import Q_
        >>> r = SequentialCanaryModel().solve(0.9, 0.8, 0.05, 0.1,
        ...     Q_(100,"1/hour"), 0.1, Q_(1,"hour"))
        >>> r.expected_samples > 0 and r.decision_time > r.admission_time
        True
        """
        success_inc, failure_inc = calc_sprt_increments(1 - p_degraded, 1 - p_base)
        # Orient the evidence so that failures push the test toward a hold.
        success_step, failure_step = -success_inc, -failure_inc
        upper, lower = calc_sprt_boundaries(alpha, beta)
        # Failure rates near zero lose digits in 1 - p, and the step inherits the loss.
        step_scale = upper / failure_step / ((1 - p_base) * failure_step)
        drift = p_degraded * success_step + (1 - p_degraded) * failure_step
        terminal = (1 - beta) * upper + beta * lower
        samples = calc_sprt_expected_samples(upper, lower, drift, 1 - beta)
        rate = (arrival_rate * fraction).to("1/hour")
        admission = (samples / rate).to("hour")
        gap = p_base - p_degraded
        pending = _ratio(rate * label_delay)
        full_pending = _ratio(arrival_rate * label_delay)
        return SequentialCanaryResult(
            upper=upper, lower=lower, failure_step=failure_step, success_step=success_step,
            drift=drift, terminal=terminal, expected_samples=samples,
            failures_to_hold=ceil_count(upper / failure_step, scale=step_scale), candidate_rate=rate,
            admission_time=admission, decision_time=(admission + label_delay).to("hour"),
            pending=pending, excess_failures=(samples + pending) * gap, full_pending=full_pending,
            full_excess_failures=(samples + full_pending) * gap, exposure_share=fraction)
