"""What does it cost to resume an interrupted task?

Start with GroupCommitModel to see when a record becomes durable. SnapshotVolumeModel counts
checkpoint bytes. CheckpointTraceModel compares pauses with recovery time on the same crashes.
RetentionCostModel prices the data left in storage.
"""

from __future__ import annotations

from typing import Sequence

from ..results import (
    CheckpointTraceResult,
    GroupCommitResult,
    RetentionCostResult,
    SnapshotVolumeResult,
)
from .base import ForwardModel
from ...core.types import Quantity
from ...physics.reliability import (
    calc_checkpoint_stride,
    calc_group_commit_waits,
    calc_snapshot_write_volume,
)


class GroupCommitModel(ForwardModel):
    """
    Flush work per record and the waits at either end of a batch.

    **The question.** Does sharing a flush also shorten the wait for confirmation?

    The device writes a group together, so each record accounts for only a fraction of the
    flush work. Every writer still waits for the flush to finish. The first writer also waits
    while the group fills.

    **A worked case.** Four records share a 2 ms flush after a 1 ms collection timer.
    The device spends 0.5 ms per record. The first writer waits 3 ms and the last waits 2 ms.

    A busy device can queue a group behind earlier writes. Neither wait includes that delay.
    """
    requires = ()
    produces = GroupCommitResult

    def solve(self, batch_timer: Quantity, flush_time: Quantity, batch_size: int) -> GroupCommitResult:
        """Separate amortized flush work from the first and last record waits.

        Parameters
        ----------
        batch_timer : Quantity
            Nonnegative collection interval before the flush begins.
        flush_time : Quantity
            Nonnegative duration of one synchronous flush.
        batch_size : int
            Positive record count acknowledged by the flush.

        Returns
        -------
        GroupCommitResult
            Amortized work per record and first/last record waits,
            all time quantities.

        See Also
        --------
        mlsysim.physics.reliability.calc_group_commit_waits :
            Compute the amortized work and per-arrival waits.

        Notes
        -----
        Equation: Work per record = flush_time/batch_size; first wait = timer + flush;
        last wait = flush_time.

        Assumptions: One flush acknowledges the group. The waits describe arrivals
        at the start and end of collection. For a single record, use the wait that
        matches its arrival.

        Excludes: Queueing between groups, variable flush duration, and partial
        acknowledgments.

        References
        ----------
        Derivation: Divide the shared flush work among the acknowledged records. The
        first arrival waits for collection and flushing; the last arrival
        waits only for flushing, independent of that amortized work.

        Examples
        --------
        >>> from mlsysim.core.units import Q_
        >>> from mlsysim.solvers import GroupCommitModel
        >>> r = GroupCommitModel().solve(Q_(1, "ms"), Q_(2, "ms"), 4)
        >>> assert r.first_wait >= r.last_wait >= r.work_per_record
        """
        work, first, last = calc_group_commit_waits(batch_timer, flush_time, batch_size)
        return GroupCommitResult(work_per_record=work, first_wait=first, last_wait=last)


class SnapshotVolumeModel(ForwardModel):
    """
    Bytes written by full snapshots and incremental checkpoints.

    **The question.** How often does the storage device write the same state again?

    A full snapshot includes every earlier change. With steady growth, successive snapshots
    form an arithmetic sequence. A delta writes only the changes since the last save, so each
    delta has the same size.

    **A worked case.** Across 2 checkpoints below, full copies write 6 MB and deltas write 4
    MB.

    Only complete intervals count. A final partial interval needs a separate save if the last
    turn must survive. Deltas may also take longer to replay.
    """
    requires = ()
    produces = SnapshotVolumeResult

    def solve(self, turns: int, stride: int, state_growth: Quantity) -> SnapshotVolumeResult:
        """Compare full-snapshot and incremental-delta checkpoint write volume.

        Parameters
        ----------
        turns : int
            Nonnegative completed trajectory turns; must contain at least one stride.
        stride : int
            Positive checkpoint spacing in turns.
        state_growth : Quantity
            Positive added state bytes per turn.

        Returns
        -------
        SnapshotVolumeResult
            Checkpoint count, full and incremental byte totals, and
            their dimensionless ratio.

        See Also
        --------
        mlsysim.physics.reliability.calc_snapshot_write_volume :
            Sum full snapshots and incremental deltas.

        Notes
        -----
        Equation: N = floor(turns/stride); full = ``growth*stride*N*(N+1)/2``;
        delta = ``growth*stride*N``.

        Assumptions: State starts empty and grows by equal bytes every turn. Only
        complete strides are checkpointed; no final partial-stride save is added.

        Excludes: State deletion, compression, metadata, and checkpoint service
        time.

        References
        ----------
        Derivation: Full snapshots contain one, two, and then up to N strides of new
        state; summing this arithmetic progression gives ``N*(N+1)/2`` strides.
        Deltas contain one stride each, for N strides in total.

        Examples
        --------
        >>> from mlsysim.core.units import Q_
        >>> from mlsysim.solvers import SnapshotVolumeModel
        >>> r = SnapshotVolumeModel().solve(4, 2, Q_(1, "MB"))
        >>> assert r.full_bytes >= r.delta_bytes
        """
        n = turns // stride
        full, delta = calc_snapshot_write_volume(state_growth, stride, n)
        return SnapshotVolumeResult(checkpoints=n, full_bytes=full, delta_bytes=delta,
                                    ratio=float((full / delta).to("").magnitude))


class CheckpointTraceModel(ForwardModel):
    """
    Which checkpoint interval costs the least time on a given crash trace.

    **The question.** How much recovery work is worth avoiding with another pause?

    Try each interval on the same crashes. Pause at every scheduled save and at the end. Each
    crash costs a restore plus the work to rebuild turns since the last save. Add these costs
    to rank the intervals.

    **A worked case.** Over 8 turns, saving every turn costs 9 s. A stride of 2 costs 6 s
    because fewer pauses more than offset the cost of rebuilding 1 turn.

    Crash timing can favor a particular schedule. Young's approximation uses the average crash
    rate instead. It balances pauses against lost work for both logged replay and full
    reexecution.
    """
    requires = ()
    produces = CheckpointTraceResult

    def solve(self, turns: int, crashes: Sequence[int], strides: Sequence[int], pause: Quantity,
              restore: Quantity, rebuild_per_turn: Quantity,
              reexecute_per_turn: Quantity) -> CheckpointTraceResult:
        """Price checkpoint strides on a supplied crash trace.

        Parameters
        ----------
        turns : int
            Positive trajectory length in turns.
        crashes : sequence of int
            Nonempty crash positions in [0, turns], interpreted after the indicated turn.
        strides : sequence of int
            Nonempty positive checkpoint spacings to compare.
        pause : Quantity
            Positive pause to capture one checkpoint.
        restore : Quantity
            Nonnegative fixed restore time per crash.
        rebuild_per_turn : Quantity
            Positive time to rebuild one lost turn from a log.
        reexecute_per_turn : Quantity
            Positive time to re-execute one lost turn without the log.

        Returns
        -------
        CheckpointTraceResult
            Per-stride pause/recovery/total seconds and lost-turn counts,
            cheapest candidate, and continuous balance strides in turns.

        See Also
        --------
        mlsysim.physics.reliability.calc_checkpoint_stride :
            Compute the continuous pause/rework balance.

        Notes
        -----
        Equation: A crash after the final checkpoint loses no turns. At each
        earlier crash c, lost turns for stride k = c mod k. Total time equals
        ``checkpoint_count*pause`` + ``crash_count*restore`` + ``lost_turns*rebuild``.
        Continuous balance stride = ``sqrt(2*pause/(crash_rate*turn_cost))``.
        The factor of two comes from assuming a crash falls halfway between saves
        on average, so only half an interval of work needs rebuilding.

        Assumptions: Every candidate sees the same trace; capture occurs at stride
        multiples and at the final turn. The balance uses crashes/turns as a rate.

        Excludes: Failures during checkpoint or recovery, checkpoint corruption,
        and a probabilistic guarantee about future traces.

        References
        ----------
        Young (1974), "A first order approximation to the optimum checkpoint interval."
        https://doi.org/10.1145/361147.361115 (bibliography key: young1974).
        The continuous balance minimizes pause/k + ``crash_rate*turn_cost*k/2``.

        Derivation: Count every scheduled pause, fixed restore, and rebuilt turn on the
        supplied trace. For the continuous comparison, minimizing pause/k +
        ``crash_rate*turn_cost*k/2`` gives the square-root balance; this is a
        separate expected-loss approximation, not the discrete trace optimum.

        Examples
        --------
        >>> from mlsysim.core.units import Q_
        >>> from mlsysim.solvers import CheckpointTraceModel
        >>> r = CheckpointTraceModel().solve(8, [3], [1, 2], Q_(1, "s"),
        ...     Q_(1, "s"), Q_(1, "s"), Q_(2, "s"))
        >>> assert r.best_stride in r.total_time
        """
        checkpoints, lost, capture, recovery, total = {}, {}, {}, {}, {}
        for k in strides:
            # A final save also covers an incomplete stride. Count it only once.
            marks = set(range(k, turns + 1, k)) | {turns}
            checkpoints[k] = len(marks)
            lost[k] = tuple(0 if c == turns else c % k for c in crashes)
            capture[k] = (len(marks) * pause).to("second")
            recovery[k] = (len(crashes) * restore + sum(lost[k]) * rebuild_per_turn).to("second")
            total[k] = (capture[k] + recovery[k]).to("second")
        best = min(strides, key=lambda k: total[k].m_as("second"))
        every = (turns * pause + len(crashes) * restore).to("second")
        rate = len(crashes) / turns
        logged = calc_checkpoint_stride(pause, rate, rebuild_per_turn)
        reexec = calc_checkpoint_stride(pause, rate, reexecute_per_turn)
        return CheckpointTraceResult(
            checkpoints=checkpoints, lost_turns=lost, capture_time=capture, recovery_time=recovery,
            total_time=total, best_stride=best, every_turn_time=every, crash_rate=rate,
            stride_logged=logged, stride_reexecuted=reexec, stride_gain=logged / reexec,
        )


class RetentionCostModel(ForwardModel):
    """
    Storage cost of keeping a task log and a workspace snapshot.

    **The question.** How much does recovery data add to the price of an attempt?

    Each turn adds a record header and its contents. The workspace snapshot enters the bill
    only once. Multiply their combined size by the storage rate and retention time, then
    compare the bill with the attempt cost.

    **A worked case.** The small example below stores 6 bytes of log data and 9 bytes in all.

    Retrieval charges can matter if operators replay tasks often. Only storage over the full
    period enters this bill.
    """
    requires = ()
    produces = RetentionCostResult

    def solve(self, turns: int, envelope: Quantity, payload: Quantity, workspace: Quantity,
              rate: Quantity, period: Quantity, attempt_cost: Quantity) -> RetentionCostResult:
        """Price recovery logs and one workspace snapshot over a retention period.

        Parameters
        ----------
        turns : int
            Nonnegative number of retained trajectory turns.
        envelope : Quantity
            Nonnegative metadata bytes per turn.
        payload : Quantity
            Nonnegative payload bytes per turn.
        workspace : Quantity
            Nonnegative bytes in one workspace snapshot; total retained bytes must be positive.
        rate : Quantity
            Nonnegative storage price in currency/(byte*time).
        period : Quantity
            Nonnegative retention duration.
        attempt_cost : Quantity
            Positive cost of one attempt, in currency.

        Returns
        -------
        RetentionCostResult
            Log and total bytes, USD cost quantities, and dimensionless
            cost and workspace shares.

        Notes
        -----
        Equation: Log bytes = ``turns*(envelope+payload)``; total = log + workspace;
        cost = ``total*rate*period``; attempt share = cost/attempt_cost.

        Assumptions: All retained bytes live for the full period at a uniform rate.
        One workspace snapshot accompanies the per-turn log.

        Excludes: Replication, retrieval charges, tier changes, and deletion
        overhead.

        References
        ----------
        Derivation: Add per-turn envelope and payload bytes across the trajectory, then
        add the single workspace snapshot. Byte-time times unit storage price
        gives the retention cost; divide by attempt cost to express its share.

        Examples
        --------
        >>> from mlsysim.core.units import Q_
        >>> from mlsysim.solvers import RetentionCostModel
        >>> r = RetentionCostModel().solve(2, Q_(1, "byte"), Q_(2, "byte"),
        ...     Q_(3, "byte"), Q_(1, "USD/GB/day"), Q_(1, "day"), Q_(1, "USD"))
        >>> assert r.total_bytes >= r.log_bytes
        """
        log = (turns * (envelope + payload)).to("byte")
        total = (log + workspace).to("byte")
        cost = (total * rate * period).to("USD")
        log_cost = (log * rate * period).to("USD")
        return RetentionCostResult(
            log_bytes=log, total_bytes=total, cost=cost, log_cost=log_cost,
            attempt_share=float((cost / attempt_cost).to("").magnitude),
            log_share=float((log_cost / attempt_cost).to("").magnitude),
            workspace_share=float((workspace / total).to("").magnitude),
        )


__all__ = ["GroupCommitModel", "SnapshotVolumeModel", "CheckpointTraceModel", "RetentionCostModel"]
