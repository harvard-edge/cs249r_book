"""Whether training can feed the accelerator a batch on every step.

Start with ``DataModel``. Divide the bytes needed for a batch by the time the accelerator
takes to train on it. Compare that demand with the slowest link on the way from storage.
Then use ``TransformationModel`` to check whether the CPU can turn those bytes into
samples fast enough. A fast disk alone cannot keep a slow image decoder ahead of training.
"""

from __future__ import annotations


from ..results import (
    DataResult,
    TransformationResult,
)
from ...core.units import Q_
from ...core.types import Quantity
from ...hardware.types import HardwareNode
from .base import ForwardModel
from mlsysim.core._rounding import at_most

class DataModel(ForwardModel):
    """
    The slowest input link and how much bandwidth it has to spare.

    **The question.** Can the next batch arrive as fast as training consumes it?

    **The method.** Each byte passes through storage and the interconnect. A faster
    link can finish its part early, but the slower one sets the sustained rate.
    Subtract demand from that rate. A negative margin means a buffer will eventually
    empty even if it starts full.

    **A worked case.** At 1 GB/s of demand, storage sets the H100 profile's limit
    at 7 GB/s. That leaves 6 GB/s to spare. These are input rates. The accelerator
    reads its own memory over a different path.

    Only positive rates enter the comparison. If neither rate is available, the stall
    flag signals missing capacity information. Other jobs sharing storage can reduce
    the rate available to this job.

    Literature Source:

    1. Janapa Reddi et al. (2025), "Machine Learning Systems," Chapter 4 (Data Engineering).
    2. Beitzel et al. (2024), "The Data Wall: Scaling Laws for Data Ingestion in AI."
    3. Mohan et al. (2022), "Analyzing and Mitigating Data Bottlenecks in Deep Learning Training."
    """
    requires = ("workload_data_rate", "hardware")
    produces = DataResult

    def solve(self, workload_data_rate: Quantity, hardware: HardwareNode) -> DataResult:
        """Compare ingestion demand with the slowest specified data path.

        Parameters
        ----------
        workload_data_rate : Quantity
            Nonnegative required ingestion bandwidth, convertible to GB/s.
        hardware : HardwareNode
            Hardware entry with optional storage and I/O bandwidth specifications.

        Returns
        -------
        DataResult
            Demand, supply, and margin in GB/s; utilization is demand/supply.
            With known supply, ``is_stalled`` means demand exceeds supply. With no positive path,
            the bottleneck is ``Unknown``, supply is zero and utilization is infinite. The flag is
            then true even at zero demand.

        Notes
        -----
        Equation: supply = min(positive specified storage and I/O bandwidths);
        utilization = demand/supply and margin = supply - demand.

        Assumptions: each specified path carries the same steady-state byte stream.
        An absent or nonpositive path is omitted rather than treated as a zero-rate
        physical link. If all paths are absent, capacity is unknown.

        Excludes: CPU transformations, buffering, burstiness, cache reuse, and
        concurrent clients. The stall flag alone does not predict elapsed time.

        References
        ----------
        Derivation: conservation of the same byte stream across serial stages makes
        the smallest stage bandwidth the sustainable pipeline supply.

        Examples
        --------
        >>> from mlsysim import Hardware, Q_
        >>> result = DataModel().solve(Q_("1 MB/s"), Hardware.Cloud.H100)
        >>> result.margin == result.supply_bw - result.demand_bw
        True
        """
        storage_bw = getattr(hardware.storage, 'bandwidth', None) if hardware.storage else None
        io_bw = getattr(hardware.interconnect, 'bandwidth', None) if hardware.interconnect else None

        # The pipeline is limited by the slowest modeled data path. If a
        # subsystem is absent from the hardware spec, do not treat it as a
        # physical 0 GB/s link; use the paths that are actually described.
        available_paths = []
        if storage_bw is not None and storage_bw.to("GB/s").magnitude > 0:
            available_paths.append(("Storage", storage_bw.to("GB/s")))
        if io_bw is not None and io_bw.to("GB/s").magnitude > 0:
            available_paths.append(("Interconnect", io_bw.to("GB/s")))

        if available_paths:
            bottleneck, supply_bw = min(available_paths, key=lambda item: item[1].magnitude)
        else:
            bottleneck, supply_bw = "Unknown", Q_("0 GB/s")
        demand_bw = workload_data_rate.to("GB/s")

        # This ratio measures load on the link. It can exceed capacity.
        utilization = (demand_bw / supply_bw).magnitude if supply_bw.magnitude > 0 else float('inf')
        is_stalled = not at_most(utilization, 1.0)

        return DataResult(
            is_stalled=is_stalled,
            utilization=utilization,
            demand_bw=demand_bw,
            supply_bw=supply_bw,
            bottleneck=bottleneck,
            margin=(supply_bw - demand_bw).to("GB/s"),
        )

class TransformationModel(ForwardModel):
    """
    CPU preparation time and the fraction of each step the accelerator stays busy.

    **The question.** Can the CPU finish the next batch while the accelerator trains
    on this one?

    **The method.** Divide the bytes in a batch by the combined rate of the CPU
    workers. Once the pipeline fills, the slower stage sets the time between batches.
    The accelerator stays busy for its own step time divided by that interval.

    **A worked case.** With 2 samples of 1 MB each and a CPU rate of 1 MB/s, preparation
    takes 2 s. An accelerator that finishes in 1 s stays busy 50% of the time. Making
    the accelerator faster alone would leave the batch rate unchanged.

    This assumes the next batch has somewhere to wait. Without prefetch, the stages
    run in sequence and their times add.

    Literature Source:

    1. Mohan et al. (2022), "Analyzing and Mitigating Data Bottlenecks in
       Deep Learning Training."
    2. Murray et al. (2021), "tf.data: A Machine Learning Data Processing
       Framework." (Pipeline stall analysis.)
    3. NVIDIA DALI Documentation (2024). (GPU-accelerated preprocessing.)
    """
    requires = ("batch_size", "sample_size_bytes", "cpu_throughput", "accelerator_step_time")
    produces = TransformationResult

    def solve(self, batch_size: int, sample_size_bytes: Quantity,
              cpu_throughput: Quantity, accelerator_step_time: Quantity) -> TransformationResult:
        """Compare batch preprocessing time with accelerator step time.

        Parameters
        ----------
        batch_size : int
            Positive number of samples in one batch.
        sample_size_bytes : Quantity
            Nonnegative encoded or transformed byte size per sample, as appropriate
            for the supplied CPU throughput measurement.
        cpu_throughput : Quantity
            Positive aggregate preprocessing throughput, convertible to byte/s.
        accelerator_step_time : Quantity
            Positive time for the accelerator to process that same batch.

        Returns
        -------
        TransformationResult
            Preprocessing and accelerator times in ms, bottleneck flag, dimensionless
            utilization, and slowdown relative to the accelerator alone.

        Notes
        -----
        Equation: T_cpu = batch_size * sample_size_bytes / cpu_throughput;
        T_step = max(T_cpu, T_accelerator), utilization = T_accelerator/T_step.

        Assumptions: steady-state prefetch perfectly overlaps the CPU and accelerator
        stages; CPU throughput is already aggregate across its workers.

        Excludes: pipeline fill/drain, transfer latency, storage stalls, and
        contention. The maximum describes overlap, not serial execution.

        References
        ----------
        Derivation: byte volume divided by byte rate gives stage service time;
        the slower of two fully overlapped stages determines steady-state cadence.

        Examples
        --------
        >>> from mlsysim import Q_
        >>> result = TransformationModel().solve(2, Q_("1 MB"), Q_("1 MB/s"), Q_("1 s"))
        >>> result.accelerator_utilization == 0.5
        True
        """
        # T_transform = (B × S_sample) / C_throughput
        batch_data = batch_size * sample_size_bytes.to("byte")
        transform_time = (batch_data / cpu_throughput.to("byte/s")).to("ms")

        accel_time = accelerator_step_time.to("ms")
        is_bottleneck = transform_time.magnitude > accel_time.magnitude

        # Accelerator utilization: fraction of time the accelerator is active.
        # Assumes perfect pipelining (prefetch overlaps CPU work with the
        # accelerator step), so the steady-state step time is the max of the two
        # stages, not their sum.
        total_step_time = max(transform_time.magnitude, accel_time.magnitude)
        accelerator_utilization = accel_time.magnitude / total_step_time if total_step_time > 0 else 0.0

        return TransformationResult(
            transform_time=transform_time,
            accelerator_step_time=accel_time,
            is_bottleneck=is_bottleneck,
            accelerator_utilization=accelerator_utilization,
            slowdown_factor=total_step_time / accel_time.magnitude if accel_time.magnitude > 0 else float('inf'),
        )

__all__ = [
    "DataModel",
    "TransformationModel",
]
