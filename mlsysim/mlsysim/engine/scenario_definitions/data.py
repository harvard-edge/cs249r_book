"""How training data moves, what it costs, and which examples earn their place.

Start with ``DataStallScenario``. A batch must arrive before the accelerator can use it.
The storage, cache, decoding and prefetch cases trace that wait back to its source.
Checkpoint and billing cases follow the bytes that leave the training job.

The labeling and selection cases compare what a smaller dataset saves with the work of
choosing it. Corpus cases distinguish new tokens from repeated work. The final cases
follow generated attempts through verification, admission and selection for training.
"""

from __future__ import annotations
from typing import Any, Dict, List, Optional, Tuple
from ...core.types import Quantity
from ...core.units import Q_
from ...hardware.types import HardwareNode
from ...models.types import Workload
from ...systems.types import Fleet
from .base import BaseScenario
from mlsysim.core._rounding import ceil_count


class StorageFootprintScenario(BaseScenario):
    """A training job saves enough state to restart after a failure.

    Frequent saves reduce lost work after a crash. Compare bytes written and bytes kept in
    ``result``. Discarded saves still cross the storage link.

    Notes
    -----
    Equation: checkpoint bytes = parameters × bytes of restart state per parameter.

    Assumptions: Every save covers the same state.

    Excludes: Incremental saves and compression.

    References
    ----------
    Derivation: ``StorageFootprintModel`` computes checkpoint traffic and retained storage in bytes.
    Every save adds traffic. The archive holds the retained saves, compressed source and corpus.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.Gpt3StorageFootprint
    >>> type(case.result).__name__
    'StorageFootprintResult'
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    workload: Workload
    bytes_per_param: Quantity  # bytes of restart state per parameter
    corpus_bytes: Quantity  # bytes read per epoch
    source_bytes: Quantity  # the compressed source kept for lineage
    run_duration: Quantity
    save_interval: Quantity  # time between checkpoint writes
    shard_bytes: Quantity  # target bytes per file
    archive_every: int = 100  # keep every Nth checkpoint (and the final one)

    @property
    def result(self):
        """Checkpoint traffic and retained storage in bytes.

        Equation: checkpoint bytes = parameters × bytes of restart state per parameter.
        """
        from ..solvers import StorageFootprintModel

        return StorageFootprintModel().solve(
            self.workload.parameters,
            self.bytes_per_param,
            self.corpus_bytes,
            self.source_bytes,
            self.run_duration,
            self.save_interval,
            self.shard_bytes,
            self.archive_every,
        )


class TieredCheckpointScenario(BaseScenario):
    """Training nodes save locally while a shared store copies their checkpoints.

    The local write sets the pause in ``result``. Adding nodes shrinks each local write but leaves
    the shared store just as many bytes to copy.

    Notes
    -----
    Equation: local pause = checkpoint bytes / (nodes × local write rate).

    Assumptions: Nodes write equal shares in parallel.

    Excludes: Uneven shards and competing writers.

    References
    ----------
    Derivation: ``TieredCheckpointModel`` computes foreground pause and background copy time in
    seconds. Divide the whole checkpoint by durable bandwidth for the background copy.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.Gpt3TieredCheckpoint2K
    >>> type(case.result).__name__
    'TieredCheckpointResult'
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    workload: Workload
    bytes_per_param: Quantity  # restart state bytes per model parameter
    fleet: Fleet
    local_bandwidth: Quantity  # per node
    durable_bandwidth: Quantity  # aggregate, shared by every node
    save_interval: Quantity  # time between checkpoint writes

    @property
    def result(self):
        """Foreground pause and background copy time in seconds.

        Equation: local pause = checkpoint bytes / (nodes × local write rate).
        """
        from ...physics.quantities import memory_from_params
        from ..solvers import TieredCheckpointModel

        return TieredCheckpointModel().solve(
            memory_from_params(self.workload.parameters, self.bytes_per_param),
            self.fleet.count,
            self.local_bandwidth,
            self.durable_bandwidth,
            self.save_interval,
        )


class CheckpointStormScenario(BaseScenario):
    """Replicas save identical training state at the same time.

    Keeping separate copies consumes shared bandwidth. Use ``result`` to compare completion times
    with a single writer. Parallel writers cannot shorten a transfer through a saturated link.

    Notes
    -----
    Equation: write time = replicas × checkpoint bytes / ingest rate.

    Assumptions: Every replica writes a complete copy.

    Excludes: Deduplication and independent links.

    References
    ----------
    Derivation: ``CheckpointStormModel`` computes shared write time in seconds and slowdown factor.
    Each replica adds another full checkpoint to the same queue.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.Llama2_70BCheckpointStorm1K
    >>> type(case.result).__name__
    'CheckpointStormResult'
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    workload: Workload
    bytes_per_param: Quantity  # restart state bytes per model parameter
    replicas: int
    ingest_bandwidth: Quantity  # shared write rate in bytes/s

    @property
    def result(self):
        """Shared write time in seconds and slowdown factor.

        Equation: write time = replicas × checkpoint bytes / ingest rate.
        """
        from ...physics.quantities import memory_from_params
        from ..solvers import CheckpointStormModel

        return CheckpointStormModel().solve(
            memory_from_params(self.workload.parameters, self.bytes_per_param), self.replicas, self.ingest_bandwidth
        )


class InputDemandScenario(BaseScenario):
    """Training workers need a fresh batch at each step.

    Shorter steps give storage less time to deliver the same bytes. Read ``result`` for average
    demand. Idle periods lower that average even if a busy step needs the same burst.

    Notes
    -----
    Equation: average rate = workers × batch bytes × busy fraction / step time.

    Assumptions: Workers consume distinct samples at equal rates.

    Excludes: Caching and synchronized bursts.

    References
    ----------
    Derivation: ``InputDemandModel`` computes average input bandwidth in bytes per unit of step
    time. Each busy worker reads its batch once per step.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.TextInputDemand2K
    >>> type(case.result).__name__
    'InputDemandResult'
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    consumers: int
    samples_per_step: int  # batch size per consumer
    bytes_per_sample: Quantity
    step_time: Quantity  # compute time per busy step
    busy_fraction: float = 1.0  # share of wall time spent computing

    @property
    def result(self):
        """Average input bandwidth in bytes per unit of step time.

        Equation: average rate = workers × batch bytes × busy fraction / step time.
        """
        from ..solvers import InputDemandModel

        return InputDemandModel().solve(
            self.consumers, self.samples_per_step, self.bytes_per_sample, self.step_time, self.busy_fraction
        )


class DataStallScenario(BaseScenario):
    """An accelerator computes on one batch while the host reads the next.

    Overlap hides only the shorter operation. Compare step times in ``result``, then read
    ``plateau`` for the most that faster arithmetic could buy.

    Notes
    -----
    Equation: serial time = compute + read, overlapped time = max(compute, read).

    Assumptions: Compute and I/O durations describe one batch. Throughput comparisons use ideal
    overlap and constant I/O time.

    Excludes: Startup delays, finite buffers and partial overlap.

    References
    ----------
    Derivation: ``DataStallModel`` computes batch times in the input time units and the fraction
    spent waiting. The next step needs both the current computation and the next batch to finish.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.OverlappedInputStall
    >>> type(case.result).__name__
    'DataStallResult'
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    compute_time: Quantity  # time to process a batch
    io_time: Quantity  # time to deliver a batch

    @property
    def result(self):
        """Step durations in the input time units and fractions spent waiting for data.

        Equation: serial time = compute + read, overlapped time = max(compute, read).
        """
        from ..solvers import DataStallModel

        return DataStallModel().solve(self.compute_time, self.io_time)

    def relative_throughput(self, compute_speedup: float) -> float:
        """Throughput multiple when only computation gets faster under full overlap.

        Equation: original overlapped step time / max(original compute time / speedup, read time).
        """
        return (
            (max(self.compute_time, self.io_time) / max(self.compute_time / compute_speedup, self.io_time))
            .to("")
            .magnitude
        )

    @property
    def plateau(self) -> float:
        """Maximum throughput multiple from faster computation alone.

        Equation: original overlapped step time / read time.
        """
        return (max(self.compute_time, self.io_time) / self.io_time).to("").magnitude


class PrefetchDepthScenario(BaseScenario):
    """A loader queues batches to cover an unusually slow read.

    Each ready batch buys another step of compute time. Compare queue depths in ``result`` with the
    memory bill, which uses the chosen safety depth even on faster tiers.

    Notes
    -----
    Equation: ready batches = ceiling(tail read time / compute time).

    Assumptions: Each consumer drains its own queue at a steady rate.

    Excludes: Consecutive slow reads and allocator overhead.

    References
    ----------
    Derivation: ``PrefetchDepthModel`` computes queue depths in batches and host memory in the batch
    size unit (MB in the example). Multiply the chosen depth by batch size and consumers per node.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.PrefetchDepthByTier
    >>> type(case.result).__name__
    'PrefetchDepthResult'
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    compute_time: Quantity  # time to process a batch
    tail_latencies: Dict[str, Quantity]  # slow read duration by storage tier
    batch_bytes: Quantity
    safety_depth: int  # batches reserved per consumer
    consumers_per_node: int

    @property
    def result(self):
        """Queue depths in batches and host memory in the batch size unit (MB in the example).

        Equation: ready batches = ceiling(tail read time / compute time).
        """
        from ..solvers import PrefetchDepthModel

        return PrefetchDepthModel().solve(
            self.compute_time, self.tail_latencies, self.batch_bytes, self.safety_depth, self.consumers_per_node
        )


class TieredCacheScenario(BaseScenario):
    """A fast cache serves some reads and a slower store serves the rest.

    A few misses can occupy most of the read time. Check ``hit`` for the assumed fraction and
    ``result`` for the effect on throughput. In HotTierCacheExample, 95% of reads hit, but a miss
    takes 100 times as long as a hit. The cache delivers only 16.8% of all-hit throughput.

    Notes
    -----
    Equation: mean time per byte = hit fraction × hit time per byte + miss fraction × miss time per
    byte.

    Assumptions: A stated hit fraction overrides capacity inference. Otherwise accesses are uniform
    over nonoverlapping corpus parts.

    Excludes: Capacity-derived hit fractions are not clipped here, and eviction policy or locality
    is not simulated.

    References
    ----------
    Derivation: ``TieredCacheModel`` computes relative read time and optional effective bandwidth in
    bytes per second. Average the time spent serving bytes before taking the reciprocal.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.HotTierCacheExample
    >>> round(case.hit, 4)
    0.95
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    hit_rate: Optional[float] = None  # explicit fraction of reads served locally
    hot_capacity: Optional[Quantity] = None  # bytes available for cached data
    corpus_parts: Optional[Dict[str, Quantity]] = None  # bytes per part for uniform sampling
    miss_penalty: Optional[float] = None  # miss / hit service time, when no bandwidths are given
    hot_bandwidth: Optional[Quantity] = None
    miss_bandwidth: Optional[Quantity] = None

    @property
    def hit(self) -> float:
        """Supplied hit fraction, or uniform-corpus capacity fraction when absent.

        Equation: use the supplied fraction if present, otherwise divide cache capacity by corpus
        size.
        """
        if self.hit_rate is not None:
            return self.hit_rate
        return (self.hot_capacity / self.corpus_bytes).to("").magnitude

    @property
    def corpus_bytes(self) -> Quantity:
        """Total size of all corpus parts in bytes.

        Equation: sum of the sizes of all corpus parts.
        """
        return sum(self.corpus_parts.values())

    @property
    def result(self):
        """Relative read time and optional effective bandwidth in bytes per second.

        Equation: mean time per byte = hit fraction × hit time per byte + miss fraction × miss time
        per byte.
        """
        from ..solvers import TieredCacheModel

        return TieredCacheModel().solve(self.hit, self.miss_penalty, self.hot_bandwidth, self.miss_bandwidth)


class HostIoCpuScenario(BaseScenario):
    """Storage devices compete for host CPU time.

    Even when the disks keep up, each request takes a little processor time. Compare paths in
    ``result`` to see how small differences accumulate across devices.

    Notes
    -----
    Equation: cores occupied = devices × requests per second per device × CPU seconds per request.

    Assumptions: Each request pays the same CPU cost on a given path.

    Excludes: Queueing and contention among cores.

    References
    ----------
    Derivation: ``HostIoCpuModel`` computes cPU demand in equivalent full-time cores by path. A core
    supplies a CPU second per second of wall time.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.GpuDirectStorageNodeCpu
    >>> type(case.result).__name__
    'HostIoCpuResult'
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    requests_per_device: float  # per second
    devices: int
    service_times: Dict[str, Quantity]  # CPU time per request by path

    @property
    def result(self):
        """CPU demand in equivalent full-time cores by path.

        Equation: cores occupied = devices × requests per second per device × CPU seconds per
        request.
        """
        from ..solvers import HostIoCpuModel

        return HostIoCpuModel().solve(self.devices * self.requests_per_device, self.service_times)


class ObjectStorageBillScenario(BaseScenario):
    """A training job keeps a dataset in object storage and reads it across a billing boundary.

    Rereading the same bytes adds transfer charges without increasing stored size. Compare the
    charges in ``result`` to see why the file count also matters.

    Notes
    -----
    Equation: egress cost = dataset bytes × complete reads × price per transferred byte.

    Assumptions: Only egress scales with the number of reads. Requests cover one pass over
    the files, and retrieval and restore costs cover one recovery.

    Excludes: Partial reads and negotiated discounts.

    References
    ----------
    Derivation: ``ObjectStorageBillModel`` computes storage, transfer, request and retrieval charges
    in USD. Charge capacity over time and transfers by the bytes that cross the boundary.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.ObjectStorage100TB
    >>> type(case.result).__name__
    'ObjectStorageBillResult'
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    dataset_bytes: Quantity
    storage_rate: Quantity  # rent per byte per unit time
    billing_period: Quantity
    egress_rate: Quantity  # price per byte transferred out
    reads: int  # complete dataset passes
    files: int
    request_fee: Quantity  # charge per group of requests
    requests_per_fee: int
    retrieval_rate: Quantity  # price per byte recovered

    @property
    def result(self):
        """Storage, transfer, request and retrieval charges in USD.

        Equation: egress cost = dataset bytes × complete reads × price per transferred byte.
        """
        from ..solvers import ObjectStorageBillModel

        return ObjectStorageBillModel().solve(
            self.dataset_bytes,
            self.storage_rate,
            self.billing_period,
            self.egress_rate,
            self.reads,
            self.files,
            self.request_fee,
            self.requests_per_fee,
            self.retrieval_rate,
        )


class StreamVsStageScenario(BaseScenario):
    """Training can stream every pass or copy the dataset locally before each run.

    A local copy adds storage rent but avoids repeated transfers. The crossover in ``result``
    depends on how many passes reuse the copy.

    Notes
    -----
    Equation: streamed bytes per run = epochs × dataset bytes, staged transfer = dataset bytes.

    Assumptions: Each run copies the dataset again. Local storage accrues rent all year,
    even between runs.

    Excludes: Partial caching and staging delays.

    References
    ----------
    Derivation: ``StreamVsStageModel`` computes annual costs in USD and break-even epoch count.
    Compare local rent with the transfer fees avoided after the first pass.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.VisionCorpusStreamVsStage
    >>> type(case.result).__name__
    'StreamVsStageResult'
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    dataset_bytes: Quantity
    epochs: int
    runs_per_year: int
    object_rate: Quantity  # remote storage rent per byte per unit time
    local_rate: Quantity  # local storage rent per byte per unit time
    egress_rate: Quantity  # price per byte transferred out
    year: Quantity  # billing duration for annual costs

    @property
    def result(self):
        """Annual costs in USD and break-even epoch count.

        Equation: streamed bytes per run = epochs × dataset bytes, staged transfer = dataset bytes.
        """
        from ..solvers import StreamVsStageModel

        return StreamVsStageModel().solve(
            self.dataset_bytes,
            self.epochs,
            self.runs_per_year,
            self.object_rate,
            self.local_rate,
            self.egress_rate,
            self.year,
        )


class UtilizationLossScenario(BaseScenario):
    """A rented fleet spends more of its time waiting.

    The hourly bill stays the same as useful work falls. Read ``result`` as the value of lost busy
    time, not an extra invoice.

    Notes
    -----
    Equation: lost value = fleet rental cost × drop in busy fraction.

    Assumptions: All devices rent at the same rate.

    Excludes: Catch-up runs and changes in power draw.

    References
    ----------
    Derivation: ``UtilizationLossModel`` computes rental value of idle time added over the interval
    in USD. Price the difference in busy device-hours at the rental rate.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.InputStallIdleCost1K
    >>> type(case.result).__name__
    'UtilizationLossResult'
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    fleet: Fleet
    device_hour_rate: Quantity  # USD per device-hour
    healthy_utilization: float
    degraded_utilization: float
    duration: Quantity

    @property
    def result(self):
        """Rental value of idle time added over the interval in USD.

        Equation: lost value = fleet rental cost × drop in busy fraction.
        """
        from ..solvers import UtilizationLossModel

        return UtilizationLossModel().solve(
            self.fleet.total_accelerators,
            self.device_hour_rate,
            self.healthy_utilization,
            self.degraded_utilization,
            self.duration,
        )


class SyntheticFootprintScenario(BaseScenario):
    """Generated samples carry a record of how they were made.

    The record takes space on disk, but verification reads only the samples. In ``result``, more
    checks increase traffic without increasing stored size.

    Notes
    -----
    Equation: stored bytes = payload + metadata. Verification reads = passes × payload bytes.

    Assumptions: Every check reads the entire payload and skips the provenance record.

    Excludes: Retries and extra copies of verified output.

    References
    ----------
    Derivation: ``SyntheticFootprintModel`` computes stored size and verification traffic in bytes.
    Total traffic adds the initial write to all payload reads.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.SyntheticDataProvenance
    >>> type(case.result).__name__
    'SyntheticFootprintResult'
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    payload_bytes: Quantity
    provenance_overhead: float  # metadata bytes as a fraction of payload
    verification_passes: int

    @property
    def result(self):
        """Stored size and verification traffic in bytes.

        Equation: stored bytes = payload + metadata. Verification reads = passes × payload bytes.
        """
        from ..solvers import SyntheticFootprintModel

        return SyntheticFootprintModel().solve(self.payload_bytes, self.provenance_overhead, self.verification_passes)


class ShardPackagingScenario(BaseScenario):
    """Small files are packed together for training.

    Larger shards mean fewer files to open but less freedom to fetch individual samples. Read
    ``files_per_shard`` as an average. The file system rating alone says nothing about the time
    spent opening files.

    Notes
    -----
    Equation: mean files per shard = input files / output shards.

    Assumptions: Every sample belongs to one shard. Files-per-shard is an average, not an integer
    packing guarantee.

    Excludes: Metadata overhead and the effect of shard size on throughput.

    References
    ----------
    Derivation: Divide the number of original files by the number of containers that now hold them.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.ImageFileMetadataMeltdown
    >>> round(case.files_per_shard, 4)
    4000.0
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    files: int
    shards: int
    rated_bandwidth: Quantity

    @property
    def files_per_shard(self) -> float:
        """Average small-file count represented by one shard.

        Equation: files / shards.
        """
        return self.files / self.shards


class CompressedReadScenario(BaseScenario):
    """CPU workers unpack compressed training data.

    A stronger codec lets the disk deliver more decoded bytes per second. Check ``decode_cores``
    before counting that gain. The host may need more cores just to keep up.

    Notes
    -----
    Equation: cores = compressed read rate × expansion factor / decoded rate per core.

    Assumptions: Compression ratios are uncompressed/compressed sizes. Decoder rates are per-core
    uncompressed output rates and scale linearly across cores.

    Excludes: Codec startup, load imbalance, memory contention, and quality changes are absent.

    References
    ----------
    Derivation: Compare supply and demand in decoded bytes per second.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.NodeStripeCodecs
    >>> type(case.output_bandwidth(next(iter(case.compression_ratios)))).__name__
    'Quantity'
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    read_bandwidth: Quantity
    compression_ratios: Dict[str, float]  # decoded bytes per stored byte
    decode_rates: Dict[str, Quantity]  # decoded output per core

    def output_bandwidth(self, codec: str) -> Quantity:
        """Decoded output in bytes per second at the compressed read rate.

        Equation: compressed read rate × expansion factor.
        """
        return self.read_bandwidth * self.compression_ratios[codec]

    def decode_cores(self, codec: str) -> float:
        """Ideal CPU-equivalent core demand to keep up with the decompressed stream.

        Equation: output byte rate / decoded byte rate per core.
        """
        return (self.output_bandwidth(codec) / self.decode_rates[codec]).to("").magnitude


class AlwaysOnDetectorTargetsScenario(BaseScenario):
    """A detector listens continuously on a small device.

    It needs to catch events without waking the device too often. Read the false wake limit together
    with its time horizon. These targets alone cannot establish whether a design meets them.

    Notes
    -----
    Equation: allowed false wake rate = allowed wakes / observation horizon.

    Assumptions: Targets are supplied product requirements. Memory and time budgets carry units.

    Excludes: A solver proving these targets are jointly achievable or an empirical validation of
    detection quality.

    References
    ----------
    Derivation: A wake count has meaning only over its specified interval.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.KeywordSpotterTargets
    >>> round(float(case.detection_target), 3)
    0.98
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    detection_target: float  # fraction of spoken wake words caught
    false_wake_budget: float  # expected false wakes per false_wake_horizon
    false_wake_horizon: Quantity  # period over which false wakes count
    response_limit: Quantity
    model_memory: Quantity  # always-on model-size budget
    preprocessing_memory: Quantity  # separate preprocessing-state budget
    data_budget: Quantity  # USD
    timeline: Quantity  # time available for development
    base_detection_rate: float  # an illustrative starting detection rate


class DataBudgetScenario(BaseScenario):
    """A team divides a data budget among competing expenses.

    Review draws from the same allocation as annotation. The ``labels`` count falls as review gets
    more expensive even when the quoted label price stays flat.

    Notes
    -----
    Equation: labels = labeling allocation / price including review.

    Assumptions: Shares and review overhead are supplied budget assumptions and the effective label
    price is positive.

    Excludes: Measured label quality, economies of scale, and integer rounding of purchased labels.

    References
    ----------
    Derivation: Apply the review surcharge to each label before dividing the allocation.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.KeywordSpotterDataBudget
    >>> round(float(case.effective_label_cost.to('USD').magnitude), 3)
    0.12
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    total: Quantity  # USD
    shares: Dict[str, float]  # fraction of the budget per category
    label_price: Quantity  # USD per label
    review_overhead: float  # review cost as a fraction of label price
    labeling_category: str = "labeling"

    def allocation(self, category: str) -> Quantity:
        """USD allocated to a named category, total budget times its fractional share.

        Equation: total budget × category share.
        """
        return self.total * self.shares[category]

    @property
    def effective_label_cost(self) -> Quantity:
        """USD per label including proportional review overhead.

        Equation: label price + label price × review fraction.
        """
        return self.label_price * (1 + self.review_overhead)

    @property
    def labels(self) -> float:
        """Affordable label count, labeling allocation divided by effective label cost.

        Equation: labeling allocation / reviewed label price.
        """
        return (self.allocation(self.labeling_category) / self.effective_label_cost).to("").magnitude


class LabelingVersusTrainingScenario(BaseScenario):
    """A vision project pays for both image labels and accelerator time.

    More accelerators shorten the run but leave total device-hours unchanged at constant throughput
    per device. The lower bound, ``ratio_low``, uses the higher rental price.

    Notes
    -----
    Equation: labeling multiple = labeling budget / (devices × training hours × hourly price).

    Assumptions: Accelerators sustain the same constant per-device sample rate and training volume
    is constant.

    Excludes: Scaling loss, retries, evaluation overhead, and changes in labeling quality.

    References
    ----------
    Derivation: Divide all example visits by the fleet rate to find elapsed hours.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.ImageNetLabelingVersusResNetRun
    >>> round(float(case.train_time.to('h').magnitude), 3)
    1.251
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    labeling_budget: Quantity  # USD
    dataset_examples: Quantity  # count
    epochs: int
    throughput_per_accelerator: Quantity  # count/second
    accelerators: int
    price_low: Quantity  # USD per accelerator-hour
    price_high: Quantity  # USD per accelerator-hour
    labeling_time_low: Optional[Quantity] = None  # calendar time the labeling takes, low
    labeling_time_high: Optional[Quantity] = None  # and high

    @property
    def train_time(self) -> Quantity:
        """Ideal training hours from epochs times examples divided by aggregate constant throughput.

        Equation: examples × epochs / (devices × examples per second per device).
        """
        return (self.dataset_examples * self.epochs / (self.accelerators * self.throughput_per_accelerator)).to("hour")

    @property
    def train_cost_low(self) -> Quantity:
        """Low-price training bill in USD for all occupied device-hours.

        Equation: device-hours × lower hourly price.
        """
        return (self.accelerators * self.train_time * self.price_low).to("USD")

    @property
    def train_cost_high(self) -> Quantity:
        """High-price training bill in USD for all occupied device-hours.

        Equation: device-hours × higher hourly price.
        """
        return (self.accelerators * self.train_time * self.price_high).to("USD")

    @property
    def ratio_low(self) -> float:
        """Lower bound on the labeling-to-training cost ratio.

        Equation: labeling budget / higher training bill.
        """
        return (self.labeling_budget / self.train_cost_high).to("").magnitude

    @property
    def ratio_high(self) -> float:
        """Upper bound on the labeling-to-training cost ratio.

        Equation: labeling budget / lower training bill.
        """
        return (self.labeling_budget / self.train_cost_low).to("").magnitude


class LabelGranularityScenario(BaseScenario):
    """An annotator outlines objects with boxes or marks every pixel.

    The mask grows with image area while boxes grow with object count. The ``mask_to_box_ratio``
    compares entries. It cannot tell how long an annotator needs.

    Notes
    -----
    Equation: entry ratio = image area in pixels / (boxes × coordinates per box).

    Assumptions: Images are rectangular and each pixel or coordinate contributes one label entry.

    Excludes: Different bit widths, compressed encodings, object-class metadata, and annotation
    time.

    References
    ----------
    Derivation: Count each pixel once and each box coordinate once.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.FullHdMaskVersusBoxes
    >>> round(float(case.mask_entries), 3)
    2073600.0
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    image_width: int
    image_height: int
    boxes: int
    coords_per_box: int

    @property
    def mask_entries(self) -> int:
        """Per-pixel label-entry count, image width times height.

        Equation: width × height.
        """
        return self.image_width * self.image_height

    @property
    def box_entries(self) -> int:
        """Coordinate-entry count for all boxes, boxes times coordinates per box.

        Equation: boxes × coordinates per box.
        """
        return self.boxes * self.coords_per_box

    @property
    def mask_to_box_ratio(self) -> float:
        """Mask entries per box coordinate, independent of labeling speed.

        Equation: pixels / box coordinates.
        """
        return self.mask_entries / self.box_entries


class LaborEffortScenario(BaseScenario):
    """Annotators label a collection by hand.

    Short tasks add up across the collection. The ``person_years`` estimate measures effort, so
    hiring more people can shorten the calendar schedule without reducing that number.

    Notes
    -----
    Equation: person-years = items × hours per item / productive hours per year.

    Assumptions: Per-item labeling time and productive hours per person-year are constant.

    Excludes: Learning curves, disagreement review, staffing queues, and calendar scheduling.

    References
    ----------
    Derivation: Sum labor before dividing it among workers.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.CityscapesMasksForMillionFrames
    >>> round(float(case.total_time.to('h').magnitude), 3)
    1500000.0
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    items: float
    time_per_item: Quantity  # labor per annotation
    work_year: Quantity  # working hours in one full-time person-year

    @property
    def total_time(self) -> Quantity:
        """Total labeling labor in hours, item count times constant time per item.

        Equation: items × time per item.
        """
        return (self.items * self.time_per_item).to("hour")

    @property
    def person_years(self) -> float:
        """Labeling effort in full-time person-years.

        Equation: total hours / working hours per year.
        """
        return (self.total_time / self.work_year).to("").magnitude


class ActiveLearningBudgetScenario(BaseScenario):
    """An annotation project can pay for labels or score candidates to decide which ones to label.

    Reserving more money for scoring grows ``candidate_pool`` but shrinks ``affordable_labels``.
    Compare ``active_total_low`` and ``active_total_high`` separately. Both charge for scoring the
    entire pool.

    Notes
    -----
    Equation: affordable labels = (budget − scoring reserve) / label price.

    Assumptions: Required label counts are stipulated for the target quality and unit prices remain
    constant.

    Excludes: Predicting an acquisition strategy's accuracy or discovering the required label count
    empirically.

    References
    ----------
    Derivation: Full-pool comparisons charge every candidate even if few receive labels.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.ActiveLearningTenMillionPool
    >>> round(float(case.random_label_cost.to('USD').magnitude), 3)
    500000.0
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    pool: float
    label_budget: Quantity  # USD for scoring and labels
    label_price: Quantity  # USD per label
    scoring_price: Quantity  # USD per candidate
    random_labels_needed: float
    active_labels_low: float  # lower estimate of labels needed at target quality
    active_labels_high: float  # upper estimate at the same quality
    compute_share: float  # fraction reserved for scoring
    baseline_accuracy: float
    target_accuracy: float

    @property
    def random_label_cost(self) -> Quantity:
        """USD needed for the assumed random-sampling label count.

        Equation: random labels × unit price.
        """
        return self.random_labels_needed * self.label_price

    @property
    def active_label_cost_low(self) -> Quantity:
        """USD needed for the lower stipulated active-learning label count.

        Equation: lower label count × unit price.
        """
        return self.active_labels_low * self.label_price

    @property
    def active_label_cost_high(self) -> Quantity:
        """USD needed for the upper stipulated active-learning label count.

        Equation: higher label count × unit price.
        """
        return self.active_labels_high * self.label_price

    @property
    def full_pool_scoring_cost(self) -> Quantity:
        """USD charged to score every candidate in the full pool once.

        Equation: candidates × scoring price per candidate.
        """
        return self.pool * self.scoring_price

    @property
    def active_total_low(self) -> Quantity:
        """USD for full-pool scoring plus the lower active-label requirement.

        Equation: full scoring bill + lower labeling bill.
        """
        return self.full_pool_scoring_cost + self.active_label_cost_low

    @property
    def active_total_high(self) -> Quantity:
        """USD for full-pool scoring plus the upper active-label requirement.

        Equation: full scoring bill + higher labeling bill.
        """
        return self.full_pool_scoring_cost + self.active_label_cost_high

    @property
    def compute_budget(self) -> Quantity:
        """USD allocated to candidate scoring by the compute share.

        Equation: budget × scoring share.
        """
        return self.label_budget * self.compute_share

    @property
    def candidate_pool(self) -> float:
        """Candidates that the scoring budget can process at the constant per-candidate price.

        Equation: scoring budget / cost per candidate.
        """
        return (self.compute_budget / self.scoring_price).to("").magnitude

    @property
    def affordable_labels(self) -> float:
        """Label count the remaining budget buys, including fractional labels.

        Equation: (budget − scoring reserve) / label price.
        """
        return ((self.label_budget - self.compute_budget) / self.label_price).to("").magnitude


class BatchVersusStreamingIngestScenario(BaseScenario):
    """Events can be processed as they arrive or in an hourly batch.

    A shorter batch window saves core-hours but raises the rate each core must sustain. Compare
    ``cost_ratio`` with ``batch_per_core``. Redundant streaming cores cost money even when only
    primaries carry the traffic.

    Notes
    -----
    Equation: cost ratio = daily streaming core-hours / daily batch core-hours.

    Assumptions: A batch drains one hour of arrivals inside each batch window. Streaming redundancy
    is already included in reserved core count.

    Excludes: Traffic bursts, queue latency, storage I/O bottlenecks, and scheduling overhead.

    References
    ----------
    Derivation: At a common hourly price only occupied core-hours matter.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.MillionEventBatchVersusStreaming
    >>> round(float(case.throughput.to('GB/s').magnitude), 3)
    1.0
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    event_rate: Quantity  # events per second
    event_size: Quantity
    stream_cores: int
    stream_hours_per_day: Quantity
    batch_cores: int
    batch_window: Quantity  # time to process an hour of arrivals
    core_hour_price: Quantity  # USD per core-hour
    redundancy_factor: int = 1  # total cores per primary

    @property
    def throughput(self) -> Quantity:
        """Incoming data rate in GB/s, event rate times bytes per event.

        Equation: events per second × bytes per event.
        """
        return (self.event_rate * self.event_size).to("GB/s")

    @property
    def hourly_data(self) -> Quantity:
        """Data arriving in one clock hour, expressed in TB.

        Equation: incoming rate × one hour.
        """
        return (self.throughput * Q_(1, "hour")).to("TB")

    @property
    def stream_core_hours_per_day(self) -> float:
        """Reserved streaming core-hours per day, including redundant cores already in the count.

        Equation: all reserved cores × daily operating hours.
        """
        return self.stream_cores * self.stream_hours_per_day.to("hour").magnitude

    @property
    def stream_cost_per_day(self) -> Quantity:
        """Daily streaming bill in USD from reserved core-hours and price.

        Equation: streaming core-hours × hourly price.
        """
        return (self.stream_core_hours_per_day * Q_(1, "hour") * self.core_hour_price).to("USD")

    @property
    def batch_core_hours_per_day(self) -> float:
        """Daily batch core-hours when one batch runs in every clock hour.

        Equation: batch cores × hours per batch × hourly batches per day.
        """
        hours_per_day = Q_(1, "day").to("hour").magnitude
        return self.batch_cores * self.batch_window.to("hour").magnitude * hours_per_day

    @property
    def batch_cost_per_day(self) -> Quantity:
        """Daily batch bill in USD from its occupied core-hours.

        Equation: batch core-hours × hourly price.
        """
        return (self.batch_core_hours_per_day * Q_(1, "hour") * self.core_hour_price).to("USD")

    @property
    def cost_ratio(self) -> float:
        """Streaming bill divided by batch bill, a dimensionless cost ratio.

        Equation: daily streaming bill / daily batch bill.
        """
        return (self.stream_cost_per_day / self.batch_cost_per_day).to("").magnitude

    @property
    def stream_primary_cores(self) -> int:
        """Primary streaming cores after integer division by the redundancy factor.

        Equation: round down total cores / cores per primary.
        """
        return self.stream_cores // self.redundancy_factor

    @property
    def stream_per_core(self) -> Quantity:
        """Incoming MB/s per primary streaming core, assuming equal traffic partitioning.

        Equation: incoming rate / primary cores.
        """
        return (self.throughput / self.stream_primary_cores).to("MB/s")

    @property
    def batch_aggregate(self) -> Quantity:
        """GB/s needed to drain one hour's arrivals inside the batch window.

        Equation: hourly arrivals in bytes / batch window.
        """
        return (self.hourly_data / self.batch_window).to("GB/s")

    @property
    def batch_per_core(self) -> Quantity:
        """Batch decode rate in MB/s per core under equal work partitioning.

        Equation: aggregate batch rate / batch cores.
        """
        return (self.batch_aggregate / self.batch_cores).to("MB/s")


class DesignTradeoffScenario(BaseScenario):
    """A designer changes a single setting to improve quality.

    Read ``ratio`` for the cost multiple under proportional pricing. The range of quality gains is
    an input, so doubling spending need not double quality.

    Notes
    -----
    Equation: cost multiple = alternative setting / baseline setting.

    Assumptions: The scenario stipulates proportional cost scaling and a nonzero baseline.
    Quality-gain ranges are supplied.

    Excludes: A fitted cost curve or a calculation establishing the quality gains.

    References
    ----------
    Derivation: A common cost per unit cancels in the ratio.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.KeywordSpotterSampleRateChoice
    >>> round(float(case.ratio), 3)
    2.0
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    baseline: float
    alternative: float
    gain_low: float  # lower fractional quality gain
    gain_high: float  # upper fractional quality gain

    @property
    def ratio(self) -> float:
        """Alternative knob value divided by baseline, the assumed cost-scaling factor.

        Equation: alternative setting / baseline setting.
        """
        return self.alternative / self.baseline


class AcceleratorInputFeedScenario(BaseScenario):
    """A host must keep a group of accelerators supplied with samples.

    Decoding expands each sample. Compare encoded ``demand`` with storage bandwidth and decoded
    demand with interconnect bandwidth when decoding happens between the links. Either link can
    starve the accelerators.

    Notes
    -----
    Equation: required bandwidth = devices × samples per second per device × bytes per sample.

    Assumptions: Forward work and training multiplier define the arithmetic estimate. Rates and
    encoded/decoded sample sizes refer to the same workload.

    Excludes: Host-contention scaling, asynchronous pipeline transients, and automatic enforcement
    of the optional host decode cap.

    References
    ----------
    Derivation: ``DataModel`` compares a single byte rate with both links. Use ``feeding_loss``
    when both carry the same representation.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.ResNet50A100InputFeed
    >>> round(float(case.training_flops_per_sample.to('flop').magnitude), 3)
    24600000000.0
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    workload: Workload
    hardware: HardwareNode
    sustained_rate: Quantity  # samples per second per accelerator
    # The arithmetic ceiling can be evaluated without a storage path.
    encoded_sample: Optional[Quantity] = None  # bytes per sample as stored
    decoded_sample: Optional[Quantity] = None  # bytes per sample after decode
    supply: Any = None  # StorageSubsystem that feeds the accelerators
    training_flops_factor: float = 3.0  # training work relative to a forward pass
    accelerators: int = 1
    worker_rate: Optional[Quantity] = None  # samples per second per loader worker
    host_decode_cap: Optional[Quantity] = None  # samples per second the whole host can decode
    host_workers: Optional[int] = None  # loader workers per accelerator

    @property
    def host_supply(self) -> Quantity:
        """Host-decoded samples per second from worker count times per-worker throughput.

        Equation: workers per device × samples per second per worker.
        """
        return (self.host_workers * self.worker_rate).to("count/second")

    @property
    def busy_fraction(self) -> float:
        """Accelerator busy fraction limited by host supply, capped at one.

        Equation: host supply / device demand, capped at one.
        """
        return min(1.0, (self.host_supply / self.sustained_rate).to("").magnitude)

    @property
    def training_flops_per_sample(self) -> Quantity:
        """Training work in FLOPs per sample, forward work times the training multiplier.

        Equation: forward FLOPs × training multiplier.
        """
        return (self.workload.inference_flops * self.training_flops_factor).to("flop")

    @property
    def ceiling_rate(self) -> Quantity:
        """Samples per second at peak arithmetic throughput for one accelerator.

        Equation: peak FLOPs per second / training FLOPs per sample.
        """
        return (self.hardware.compute.peak_flops / self.training_flops_per_sample).to("count/second")

    @property
    def sustained_fraction(self) -> float:
        """Fraction of peak sample throughput sustained by a device.

        Equation: sustained sample rate / peak sample rate.
        """
        return (self.sustained_rate / self.ceiling_rate).to("").magnitude

    @property
    def achieved_flops(self) -> Quantity:
        """Useful training arithmetic rate in TFLOP/s at the supplied sample throughput.

        Equation: samples per second × training FLOPs per sample.
        """
        return (self.sustained_rate * self.training_flops_per_sample / Q_(1, "count")).to("TFLOP/s")

    @property
    def ceiling_gap(self) -> float:
        """Arithmetic ceiling divided by sustained throughput, a dimensionless gap factor.

        Equation: peak sample rate / sustained sample rate.
        """
        return 1 / self.sustained_fraction

    @property
    def total_rate(self) -> Quantity:
        """Aggregate sustained samples per second for the accelerator count.

        Equation: devices × sustained rate per device.
        """
        return (self.accelerators * self.sustained_rate).to("count/second")

    def demand(self, decoded: bool = False, rate: Optional[Quantity] = None) -> Quantity:
        """Fleet demand in MB/s at the sustained per-device rate unless a rate is supplied.

        Equation: devices × chosen per-device rate × bytes per sample before or after decoding.
        """
        per = self.sustained_rate if rate is None else rate
        size = self.decoded_sample if decoded else self.encoded_sample
        return (self.accelerators * per * size / Q_(1, "count")).to("MB/s")

    @property
    def ceiling_demand(self) -> Quantity:
        """Required encoded bandwidth in MB/s if every accelerator reached the arithmetic ceiling.

        Equation: devices × peak sample rate × encoded bytes per sample.
        """
        return self.demand(rate=self.ceiling_rate)

    @property
    def decode_expansion(self) -> float:
        """Decoded sample bytes divided by encoded sample bytes, a dimensionless expansion factor.

        Equation: decoded bytes / encoded bytes.
        """
        return (self.decoded_sample / self.encoded_sample).to("").magnitude

    def feeding_loss(self, decoded: bool = False) -> float:
        """Fraction of throughput lost when both links carry encoded or both carry decoded data.

        Equation: unmet demand / demand, with the slower of storage and interconnect setting supply.
        """
        from ..solvers import DataModel

        node = self.hardware.model_copy(update={"storage": self.supply})
        r = DataModel().solve(self.demand(decoded), node)
        return 1.0 - 1.0 / max(r.utilization, 1.0)

    @property
    def supplied_fraction(self) -> float:
        """Fraction of encoded sustained demand delivered by storage, capped at one.

        Equation: storage bandwidth / sustained encoded demand, capped at one.
        """
        return min((self.supply.bandwidth / self.demand()).to("").magnitude, 1.0)

    def samples_supplied(self, bandwidth: Quantity) -> Quantity:
        """Encoded samples per second supported by the supplied storage bandwidth.

        Equation: bandwidth / encoded bytes per sample.
        """
        return (bandwidth / self.encoded_sample * Q_(1, "count")).to("count/second")

    def streams_needed(self, bandwidth: Quantity, rate: Optional[Quantity] = None) -> float:
        """Fractional count of equal-bandwidth streams needed to meet the selected demand.

        Equation: encoded demand at the chosen rate (peak by default) / bandwidth per stream.
        """
        target = self.ceiling_demand if rate is None else self.demand(rate=rate)
        return (target / bandwidth).to("").magnitude

    @property
    def worker_crossing(self) -> float:
        """Fractional worker count needed to feed one accelerator.

        Equation: sustained sample rate per device / worker rate.
        """
        return (self.sustained_rate / self.worker_rate).to("").magnitude

    @property
    def workers_per_accelerator(self) -> int:
        """Whole workers needed to feed one accelerator.

        Equation: round up the fractional worker count for a single device.
        """

        return ceil_count(self.worker_crossing)

    @property
    def workers_pooled(self) -> int:
        """Whole loader-worker count for aggregate demand in one shared pool, rounded upward.

        Equation: round up aggregate sample demand / rate per worker.
        """

        return ceil_count((self.total_rate / self.worker_rate).to("").magnitude)


class FeatureLookupScenario(BaseScenario):
    """A service looks up stored features for each incoming request.

    Precomputing features can shrink the bytes stored per item. Check ``reads_per_second``
    separately. Smaller features do nothing to reduce the number of lookups.

    Notes
    -----
    Equation: read rate = requests per second × reads per request.

    Assumptions: Every request reads the same number of features and optional byte sizes are
    supplied when comparing representation sizes.

    Excludes: Cache hit rates, batching, lookup latency distributions, and storage amplification.

    References
    ----------
    Derivation: Each request contributes the same number of feature reads.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.RecommendationFeatureLookups
    >>> round(float(case.reads_per_day), 3)
    8640000000.0
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    request_rate: Quantity  # requests per second
    reads_per_request: int
    feature_bytes: Optional[Quantity] = None
    raw_sample_bytes: Optional[Quantity] = None  # the raw record a feature vector summarizes
    request_budget: Optional[Quantity] = None  # end-to-end latency allowance
    lookup_budget_low: Optional[Quantity] = None  # lower lookup latency allowance
    lookup_budget_high: Optional[Quantity] = None  # upper lookup latency allowance

    @property
    def reads_per_day(self) -> float:
        """Expected feature reads per day, request rate times reads per request.

        Equation: requests per day × reads per request.
        """
        return (self.request_rate * self.reads_per_request).to("1/day").magnitude

    @property
    def reads_per_second(self) -> float:
        """Expected feature reads per second at the stated request rate.

        Equation: requests per second × reads per request.
        """
        return (self.request_rate * self.reads_per_request).to("1/second").magnitude

    @property
    def storage_reduction(self) -> float:
        """Size of a raw record as a multiple of its feature vector size.

        Equation: raw sample bytes / feature bytes.
        """
        return (self.raw_sample_bytes / self.feature_bytes).to("").magnitude


class CorpusTierScenario(BaseScenario):
    """An audio archive can live on several storage tiers.

    Cheap capacity can mean a longer wait for the first full read. Compare ``monthly_cost`` with
    ``load_time`` for each tier. Both grow with recording duration even at the same example count.

    Notes
    -----
    Equation: corpus bytes = clips × seconds per clip × samples per second × bytes per sample.

    Assumptions: Audio is stored at the raw sample width and each tier sustains its stated
    sequential bandwidth.

    Excludes: Compression, metadata, access-operation charges, replication, and egress.

    References
    ----------
    Derivation: Apply each tier's price and transfer rate to the same raw recordings.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.MswcCorpusStorageTiers
    >>> round(float(case.corpus_bytes.to('GB').magnitude), 3)
    748.8
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    dataset: Any  # DatasetProfile with count, duration, sample rate and width
    storage_rates: Dict[str, Quantity]  # USD per byte-month, by tier
    read_bandwidths: Dict[str, Quantity]  # sequential read, by tier

    @property
    def corpus_bytes(self) -> Quantity:
        """Raw audio corpus size in GB: examples times duration, sample rate, and bytes per sample.

        Equation: clips × clip duration × samples per second × bytes per sample.
        """
        d = self.dataset
        return (d.training_examples.to("count").magnitude * d.sample_duration * d.sample_rate * d.sample_width).to("GB")

    def monthly_cost(self, tier: str) -> Quantity:
        """Storage bill in dollars per month for the named tier at the full raw corpus size.

        Equation: raw corpus size × monthly price per unit of storage.
        """
        return (self.corpus_bytes * self.storage_rates[tier]).to("dollar/month")

    def load_time(self, tier: str) -> Quantity:
        """Seconds to read the full corpus sequentially from this tier.

        Equation: raw corpus bytes / tier bandwidth.
        """
        return (self.corpus_bytes / self.read_bandwidths[tier]).to("second")


class ColumnProjectionScenario(BaseScenario):
    """A model uses only some fields of every record.

    Row storage reads unused fields along with useful ones. The ``speedup`` estimates what skipping
    those bytes buys when columns have equal sizes. A wide unused field would change the answer.

    Notes
    -----
    Equation: ideal speedup = total columns / selected columns.

    Assumptions: Columns have equal byte sizes and unused columns can be skipped completely.

    Excludes: Predicate selectivity, decompression overhead, row-group metadata, and measured
    end-to-end speedup.

    References
    ----------
    Derivation: At constant bandwidth elapsed read time scales with bytes fetched.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.FraudModelColumnProjection
    >>> round(float(case.read_fraction), 3)
    0.2
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    columns_used: int
    columns_total: int

    @property
    def read_fraction(self) -> float:
        """Fraction of equal-size columns that a projection needs to fetch.

        Equation: used columns / all columns.
        """
        return self.columns_used / self.columns_total

    @property
    def wasted_fraction(self) -> float:
        """Fraction of row-scan bytes discarded because their columns are unused.

        Equation: unused columns / all columns.
        """
        return 1 - self.read_fraction

    @property
    def speedup(self) -> float:
        """Ideal I/O speedup from projection, reciprocal of the selected-column fraction.

        Equation: all columns / used columns.
        """
        return 1 / self.read_fraction


class CodecEpochScenario(BaseScenario):
    """The host decompresses a training archive on every pass.

    Faster decoding saves time each epoch. Use ``run_time_saved`` for the accumulated difference. A
    large ``rate_ratio`` can still save little time on a small archive.

    Notes
    -----
    Equation: time saved = epochs × (slow decode time − fast decode time).

    Assumptions: Each epoch decodes the full corpus at a constant supplied codec rate.

    Excludes: Storage overlap, compression-ratio differences, and codec warm-up or parallel scaling.

    References
    ----------
    Derivation: Divide the same output byte count by each decoder's output rate.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.GzipVersusSnappyEpochs
    >>> round(float(case.decode_time('gzip').to('min').magnitude), 3)
    13.889
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    epoch_bytes: Quantity
    epochs: int
    decode_rates: Dict[str, Quantity]  # decoded bytes per second by codec

    def decode_time(self, codec: str) -> Quantity:
        """CPU decompression time for one epoch in minutes at the selected codec's constant rate.

        Equation: epoch bytes / decoder throughput.
        """
        return (self.epoch_bytes / self.decode_rates[codec]).to("minute")

    def time_saved(self, slow: str, fast: str) -> Quantity:
        """Per-epoch minutes saved by the fast codec relative to the slow one.

        Equation: slow decode time − fast decode time.
        """
        return self.decode_time(slow) - self.decode_time(fast)

    def run_time_saved(self, slow: str, fast: str) -> Quantity:
        """Total decompression hours saved across all epochs.

        Equation: epochs × saving per epoch.
        """
        return (self.epochs * self.time_saved(slow, fast)).to("hour")

    def rate_ratio(self, fast: str, slow: str) -> float:
        """Fast codec throughput divided by slow codec throughput, a dimensionless ratio.

        Equation: fast rate / slow rate.
        """
        return (self.decode_rates[fast] / self.decode_rates[slow]).to("").magnitude


class CorpusRepetitionScenario(BaseScenario):
    """A language model can exhaust its supply of new text before training ends.

    The ``passes`` count compares tokens processed with distinct corpus tokens. Repetition adds work
    without adding new text. For a sparsely activated model only active weights contribute to the
    work per token.

    Notes
    -----
    Equation: passes = training FLOPs / (FLOPs per token × unique tokens).

    Assumptions: The run uses constant per-parameter token FLOPs, corpus bytes per token, and board
    power.

    Excludes: Data-quality effects, changing utilization, and measured energy or compute-optimal
    quality.

    References
    ----------
    Derivation: Infer tokens processed from active parameters but use total parameters for corpus
    targets.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.Gpt2XlWebTextCorpus
    >>> value = case.passes
    >>> round(value, 3)
    16.667
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    run: Any  # ClusterTrainingTimeScenario
    bytes_per_token: Quantity  # bytes per token
    tokens_per_param: float
    flops_per_param_token: float

    @property
    def workload(self) -> Workload:
        """Workload specification carried by the training run.

        Equation: use the model selected for the run.
        """
        return self.run.workload

    @property
    def hardware(self) -> HardwareNode:
        """Accelerator specification carried by the training run.

        Equation: use the device selected for the run.
        """
        return self.run.hardware

    @property
    def accelerators(self) -> int:
        """Accelerator count used by the training run.

        Equation: count the devices assigned to the run.
        """
        return self.run.n_devices

    @property
    def utilization(self) -> float:
        """Declared compute-utilization fraction of the training run.

        Equation: use the run's compute efficiency.
        """
        return self.run.efficiency

    @property
    def parameters(self) -> float:
        """Total model parameters as a scalar count.

        Equation: count all workload parameters, including inactive ones.
        """
        return self.workload.parameters.to("param").magnitude

    @property
    def corpus_bytes(self) -> Quantity:
        """Registered unique-corpus storage size, retaining its byte units.

        Equation: use the workload's training dataset size.
        """
        return self.workload.training_dataset_size

    @property
    def training_flops(self) -> Quantity:
        """Registered training work, retaining its FLOP units.

        Equation: use the workload's total training operations.
        """
        return self.workload.training_ops

    @property
    def unique_tokens(self) -> Quantity:
        """Unique token count inferred by dividing corpus bytes by bytes per token.

        Equation: corpus bytes / bytes per token.
        """
        return (self.corpus_bytes / self.bytes_per_token).to("count")

    @property
    def optimal_tokens(self) -> Quantity:
        """Token count requested by the supplied compute-optimal tokens-per-parameter ratio.

        Equation: total parameters × target tokens per parameter.
        """
        return Q_(self.tokens_per_param * self.parameters, "count")

    @property
    def shortfall(self) -> float:
        """Dimensionless ratio of desired compute-optimal tokens to unique corpus tokens.

        Equation: target tokens / unique tokens.
        """
        return (self.optimal_tokens / self.unique_tokens).to("").magnitude

    @property
    def unique_tokens_per_param(self) -> float:
        """Unique corpus tokens per parameter, as a dimensionless count ratio.

        Equation: unique tokens / total parameters.
        """
        return self.unique_tokens.magnitude / self.parameters

    @property
    def tokens_processed(self) -> Quantity:
        """Processed training tokens inferred from total FLOPs and per-parameter token work.

        Equation: training FLOPs / (active parameters × FLOPs per active parameter per token).
        """
        active = self.workload.effective_compute_parameters.m_as("param")
        return Q_(self.training_flops.m_as("flop") / (self.flops_per_param_token * active), "count")

    @property
    def trained_tokens_per_param(self) -> float:
        """Processed training tokens per parameter, as a dimensionless count ratio.

        Equation: processed tokens / total parameters.
        """
        return self.tokens_processed.magnitude / self.parameters

    @property
    def passes(self) -> float:
        """Effective complete corpus passes, processed tokens divided by unique tokens.

        Equation: processed tokens / unique tokens.
        """
        return (self.tokens_processed / self.unique_tokens).to("").magnitude

    @property
    def run_time(self) -> Quantity:
        """Modeled training-run duration in seconds.

        Equation: express the run's training duration in seconds.
        """
        return self.run.training_time.to("second")

    @property
    def run_energy(self) -> Quantity:
        """Whole-fleet board-power energy in joules, accelerator count times TDP times duration.

        Equation: devices × board power × elapsed time.
        """
        return (self.accelerators * self.hardware.tdp * self.run_time).to("joule")

    @property
    def compute_optimal(self):
        """Parameter and token counts that use the training budget at the target ratio.

        Equation: solve FLOPs = work per parameter per token × parameters × tokens with tokens
        proportional to parameters.
        """
        from ...physics.scaling import calc_compute_optimal_allocation

        return calc_compute_optimal_allocation(
            self.training_flops.to("flop").magnitude, self.tokens_per_param, self.flops_per_param_token
        )


class AllocationGrowthScenario(BaseScenario):
    """A larger compute budget changes the preferred allocation to data or model size.

    The exponent determines how much of that increase reaches the chosen quantity. With a positive
    exponent below one, ``growth`` trails the compute increase.

    Notes
    -----
    Equation: fractional growth = (compute multiple raised to the allocation exponent) − one.

    Assumptions: A positive compute multiple scales an allocation by the supplied power-law
    exponent.

    Excludes: Fitting the exponent or predicting training quality.

    References
    ----------
    Derivation: Taking the ratio of power laws cancels the common coefficient.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.ChinchillaComputeDoubling
    >>> value = case.growth
    >>> round(value, 3)
    0.414
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    compute_multiple: float  # new compute budget divided by the original budget
    exponent: float

    @property
    def growth(self) -> float:
        """Fractional change in allocation relative to its original size.

        Equation: (compute multiple raised to the scaling exponent) − one.
        """
        from ...physics.scaling import calc_allocation_growth

        return calc_allocation_growth(self.compute_multiple, self.exponent)


class DuplicateRemovalScenario(BaseScenario):
    """A preprocessing job screens a corpus for repeated documents before training.

    Removing copies reduces work each epoch. Compare ``time_saved`` with ``read_time``. Even finding
    duplicates requires reading the corpus, and ``all_pairs`` grows quadratically.

    Notes
    -----
    Equation: hours avoided = duplicate fraction × original training hours.

    Assumptions: Removed data proportionally reduces training work and signatures use constant
    hashes per document.

    Excludes: Deduplication quality, selection computation, index overhead, and nonlinear training
    effects.

    References
    ----------
    Derivation: Treat the removed share as the same share of training work.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.Gpt2WebTextNearDuplicates
    >>> value = case.read_time
    >>> print(f"{value:.3f~P}")
    5.714 s
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    run: CorpusRepetitionScenario
    duplicate_shares: Dict[str, float]  # corpus name -> fraction of documents removed
    documents: float
    signature_hashes: int
    hash_bytes: Quantity
    read_bandwidth: Quantity

    def time_saved(self, corpus: str) -> Quantity:
        """Hours avoided for the named corpus, removed share times full-run duration.

        Equation: removed fraction × run duration.
        """
        return (self.duplicate_shares[corpus] * self.run.run_time).to("hour")

    def energy_saved(self, corpus: str) -> Quantity:
        """Kilowatt-hours avoided for the named corpus at the run's board-power estimate.

        Equation: removed fraction × run energy.
        """
        return (self.duplicate_shares[corpus] * self.run.run_energy).to("kWh")

    @property
    def signature_bytes(self) -> Quantity:
        """Raw MinHash signature storage in GB, documents times hashes times bytes per hash.

        Equation: documents × hashes per document × bytes per hash.
        """
        return (self.documents * self.signature_hashes * self.hash_bytes).to("GB")

    @property
    def read_time(self) -> Quantity:
        """One full corpus read in seconds at the specified sustained read bandwidth.

        Equation: corpus bytes / read bandwidth.
        """
        return (self.run.corpus_bytes / self.read_bandwidth).to("second")

    @property
    def all_pairs(self) -> float:
        """Unordered document-pair count for exhaustive comparison.

        Equation: documents × other documents per document, divided by two to remove reversed pairs.
        """
        return self.documents * (self.documents - 1) / 2


class MinHashBandingScenario(BaseScenario):
    """A search index screens document pairs for near duplicates.

    It groups hashes into bands and flags a pair when an entire band matches. More bands give a pair
    more chances while more rows make a match harder. The ``threshold`` marks a gradual transition.

    Notes
    -----
    Equation: at the threshold, bands × similarity raised to the row count equals one.

    Assumptions: Hash matches are independent within and across bands.

    Excludes: Correlated hashes, exact index overhead, and empirical recall calibration.

    References
    ----------
    Derivation: Jaccard similarity is the size of the intersection of two feature sets divided by
    the size of their union. It equals the chance that a MinHash row matches. Multiply those
    probabilities across rows to get the chance that a whole band matches. Multiplying by the band
    count gives the expected number of matching bands.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.TrajectoryMinHashScreen
    >>> value = case.threshold
    >>> round(value, 3)
    0.42
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    bands: int  # groups of hashes in each signature
    rows: int  # hashes per band
    shingle_words: Optional[int] = None  # None when the features are not word shingles
    probe_similarities: List[float] = []  # Jaccard similarities to test
    # Index size needs both the width of each hash and the number of records.
    hash_bytes: Optional[Quantity] = None
    records: Optional[int] = None

    @property
    def max_standard_error(self) -> float:
        """Largest standard error of the estimated Jaccard similarity, a fraction.

        Equation: reciprocal of twice the square root of the hash count.
        """
        from ...physics.retrieval import calc_minhash_standard_error

        return calc_minhash_standard_error(0.5, self.hashes)

    @property
    def signature_bytes(self) -> Quantity:
        """One record's signature storage in bytes.

        Equation: hash count × bytes per hash.
        """
        return (self.hashes * self.hash_bytes).to("byte")

    @property
    def index_bytes(self) -> Quantity:
        """Raw signature-index storage in bytes.

        Equation: records × signature bytes per record.
        """
        return (self.records * self.signature_bytes).to("byte")

    @property
    def hashes(self) -> int:
        """Hash count in the full signature, bands times rows.

        Equation: bands × rows per band.
        """
        return self.bands * self.rows

    @property
    def threshold(self) -> float:
        """Similarity at which a pair matches one band on average.

        Equation: similarity raised to the row count equals the reciprocal of the band count.
        """
        from ...physics.retrieval import calc_lsh_threshold

        return calc_lsh_threshold(self.bands, self.rows)

    def candidate_probability(self, similarity: float) -> float:
        """Candidate probability for the supplied Jaccard similarity under independent bands.

        Equation: subtract the chance of missing every band from one. Each band matches with
        probability similarity raised to the row count.
        """
        from ...physics.retrieval import calc_lsh_candidate_probability

        return calc_lsh_candidate_probability(similarity, self.bands, self.rows)


class InformationComputeRatioScenario(BaseScenario):
    """A smaller training set can give less accuracy gain but also costs less arithmetic.

    Compare gains per FLOP with ``icr_ratio``. The subset can win on efficiency even when its
    absolute gain is lower.

    Notes
    -----
    Equation: efficiency ratio = subset gain / (full gain × retained fraction).

    Assumptions: Accuracy gains are supplied percentage-point observations and work scales with
    retained sample count.

    Excludes: Predicting accuracy gains, convergence, or the subset-selection computation.

    References
    ----------
    Derivation: Common work per example cancels when comparing gains per FLOP.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.ResNet50HalfImageNetIcr
    >>> value = case.icr_ratio
    >>> round(value, 3)
    1.8
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    workload: Workload
    dataset: Any  # DatasetProfile
    gain_full: float  # percentage points
    gain_subset: float  # percentage points
    keep_fraction: float
    training_flops_factor: float = 3.0  # training work relative to a forward pass

    @property
    def examples(self) -> float:
        """Dataset training-example count as a scalar.

        Equation: use the dataset's training split count.
        """
        return self.dataset.training_examples.to("count").magnitude

    @property
    def training_flops_per_sample(self) -> Quantity:
        """Assumed training work per sample in GFLOP, forward work times training factor.

        Equation: forward work × training multiplier.
        """
        return (self.workload.inference_flops * self.training_flops_factor).to("GFLOP")

    @property
    def epoch_flops(self) -> Quantity:
        """FLOPs for one full training epoch.

        Equation: training examples × training work per example.
        """
        return (self.examples * self.training_flops_per_sample).to("flop")

    @property
    def subset_examples(self) -> float:
        """Expected retained-example count, with no integer rounding.

        Equation: examples × retained fraction.
        """
        return self.examples * self.keep_fraction

    @property
    def subset_flops(self) -> Quantity:
        """FLOPs for one epoch over the retained subset.

        Equation: retained examples × training work per example.
        """
        return (self.subset_examples * self.training_flops_per_sample).to("flop")

    @property
    def icr_full(self) -> float:
        """Supplied full-data accuracy gain in percentage points per training FLOP.

        Equation: full gain / full epoch FLOPs.
        """
        return self.gain_full / self.epoch_flops.magnitude

    @property
    def icr_subset(self) -> float:
        """Supplied subset accuracy gain in percentage points per training FLOP.

        Equation: subset gain / subset epoch FLOPs.
        """
        return self.gain_subset / self.subset_flops.magnitude

    @property
    def icr_ratio(self) -> float:
        """Dimensionless subset-to-full information/compute ratio.

        Equation: subset points per FLOP / full-data points per FLOP.
        """
        return self.icr_subset / self.icr_full


class CoresetRunScenario(BaseScenario):
    """A training job scores every example and keeps a smaller set for repeated use.

    The ``saving`` includes a scoring pass over even the examples that get dropped. Compare
    ``saving_fraction`` with ``rescoring_saving_fraction``. Repeating selection each epoch can erase
    the benefit.

    Notes
    -----
    Equation: net time saved = full training time − subset training time − scoring time.

    Assumptions: Training and scoring use constant FLOPs per sample and a constant sustained device
    rate.

    Excludes: Quality preservation, memory/communication limits, overlap, and measured power. TDP
    prices time.

    References
    ----------
    Derivation: A single scoring pass is spread over all training epochs.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.ResNet50TenPercentCoresetH100
    >>> value = case.epoch_time
    >>> print(f"{value:.3f~P}")
    126.303 s
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    workload: Workload
    dataset: Any  # DatasetProfile
    hardware: HardwareNode
    utilization: float
    keep_fraction: float
    epochs: int
    training_flops_factor: float = 3.0  # training work relative to a forward pass
    proxy: Optional[Workload] = None  # optional scoring model to pass as scorer
    proxy_epochs: Optional[int] = None  # epochs a proxy trained from scratch runs before scoring
    host_rate: Optional[Quantity] = None  # samples per second the host prepares
    decoded_sample: Optional[Quantity] = None  # bytes per sample sent to the accelerator

    @property
    def examples(self) -> float:
        """Dataset training-example count as a scalar.

        Equation: use the dataset's training split count.
        """
        return self.dataset.training_examples.to("count").magnitude

    @property
    def sustained_rate(self) -> Quantity:
        """Sustained arithmetic rate in FLOPs per second.

        Equation: peak FLOPs per second × utilization.
        """
        return self.hardware.compute.peak_flops * self.utilization

    @property
    def training_flops_per_sample(self) -> Quantity:
        """Assumed training FLOPs per sample, forward work times training factor.

        Equation: forward work × training multiplier.
        """
        return self.training_flops_factor * self.workload.inference_flops

    @property
    def epoch_flops(self) -> Quantity:
        """FLOPs for one full-data training epoch.

        Equation: examples × training work per example.
        """
        return (self.examples * self.training_flops_per_sample).to("flop")

    @property
    def epoch_time(self) -> Quantity:
        """Compute-only full-epoch duration in seconds.

        Equation: epoch FLOPs / sustained FLOPs per second.
        """
        return (self.epoch_flops / self.sustained_rate).to("second")

    @property
    def epoch_energy(self) -> Quantity:
        """Full-epoch board-power energy in kJ, TDP times modeled compute duration.

        Equation: board power × epoch time.
        """
        return (self.hardware.tdp * self.epoch_time).to("kJ")

    @property
    def sample_rate(self) -> float:
        """Samples per second consumed by the modeled accelerator compute path.

        Equation: examples / epoch seconds.
        """
        return self.examples / self.epoch_time.magnitude

    @property
    def run_time(self) -> Quantity:
        """Full-training duration in hours over the specified epoch count.

        Equation: epochs × epoch duration.
        """
        return (self.epochs * self.epoch_time).to("hour")

    # Charge scoring before deciding whether the smaller training set saves time.
    @property
    def full_time(self) -> Quantity:
        """Compute-only full-training duration in seconds.

        Equation: all example visits × training work per example / sustained rate.
        """
        return (
            self.examples
            * self.epochs
            * self.training_flops_factor
            * self.workload.inference_flops
            / self.sustained_rate
        ).to("second")

    @property
    def subset_time(self) -> Quantity:
        """Subset training duration, retained share times full-training duration.

        Equation: retained fraction × full training time.
        """
        return self.keep_fraction * self.full_time

    def score_time(self, scorer: Optional[Workload] = None) -> Quantity:
        """Seconds to score every example once with the chosen model or, by default, the workload.

        Equation: all examples × scorer forward work / sustained rate.
        """
        model = scorer or self.workload
        return (self.examples * model.inference_flops / self.sustained_rate).to("second")

    def score_energy(self, scorer: Optional[Workload] = None) -> Quantity:
        """Board-power energy in kJ for one full-pool scoring pass.

        Equation: board power × scoring time.
        """
        return (self.hardware.tdp * self.score_time(scorer)).to("kJ")

    def selection_time(self, scorer: Optional[Workload] = None) -> Quantity:
        """Seconds for one scoring pass followed by subset training.

        Equation: scoring time + subset training time.
        """
        return self.score_time(scorer) + self.subset_time

    def saving(self, scorer: Optional[Workload] = None) -> Quantity:
        """Seconds saved after charging scoring and subset training.

        Equation: full training time − selection and subset training time.
        """
        return self.full_time - self.selection_time(scorer)

    def saving_fraction(self, scorer: Optional[Workload] = None) -> float:
        """Dimensionless saving relative to full-data training, including scoring cost.

        Equation: net time saved / full training time.
        """
        return (self.saving(scorer) / self.full_time).to("").magnitude

    @property
    def rescoring_time(self) -> Quantity:
        """Minutes spent rescoring the whole pool before every epoch.

        Equation: epochs × workload scoring time per pass.
        """
        return (self.epochs * self.score_time()).to("minute")

    @property
    def rescoring_saving_fraction(self) -> float:
        """Saving fraction after charging every-epoch rescoring and subset training.

        Equation: (full time − repeated scoring time − subset time) / full time.
        """
        return ((self.full_time - (self.rescoring_time + self.subset_time)) / self.full_time).to("").magnitude

    @property
    def rescoring_over_training(self) -> float:
        """Dimensionless repeated-scoring duration divided by subset-training duration.

        Equation: repeated scoring time / subset time.
        """
        return (self.rescoring_time / self.subset_time).to("").magnitude

    # Reading the archive and moving decoded samples place different demands on bandwidth.
    @property
    def pruned_epoch_time(self) -> Quantity:
        """Compute time for a subset epoch in seconds.

        Equation: retained fraction × full epoch time.
        """
        return self.keep_fraction * self.epoch_time

    @property
    def pruned_epoch_energy(self) -> Quantity:
        """Energy for a subset epoch in kJ at rated board power.

        Equation: retained fraction × full epoch energy.
        """
        return self.keep_fraction * self.epoch_energy

    @property
    def run_saving_time(self) -> Quantity:
        """Hours avoided across the run before charging selection cost.

        Equation: epochs × (full epoch time − subset epoch time).
        """
        return (self.epochs * (self.epoch_time - self.pruned_epoch_time)).to("hour")

    @property
    def run_saving_energy(self) -> Quantity:
        """MJ avoided across the run before charging selection cost.

        Equation: epochs × (full epoch energy − subset epoch energy).
        """
        return (self.epochs * (self.epoch_energy - self.pruned_epoch_energy)).to("MJ")

    @property
    def saving_over_score_energy(self) -> float:
        """Dimensionless gross run energy avoided divided by one scoring pass energy.

        Equation: gross energy saved / workload scoring energy.
        """
        return (self.run_saving_energy / self.score_energy()).to("").magnitude

    def net_saving_time(self, scorer: Optional[Workload] = None) -> Quantity:
        """Hours saved across the run after deducting one full-pool scoring pass.

        Equation: full time − subset time − scoring time.
        """
        return self.saving(scorer).to("hour")

    def net_saving_energy(self, scorer: Optional[Workload] = None) -> Quantity:
        """MJ saved across the run after deducting one full-pool scoring pass.

        Equation: gross energy saved − scoring energy.
        """
        return (self.run_saving_energy - self.score_energy(scorer)).to("MJ")

    def net_saving_over_score_energy(self, scorer: Optional[Workload] = None) -> float:
        """Net energy saved as a multiple of the energy spent scoring.

        Equation: net energy saved / scoring energy.
        """
        return (self.net_saving_energy(scorer) / self.score_energy(scorer)).to("").magnitude

    @property
    def archive_bytes(self) -> Quantity:
        """Registered full training archive size in GB.

        Equation: express the dataset's training archive size in GB.
        """
        return self.dataset.training_archive_size.to("GB")

    @property
    def storage_time(self) -> Quantity:
        """Seconds for one full archive read at registered storage bandwidth.

        Equation: archive bytes / storage bandwidth.
        """
        return (self.archive_bytes / self.hardware.storage.bandwidth).to("second")

    @property
    def materialized_bytes(self) -> Quantity:
        """GB of archive retained if the coreset is materialized in its own shards.

        Equation: archive bytes × retained fraction.
        """
        return (self.keep_fraction * self.archive_bytes).to("GB")

    @property
    def link_bytes(self) -> Quantity:
        """GB sent over the host-device link for one full epoch of decoded samples.

        Equation: all examples × decoded bytes per sample.
        """
        return (self.examples * self.decoded_sample).to("GB")

    @property
    def link_time(self) -> Quantity:
        """Seconds for the full decoded epoch to traverse the host-device link.

        Equation: decoded bytes / one-way bandwidth.
        """
        return (self.link_bytes / self.hardware.interconnect.bandwidth_per_direction).to("second")

    @property
    def host_epoch_time(self) -> Quantity:
        """Seconds for the host to prepare one full epoch at its supplied sample rate.

        Equation: examples / samples prepared per second.
        """
        return Q_(self.examples / self.host_rate.to("count/second").magnitude, "second")


class DataEchoingScenario(BaseScenario):
    """An accelerator waits while its host prepares new examples.

    Reusing each prepared example fills idle slots without more host work. The ``echoed_run_time``
    stops falling once the device is busy. Extra uses then add no throughput.

    Notes
    -----
    Equation: effective rate = smaller of device rate and host rate × uses per sample.

    Assumptions: The pipeline is host-limited and an echoed sample needs no repeated host
    preparation.

    Excludes: Convergence impact, prefetch queues, and utilization clamping when host rate exceeds
    device rate.

    References
    ----------
    Derivation: Count repeated presentations toward the same total number of training steps.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.ResNet50EchoingH100
    >>> value = case.echoed_run_time
    >>> print(f"{value:.3f~P}")
    11416.340 s
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    accelerator_rate: Quantity  # samples processed per second
    host_rate: Quantity  # new samples prepared per second
    examples: Quantity  # count
    epochs: int
    echo_factor: float  # uses per prepared sample

    @property
    def ratio(self) -> float:
        """Dimensionless accelerator-to-host sample-rate ratio, the ideal useful echo limit.

        Equation: device rate / host rate.
        """
        return (self.accelerator_rate / self.host_rate).to("").magnitude

    @property
    def utilization(self) -> float:
        """Unclamped host-to-accelerator rate ratio.

        Equation: host rate / device rate.
        """
        return (self.host_rate / self.accelerator_rate).to("").magnitude

    @property
    def idle_fraction(self) -> float:
        """Unclamped idle fraction in the host-limited regime.

        Equation: (device rate − host rate) / device rate.
        """
        return 1 - (self.host_rate / self.accelerator_rate).to("").magnitude

    @property
    def run_time(self) -> Quantity:
        """Training duration in the time unit of the host rate.

        Equation: epochs × examples / host rate.
        """
        return self.epochs * self.examples / self.host_rate

    @property
    def echoed_rate(self) -> Quantity:
        """Sample presentations per unit time at the slower stage after reuse.

        Equation: min(host rate × echo factor, device rate).
        """
        return min(self.host_rate * self.echo_factor, self.accelerator_rate)

    @property
    def echoed_run_time(self) -> Quantity:
        """Training duration in the time unit of the limiting rate after reuse.

        Equation: epochs × examples / echoed rate.
        """
        return self.epochs * self.examples / self.echoed_rate


class SelectionBudgetScenario(BaseScenario):
    """Selecting examples costs time before training can begin.

    The subset has to save more time than selection takes. Read ``breakeven_selection`` for the
    limit. At equality ``pays`` is false.

    Notes
    -----
    Equation: net saving = full training time − selection time − subset training time.

    Assumptions: Selection and subset training run sequentially, with all compared durations
    supplied.

    Excludes: Accuracy equivalence, overlapping stages, and any price per unit time.

    References
    ----------
    Derivation: Add the sequential stages before comparing elapsed times.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.ExpensiveSelectionPitfall
    >>> value = case.total_time
    >>> print(f"{value:.3f~P}")
    12.000 h
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    selection_time: Quantity
    subset_time: Quantity
    full_time: Quantity
    pool: Optional[float] = None
    kept: Optional[float] = None

    @property
    def total_time(self) -> Quantity:
        """Combined selection and training time in the supplied time units.

        Equation: selection time + subset time.
        """
        return self.selection_time + self.subset_time

    @property
    def net_saving(self) -> Quantity:
        """Time saved in the input time units, negative for a slower run.

        Equation: full time − combined time.
        """
        return self.full_time - self.total_time

    @property
    def pays(self) -> bool:
        """Whether selection plus subset training is faster than full training.

        Equation: combined time < full time.
        """
        return self.total_time < self.full_time

    @property
    def breakeven_selection(self) -> Quantity:
        """Break-even selection duration in the input time units.

        Equation: full time − subset time.
        """
        return self.full_time - self.subset_time

    @property
    def overhead_ratio(self) -> float:
        """Dimensionless selection duration divided by subset-training duration.

        Equation: selection time / subset time.
        """
        return (self.selection_time / self.subset_time).to("").magnitude

    @property
    def selection_share(self) -> float:
        """Dimensionless selection duration divided by full-training duration.

        Equation: selection time / full time.
        """
        return (self.selection_time / self.full_time).to("").magnitude


class CoverageFloorScenario(BaseScenario):
    """A smaller dataset must still contain enough rare examples.

    Uniform sampling saves work across all classes, including the rare one. A negative ``shortfall``
    means an expected surplus. An individual draw can still fall below the floor.

    Notes
    -----
    Equation: expected shortfall = required count − pool size × rare share × retained fraction.

    Assumptions: Selection retains each class in expectation at the same keep fraction.

    Excludes: Sampling variance, a probability guarantee for minimum coverage, and class-aware
    selection.

    References
    ----------
    Derivation: Each rare example has the same chance of surviving selection.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.RareClassTenPercentCoreset
    >>> value = case.rare
    >>> round(value, 3)
    1000.0
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    pool: float
    rare_share: float
    keep_fraction: float
    floor: float  # minimum rare examples required

    @property
    def rare(self) -> float:
        """Expected rare-class examples in the full pool.

        Equation: pool size × rare share.
        """
        return self.pool * self.rare_share

    @property
    def expected_kept(self) -> float:
        """Expected rare-class examples retained by class-agnostic selection.

        Equation: rare examples × retained fraction.
        """
        return self.rare * self.keep_fraction

    @property
    def shortfall(self) -> float:
        """Signed rare-class shortfall relative to the requested floor.

        Equation: required count − expected retained count.
        """
        return self.floor - self.expected_kept


class CurriculumScheduleScenario(BaseScenario):
    """Training starts with a small slice of the data and gradually adds examples.

    Counting epochs alone hides the lighter early passes. The ``warmup_share`` gives the fraction of
    full passes actually served. Even a short warmup ends with the whole dataset.

    Notes
    -----
    Equation: warmup share = average of the first and last fractions served.

    Assumptions: For a warmup of W epochs, epoch j uses j/W of the data, starting with j equal to
    one. Both warmup properties need a positive ``warmup_epochs``. Only ``epoch_reduction`` can
    omit it.

    Excludes: Predicting curriculum convergence, fractional-epoch scheduling, and data-selection
    overhead.

    References
    ----------
    Derivation: Sum the linearly increasing fractions before dividing by warmup length.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.Cifar10LinearCurriculum
    >>> value = case.epoch_reduction
    >>> round(value, 3)
    0.233
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    baseline_epochs: int
    curriculum_epochs: int
    warmup_epochs: Optional[int] = None

    @property
    def epoch_reduction(self) -> float:
        """Fractional epoch reduction relative to the shuffled baseline.

        Equation: (baseline epochs − curriculum epochs) / baseline epochs.
        """
        return (self.baseline_epochs - self.curriculum_epochs) / self.baseline_epochs

    @property
    def warmup_samples(self) -> float:
        """Work during warmup in equivalent full passes over the dataset.

        Equation: warmup length × average of the first and last fractions served.
        """
        return (self.warmup_epochs + 1) / 2

    @property
    def warmup_share(self) -> float:
        """Dimensionless fraction of full-data warmup work actually served.

        Equation: equivalent full passes / warmup epochs.
        """
        return self.warmup_samples / self.warmup_epochs


class ActiveLearningRoundsScenario(BaseScenario):
    """A learner repeatedly chooses new examples to label.

    The schedule sets the label count. Buying fewer labels saves money only when those savings
    cover the cost of scoring candidates. The ``roi`` compares net savings with active spending.

    Notes
    -----
    Equation: return = (random cost − active cost) / active cost.

    Assumptions: Each round buys the same number of labels and pays a constant scoring bill.
    Baseline label demand is supplied.

    Excludes: Quality prediction, turnaround time in the returned costs, and changing unit prices.

    References
    ----------
    Derivation: Charge the initial labels once and add labels and scoring for each round.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.ActiveLearningTenRounds
    >>> value = case.active_labels
    >>> value
    2000
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    label_price: Quantity  # USD per label
    initial_labels: int
    labels_per_round: int
    rounds: int
    round_scoring_cost: Quantity  # USD per round
    random_labels: int
    label_turnaround: Optional[Quantity] = None  # time each round waits for its labels

    @property
    def active_labels(self) -> int:
        """Total labels acquired across the initial pool and subsequent rounds.

        Equation: initial labels + rounds × new labels per round.
        """
        return self.initial_labels + self.rounds * self.labels_per_round

    @property
    def random_cost(self) -> Quantity:
        """Random-baseline labeling cost in USD.

        Equation: random labels × label price.
        """
        return (self.random_labels * self.label_price).to("USD")

    @property
    def active_label_cost(self) -> Quantity:
        """Active-learning labeling cost in USD, excluding scoring.

        Equation: all active labels × label price.
        """
        return (self.active_labels * self.label_price).to("USD")

    @property
    def scoring_cost(self) -> Quantity:
        """Total pool-scoring cost in USD across all rounds.

        Equation: rounds × scoring cost per round.
        """
        return (self.rounds * self.round_scoring_cost).to("USD")

    @property
    def active_cost(self) -> Quantity:
        """Combined active-learning labeling and scoring cost in USD.

        Equation: active labeling bill + scoring bill.
        """
        return self.active_label_cost + self.scoring_cost

    @property
    def roi(self) -> float:
        """Dimensionless net saving divided by active-learning cost.

        Equation: (random bill − active bill) / active bill.
        """
        return ((self.random_cost - self.active_cost) / self.active_cost).to("").magnitude


class BudgetMatchedLabelingScenario(BaseScenario):
    """A labeling project compares random and targeted labeling under the same budget.

    Random sampling spends the budget at the quoted price. The ``saving`` uses the stated number of
    targeted labels. A negative ``unspent_share`` means that target exceeds the budget.

    Notes
    -----
    Equation: saving = budget − targeted labels × label price.

    Assumptions: Labels have constant unit price and the active-label requirement is supplied.

    Excludes: Predicting matched quality, pool-size clamping, and deadline feasibility.

    References
    ----------
    Derivation: Compare both plans at the same price per annotation.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.MedicalScanActiveLearning
    >>> value = case.full_cost
    >>> print(f"{value:.3f~P}")
    5000000.000 USD
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    pool: Quantity  # count
    label_price: Quantity  # USD per count
    budget: Quantity  # USD
    active_labels: Quantity  # count
    deadline: Optional[Quantity] = None

    @property
    def full_cost(self) -> Quantity:
        """Cost of labeling the entire pool in the currency units.

        Equation: pool size × label price.
        """
        return self.pool * self.label_price

    @property
    def random_labels(self) -> Quantity:
        """Label count affordable at the supplied budget and unit price.

        Equation: budget / label price.
        """
        return (self.budget / self.label_price).to("count")

    @property
    def active_cost(self) -> Quantity:
        """Targeted labeling cost in USD.

        Equation: active labels × label price.
        """
        return self.active_labels * self.label_price

    @property
    def unspent_share(self):
        """Fraction of the budget left after labeling, negative for an overrun.

        Equation: (budget − active cost) / budget.
        """
        return (self.budget - self.active_cost) / self.budget

    @property
    def label_ratio(self) -> float:
        """Dimensionless ratio of affordable random labels to active labels.

        Equation: affordable random labels / active labels.
        """
        return (self.random_labels / self.active_labels).to("").magnitude

    @property
    def saving(self) -> Quantity:
        """Budget minus active-labeling cost in USD.

        Equation: budget − active cost.
        """
        return self.budget - self.active_cost

    @property
    def over_budget_ratio(self) -> float:
        """Dimensionless full-pool labeling cost divided by budget.

        Equation: full labeling cost / budget.
        """
        return (self.full_cost / self.budget).to("").magnitude


class SemiSupervisedCostScenario(BaseScenario):
    """Training with unlabeled examples trades extra compute for fewer annotations.

    Compare ``label_reduction`` with ``cost_reduction``. A large drop in label count can leave the
    total bill almost unchanged when compute dominates.

    Notes
    -----
    Equation: cost reduction factor = supervised bill / semi-supervised bill.

    Assumptions: Both methods have supplied label counts and compute bills at a common label price.

    Excludes: Predicting equal quality, extra data acquisition, and campaign variance.

    References
    ----------
    Derivation: Add compute and labeling charges separately for each plan.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.FixMatchCifar10Cost
    >>> value = case.supervised_label_cost
    >>> print(f"{value:.3f~P}")
    4000.000 USD
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    label_price: Quantity  # USD per label
    supervised_labels: int
    supervised_compute: Quantity  # USD
    ssl_labels: int
    ssl_compute: Quantity  # USD

    @property
    def supervised_label_cost(self) -> Quantity:
        """Supervised labeling cost in USD.

        Equation: supervised labels × price per label.
        """
        return (self.supervised_labels * self.label_price).to("USD")

    @property
    def supervised_total(self) -> Quantity:
        """Supervised labeling plus compute cost in USD.

        Equation: supervised labeling bill + supervised compute bill.
        """
        return self.supervised_label_cost + self.supervised_compute

    @property
    def ssl_label_cost(self) -> Quantity:
        """Semi-supervised labeling cost in USD.

        Equation: semi-supervised labels × price per label.
        """
        return (self.ssl_labels * self.label_price).to("USD")

    @property
    def ssl_total(self) -> Quantity:
        """Semi-supervised labeling plus compute cost in USD.

        Equation: semi-supervised labeling bill + semi-supervised compute bill.
        """
        return self.ssl_label_cost + self.ssl_compute

    @property
    def compute_multiple(self) -> float:
        """Dimensionless semi-supervised-to-supervised compute-cost ratio.

        Equation: semi-supervised compute bill / supervised compute bill.
        """
        return (self.ssl_compute / self.supervised_compute).to("").magnitude

    @property
    def cost_reduction(self) -> float:
        """Dimensionless supervised-to-semi-supervised total-cost ratio, not a fractional cut.

        Equation: supervised total / semi-supervised total.
        """
        return (self.supervised_total / self.ssl_total).to("").magnitude

    @property
    def label_reduction(self) -> float:
        """Dimensionless supervised-to-semi-supervised label-count ratio.

        Equation: supervised labels / semi-supervised labels.
        """
        return self.supervised_labels / self.ssl_labels


class PretrainingAmortizationScenario(BaseScenario):
    """Several tasks can share a pretrained model.

    Fine-tuning saves compute on each task but pretraining must be paid for first. The
    ``crossover_tasks`` count tells when those savings cover pretraining. Label savings are
    separate.

    Notes
    -----
    Equation: break-even tasks = pretraining time / (scratch time − fine-tuning time per task).

    Assumptions: Pretraining is paid once, per-task costs are constant, and scratch compute exceeds
    fine-tuning compute for crossover.

    Excludes: Quality differences, task heterogeneity, and a monetary conversion of accelerator
    time.

    References
    ----------
    Derivation: Each task contributes the same accelerator-time saving.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.FoundationModelTenTasks
    >>> value = case.scratch_total
    >>> print(f"{value:.3f~P}")
    10000.000 h
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    pretrain_compute: Quantity  # accelerator-hours
    scratch_compute: Quantity  # accelerator-hours per task
    finetune_compute: Quantity  # accelerator-hours per task
    tasks: int
    scratch_labels: Quantity  # count per task
    finetune_labels: Quantity  # count per task
    label_price: Quantity  # USD per count

    @property
    def scratch_total(self) -> Quantity:
        """Accelerator-hours for training every task from scratch.

        Equation: tasks × scratch hours per task.
        """
        return self.scratch_compute * self.tasks

    @property
    def foundation_total(self) -> Quantity:
        """Accelerator-hours for pretraining and all fine-tuning runs.

        Equation: pretraining hours + tasks × fine-tuning hours per task.
        """
        return self.pretrain_compute + (self.finetune_compute * self.tasks)

    @property
    def scratch_label_cost(self) -> Quantity:
        """Label cost in USD for scratch training across all tasks.

        Equation: tasks × scratch labels per task × price per label.
        """
        return self.scratch_labels * self.label_price * self.tasks

    @property
    def finetune_label_cost(self) -> Quantity:
        """Label cost in USD for fine-tuning across all tasks.

        Equation: tasks × fine-tuning labels per task × price per label.
        """
        return self.finetune_labels * self.label_price * self.tasks

    @property
    def label_cost_reduction(self):
        """Dimensionless quantity comparing scratch-label cost with fine-tuning-label cost.

        Equation: scratch labeling bill / fine-tuning labeling bill.
        """
        return self.scratch_label_cost / self.finetune_label_cost

    @property
    def marginal_compute_reduction(self) -> float:
        """Dimensionless per-task scratch-to-fine-tuning compute ratio.

        Equation: scratch hours / fine-tuning hours per task.
        """
        return (self.scratch_compute / self.finetune_compute).to("").magnitude

    @property
    def crossover_tasks(self) -> float:
        """Task count at which both plans need equal accelerator-hours.

        Equation: pretraining hours / hours saved per task.
        """
        return (self.pretrain_compute / (self.scratch_compute - self.finetune_compute)).to("").magnitude


class DataCostBreakdownScenario(BaseScenario):
    """A lab reuses a labeled dataset across training runs.

    Acquisition and labeling are paid once while device rental repeats. The ``data_share`` can fall
    with each added run even when the team spends just as much on data.

    Notes
    -----
    Equation: total = acquisition + labeling + storage + runs × compute cost per run.

    Assumptions: Unit prices, storage occupancy, and run durations remain constant throughout the
    campaign.

    Excludes: Discounts, idle capacity, finance charges, and overlapping costs not listed in the
    scenario.

    References
    ----------
    Derivation: Price storage for the retention period and devices for occupied hours.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.ImageNetDataCostBreakdown
    >>> value = case.label_cost
    >>> print(f"{value:.3f~P}")
    64058.350 dollar
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    acquisition: Quantity  # USD
    labels: Quantity  # count
    label_price: Quantity  # USD per count
    storage_bytes: Quantity
    storage_rate: Quantity  # USD per GB per month
    storage_duration: Quantity
    run_time: Quantity
    runs: int
    accelerators: int
    accelerator_rate: Quantity  # USD per accelerator-hour

    @property
    def label_cost(self) -> Quantity:
        """Total label cost in USD.

        Equation: labels × unit price.
        """
        return self.labels * self.label_price

    @property
    def storage_cost(self) -> Quantity:
        """Storage cost in USD, stored bytes times duration times unit storage price.

        Equation: stored size × retention time × price per unit of storage per unit of time.
        """
        return (self.storage_bytes * self.storage_rate * self.storage_duration).to("USD")

    @property
    def accelerator_hours_per_run(self) -> Quantity:
        """Accelerator-hours consumed by one run, device count times duration.

        Equation: devices × hours per run.
        """
        return self.accelerators * self.run_time

    @property
    def accelerator_hours(self) -> Quantity:
        """Accelerator-hours consumed by the full run campaign.

        Equation: runs × device-hours per run.
        """
        return self.accelerator_hours_per_run * self.runs

    @property
    def compute_cost(self) -> Quantity:
        """Campaign compute cost in USD at the supplied accelerator-hour price.

        Equation: device-hours × hourly rate.
        """
        return (self.accelerator_hours * self.accelerator_rate).to("USD")

    @property
    def total(self) -> Quantity:
        """Total campaign cost in USD.

        Equation: acquisition + labeling + storage + compute.
        """
        return self.acquisition + self.label_cost + self.storage_cost + self.compute_cost

    @property
    def data_share(self):
        """Fraction of the bill spent acquiring, labeling and storing data.

        Equation: (acquisition + labeling + storage) / total bill.
        """
        return (self.acquisition + self.label_cost + self.storage_cost) / self.total

    @property
    def compute_share(self):
        """Fraction of the bill spent renting accelerators.

        Equation: compute bill / total bill.
        """
        return self.compute_cost / self.total


class RunAmortizationScenario(BaseScenario):
    """A lab builds a data pipeline to save money on future runs.

    Each reuse recovers some of the initial ``investment``. Check ``breakeven_runs`` before counting
    a profit. The operating charge enters the ``investment`` only once.

    Notes
    -----
    Equation: break-even runs = (build cost + operating cost) / saving per run.

    Assumptions: Investment is paid once and each reuse yields the same positive saving.

    Excludes: Discounting, depreciation, and changes in savings across runs.

    References
    ----------
    Derivation: Set cumulative savings equal to the initial investment.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.MinHashPipelineAmortization
    >>> value = case.investment
    >>> print(f"{value:.3f~P}")
    55000.000 USD
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    build_cost: Quantity  # USD
    operating_cost: Quantity  # USD, one-time
    saving_per_run: Quantity  # USD per run
    run_counts: List[int] = []  # campaign sizes at which to read the return

    @property
    def investment(self) -> Quantity:
        """Initial investment in USD, build plus one-time operating cost.

        Equation: build cost + operating cost.
        """
        return self.build_cost + self.operating_cost

    def net_return(self, runs: int) -> float:
        """Net return fraction after the supplied run count.

        Equation: (runs × saving per run − investment) / investment.
        """
        return ((runs * self.saving_per_run - self.investment) / self.investment).to("").magnitude

    def savings_multiple(self, runs: int) -> float:
        """Dimensionless gross savings divided by initial investment.

        Equation: runs × saving per run / investment.
        """
        return (runs * self.saving_per_run / self.investment).to("").magnitude

    @property
    def breakeven_runs(self) -> float:
        """Continuous number of runs needed to recover the investment.

        Equation: investment / saving per run.
        """
        return (self.investment / self.saving_per_run).to("").magnitude


class DataScalingReturnScenario(BaseScenario):
    """A research group collects more examples to improve accuracy.

    Read ``scale`` for the increase in examples alongside the stated accuracy gain. The gain comes
    from the case and cannot predict what another expansion would buy.

    Notes
    -----
    Equation: size multiple = expanded example count / starting count.

    Assumptions: Dataset counts and accuracy gain are supplied observations with a positive baseline
    count.

    Excludes: A law predicting accuracy from dataset size.

    References
    ----------
    Derivation: Divide counts on the same example basis.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.TenfoldDataFourPoints
    >>> value = case.scale
    >>> round(value, 3)
    10.0
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    base_examples: Quantity  # count
    scaled_examples: Quantity  # count
    accuracy_gain: float  # percentage points

    @property
    def scale(self) -> float:
        """Dimensionless dataset-size multiple.

        Equation: expanded examples / original examples.
        """
        return (self.scaled_examples / self.base_examples).to("").magnitude


class FailureTriageScenario(BaseScenario):
    """Engineers investigate failed runs before using them for training.

    Repairing system faults leaves fewer sequences to learn from. Compare training costs in
    ``result``. Rounding each probe separately could change the number of failures left.

    Notes
    -----
    Equation: training work scales with remaining failures × tokens per sequence × epochs.

    Assumptions: Probe shares cover disjoint failures.

    Excludes: Overlapping diagnoses and changes in sequence length.

    References
    ----------
    Derivation: ``FailureTriageModel`` computes failure counts and estimated training charges in
    USD. Combine attributed shares before rounding the count.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.RepairAgentFailureTriage
    >>> value = case.result.cost
    >>> print(f"{value:.3g~}")
    58.5 dollar
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    runs: int
    failure_rate: float
    probe_shares: Dict[str, float]  # failures each counterfactual probe attributes to its rung
    workload: Workload
    hardware: HardwareNode
    devices: int
    utilization: float  # model FLOPs utilization
    hourly_price: Quantity  # USD per device-hour
    sequence_tokens: int
    epochs: int

    @property
    def result(self):
        """Failure counts and estimated training charges in USD.

        Equation: training work scales with remaining failures × tokens per sequence × epochs.
        """
        from ..solvers import FailureTriageModel

        return FailureTriageModel().solve(
            self.runs,
            self.failure_rate,
            self.probe_shares,
            self.workload.effective_compute_parameters,
            self.sequence_tokens,
            self.epochs,
            self.devices,
            self.hardware.compute.peak_flops,
            self.utilization,
            self.hourly_price,
        )


class RunSplitLeakageScenario(BaseScenario):
    """Repeated attempts at a task are split between training and testing.

    More attempts give the task more chances to appear on both sides. Read ``result`` for the
    overlap probability. Holding out individual attempts can still expose the task during training.

    Notes
    -----
    Equation: overlap probability = one − probability all train − probability all test.

    Assumptions: Each attempt draws its split independently. The solver also searches for
    the first attempt count where overlap exceeds half. If the split is too uneven to reach
    that point within the search limit, ``result`` raises ``StopIteration``.

    Excludes: Grouped splits and related tasks.

    References
    ----------
    Derivation: ``RunSplitLeakageModel`` computes probability of task overlap and optional expected
    task count. Only the two unanimous outcomes keep a task together.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.EightAttemptRunSplit
    >>> value = case.result.straddle
    >>> print(f"{value:.3g}")
    0.832
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    attempts: int  # independent runs per task
    train_fraction: float  # probability of assigning a run to training
    tasks: Optional[int] = None

    @property
    def result(self):
        """Probability of task overlap and optional expected task count.

        Equation: overlap probability = one − probability all train − probability all test.
        """
        from ..solvers import RunSplitLeakageModel

        return RunSplitLeakageModel().solve(self.attempts, self.train_fraction, self.tasks)


class AdmissionOrderScenario(BaseScenario):
    """Records must pass a series of checks before admission.

    A quick check saves little if almost every record passes it. Compare times in ``result``.
    Reordering independent checks changes the work but preserves the chance of admission.

    Notes
    -----
    Equation: expected time = sum of each check duration × probability of reaching it.

    Assumptions: Checks are independent and stop at the first rejection.

    Excludes: Parallel checks and retries.

    References
    ----------
    Derivation: ``AdmissionOrderModel`` computes expected service time per candidate and per
    acceptance in seconds. A check runs only when all earlier checks pass.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.DemonstrationAdmissionOrder
    >>> value = case.result.saving_per_attempted
    >>> print(f"{value:.3g~}")
    1.27 s
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    checks: Dict[str, Tuple[float, Quantity]]  # pass probability and slot time per check
    orders: List[List[str]]
    candidates: Optional[int] = None

    @property
    def result(self):
        """Expected service time per candidate and per acceptance in seconds.

        Equation: expected time = sum of each check duration × probability of reaching it.
        """
        from ..solvers import AdmissionOrderModel

        return AdmissionOrderModel().solve(self.checks, self.orders, self.candidates)


class CorpusDenominatorsScenario(BaseScenario):
    """Training records differ in how much of their text the model learns to predict.

    Long prompts consume storage even when only short answers count as targets. Compare the shares
    in ``result``. A common record type can supply very few targets.

    Notes
    -----
    Equation: class target share = class target tokens / total target tokens.

    Assumptions: Each class has constant lengths per record. Only ``admitted_stored_share``
    divides by stored tokens in admitted classes. All other shares use the entire corpus.

    Excludes: Token weighting and repeated sampling.

    References
    ----------
    Derivation: ``CorpusDenominatorsModel`` computes fractions of records, stored tokens and target
    tokens. Weight record counts by the relevant length before taking each share.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.RecoveryPoolDenominators
    >>> value = case.result.target_share
    >>> print(f"{value:.3g}")
    0.391
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    # record count, stored tokens and target tokens per record
    classes: Dict[str, Tuple[int, Quantity, Quantity]]
    focus: str  # class whose shares are compared
    admitted: List[str]  # classes in the restricted storage denominator

    @property
    def result(self):
        """Fractions of records, stored tokens and target tokens.

        Equation: class target share = class target tokens / total target tokens.
        """
        from ..solvers import CorpusDenominatorsModel

        return CorpusDenominatorsModel().solve(self.classes, self.focus, self.admitted)


class AttemptGroupContrastScenario(BaseScenario):
    """A system tries the same task repeatedly to collect contrasting examples.

    More attempts improve ``success_yield``. Compare ``mixed_fraction`` as well. A task that nearly
    always passes rarely supplies a failure for comparison.

    Notes
    -----
    Equation: mixed probability = one − probability all pass − probability all fail.

    Assumptions: Attempts have identical independent pass probability. Each fixture consumes the
    full attempt count.

    Excludes: Correlated attempts, early stopping, and unequal attempt costs.

    References
    ----------
    Derivation: Subtract the mutually exclusive unanimous outcomes.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.EightAttemptGroupContrast
    >>> value = case.success_yield(case.pass_rates[0])
    >>> print(f"{value:.3g}")
    0.337
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    attempts: int
    pass_rates: List[float]

    def success_yield(self, pass_rate: float) -> float:
        """Dimensionless probability of at least one pass, via ``calc_independent_success``.

        Equation: one minus the probability that every attempt fails.
        """
        from ...physics.agents import calc_independent_success

        return calc_independent_success(pass_rate, self.attempts)

    def mixed_fraction(self, pass_rate: float) -> float:
        """Dimensionless probability of both pass and failure, via ``calc_mixed_outcome_fraction``.

        Equation: one minus the probabilities of all passes and all failures.
        """
        from ...physics.agents import calc_mixed_outcome_fraction

        return calc_mixed_outcome_fraction(pass_rate, self.attempts)

    def attempts_per_success(self, pass_rate: float) -> float:
        """Expected attempts spent per fixture yielding any success.

        Equation: attempts per fixture / probability of any success.
        """
        return self.attempts / self.success_yield(pass_rate)


class StagingBurstScenario(BaseScenario):
    """A collector keeps producing records while verification stalls.

    Longer timeouts hold slots and let the queue grow. Read ``result`` for the storage margin. The
    collector still needs room for arrivals while it reacts.

    Notes
    -----
    Equation: queue growth rate = arrivals per second − slots / timeout during a stall.

    Assumptions: Each stalled check occupies its slot until timeout.

    Excludes: Variable arrival rates and early cancellation.

    References
    ----------
    Derivation: ``StagingBurstModel`` computes backlog growth in records per second and storage
    demand in bytes. Multiply accumulated records by the byte ceiling per record.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.VerifierTimeoutStagingBurst
    >>> value = case.result.arrival_rate
    >>> print(f"{value:.3g~}")
    22.8 / s
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    rollouts: int  # concurrent producers
    rollout_time: Quantity
    slots: int  # parallel verifier capacity
    mean_service: Quantity
    timeout: Quantity
    record_ceiling: Quantity  # maximum bytes reserved per record
    store: Quantity  # available staging bytes
    reaction: Quantity  # delay before producers respond

    @property
    def result(self):
        """Backlog growth in records per second and storage demand in bytes.

        Equation: queue growth rate = arrivals per second − slots / timeout during a stall.
        """
        from ..solvers import StagingBurstModel

        return StagingBurstModel().solve(
            self.rollouts,
            self.rollout_time,
            self.slots,
            self.mean_service,
            self.timeout,
            self.record_ceiling,
            self.store,
            self.reaction,
        )


class CohortDispositionScenario(BaseScenario):
    """Only some attempts produce a usable training artifact.

    Every attempt still costs money. Compare ``cost_per_attempt`` with ``cost_per_artifact``. A
    lower emission yield raises the price of each useful output even if attempts cost the same.

    Notes
    -----
    Equation: cost per artifact = cost per attempt / emission yield.

    Assumptions: Dispositions partition a nonempty cohort. Artifact yield is positive for finite
    artifact cost.

    Excludes: Overlapping categories, time-varying costs, and causal claims about a yield
    intervention.

    References
    ----------
    Derivation: Spread the entire cohort bill over emitting attempts.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.CurationCohortDispositions
    >>> value = case.cost_per_artifact()
    >>> print(f"{value:.3g~}")
    20 USD
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    dispositions: Dict[str, int]  # attempt count by outcome at cutoff
    emitted: str  # outcome that supplies training artifacts
    cohort_cost: Quantity
    yield_multiple: Optional[float] = None  # a raised emission yield to compare, as a multiple

    @property
    def attempts(self) -> int:
        """Total attempt count across all disposition categories.

        Equation: sum the counts across all dispositions.
        """
        return sum(self.dispositions.values())

    @property
    def emission_yield(self) -> float:
        """Dimensionless fraction of attempts in the artifact-emitting disposition.

        Equation: emitting attempts / total attempts.
        """
        return self.dispositions[self.emitted] / self.attempts

    @property
    def cost_per_attempt(self) -> Quantity:
        """Cohort cost divided by total attempts, in USD per attempt.

        Equation: cohort bill / total attempts.
        """
        return (self.cohort_cost / self.attempts).to("USD")

    def cost_per_artifact(self, emission_yield: Optional[float] = None) -> Quantity:
        """USD per emitted artifact from ``calc_cost_per_accepted``.

        Equation: cost per attempt / chosen yield, using the cohort yield by default.
        """
        from ...physics.agents import calc_cost_per_accepted

        y = self.emission_yield if emission_yield is None else emission_yield
        return calc_cost_per_accepted(self.cost_per_attempt, y).to("USD")
