"""How a request uses compute time, memory and a place in line.

Start with ``ServingScenario``. The server reads a prompt in a pass called prefill, then
generates tokens one at a time during decode. Each request keeps the keys and values from
earlier tokens in a KV cache. Requests can share the weights even when their histories differ.

Follow ``TransformerBlockScenario`` for the arithmetic and ``KvDecodeBatchScenario`` for the
bytes read at each step. The cache cases explore admission, shared openings and pauses for
tools. The embedding and image cases show how batching changes traffic and energy.

For a service, start with ``BatchingKneeScenario``, then follow requests through batch
formation, queues, routing and replica startup. The fleet cases separate time lost to
scheduling, interruptions and slow execution. ``SingleAcceleratorLlmServiceScenario`` puts
prompt admission, memory and cost together for a chat service.

Public compatibility imports remain in ``mlsysim.engine.scenario_types``.
"""

from __future__ import annotations
import math as _math
from numbers import Integral
from typing import Any, Callable, Dict, List, Optional
from ...core.types import Quantity
from ...core.units import Q_
from ...hardware.types import HardwareNode
from ...models.types import Workload
from ...datasets.types import DatasetProfile
from .base import BaseScenario
from mlsysim.core._rounding import at_most, ceil_count, floor_count


class DecodeScenario(BaseScenario):
    """A batch of requests generates its next tokens together.

    Each request adds arithmetic, but the batch shares a read of the weights. Compare
    ``result.compute_time`` with ``result.memory_time``. Splitting the weights across devices
    shortens both times. The solver skips the capacity check, and the example's weights
    exceed the memory of a single H100.

    Notes
    -----
    Equation: DecodeBoundModel compares shard bytes divided by bandwidth with work divided by peak
    rate.

    Assumptions: Devices split the work evenly.

    Excludes: Cache reads and communication.

    References
    ----------
    Implementation references: ``mlsysim.solvers.DecodeBoundModel``.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.Llama3_70B_DecodeH100
    >>> type(case.result).__name__
    'DecodeBoundResult'
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    workload: Workload
    hardware: HardwareNode
    precision: str = "fp16"
    batch_size: int = 1
    # The chip can multiply in a different format from the one used to store weights.
    # None selects the rate for the stored format.
    peak_precision: Optional[str] = None
    # With tensor parallelism each device streams
    # and multiplies only its 1/tp_size shard of the weights.
    tp_size: int = 1  # devices sharing the weights

    @property
    def result(self):
        """Step times for arithmetic and weight reads in ms.

        Equation: compare work / peak rate with weight bytes / bandwidth per device.
        """
        from ..solvers import DecodeBoundModel

        peak = self.hardware.registered_rate(self.peak_precision) if self.peak_precision else None
        return DecodeBoundModel().solve(
            self.workload, self.hardware, self.precision, self.batch_size, peak_flops=peak, tp_size=self.tp_size
        )


class ServingScenario(BaseScenario):
    """One accelerator reads a prompt and then generates the answer.

    The chip processes many prompt tokens together. During generation it can spend most of
    each step reading weights. Check ``result.feasible`` before comparing time to first token
    with the gap between tokens. The example exceeds device memory, so its times describe
    what the chip could do if it had room for the model and cache.

    Notes
    -----
    Equation: ServingModel takes the longer of arithmetic and memory time in each phase before
    overhead.

    Assumptions: Requests have equal context lengths.

    Excludes: Waiting in line and network delays.

    References
    ----------
    Implementation references: ``mlsysim.solvers.ServingModel``.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.Llama3_70B_ServingH100
    >>> type(case.result).__name__
    'ServingResult'
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    workload: Workload
    hardware: HardwareNode
    seq_len: int  # context tokens per request
    batch_size: int = 1

    @property
    def result(self):
        """First-token time and token interval in ms, plus memory in GB.

        Equation: compare compute and transfer times separately for prefill and decode.
        """
        from ..solvers import ServingModel

        return ServingModel().solve(self.workload, self.hardware, seq_len=self.seq_len, batch_size=self.batch_size)


class QueueWaitScenario(BaseScenario):
    """Requests wait in a single line for a busy server.

    Even at the same average load, long jobs can make many short jobs wait. Read ``wait_ratio`` in
    units of mean service time. Variability costs most when the server has little idle time.

    Notes
    -----
    Equation: Mean wait in service-time units equals the busy fraction divided by the idle
    fraction, times the variability factor. Long jobs occupy the server longer, so arrivals
    encounter them more often and wait longer when they do. That gives service time its squared
    weight. Only spare capacity can clear the backlog.

    Assumptions: The server takes requests in arrival order and stays below saturation.
    Arrivals are Poisson. Service times are independent draws from the same distribution
    with finite variance.

    Excludes: Priority scheduling and parallel servers.

    References
    ----------
    Implementation references: ``mlsysim.physics.serving.calc_mg1_wait_ratio``.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.Mg1MixedJobQueueAt80
    >>> round(case.load_factor, 4)
    4.0
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    utilization: float
    service_cv: float  # standard deviation of service time divided by its mean

    @property
    def load_factor(self) -> float:
        """Load multiplier for mean wait.

        Equation: busy fraction / idle fraction.
        """
        return self.utilization / (1 - self.utilization)

    @property
    def variability_factor(self) -> float:
        """Multiplier due to variation in service duration.

        Equation: average of unity and squared service coefficient of variation.
        """
        return (1 + self.service_cv**2) / 2

    @property
    def wait_ratio(self) -> float:
        """Mean wait in units of mean service time.

        Equation: load factor × variability factor.
        """
        from ...physics.serving import calc_mg1_wait_ratio

        return calc_mg1_wait_ratio(self.utilization, self.service_cv)


class SchedulingSnapshotScenario(BaseScenario):
    """A scheduler has assigned devices to jobs that need to start together.

    A job missing a device cannot run a synchronous step. Only complete groups count toward
    ``scheduling_goodput``. Even those devices can sit idle waiting for input.

    Notes
    -----
    Equation: Subtract the incomplete groups from the assigned share.

    Assumptions: All shares use the same offered capacity.

    Excludes: Changes over time and job priorities.

    References
    ----------
    Derivation: A device belongs to a complete group, an incomplete group or no group. Only the
    first category can advance a step.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.SharedPoolSchedulingSnapshot
    >>> round(float(case.scheduling_goodput), 3)
    0.65
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    assigned_share: float  # fraction of offered devices held by jobs
    incomplete_gang_share: float  # fraction held by groups missing devices
    input_wait_share: float  # fraction stalled on input in complete groups

    @property
    def scheduling_goodput(self) -> float:
        """Fraction of devices in complete groups.

        Equation: assigned share minus incomplete share.
        """
        return self.assigned_share - self.incomplete_gang_share

    @property
    def scheduling_loss(self) -> float:
        """Fraction outside complete groups.

        Equation: one minus scheduling goodput.
        """
        return 1 - self.scheduling_goodput

    @property
    def unassigned_share(self) -> float:
        """Fraction without an assignment.

        Equation: one minus assigned share.
        """
        return 1 - self.assigned_share

    @property
    def executing_share(self) -> float:
        """Fraction running after input stalls.

        Equation: complete share minus input wait share.
        """
        return self.scheduling_goodput - self.input_wait_share

    @property
    def input_wait_of_held(self) -> float:
        """Fraction of devices in complete groups waiting for input.

        Equation: input wait share / complete share.
        """
        return self.input_wait_share / self.scheduling_goodput

    @property
    def partial_hold_ceiling(self) -> float:
        """Upper bound on the share in complete groups at the current assignment.

        Equation: complete share plus incomplete share equals the assigned share.
        Reaching it requires regrouping all assigned devices without adding any.
        """
        return self.scheduling_goodput + self.incomplete_gang_share


class RuntimeGoodputScenario(BaseScenario):
    """A training job loses time to interruptions and slow input.

    Larger jobs expose more devices to failure, while the input wait stays the same in the sweep.
    Read ``result.runtime_goodput`` for the fraction of held time that produces lasting work.
    Use ``crossover`` to find where checkpointing, lost work and recovery outweigh input stalls.

    Notes
    -----
    Equation: RuntimeGoodputModel accounts for checkpoint writes, lost work and recovery within the
    allocation.

    Assumptions: The checkpoint scales with parameter count.

    Excludes: Time waiting for an allocation.

    References
    ----------
    Implementation references: ``mlsysim.solvers.RuntimeGoodputModel.solve``.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.Llama2_70BRuntimeGoodput128
    >>> round(float(case.checkpoint_bytes.to('B').magnitude), 3)
    980000000000.0
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    failures: Any  # SeriesFailureScenario
    workload: Workload
    bytes_per_param: Quantity
    recovery: Any  # startup and recovery costs
    input_wait: float  # share of held time
    window: Quantity  # held time per launch
    lost_work: Quantity  # work since the last save, per forced preemption
    preemption_rate: Quantity  # forced preemptions per unit time

    @property
    def checkpoint_bytes(self) -> Quantity:
        """Checkpoint size in bytes.

        Equation: parameter count × bytes per parameter.
        """
        from ...physics.quantities import memory_from_params

        return memory_from_params(self.workload.parameters, self.bytes_per_param).to("byte")

    @property
    def result(self):
        """Fraction of held time spent on work the job keeps.

        Equation: deduct input stalls and interruption costs from held time as in
        RuntimeGoodputModel.
        """
        from ..solvers import RuntimeGoodputModel

        return RuntimeGoodputModel().solve(
            self.failures.result.mtbf,
            self.checkpoint_bytes,
            self.recovery,
            self.input_wait,
            self.window,
            self.lost_work,
            self.preemption_rate,
        )

    def at(self, n_devices: int) -> "RuntimeGoodputScenario":
        """Scenario at another device count.

        Equation: replace only the device count in the failure model.
        """
        return self.variant(failures=self.failures.variant(n_devices=n_devices))

    def sweep(self, sizes: List[int]) -> Dict[int, Any]:
        """Runtime results by device count.

        Equation: evaluate the same job at each requested size.
        """
        return {n: self.at(n).result for n in sizes}

    def crossover(self, step: int) -> int:
        """First sampled device count where failure-related losses exceed input wait.

        Equation: increase the device count by step until checkpointing, rework and recovery
        together exceed input wait. Startup and forced preemption do not enter this comparison.
        """
        if isinstance(step, bool) or not isinstance(step, Integral) or step <= 0:
            raise ValueError("step must be a positive integer number of devices")
        n = self.failures.n_devices
        while self.at(n).result.failure_side <= self.input_wait:
            n += step
        return n


class GoodputScenario(BaseScenario):
    """A fleet loses useful work at several stages.

    A job must acquire devices, keep the work it runs and use the hardware efficiently. Read
    ``result.mpg`` for the fraction that survives all stages. Improving one stage leaves losses at
    the others in place.

    Notes
    -----
    Equation: GoodputModel multiplies scheduling, runtime and program goodput.

    Assumptions: Each fraction applies to time left by the preceding stage.

    Excludes: Interactions that would change the supplied fractions.

    References
    ----------
    Implementation references: ``mlsysim.solvers.GoodputModel.solve``.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.Llama2_70BSharedPoolGoodput128
    >>> round(float(case.result.mpg), 3)
    0.282
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    scheduling: float  # fraction of offered time allocated
    runtime: float  # fraction of held time spent on retained work
    program: float  # fraction of ideal performance on retained steps
    ceilings: Dict[str, float] = {}  # upper bounds by goodput component
    device_hour_rate: Optional[Quantity] = None  # cost per device hour

    @property
    def result(self):
        """Fraction of ideal fleet work delivered.

        Equation: scheduling × runtime × program goodput.
        """
        from ..solvers import GoodputModel

        return GoodputModel().solve(self.scheduling, self.runtime, self.program, self.ceilings, self.device_hour_rate)

    def trade_ratio(self, other: "GoodputScenario") -> float:
        """Useful work relative to this configuration.

        Equation: other goodput / current goodput.
        """
        return other.result.mpg / self.result.mpg


class FleetMfuScenario(BaseScenario):
    """A training step grows from one node to a fleet.

    More devices raise peak arithmetic capacity, but a longer step can consume that gain. Compare
    ``scaling_efficiency`` with unity to see how well each device keeps up. A longer step can still
    be efficient if it handles more tokens.

    Notes
    -----
    Equation: Divide fleet model FLOP utilization by node utilization.

    Assumptions: Both runs use the same device peak and work estimate.

    Excludes: Attributing extra time to any particular bottleneck.

    References
    ----------
    Derivation: Peak work is the product of device count, peak rate and elapsed time. Compare useful
    work with that product separately for each run.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.Llama2_70BFleetMfu128
    >>> round(float(case.node_useful_work.to('flop').magnitude), 3)
    9542400000000000.0
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    workload: Workload
    hardware: HardwareNode
    node_devices: int
    fleet_devices: int
    node_tokens: int  # tokens per node step
    fleet_tokens: int  # tokens per fleet step
    node_step_time: Quantity
    fleet_step_time: Quantity

    def _useful(self, tokens: int) -> Quantity:
        from ...physics.transformer import calc_transformer_training_flops

        return calc_transformer_training_flops(self.workload.effective_compute_parameters, tokens)

    @property
    def node_useful_work(self) -> Quantity:
        """Useful training FLOPs per node step.

        Equation: training FLOPs per token × node tokens.
        """
        return self._useful(self.node_tokens)

    @property
    def fleet_useful_work(self) -> Quantity:
        """Useful training FLOPs per fleet step.

        Equation: training FLOPs per token × fleet tokens.
        """
        return self._useful(self.fleet_tokens)

    @property
    def fleet_peak_work(self) -> Quantity:
        """FLOPs available at peak during a fleet step.

        Equation: device count × peak FLOPs per second × step duration.
        """
        return self.fleet_devices * self.hardware.compute.peak_flops * self.fleet_step_time

    @property
    def node_mfu(self) -> float:
        """Fraction of node peak used for model work.

        Equation: node work / peak node work over the step.
        """
        peak = self.node_devices * self.hardware.compute.peak_flops * self.node_step_time
        return (self.node_useful_work / peak).to("").magnitude

    @property
    def fleet_mfu(self) -> float:
        """Fraction of fleet peak used for model work.

        Equation: fleet work / peak fleet work over the step.
        """
        return (self.fleet_useful_work / self.fleet_peak_work).to("").magnitude

    @property
    def scaling_efficiency(self) -> float:
        """Fraction of node utilization retained at scale.

        Equation: fleet utilization / node utilization.
        """
        return self.fleet_mfu / self.node_mfu

    @property
    def extra_step_time(self) -> Quantity:
        """Additional milliseconds per fleet step.

        Equation: fleet time minus node time.
        """
        return (self.fleet_step_time - self.node_step_time).to("ms")

    @property
    def extra_share(self) -> float:
        """Signed fraction of fleet time beyond the node step.

        Equation: extra time / fleet time.
        """
        return (self.extra_step_time / self.fleet_step_time).to("").magnitude


class CompilationPaybackScenario(BaseScenario):
    """A server spends time compiling a faster token generator.

    Each token saves a little time until the savings cover the build. Use ``time_to_repay`` for a
    single copy. Sharing the build spreads that cost across replicas, while rebuilding everywhere
    consumes device hours on each replica.

    Notes
    -----
    Equation: Divide build time by savings per token and then by the compiled token rate.

    Assumptions: Step components add and compilation saves time.

    Excludes: Idle gaps and changes in request mix.

    References
    ----------
    Derivation: Each generated token earns back the difference between the original and compiled
    step durations. At break-even those differences sum to the build time.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.Decode13BCompilationPayback
    >>> round(float(case.step_fraction), 3)
    0.635
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    token_rate: Quantity  # eager tokens per second
    step_time: Quantity  # eager time per token, as the example carries it
    shares: Dict[str, float]  # fraction of step time by component
    removed: Dict[str, float]  # fraction eliminated within each component
    builds: Dict[str, Quantity]  # compile duration by build name
    replicas: int
    gpus_per_replica: int = 1
    replica_life: Optional[Quantity] = None  # held time of a short-lived replica

    @property
    def step_fraction(self) -> float:
        """Fraction of the original step left after compilation.

        Equation: sum each time share times its remaining fraction.
        """
        return sum(v * (1 - self.removed.get(k, 0)) for k, v in self.shares.items())

    @property
    def compiled_step(self) -> Quantity:
        """Compiled step duration in ms.

        Equation: original duration × remaining fraction.
        """
        return (self.step_time * self.step_fraction).to("ms")

    @property
    def saved_per_token(self) -> Quantity:
        """Milliseconds saved per token.

        Equation: original time minus compiled time.
        """
        return (self.step_time - self.compiled_step).to("ms")

    @property
    def compiled_rate(self) -> Quantity:
        """Compiled tokens per second.

        Equation: reciprocal of compiled step time.
        """
        return (1 / self.compiled_step).to("1/second")

    @property
    def speedup(self) -> float:
        """Token rate relative to the supplied baseline.

        Equation: compiled rate / baseline rate.
        """
        return (self.compiled_rate / self.token_rate).to("").magnitude

    def tokens_to_repay(self, build: str) -> float:
        """Tokens needed to recover the build time.

        Equation: build duration / time saved per token.
        """
        return (self.builds[build] / self.saved_per_token).to("").magnitude

    def time_to_repay(self, build: str) -> Quantity:
        """Minutes of generation to recover the build cost.

        Equation: repayment tokens / compiled rate.
        """
        return (self.tokens_to_repay(build) / self.compiled_rate).to("minute")

    def shared_repay(self, build: str) -> Quantity:
        """Seconds to repay a build shared across busy replicas.

        Equation: single replica repayment time / replicas.
        """
        return (self.time_to_repay(build) / self.replicas).to("second")

    def rollout_cost(self, build: str) -> Quantity:
        """Device hours spent building separately on every replica.

        Equation: build time × devices per replica × replicas.
        """
        return (self.builds[build] * self.gpus_per_replica * self.replicas).to("hour")

    def build_share(self, build: str) -> float:
        """Fraction of replica lifetime spent building.

        Equation: build time / replica lifetime.
        """
        return (self.builds[build] / self.replica_life).to("").magnitude


class TraceVolumeScenario(BaseScenario):
    """Every device records a trace during the same interval.

    A short capture on one device can still fill the storage system when the fleet records together.
    Read ``total`` for the space needed. The per-device volume already covers the window.

    Notes
    -----
    Equation: Multiply bytes collected per device by the device count.

    Assumptions: Devices write equal amounts.

    Excludes: Compression and transfer time.

    References
    ----------
    Derivation: Concatenating device traces adds their sizes without multiplying by elapsed time
    again.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.NsightTraceVolume1K
    >>> round(float(case.total.to('GB').magnitude), 3)
    512.0
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    per_device: Quantity  # trace bytes per device for one window
    devices: int
    window: Quantity

    @property
    def total(self) -> Quantity:
        """Fleet trace size in GB.

        Equation: per-device volume × devices.
        """
        return (self.per_device * self.devices).to("GB")


class ServingTaxScenario(BaseScenario):
    """A request crosses service boundaries on its way to the model.

    Model execution leaves only ``outside_model`` for everything else. Compare that remainder with
    the time for all exchanges. Even a small delay per exchange adds up when the calls run in
    sequence.

    Notes
    -----
    Equation: Subtract model time from the latency target.

    Assumptions: Exchanges run in series.

    Excludes: Overlap and retries.

    References
    ----------
    Derivation: Execution and external work share one deadline. A negative remainder means execution
    alone misses it.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.InteractiveRequestServingTax
    >>> round(float(case.outside_model.to('ms').magnitude), 3)
    30.0
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    latency_target: Quantity
    model_time: Quantity  # model execution on an idle replica
    exchanges: int  # sequential network exchanges on the request path
    exchange_low: Quantity
    exchange_high: Quantity

    @property
    def outside_model(self) -> Quantity:
        """Milliseconds left for work outside the model.

        Equation: target minus model time.
        """
        return (self.latency_target - self.model_time).to("ms")

    @property
    def exchanges_low(self) -> Quantity:
        """Total exchange time in ms at the low estimate.

        Equation: exchanges × low delay.
        """
        return (self.exchanges * self.exchange_low).to("ms")

    @property
    def exchanges_high(self) -> Quantity:
        """Total exchange time in ms at the high estimate.

        Equation: exchanges × high delay.
        """
        return (self.exchanges * self.exchange_high).to("ms")


class BatchingKneeScenario(BaseScenario):
    """A server pays a startup cost each time it runs a batch.

    Larger batches spread startup over more requests but keep each member waiting longer. At
    ``knee`` the requests together cost as much as startup. In the vision example that happens at 2
    requests, where throughput reaches half its limiting rate.

    Notes
    -----
    Equation: Divide startup time by the extra time per request.

    Assumptions: Each additional request costs the same time.

    Excludes: Waiting for the batch to fill.

    References
    ----------
    Implementation references: ``mlsysim.physics.serving.calc_batch_knee``, ``mlsysim.physics.serving.calc_batch_throughput_share``.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> scenario = Scenarios.VisionBatchingKnee
    >>> round(scenario.knee, 6)
    2.0
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    fixed_time: Quantity  # paid once per batch
    per_request_time: Quantity  # added per request
    batch_sizes: List[int] = []  # batch sizes at which the service is reported

    @property
    def knee(self) -> float:
        """Batch size where startup and request work take equal time.

        Equation: startup time / time per request.
        """
        from ...physics.serving import calc_batch_knee

        return calc_batch_knee(self.fixed_time, self.per_request_time)

    def throughput_share(self, batch_size) -> float:
        """Fraction of limiting throughput reached.

        Equation: batch size / (batch size + knee).
        """
        from ...physics.serving import calc_batch_throughput_share

        return calc_batch_throughput_share(batch_size, self.fixed_time, self.per_request_time)

    # Startup is paid once, even when several requests share a batch.
    def service_time(self, batch_size) -> Quantity:
        """Milliseconds to serve a batch.

        Equation: startup time + batch size × incremental time.
        """
        return (self.fixed_time + batch_size * self.per_request_time).to("ms")

    def throughput(self, batch_size) -> Quantity:
        """Requests per second with batches always ready.

        Equation: batch size / batch duration.
        """
        return (batch_size / self.service_time(batch_size)).to("1/second")

    def time_per_request(self, batch_size) -> Quantity:
        """Amortized milliseconds per request.

        Equation: batch duration / batch size.
        """
        return (self.service_time(batch_size) / batch_size).to("ms")

    def fixed_share(self, batch_size) -> float:
        """Fraction of service time spent on startup.

        Equation: startup time / batch duration.
        """
        return (self.fixed_time / self.service_time(batch_size)).to("").magnitude


class LittlesLawScenario(BaseScenario):
    """A service must keep up with arrivals while leaving room for bursts.

    Use ``replicas_needed`` to size the fleet at the target utilization. Requests waiting in line
    count toward ``in_flight`` even when they occupy no execution slot.

    Notes
    -----
    Equation: Round up arrival rate divided by target throughput per replica.

    Assumptions: Steady traffic and full batches.

    Excludes: A guarantee on individual wait times.

    References
    ----------
    Implementation references: ``mlsysim.physics.serving.calc_littles_law_occupancy``.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> scenario = Scenarios.VisionServingLittlesLaw
    >>> round(scenario.in_flight, 6)
    100.0
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    arrival_rate: Quantity
    time_in_system: Quantity
    batch_size: Optional[int] = None
    batch_service_time: Optional[Quantity] = None
    utilization_target: Optional[float] = None  # target busy fraction per replica

    @property
    def in_flight(self) -> float:
        """Mean requests waiting or running.

        Equation: arrival rate × time in system.
        """
        from ...physics.serving import calc_littles_law_occupancy

        return calc_littles_law_occupancy(self.arrival_rate, self.time_in_system).to("").magnitude

    @property
    def replica_throughput(self) -> Quantity:
        """Requests per second per busy replica.

        Equation: batch size / batch service time.
        """
        return (self.batch_size / self.batch_service_time).to("1/second")

    @property
    def throughput_floor(self) -> int:
        """Minimum replica count at saturation.

        Equation: round up arrival rate / replica throughput.
        """
        return ceil_count((self.arrival_rate / self.replica_throughput).to("").magnitude)

    @property
    def replicas_needed(self) -> int:
        """Replica count at the target load.

        Equation: round up arrival rate / (replica throughput × target utilization).
        """
        return ceil_count((self.arrival_rate / (self.utilization_target * self.replica_throughput)).to("").magnitude)

    @property
    def executing_positions(self) -> int:
        """Available execution slots.

        Equation: replicas needed × batch size.
        """
        return self.replicas_needed * self.batch_size

    @property
    def mean_executing(self) -> float:
        """Mean occupied execution slots.

        Equation: arrival rate × batch service time.
        """
        return (self.arrival_rate * self.batch_service_time).to("").magnitude

    @property
    def service_utilization(self) -> float:
        """Fraction of provisioned capacity in use.

        Equation: arrival rate / total replica throughput.
        """
        return (self.arrival_rate / (self.replicas_needed * self.replica_throughput)).to("").magnitude


class RequestZonesScenario(BaseScenario):
    """Several requests begin with the same sections of text.

    A cache can reuse the opening until the first differing token. Read ``shared_share`` for the
    fraction eligible for reuse. An identical section later in the prompt can still depend on
    different earlier text.

    Notes
    -----
    Equation: Divide tokens in the leading shared zones by all prompt tokens.

    Assumptions: Zone order matches prompt order.

    Excludes: Actual cache hits and eviction.

    References
    ----------
    Derivation: A prefix ends at a zone boundary. Summing only zones before that boundary excludes
    all private text.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> scenario = Scenarios.RepairRequestZones
    >>> scenario.shared_tokens
    14336
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    zones: Dict[str, int]  # zone name -> tokens, in serialization order
    shared_zones: int  # leading zones that form the invariant prefix

    @property
    def total_tokens(self) -> int:
        """Tokens in the entire request.

        Equation: sum all zone lengths.
        """
        return sum(self.zones.values())

    @property
    def shared_tokens(self) -> int:
        """Tokens in the reusable opening.

        Equation: sum the first shared zones in insertion order.
        """
        return sum(list(self.zones.values())[: self.shared_zones])

    @property
    def shared_share(self) -> float:
        """Reusable fraction of the prompt.

        Equation: opening tokens / total tokens.
        """
        return self.shared_tokens / self.total_tokens


class KvAdmissionScenario(BaseScenario):
    """A replica must fit both the model and its active conversations in memory.

    Each additional conversation needs its own keys and values. Read ``result`` for how many fit at
    the chosen length. With a given request count, ``context_fit`` turns the same budget into tokens
    per request.

    Notes
    -----
    Equation: KvAdmissionModel divides memory left after weights and reserve by cache bytes per
    request.

    Assumptions: Devices pool memory and contexts have equal length.

    Excludes: Block rounding and prefix reuse.

    References
    ----------
    Implementation reference: ``mlsysim.solvers.KvAdmissionModel.solve`` documents
    the composed equation and its sources.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> scenario = Scenarios.Llama3_70BLongContextAdmissionDgxH100
    >>> scenario.result.head_dim
    128
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    workload: Workload
    accelerators: int
    hbm_per_accelerator: Quantity
    weight_bytes_per_param: Quantity
    reserve: Quantity  # memory withheld for the runtime
    context_tokens: int
    kv_bytes_per_elem: Quantity
    # Default concurrency for context_fit when the caller omits the count.
    requests: Optional[int] = None

    @property
    def result(self):
        """Cache budget in GB and number of complete requests that fit.

        Equation: round down available cache bytes / bytes per request.
        """
        from ..solvers import KvAdmissionModel

        return KvAdmissionModel().solve(
            self.workload,
            self.accelerators,
            self.hbm_per_accelerator,
            self.weight_bytes_per_param,
            self.reserve,
            self.context_tokens,
            self.kv_bytes_per_elem,
        )

    def context_fit(self, requests: Optional[int] = None) -> float:
        """Unrounded tokens per request. Supply a count here if the case has none.

        Equation: cache budget / (requests × cache bytes per token).
        """
        r = self.result
        n = self.requests if requests is None else requests
        return (r.kv_budget / (n * r.kv_per_token)).to("").magnitude


class PrefixSharingScenario(BaseScenario):
    """Users share an opening prompt and then write different endings.

    Keeping the opening once saves both memory and repeated prompt work. Read ``reduction`` for the
    fraction of cache bytes saved. Each new user still needs space for a private ending.

    Notes
    -----
    Equation: Count the prefix once and add all private tokens before multiplying by bytes per
    token.

    Assumptions: The opening stays cached for every user.

    Excludes: Block boundaries and eviction.

    References
    ----------
    Implementation references: ``mlsysim.physics.memory.calc_kv_cache_size``.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> scenario = Scenarios.ChatbotSharedSystemPrompt
    >>> round(scenario.capacity_ratio, 6)
    4.98008
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    workload: Workload
    prefix_tokens: int
    users: int
    unique_tokens_per_user: int
    kv_width: int  # key-value heads x head width cached per layer
    bytes_per_elem: Quantity

    @property
    def tokens_per_user(self) -> int:
        """Tokens per conversation.

        Equation: prefix length + private length.
        """
        return self.prefix_tokens + self.unique_tokens_per_user

    @property
    def tokens_unshared(self) -> int:
        """Stored positions without sharing.

        Equation: users × tokens per conversation.
        """
        return self.tokens_per_user * self.users

    @property
    def tokens_shared(self) -> int:
        """Stored positions with sharing.

        Equation: prefix length + users × private length.
        """
        return self.prefix_tokens + self.unique_tokens_per_user * self.users

    def _kv(self, tokens: int) -> Quantity:
        from ...physics.memory import calc_kv_cache_size

        return calc_kv_cache_size(self.workload.layers, 1, self.kv_width, tokens, 1, self.bytes_per_elem)

    @property
    def kv_unshared(self) -> Quantity:
        """Cache bytes with independent copies.

        Equation: unshared positions × key and value bytes across layers per position.
        """
        return self._kv(self.tokens_unshared)

    @property
    def kv_shared(self) -> Quantity:
        """Cache bytes with one common opening.

        Equation: shared layout positions × cache bytes per position.
        """
        return self._kv(self.tokens_shared)

    @property
    def reduction(self) -> float:
        """Fraction of memory saved.

        Equation: one minus shared bytes / unshared bytes.
        """
        return 1 - (self.kv_shared / self.kv_unshared).to("").magnitude

    @property
    def capacity_ratio(self) -> float:
        """Storage multiple without sharing.

        Equation: unshared bytes / shared bytes.
        """
        return (self.kv_unshared / self.kv_shared).to("").magnitude

    @property
    def prefill_tokens_skipped(self) -> int:
        """Prompt tokens that later users skip.

        Equation: prefix length × users after the first.
        """
        return (self.users - 1) * self.prefix_tokens


class PrecisionDividendScenario(BaseScenario):
    """A server stores weights and cached tokens in fewer bytes.

    Smaller weights free memory once, but smaller keys and values save space for every request.
    Compare the batch limits in ``result``. A small saving can leave the batch unchanged if another
    complete request still cannot fit.

    Notes
    -----
    Equation: PrecisionDividendModel divides the remaining memory by each format's cache size per
    request.

    Assumptions: The context length stays the same across formats.

    Excludes: Accuracy changes and conversion time.

    References
    ----------
    Implementation reference: ``mlsysim.solvers.PrecisionDividendModel.solve`` documents
    the composed equation and its sources.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> scenario = Scenarios.Llama2_70BPrecisionDividendGqaTp8
    >>> round((scenario.result.weights_per_device).to('B').magnitude, 6)
    17500000000.0
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    workload: Workload
    tp_size: int  # devices sharing the weights
    hbm_per_accelerator: Quantity
    context_tokens: int
    kv_heads: int
    weight_bytes: Quantity  # bytes per original weight
    weight_bytes_low: Quantity  # bytes per reduced-precision weight
    kv_bytes: Quantity  # bytes per original cache value
    kv_bytes_low: Quantity  # bytes per reduced-precision cache value

    @property
    def result(self):
        """Whole requests that fit at each precision.

        Equation: round down memory left by weights / cache bytes per request.
        """
        from ..solvers import PrecisionDividendModel

        return PrecisionDividendModel().solve(
            self.workload,
            self.tp_size,
            self.hbm_per_accelerator,
            self.context_tokens,
            self.kv_heads,
            self.weight_bytes,
            self.weight_bytes_low,
            self.kv_bytes,
            self.kv_bytes_low,
        )


class KvAttentionDesignScenario(BaseScenario):
    """Different attention designs save different amounts of history.

    Some heads keep separate keys and values, others share them, and a latent representation stores
    a compressed state. Compare session sizes in ``result``. Similar weight counts can hide very
    different memory needs.

    Notes
    -----
    Equation: KvAttentionDesignModel multiplies saved values per token across layers by value size
    and session length.

    Assumptions: All sessions use the same token count.

    Excludes: The work to reconstruct compressed state.

    References
    ----------
    Implementation reference: ``mlsysim.solvers.KvAttentionDesignModel.solve`` documents
    the composed equation and its sources.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> scenario = Scenarios.KvBytesPerTokenByAttentionDesign
    >>> round(scenario.result.mha_over_mla, 6)
    67.147541
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    models: List[Workload]  # display order
    mha: Workload  # multi-head attention
    gqa: Workload  # grouped-query attention
    mla: Workload  # multi-head latent attention
    precision: str = "fp16"
    session_tokens: int  # one long session, for the GQA and MLA references

    @property
    def result(self):
        """Cache bytes per token and per session.

        Equation: saved values across layers × bytes per value, multiplied by length for a session.
        """
        from ..solvers import KvAttentionDesignModel

        return KvAttentionDesignModel().solve(
            self.models, self.mha, self.gqa, self.mla, self.precision, self.session_tokens
        )


class PagedAllocationScenario(BaseScenario):
    """A server can reserve the longest reply up front or allocate memory as it grows.

    Short replies leave much of a reservation empty. Compare request counts in ``result``. Smaller
    blocks reduce the space stranded in each last block.

    Notes
    -----
    Equation: PagedAllocationModel divides the cache budget by bytes per request under each
    policy. A reservation covers the maximum length. For paging, add the probabilities that
    a request needs each successive block to get the expected block count.

    Assumptions: Final lengths follow a capped exponential distribution fitted to the mean.
    Even when the mean fills whole blocks, individual requests can leave a block partly empty.

    Excludes: Allocator latency and other length distributions.

    References
    ----------
    Implementation reference: ``mlsysim.solvers.PagedAllocationModel.solve`` documents
    the composed equation and its sources.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> scenario = Scenarios.CappedRequestsPagedAllocation
    >>> round((scenario.result.reservation).to('B').magnitude, 6)
    10737418240
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    pool: KvAdmissionScenario
    cap: int  # admission cap, tokens
    mean_final: int  # mean final length, tokens
    small_block: int  # tokens per block
    large_block: int  # tokens per block

    @property
    def result(self):
        """Request capacity under reservations and paging.

        Equation: divide the pool by the bytes held per request under each policy.
        """
        from ..solvers import PagedAllocationModel

        p = self.pool.result
        return PagedAllocationModel().solve(
            p.kv_per_token, p.kv_budget, self.cap, self.mean_final, self.small_block, self.large_block
        )


class KvForkCopyScenario(BaseScenario):
    """A search splits a common prompt into independent continuations.

    Copying the opening lets each branch own its state. Read ``copied`` for the resulting traffic in
    bytes. Even a branch that adds very little text receives the entire prefix.

    Notes
    -----
    Equation: Multiply branch count by prefix length and cache bytes per token.

    Assumptions: Every branch receives a full copy.

    Excludes: Shared blocks and copy latency.

    References
    ----------
    Derivation: Each branch receives the same number of cached positions and each position carries
    the same number of bytes.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> scenario = Scenarios.ForkedCandidatesPrefixCopy
    >>> round((scenario.copied).to('B').magnitude, 6)
    10737418240
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    pool: KvAdmissionScenario
    prefix_tokens: int
    branches: int

    @property
    def copied(self) -> Quantity:
        """Prefix bytes copied across branches.

        Equation: branches × prefix tokens × bytes per token.
        """
        return self.branches * self.prefix_tokens * self.pool.result.kv_per_token


class PrefixRebuildScenario(BaseScenario):
    """A server has lost the cached opening of a prompt.

    Rebuilding the prefix costs both dense arithmetic and causal attention. On a cache hit,
    the server still reads the weights, which can take longer than the new text's dense
    arithmetic. Compare the two paths in ``result.rebuild_over_hit``.

    Notes
    -----
    Equation: PrefixRebuildModel divides prefix work by sustained compute rate. For a hit,
    it takes the longer of the weight read and the suffix's dense computation.

    Assumptions: The node sustains the specified fraction of peak.

    Excludes: Weight reads during rebuild, cache lookup and queueing. The hit estimate
    omits attention and cache reads for new tokens, so it can be low for long prefixes.

    References
    ----------
    Implementation reference: ``mlsysim.solvers.PrefixRebuildModel.solve`` documents
    the composed equation and its sources.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> scenario = Scenarios.InvariantPrefixRebuildDgxH100
    >>> round(scenario.result.n_params, 6)
    70600000000.0
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    workload: Workload
    node: Any
    precision: str = "fp16"
    prefix_tokens: int
    suffix_tokens: int
    utilization: float  # sustained share of the node's peak rate

    @property
    def result(self):
        """Rebuild and suffix times in ms.

        Equation: compare rebuild time with the longer of suffix compute and weight read time.
        """
        from ..solvers import PrefixRebuildModel

        return PrefixRebuildModel().solve(
            self.workload, self.node, self.precision, self.prefix_tokens, self.suffix_tokens, self.utilization
        )


class ChunkedPrefillScenario(BaseScenario):
    """A long prompt arrives while other users are reading generated text.

    Processing the whole prompt delays their next token. Compare that gap in ``result``
    with a step that processes a prompt chunk and the active decode tokens together.
    Smaller chunks deliver tokens more often but can require more reads of the weights.

    Notes
    -----
    Equation: ChunkedPrefillModel compares separate prompt and decode steps with one step
    that processes a chunk alongside the active decodes.

    Assumptions: Only lengths are needed for ``iterations``. Timing requires both ``prefill``
    and ``decodes``.

    Excludes: Other arrivals and scheduling delays.

    References
    ----------
    Implementation reference: ``mlsysim.solvers.ChunkedPrefillModel.solve`` documents
    the composed equation and its sources.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> scenario = Scenarios.LongPromptChunkedPrefill
    >>> scenario.iterations
    20
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    # Counting chunks needs only lengths. Timing also needs prefill and decode inputs.
    prompt_tokens: int
    chunk_tokens: int
    prefill: Optional[PrefixRebuildScenario] = None  # model, node, and sustained rate
    decodes: Optional[int] = None  # ongoing decode requests

    @property
    def iterations(self) -> int:
        """Prompt chunks including a partial last chunk.

        Equation: round up prompt length / chunk length.
        """
        return _math.ceil(self.prompt_tokens / self.chunk_tokens)

    @property
    def result(self):
        """Token gaps in ms when prefill and decodes are supplied.

        Equation: compare separate steps with a joint step for decodes and the largest chunk.
        """
        from ..solvers import ChunkedPrefillModel

        p = self.prefill.result
        return ChunkedPrefillModel().solve(
            self.prefill.workload.effective_compute_parameters,
            p.sustained_rate,
            p.weight_read_time,
            self.decodes,
            self.prompt_tokens,
            self.chunk_tokens,
        )


class TensorParallelSpeedupScenario(BaseScenario):
    """Devices split the matrix work of a layer and then exchange partial results.

    More devices shorten the arithmetic but leave the exchange time in each layer. Read ``speedup``
    to see when communication consumes the savings. A parallel layer can take longer than a serial
    one.

    Notes
    -----
    Equation: Divide serial time by the sum of split compute time and collective delays.

    Assumptions: Phases split evenly and exchanges run in series.

    Excludes: Link contention and overlap.

    References
    ----------
    Derivation: Every device finishes its share before the layer completes. Each collective then
    adds its full delay to the critical path.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> scenario = Scenarios.Llama2_70BPrefillTensorParallel8
    >>> round(scenario.speedup, 6)
    6.896552
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    serial_layer_times: Dict[str, Quantity]  # compute per layer on one device, by phase
    tp_size: int  # devices sharing the weights
    allreduce_time: Quantity  # per collective
    collectives_per_layer: int = 2
    layers: int

    def sharded(self, phase: str) -> Quantity:
        """Milliseconds per device for one phase.

        Equation: serial phase time / devices.
        """
        return (self.serial_layer_times[phase] / self.tp_size).to("ms")

    @property
    def serial_layer_time(self) -> Quantity:
        """Serial milliseconds per layer.

        Equation: sum the phase durations.
        """
        return sum(self.serial_layer_times.values(), Q_(0, "ms")).to("ms")

    @property
    def sharded_compute_time(self) -> Quantity:
        """Parallel compute time per layer in ms.

        Equation: serial time / devices.
        """
        return (self.serial_layer_time / self.tp_size).to("ms")

    @property
    def parallel_layer_time(self) -> Quantity:
        """Milliseconds per layer including communication.

        Equation: split compute time + exchanges × time per exchange.
        """
        return (
            sum((self.sharded(p) for p in self.serial_layer_times), Q_(0, "ms"))
            + self.collectives_per_layer * self.allreduce_time
        ).to("ms")

    @property
    def speedup(self) -> float:
        """Layer speedup factor.

        Equation: serial time / parallel time.
        """
        return (self.serial_layer_time / self.parallel_layer_time).to("").magnitude

    @property
    def serial_total(self) -> Quantity:
        """Serial milliseconds for the stack.

        Equation: layers × serial layer time.
        """
        return (self.serial_layer_time * self.layers).to("ms")

    @property
    def parallel_total(self) -> Quantity:
        """Parallel milliseconds for the stack.

        Equation: layers × parallel layer time.
        """
        return (self.parallel_layer_time * self.layers).to("ms")


class DecodeBudgetScenario(BaseScenario):
    """A team budgets the time between output tokens.

    Lower precision shortens matrix products, while fusion changes several other intervals. Compare
    ``totals`` with the target and with ``floor``. A budget can meet the target on paper yet leave
    too little time to read the weights.

    Notes
    -----
    Equation: Sum the revised intervals and compare with shard bytes divided by bandwidth.

    Assumptions: Give nonoverlapping time shares in order of matrix multiplication,
    attention, elementwise operations, all-reduce and launch overhead. The cuts follow
    positions in ``baseline_shares`` regardless of the labels in ``intervals``.

    Excludes: Evidence that the proposed cuts are attainable.

    References
    ----------
    Derivation: A fractional cut scales an existing interval. An absolute replacement discards the
    old duration entirely.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> scenario = Scenarios.Llama3_70B_ReplicaDecodeBudget
    >>> round((scenario.floor).to('ms').magnitude, 6)
    5.223881
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    workload: Workload
    tp_size: int  # devices sharing the weights
    accelerator: HardwareNode
    weight_bytes_per_param: Quantity
    tpot_target: Quantity  # target time between output tokens
    baseline_step: Quantity
    intervals: List[str]  # GEMM, attention, element-wise, AllReduce, launch
    baseline_shares: List[float]  # share of step duration in each interval
    gemm_cut: float  # after precision: share of GEMM time removed
    attention_cut: float  # after fusion: share of attention time removed
    fused_elementwise: Quantity
    replay_overhead: Quantity
    collective_launch: Quantity
    allreduces_per_layer: int = 2

    @property
    def baseline(self) -> List[float]:
        """Milliseconds per original interval.

        Equation: step duration × each interval share.
        """
        total = self.baseline_step.to("ms").magnitude
        return [total * s for s in self.baseline_shares]

    @property
    def after_precision(self) -> List[float]:
        """Milliseconds per interval after changing precision.

        Equation: scale only matrix multiplication by the remaining fraction.
        """
        r = self.baseline.copy()
        r[0] *= 1 - self.gemm_cut
        return r

    @property
    def after_fusion(self) -> List[float]:
        """Milliseconds per interval after fusion.

        Equation: reduce attention time and replace elementwise and launch times with the supplied
        costs.
        """
        r = self.after_precision.copy()
        r[1] *= 1 - self.attention_cut
        r[2] = self.fused_elementwise.to("ms").magnitude
        r[4] = self.replay_overhead.to("ms").magnitude
        return r

    @property
    def totals(self) -> List[float]:
        """Step durations in ms before and after each change.

        Equation: sum the intervals in each configuration.
        """
        return [sum(self.baseline), sum(self.after_precision), sum(self.after_fusion)]

    @property
    def weight_shard(self) -> Quantity:
        """Weight storage per device in GB.

        Equation: weight bytes / devices.
        """
        return (self.workload.size_in_bytes(self.weight_bytes_per_param) / self.tp_size).to("GB")

    @property
    def floor(self) -> Quantity:
        """Minimum milliseconds to read a shard.

        Equation: shard bytes / bandwidth.
        """
        return (self.weight_shard / self.accelerator.memory.bandwidth).to("ms")

    @property
    def allreduces_per_step(self) -> int:
        """Collective calls per step.

        Equation: calls per layer × layers.
        """
        return self.allreduces_per_layer * self.workload.layers

    @property
    def allreduce_per_collective(self) -> Quantity:
        """Mean microseconds per collective in the baseline.

        Equation: collective interval / calls per step.
        """
        return Q_(self.baseline[3] / self.allreduces_per_step, "ms").to("microsecond")

    @property
    def collective_estimate(self) -> Quantity:
        """Estimated microseconds per collective.

        Equation: launch delay + bytes for a pair of half-precision hidden vectors / one-way
        bandwidth.
        """
        from ...core.units import BYTES_FP16

        payload = 2 * self.workload.hidden_dim * BYTES_FP16
        return (self.collective_launch + payload / self.accelerator.nvlink.bandwidth_per_direction).to("microsecond")


class SpeculativeRoundScenario(BaseScenario):
    """A small model drafts tokens for a larger model to check together.

    A guess helps only if the verifier accepts every guess before it. The verifier supplies a
    replacement at the first rejection or a bonus after a perfect draft. In the example, drafting 5
    tokens yields 3.52 emitted tokens on average. The round takes 53.6 ms, so ``per_token_time`` is
    15.22 ms.

    Notes
    -----
    Equation: Divide draft plus verification time by expected tokens emitted per round.

    Assumptions: Acceptance probability stays constant and the phases run in series.

    Excludes: Changes in acceptance with position.

    References
    ----------
    Implementation references: ``mlsysim.physics.serving.calc_speculative_expected_tokens``.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> scenario = Scenarios.Llama3_70B_ReplicaSpeculation
    >>> round(scenario.expected_tokens, 6)
    3.52182
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    acceptance: float  # probability of accepting the next guess
    draft_length: int
    draft_time: Optional[Quantity] = None  # all draft steps of one round
    verify_time: Quantity
    # Without a total draft time, each proposed token costs one draft step.
    draft_step: Optional[Quantity] = None

    @property
    def draft_cost(self) -> Quantity:
        """Milliseconds spent drafting.

        Equation: use the supplied total or draft length × time per guess.
        """
        if self.draft_time is not None:
            return self.draft_time.to("ms")
        return (self.draft_length * self.draft_step).to("ms")

    @property
    def expected_tokens(self) -> float:
        """Mean tokens emitted per round.

        Equation: start with one guaranteed token and add the probability that each successive draft
        prefix is accepted.
        """
        from ...physics.serving import calc_speculative_expected_tokens

        return calc_speculative_expected_tokens(self.acceptance, self.draft_length)

    @property
    def round_time(self) -> Quantity:
        """Milliseconds per round.

        Equation: draft time + verification time.
        """
        return (self.draft_cost + self.verify_time).to("ms")

    @property
    def per_token_time(self) -> Quantity:
        """Mean milliseconds per emitted token.

        Equation: round duration / expected tokens.
        """
        return (self.round_time / self.expected_tokens).to("ms")

    @property
    def tpot_gain(self) -> float:
        """Speedup using verification time as the single-token baseline.

        Equation: verification time / mean token time.
        """
        return (self.verify_time / self.per_token_time).to("").magnitude


class WeightedRoutingScenario(BaseScenario):
    """A router sends traffic to servers of different speeds.

    Equal request counts can overload slow servers while faster ones sit idle. Read ``utilization``
    for the ratio of offered load to capacity. Weighting equalizes this ratio across servers.
    A ratio above one means the queue grows as long as that load persists.

    Notes
    -----
    Equation: Assign each server its capacity divided by total fleet capacity as its traffic share.

    Assumptions: Requests cost the same on average within a pool.

    Excludes: Bursts and routing based on queue length.

    References
    ----------
    Derivation: Dividing a server's assigned traffic by its capacity cancels that capacity in the
    routing weight. Only total demand and fleet capacity remain.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> scenario = Scenarios.HeterogeneousH100A100Routing
    >>> round(scenario.total_capacity, 6)
    22000.0
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    servers: Dict[str, int]
    capacity: Dict[str, float]  # requests per second one server sustains
    offered: float  # requests per second offered to the fleet

    @property
    def total_capacity(self) -> float:
        """Fleet capacity in requests per second.

        Equation: sum server count × per-server capacity across pools.
        """
        return sum(self.servers[k] * self.capacity[k] for k in self.servers)

    def weight(self, pool: str) -> float:
        """Traffic fraction for one server.

        Equation: server capacity / fleet capacity.
        """
        return self.capacity[pool] / self.total_capacity

    def utilization(self, pool: str) -> float:
        """Offered load as a multiple of server capacity under weighted routing.

        Equation: offered rate × server weight / server capacity.
        """
        return self.offered * self.weight(pool) / self.capacity[pool]

    @property
    def equal_split_load(self) -> float:
        """Requests per second per server under uniform routing.

        Equation: offered rate / server count.
        """
        return self.offered / sum(self.servers.values())

    def equal_split_utilization(self, pool: str) -> float:
        """Offered load as a multiple of server capacity under uniform routing.

        Equation: equal load / server capacity.
        """
        return self.equal_split_load / self.capacity[pool]


class TailEventRateScenario(BaseScenario):
    """A rare delay affects a fraction of requests.

    As traffic rises, the same probability produces more incidents per second. Read
    ``events_per_second`` for the mean frequency. That average tells little about whether incidents
    arrive together.

    Notes
    -----
    Equation: Multiply requests per second by event probability.

    Assumptions: The probability applies to the incoming request mix.

    Excludes: Clustering and event duration.

    References
    ----------
    Derivation: Expected counts add across requests even if delays occur in clusters.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> scenario = Scenarios.RecommenderTailEvents
    >>> round(scenario.events_per_second, 6)
    1000.0
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    request_rate: Quantity
    event_probability: float

    @property
    def events_per_second(self) -> float:
        """Expected events per second.

        Equation: request rate × event probability.
        """
        return (self.request_rate * self.event_probability).to("1/second").magnitude


class ColdStartScenario(BaseScenario):
    """A new replica must fetch its weights before it serves traffic.

    Starting early can hide the delay but ties up devices sooner. Compare ``cold_start_time`` with
    the prewarm lead. The peak replica counts come from the caller.

    Notes
    -----
    Equation: Add provisioning, transfer and warmup times.

    Assumptions: The transfer sustains the specified bandwidth.

    Excludes: Overlapping phases and forecasting replica demand.

    References
    ----------
    Derivation: Fetching ends when bandwidth times elapsed time equals the artifact size.
    Provisioning comes before that transfer and warmup follows it.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> scenario = Scenarios.Llama70BReplicaColdStart
    >>> round((scenario.cold_start_time).to('s').magnitude, 6)
    400.0
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    workload: Workload
    weight_bytes_per_param: Quantity
    fetch_bandwidth: Quantity
    provisioning_time: Quantity
    load_warmup_time: Quantity
    reactive_peak_replicas: int  # peak fleet when scaling only reacts
    predictive_peak_replicas: int  # peak fleet when replicas start ahead of the ramp
    prewarm_lead: Quantity

    @property
    def artifact(self) -> Quantity:
        """Weight download size in GB.

        Equation: parameters × bytes per weight.
        """
        return self.workload.size_in_bytes(self.weight_bytes_per_param).to("GB")

    @property
    def fetch_time(self) -> Quantity:
        """Seconds to fetch the model.

        Equation: artifact size / bandwidth.
        """
        return (self.artifact / self.fetch_bandwidth).to("second")

    @property
    def cold_start_time(self) -> Quantity:
        """Seconds until the replica is ready.

        Equation: provisioning + fetch + load and warmup.
        """
        return (self.provisioning_time + self.fetch_time + self.load_warmup_time).to("second")

    @property
    def peak_saving(self) -> float:
        """Fraction of peak replicas avoided.

        Equation: one minus predictive count / reactive count.
        """
        return 1 - self.predictive_peak_replicas / self.reactive_peak_replicas


class NoisyNeighborScenario(BaseScenario):
    """Tenants share a pool of cached tokens and one tenant bursts.

    The tenant with the burst takes a larger slice of memory. In the example, 3 tenants start with
    room for 200 sequences each. After the burst, each other tenant has room for only 75. Read
    ``other_sequences`` for that whole-sequence limit.

    Notes
    -----
    Equation: Divide the remaining pool equally and round each tenant's sequence capacity down.

    Assumptions: Each sequence costs the same as at baseline.

    Excludes: Predicting tail latency or deriving allocation from traffic.

    References
    ----------
    Derivation: The initial equal allocation divided by its sequence count gives the memory that
    each remaining slot requires.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> scenario = Scenarios.SharedPoolNoisyNeighbor
    >>> round(scenario.batch_reduction, 6)
    0.625
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    kv_pool: Quantity
    pool_tenants: int
    swollen_share: Quantity  # long-context tenant's allocation without limits
    base_sequences: int  # sequences per equal share
    base_rate: float  # requests per second per tenant
    burst_rate: float  # requests per second during the burst
    slo: Quantity  # p99 target
    unprotected_p99_low: Quantity
    unprotected_p99_high: Quantity
    quota_rate: float  # requests per second allowed per tenant
    protected_p99: Quantity

    @property
    def base_share(self) -> Quantity:
        """Baseline cache allocation per tenant in bytes.

        Equation: pool / tenants.
        """
        return self.kv_pool / self.pool_tenants

    @property
    def other_share(self) -> Quantity:
        """Bytes per tenant outside the burst.

        Equation: remaining pool / remaining tenants.
        """
        return (self.kv_pool - self.swollen_share) / (self.pool_tenants - 1)

    @property
    def other_sequences(self) -> int:
        """Whole sequences per remaining tenant.

        Equation: round down remaining share / baseline bytes per sequence.
        """
        per_seq = self.base_share / self.base_sequences
        return floor_count((self.other_share / per_seq).to("").magnitude)

    @property
    def batch_reduction(self) -> float:
        """Fraction of sequence slots lost.

        Equation: one minus remaining slots / baseline slots.
        """
        return 1 - self.other_sequences / self.base_sequences

    @property
    def burst_multiple(self) -> float:
        """Traffic multiplier for the burst.

        Equation: burst rate / baseline rate.
        """
        return self.burst_rate / self.base_rate


class ReasoningLatencyScenario(BaseScenario):
    """A model generates hidden reasoning tokens before showing an answer.

    More reasoning delays the visible response even if its length stays the same. Read
    ``reasoning_time`` for the added delay. The steps run in sequence because each token depends on
    the preceding ones.

    Notes
    -----
    Equation: Multiply reasoning length by time per token.

    Assumptions: The token interval stays constant.

    Excludes: Prompt processing and visible output.

    References
    ----------
    Derivation: Each hidden token extends the serial path by another token interval.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> scenario = Scenarios.ReasoningTokenLatency
    >>> round((scenario.reasoning_time).to('s').magnitude, 6)
    12.8
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    per_token_time: Quantity
    reasoning_tokens: int

    @property
    def reasoning_time(self) -> Quantity:
        """Seconds spent reasoning.

        Equation: reasoning tokens × token interval.
        """
        return (self.per_token_time * self.reasoning_tokens).to("second")

    @property
    def expansion(self) -> int:
        """Delay in units of a single token interval.

        Equation: count the serial reasoning tokens.
        """
        return self.reasoning_tokens


class FixedBatchScheduleScenario(BaseScenario):
    """A batch contains replies of unequal lengths.

    A server that waits for the longest reply leaves finished slots empty. Read ``idle_share`` for
    that loss. Compare the completion times when waiting requests start together or take the next
    free slot.

    Notes
    -----
    Equation: Divide unused slot iterations by batch width times the longest output length.

    Assumptions: Waiting requests are ready at the start and the second group fits together.

    Excludes: Prompt work and changes in step duration.

    References
    ----------
    Implementation references: ``mlsysim.physics.serving.calc_padding_waste_fraction``.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> scenario = Scenarios.FourRequestDecodeBatch
    >>> round(scenario.idle_share, 6)
    0.375
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    output_lengths: List[int]
    prompt_lengths: Optional[List[int]] = None
    iteration_time: Optional[Quantity] = None
    # Both schedules admit these waiting replies in order, starting from the same queue.
    waiting_lengths: Optional[List[int]] = None

    @property
    def total_tokens(self) -> List[int]:
        """Tokens per paired request.

        Equation: add each prompt to its corresponding output.
        """
        return [p + o for p, o in zip(self.prompt_lengths, self.output_lengths)]

    @property
    def max_output(self) -> int:
        """Iterations until the initial batch finishes.

        Equation: longest output length.
        """
        return max(self.output_lengths)

    @property
    def mean_output(self) -> float:
        """Mean initial output length in tokens.

        Equation: total output tokens / initial requests.
        """
        return sum(self.output_lengths) / len(self.output_lengths)

    @property
    def slot_iterations(self) -> int:
        """Available slot iterations in the initial batch.

        Equation: batch width × longest output.
        """
        return len(self.output_lengths) * self.max_output

    @property
    def useful_iterations(self) -> int:
        """Useful initial slot iterations.

        Equation: sum initial output lengths.
        """
        return sum(self.output_lengths)

    @property
    def idle_share(self) -> float:
        """Idle fraction of initial slot iterations.

        Equation: one minus useful / available iterations.
        """
        from ...physics.serving import calc_padding_waste_fraction

        return calc_padding_waste_fraction(self.output_lengths)

    @property
    def requests_advanced(self) -> int:
        """Requests counted with one possible refill per early finish.

        Equation: initial count + count finishing before the longest output.
        """
        return len(self.output_lengths) + sum(1 for x in self.output_lengths if x < self.max_output)

    @property
    def all_lengths(self) -> List[int]:
        """Output lengths in tokens for the whole queue.

        Equation: append waiting lengths to initial lengths.
        """
        return list(self.output_lengths) + list(self.waiting_lengths or [])

    @property
    def all_useful_iterations(self) -> int:
        """Useful slot iterations across both groups.

        Equation: sum all output lengths.
        """
        return sum(self.all_lengths)

    def request_level_spans(self) -> List[tuple]:
        """Start and end iterations when the waiting group starts after the initial group ends.

        Equation: start the waiting group at the longest initial output and add each reply length to
        its start.
        """
        first = [(0, n) for n in self.output_lengths]
        return first + [(self.max_output, self.max_output + n) for n in (self.waiting_lengths or [])]

    def continuous_spans(self) -> List[tuple]:
        """Start and end iterations with immediate slot reuse.

        Equation: start each waiting request at the earliest free slot and add its length.
        """
        import heapq

        free = [(n, i) for i, n in enumerate(self.output_lengths)]
        heapq.heapify(free)
        spans = [(0, n) for n in self.output_lengths]
        for n in self.waiting_lengths or []:
            t, slot = heapq.heappop(free)
            spans.append((t, t + n))
            heapq.heappush(free, (t + n, slot))
        return spans

    @property
    def request_level_iterations(self) -> int:
        """Iterations to finish both groups.

        Equation: latest end in the group schedule.
        """
        return max(end for _, end in self.request_level_spans())

    @property
    def continuous_iterations(self) -> int:
        """Iterations to finish with immediate refill.

        Equation: latest end in the slot schedule.
        """
        return max(end for _, end in self.continuous_spans())

    @property
    def request_level_utilization(self) -> float:
        """Fraction of slot iterations busy when groups run in sequence.

        Equation: useful iterations / (initial width × group schedule duration).
        """
        return self.all_useful_iterations / (len(self.output_lengths) * self.request_level_iterations)

    @property
    def continuous_utilization(self) -> float:
        """Busy fraction with immediate refill.

        Equation: useful iterations / (initial width × refill schedule duration).
        """
        return self.all_useful_iterations / (len(self.output_lengths) * self.continuous_iterations)


class PausedKvStateScenario(BaseScenario):
    """A conversation pauses while a tool runs.

    Keeping its cache saves work on return but occupies memory throughout the wait. Compare the
    alternatives in ``result``. Moving state out and back can take longer than the tool call.

    Notes
    -----
    Equation: PausedKvStateModel compares transfer time at usable link bandwidth with the wait and
    the time to rebuild state.

    Assumptions: Device links can transfer in parallel.

    Excludes: Competing transfers beyond the supplied bandwidth allowance.

    References
    ----------
    Implementation reference: ``mlsysim.solvers.PausedKvStateModel.solve`` documents
    the composed equation and its sources.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> scenario = Scenarios.RepairToolWaitPausedState
    >>> round((scenario.link).to('GB/s').magnitude, 6)
    512.0
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    pool: KvAdmissionScenario
    prefill: PrefixRebuildScenario  # node, links, and sustained prefill rate
    context_tokens: int
    block_tokens: int
    wait: Quantity
    link_fraction: float  # share of rated link bandwidth under contention
    returns: int  # paused requests whose waits end together

    @property
    def link(self) -> Quantity:
        """Aggregate one-way link rate in GB per second.

        Equation: devices × bandwidth per link.
        """
        node = self.prefill.node
        return node.accelerators_per_node * node.accelerator.interconnect.bandwidth_per_direction

    @property
    def result(self):
        """State in bytes, copy times in ms and rebuild time in seconds.

        Equation: compare copying bytes at usable bandwidth with recomputing prompt work at
        sustained speed.
        """
        from ..solvers import PausedKvStateModel

        return PausedKvStateModel().solve(
            self.pool.result.kv_per_token,
            self.prefill.workload.effective_compute_parameters,
            self.prefill.result.sustained_rate,
            self.link,
            self.context_tokens,
            self.block_tokens,
            self.wait,
            self.link_fraction,
            self.returns,
        )


class KvBlockSharingScenario(BaseScenario):
    """A server stores a common opening in whole cache blocks.

    Sharing frees room for more conversations, but private replies still need space. Read ``result``
    for capacity and turns per second. An incomplete block at the end of the opening earns no
    sharing credit.

    Notes
    -----
    Equation: KvBlockSharingModel subtracts shared blocks once and divides the remaining usable pool
    by private blocks per request.

    Assumptions: Only complete common blocks can be shared.

    Excludes: Eviction and variation in reply lengths.

    References
    ----------
    Implementation reference: ``mlsysim.solvers.KvBlockSharingModel.solve`` documents
    the composed equation and its sources.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> scenario = Scenarios.RepairBlockSharingResidency
    >>> round((scenario.result.block_bytes).to('B').magnitude, 6)
    5242880
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    pool: KvAdmissionScenario
    headroom: float  # fraction of the pool withheld
    context: int  # input tokens per request
    output: int  # output allowance per request
    common: int  # shareable prefix tokens
    block_tokens: int
    generation: Quantity  # residence while generating
    wait: Quantity  # tool wait with the state kept

    @property
    def result(self):
        """Resident requests and turns per second.

        Equation: divide remaining blocks by private blocks per request, then divide capacity by
        residence time.
        """
        from ..solvers import KvBlockSharingModel

        p = self.pool.result
        return KvBlockSharingModel().solve(
            p.kv_per_token,
            p.kv_budget,
            self.headroom,
            self.context,
            self.output,
            self.common,
            self.block_tokens,
            self.generation,
            self.wait,
        )


class KvResidencyArchetypeScenario(BaseScenario):
    """A service handles conversations that share text and pause for tools.

    Sharing the opening makes room for more conversations. Holding cache space during a
    tool call slows turnover. In ``result``, the released rates count only generation time
    against each slot. Check the separate reload and recomputation times to see what a
    returning user may have to wait for.

    Notes
    -----
    Equation: KvResidencyArchetypeModel divides resident capacity by generation time or by the full
    turn duration.

    Assumptions: Conversations have equal lengths and waits.

    Excludes: Block fragmentation and queueing.

    References
    ----------
    Implementation reference: ``mlsysim.solvers.KvResidencyArchetypeModel.solve`` documents
    the composed equation and its sources.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> scenario = Scenarios.RepairAgentResidency
    >>> round(scenario.result.shared_fraction, 6)
    0.1875
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    paused: PausedKvStateScenario  # pool, link, and sustained prefill rate
    context_tokens: int
    shared_prefix: int  # tokens common to all requests
    generation: Quantity
    wait: Quantity

    @property
    def result(self):
        """Resident requests and turns per second across waiting policies.

        Equation: divide capacity after prefix sharing by time held per turn.
        """
        from ..solvers import KvResidencyArchetypeModel

        p = self.paused
        pool = p.pool.result
        return KvResidencyArchetypeModel().solve(
            pool.kv_per_token,
            pool.kv_budget,
            p.prefill.workload.effective_compute_parameters,
            p.prefill.result.sustained_rate,
            p.link,
            self.context_tokens,
            self.shared_prefix,
            self.generation,
            self.wait,
        )


def _labeled_capacity(hardware: HardwareNode) -> Quantity:
    """Return the labeled capacity for comparisons with advertised storage."""
    return hardware.memory.labeled_capacity


class PackedQkvProjectionScenario(BaseScenario):
    """A layer forms queries, keys and values in a single matrix product.

    Packing puts the output columns side by side. Read ``macs`` for the multiply-accumulate count.
    Packing can avoid separate launches while leaving the arithmetic unchanged.

    Notes
    -----
    Equation: Multiply token count by input width and combined output width.

    Assumptions: Each projection spans the hidden width.

    Excludes: Launch time and data movement.

    References
    ----------
    Derivation: Each output feature requires a dot product over all input features for every token.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> s = Scenarios.Gpt2SmallSixTokenQkvProjection
    >>> s.macs == s.tokens*s.width*s.packed_width
    True
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    workload: Workload
    tokens: int
    projections: int = 3  # query, key, value

    @property
    def width(self) -> int:
        """Input features per token.

        Equation: model hidden width.
        """
        return self.workload.hidden_dim

    @property
    def packed_width(self) -> int:
        """Output features per token.

        Equation: projection count × input width.
        """
        return self.projections * self.width

    @property
    def macs(self) -> int:
        """Multiply-accumulates for the packed projection.

        Equation: tokens × input width × packed width.
        """
        return self.tokens * self.width * self.packed_width


class TransformerBlockScenario(BaseScenario):
    """A transformer processes a prompt through repeated layers.

    Each dense matrix acts once per token, while attention compares every pair of positions. Read
    ``crossover`` for the length where those costs match. A training estimate based on parameter
    count alone misses the growing cost of token pairs.

    Notes
    -----
    Equation: Add dense weights times token count to the work of forming scores and mixing values.

    Assumptions: Dense projections and full attention cover the entire sequence.

    Excludes: Kernel timing and sparse attention.

    References
    ----------
    Derivation: Every dense weight participates once per token. Both attention products instead span
    every pair of positions.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> s = Scenarios.Gpt2XlBlockFullWindow
    >>> s.block_macs == s.dense_macs+s.attention_macs
    True
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    workload: Workload
    context_tokens: int
    ffn_multiple: int = 4  # feed-forward width over model width
    attention_projections: int = 4  # query, key, value, output
    hardware: Optional[HardwareNode] = None
    # Each sequence in a training step contains context_tokens positions.
    batch_size: int = 1

    def _w(self):
        from ...physics.transformer import calc_transformer_block_weights

        return calc_transformer_block_weights(self.width, self.ffn_multiple, self.attention_projections)

    @property
    def width(self) -> int:
        """Hidden features per position.

        Equation: model hidden width.
        """
        return self.workload.hidden_dim

    @property
    def attention_weights_per_block(self) -> int:
        """Attention projection weights per layer.

        Equation: projection count × squared width.
        """
        return self._w()[0]

    @property
    def mlp_weights_per_block(self) -> int:
        """Feed-forward weights per layer.

        Equation: count both directions between hidden and expanded widths.
        """
        return self._w()[1]

    @property
    def weights_per_block(self) -> int:
        """Matrix weights per layer.

        Equation: attention weights + feed-forward weights.
        """
        return self._w()[2]

    @property
    def block_coefficient(self) -> int:
        """Weights per squared width.

        Equation: whole quotient of layer weights by squared width.
        """
        return self.weights_per_block // self.width**2

    @property
    def mlp_share(self) -> float:
        """Fraction of matrix weights in the feed-forward network.

        Equation: feed-forward weights / layer weights.
        """
        return self.mlp_weights_per_block / self.weights_per_block

    @property
    def block_weights(self) -> int:
        """Matrix weights in the stack.

        Equation: layers × weights per layer.
        """
        return self.weights_per_block * self.workload.layers

    @property
    def attention_weights(self) -> int:
        """Attention projection weights in the stack.

        Equation: layers × attention weights per layer.
        """
        return self.attention_weights_per_block * self.workload.layers

    @property
    def mlp_weights(self) -> int:
        """Feed-forward weights in the stack.

        Equation: layers × feed-forward weights per layer.
        """
        return self.mlp_weights_per_block * self.workload.layers

    @property
    def token_table(self) -> int:
        """Token embedding parameters.

        Equation: vocabulary size × width.
        """
        return self.workload.vocab_size * self.width

    @property
    def block_rule_parameters(self) -> int:
        """Approximate model parameter count.

        Equation: stack weights + token table.
        """
        return self.block_weights + self.token_table

    @property
    def exact_parameters(self) -> int:
        """Parameter count for a GPT-style decoder with a shared input and output token table.

        Equation: count full-width query, key, value and output maps regardless of
        ``attention_projections``. Include both feed-forward maps, biases and affine layer
        normalizations in each block. Add the token table, learned positions and final norm.
        """
        d, f = self.width, self.ffn_multiple
        per_block = (d * 3 * d + 3 * d) + (d * d + d) + (d * f * d + f * d) + (f * d * d + d) + 2 * (2 * d)
        return (
            self.workload.layers * per_block + self.workload.vocab_size * d + self.workload.context_length * d + 2 * d
        )

    @property
    def flops_per_token(self) -> Quantity:
        """Dense stack FLOPs per token.

        Equation: count a multiply and an add per matrix weight.
        """
        return Q_(2 * self.block_weights, "flop")

    @property
    def output_layer_flops(self) -> Quantity:
        """Vocabulary projection FLOPs per token.

        Equation: count a multiply and an add per token table entry.
        """
        return Q_(2 * self.token_table, "flop")

    @property
    def dense_macs(self) -> int:
        """Dense multiply-accumulates per layer.

        Equation: matrix weights × tokens.
        """
        return self.weights_per_block * self.context_tokens

    @property
    def attention_macs(self) -> int:
        """Attention multiply-accumulates per layer.

        Equation: count a width-long product per token pair for both scores and value mixing.
        """
        from ...physics.transformer import calc_attention_score_macs

        return calc_attention_score_macs(self.context_tokens, self.width)

    @property
    def block_macs(self) -> int:
        """Total multiply-accumulates per layer.

        Equation: dense work + attention products.
        """
        return self.dense_macs + self.attention_macs

    @property
    def attention_share(self) -> float:
        """Fraction of work in attention products.

        Equation: attention work / total work.
        """
        return self.attention_macs / self.block_macs

    @property
    def dense_to_attention(self) -> float:
        """Dense work per unit of attention work.

        Equation: dense work / attention work.
        """
        return self.dense_macs / self.attention_macs

    @property
    def attention_to_dense(self) -> float:
        """Attention work per unit of dense work.

        Equation: attention work / dense work.
        """
        return self.attention_macs / self.dense_macs

    @property
    def crossover(self) -> float:
        """Tokens where attention and dense work match.

        Equation: divide weights per layer by twice the hidden width.
        """
        from ...physics.transformer import calc_attention_crossover

        return calc_attention_crossover(self.width, self.ffn_multiple, self.attention_projections)

    @property
    def crossover_multiple(self) -> float:
        """Crossover length in units of model width.

        Equation: crossover tokens / hidden width.
        """
        return self.crossover / self.width

    @property
    def prompt_dense_flops(self) -> Quantity:
        """Dense stack FLOPs for the prompt.

        Equation: per-token dense work × prompt length.
        """
        return (self.flops_per_token * self.context_tokens).to("flop")

    @property
    def prompt_attention_flops(self) -> Quantity:
        """Attention FLOPs for the prompt.

        Equation: count a multiply and an add per attention multiply-accumulate across layers.
        """
        return Q_(2 * self.attention_macs * self.workload.layers, "flop")

    @property
    def prompt_flops(self) -> Quantity:
        """Prompt FLOPs excluding the vocabulary projection.

        Equation: dense FLOPs + attention FLOPs.
        """
        return self.prompt_dense_flops + self.prompt_attention_flops

    @property
    def attention_time_at_peak(self) -> Quantity:
        """Minutes for attention with a device specified.

        Equation: attention FLOPs / peak FLOPs per minute.
        """
        return (self.prompt_attention_flops / self.hardware.compute.peak_flops).to("minute")

    @property
    def training_to_forward(self) -> float:
        """Training work in units of forward passes.

        Equation: per-token training work / per-token decode work.
        """
        from ...physics.transformer import calc_transformer_training_flops, calc_transformer_decode_flops

        p = self.workload.effective_compute_parameters
        return (calc_transformer_training_flops(p, 1) / calc_transformer_decode_flops(p, 1)).to("").magnitude

    @property
    def layer_forward_flops(self) -> Quantity:
        """Forward GFLOPs per layer for the batch.

        Equation: count a multiply and an add per layer multiply-accumulate for every sequence.
        """
        return Q_(2 * self.block_macs * self.batch_size, "flop").to("GFLOP")

    @property
    def training_step_flops(self) -> Quantity:
        """Training TFLOPs including attention.

        Equation: layer forward work × layers × training multiplier.
        """
        return (self.layer_forward_flops * self.workload.layers * self.training_to_forward).to("TFLOP")

    @property
    def six_p_step_flops(self) -> Quantity:
        """Approximate training work in TFLOPs from active parameters.

        Equation: each active weight costs a multiply and an add per token on the forward
        pass. Backpropagation repeats that much work for weight gradients and again for
        input gradients. Multiply the resulting six FLOPs by active parameters, batch size
        and context length. This omits attention products between token pairs.
        """
        from ...physics.transformer import calc_transformer_training_flops

        tokens = self.batch_size * self.context_tokens
        return calc_transformer_training_flops(self.workload.effective_compute_parameters, tokens).to("TFLOP")

    @property
    def attention_step_flops(self) -> Quantity:
        """Training TFLOPs for attention products.

        Equation: prompt attention work × batch size × training multiplier.
        """
        return Q_(
            2 * self.attention_macs * self.batch_size * self.workload.layers * self.training_to_forward, "flop"
        ).to("TFLOP")


class MaterializedScoresScenario(BaseScenario):
    """A layer writes every attention score to memory.

    Each head stores a square grid with a row and column for every position. Check
    ``layer_device_multiple`` before adding up the layers. A single grid per head can already
    exhaust the device.

    Notes
    -----
    Equation: Multiply squared sequence length by heads and bytes per score.

    Assumptions: Every head stores the full grid.

    Excludes: Tiled attention that consumes scores as it computes them.

    References
    ----------
    Derivation: Each query row contains a score for every key position. Every head produces its own
    rows.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> s = Scenarios.TwelveHeadScoresAt100kTokens
    >>> s.total_bytes == s.layer_bytes*s.layers
    True
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    seq_len: int  # context tokens per request
    heads: int
    layers: int
    bytes_per_score: Quantity
    hardware: Optional[HardwareNode] = None

    @property
    def scores_per_layer(self) -> int:
        """Scores stored per layer.

        Equation: heads × squared length.
        """
        return self.seq_len**2 * self.heads

    @property
    def layer_bytes(self) -> Quantity:
        """GB of scores per layer.

        Equation: scores × bytes per score.
        """
        return (self.scores_per_layer * self.bytes_per_score).to("GB")

    @property
    def total_bytes(self) -> Quantity:
        """GB of scores across layers.

        Equation: layers × GB per layer.
        """
        return (self.layer_bytes * self.layers).to("GB")

    @property
    def layer_device_multiple(self) -> float:
        """One layer's storage in units of labeled capacity.

        Equation: layer bytes / labeled bytes.
        """
        return (self.layer_bytes / _labeled_capacity(self.hardware)).to("").magnitude


class ContextGrowthScenario(BaseScenario):
    """A request grows beyond its original context length.

    Saving another token adds one entry to the cache but a row and a column to the score grid.
    Compare ``score_ratio`` with ``ratio``. The gap widens as the context grows.

    Notes
    -----
    Equation: The score count grows as the square of the length ratio.

    Assumptions: Head count and width stay constant.

    Excludes: Changes in precision or attention pattern.

    References
    ----------
    Derivation: Both dimensions of the score grid grow by the context ratio. Their product gives the
    storage ratio.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> s = Scenarios.BertWindowToFourK
    >>> s.score_ratio == s.ratio**2
    True
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    base_tokens: int
    tokens: int

    @property
    def ratio(self) -> float:
        """Factor by which cache length grows.

        Equation: new length / original length.
        """
        return self.tokens / self.base_tokens

    @property
    def score_ratio(self) -> float:
        """Factor by which score count grows.

        Equation: square the length ratio.
        """
        return self.ratio**2


class KvFootprintScenario(BaseScenario):
    """A device sets aside part of memory for conversation history.

    Longer conversations need more cache even when the weights stay the same. Supply ``hardware``
    and ``kv_share`` to read the unrounded capacity in ``requests``. The reserve comes from labeled
    memory, so check separately that the weights also fit.

    Notes
    -----
    Equation: Divide the cache budget by tokens per request times bytes per token.

    Assumptions: The width factor scales all cached positions equally.

    Excludes: Whole block allocation and checking that weights also fit.

    References
    ----------
    Derivation: The reserved share determines the available bytes independently of the model size. A
    full request consumes one position's storage for each token.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> s = Scenarios.Gpt2XlKvFullWindow
    >>> s.total.to("GB").magnitude > 0
    True
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    workload: Workload
    tokens: int
    bytes_per_value: Quantity
    hardware: Optional[HardwareNode] = None
    kv_share: Optional[float] = None  # fraction of labeled capacity available to the cache
    kv_width_factor: float = 1.0  # multiplier on cache bytes per position

    @property
    def per_token(self) -> Quantity:
        """Cache bytes per token.

        Equation: workload storage for a single position × width factor.
        """
        return (self.workload.get_kv_cache_size(1, 1, self.bytes_per_value) * self.kv_width_factor).to("byte")

    @property
    def total(self) -> Quantity:
        """Cache GB per request.

        Equation: tokens × bytes per token.
        """
        return (self.per_token * self.tokens).to("GB")

    @property
    def weights(self) -> Quantity:
        """Weight size in GB.

        Equation: parameters × bytes per value.
        """
        return self.workload.size_in_bytes(self.bytes_per_value).to("GB")

    @property
    def kv_budget(self) -> Quantity:
        """Cache reserve in GB with a device and reserve fraction specified.

        Equation: labeled capacity × reserved fraction.
        """
        return (_labeled_capacity(self.hardware) * self.kv_share).to("GB")

    @property
    def tokens_in_budget(self) -> float:
        """Token capacity before rounding.

        Equation: reserve / bytes per token.
        """
        return (self.kv_budget / self.per_token).to("").magnitude

    @property
    def requests(self) -> float:
        """Request capacity before rounding.

        Equation: reserve / bytes per request.
        """
        return (self.kv_budget / self.total).to("").magnitude


class ContextMemoryCrossingScenario(BaseScenario):
    """A long prompt fills memory with both saved tokens and attention scores.

    The cache grows with length while a full score grid grows with its square. Read ``kv_crossing``
    for when the cache matches the weights. The score grid can fill a device even in a single layer.

    Notes
    -----
    Equation: Equate cache bytes per token times length with weight bytes.

    Assumptions: Scores and cache values use the same storage width.

    Excludes: Simultaneous allocation of weights, cache and scores.

    References
    ----------
    Derivation: The score grid grows with squared length. Dividing its size by length leaves a
    linear expression to compare with cache bytes per token.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> s = Scenarios.Gpt2XlContextMemoryOnH100
    >>> s.kv_crossing > 0
    True
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    workload: Workload
    hardware: HardwareNode
    bytes_per_value: Quantity

    @property
    def weights(self) -> Quantity:
        """Weight size in GB.

        Equation: parameters × bytes per value.
        """
        return self.workload.size_in_bytes(self.bytes_per_value).to("GB")

    @property
    def kv_per_token(self) -> Quantity:
        """Cache bytes per token.

        Equation: sum key and value bytes across layers for one position.
        """
        return self.workload.get_kv_cache_size(1, 1, self.bytes_per_value).to("byte")

    @property
    def score_bytes_per_pair(self) -> Quantity:
        """Score bytes per token pair in one layer.

        Equation: heads × bytes per score.
        """
        return (self.workload.heads * self.bytes_per_value).to("byte")

    @property
    def kv_crossing(self) -> float:
        """Tokens where cache and weights occupy equal space.

        Equation: weight bytes / cache bytes per token.
        """
        return (self.weights / self.kv_per_token).to("").magnitude

    @property
    def score_crossing(self) -> float:
        """Sequence length in tokens where one layer's scores fill modeled device memory.

        Equation: take the square root of (device bytes / score bytes per token pair).
        This uses ``hardware.memory.capacity``. The advertised capacity used by
        ``MaterializedScoresScenario`` can differ.
        """
        return _math.sqrt((self.hardware.memory.capacity / self.score_bytes_per_pair).to("").magnitude)

    @property
    def kv_score_crossing(self) -> float:
        """Tokens where cache and one layer's scores occupy equal space.

        Equation: cache bytes per token / score bytes per pair.
        """
        return (self.kv_per_token / self.score_bytes_per_pair).to("").magnitude


class EmbeddingTableScenario(BaseScenario):
    """A device holds tables of learned vectors.

    More rows cover more items, while wider rows cost more bytes per item. Check ``fits`` against
    the device capacity. The fraction of labeled memory can differ from the fraction of modeled
    memory.

    Notes
    -----
    Equation: Compare tables times rows times bytes per row with device memory.

    Assumptions: Tables are dense and equally sized.

    Excludes: Runtime reservations and indexing overhead.

    References
    ----------
    Derivation: Each table adds the same number of rows. Multiplying their combined row count by
    vector size gives the required capacity.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> s = Scenarios.HundredMillionItemTableOnA100
    >>> s.total_bytes == s.table_bytes*s.tables
    True
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    rows: int
    width: int
    bytes_per_value: Quantity
    hardware: HardwareNode
    tables: int = 1

    @property
    def row_bytes(self) -> Quantity:
        """Bytes per vector.

        Equation: width × bytes per value.
        """
        return (self.width * self.bytes_per_value).to("byte")

    @property
    def table_bytes(self) -> Quantity:
        """GB per table.

        Equation: rows × row size.
        """
        return (self.rows * self.row_bytes).to("GB")

    @property
    def total_bytes(self) -> Quantity:
        """GB across tables.

        Equation: tables × size per table.
        """
        return (self.table_bytes * self.tables).to("GB")

    @property
    def labeled_share(self) -> float:
        """Fraction of labeled capacity used.

        Equation: table total / labeled capacity.
        """
        return (self.total_bytes / _labeled_capacity(self.hardware)).to("").magnitude

    @property
    def capacity_share(self) -> float:
        """Fraction of modeled capacity used.

        Equation: table total / device capacity.
        """
        return (self.total_bytes / self.hardware.memory.capacity).to("").magnitude

    @property
    def fits(self) -> bool:
        """Whether the tables fit.

        Equation: total storage must be at most the device capacity.
        """
        return at_most(self.total_bytes, self.hardware.memory.capacity)


class EmbeddingGatherScenario(BaseScenario):
    """A recommendation request looks up a vector for each categorical feature.

    Local rows use device bandwidth, while remote rows cross the host link. Compare ``device_rate``
    with ``host_rate``. The dense network adds a vector to the interactions without adding a lookup.

    Notes
    -----
    Equation: Divide each path's bandwidth by bytes gathered per request.

    Assumptions: Each feature fetches a complete row.

    Excludes: Cache hits and random access latency.

    References
    ----------
    Derivation: A feature contributes one row of traffic. Its vector then pairs with every other
    vector, with each unordered pair counted once.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> s = Scenarios.CriteoShapedRequestOnH100
    >>> s.pairs == s.vectors*(s.vectors-1)//2
    True
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    dataset: DatasetProfile
    width: int
    bytes_per_value: Quantity
    hardware: HardwareNode

    @property
    def features(self) -> int:
        """Rows fetched per request.

        Equation: count categorical features.
        """
        return self.dataset.categorical_features

    @property
    def row_bytes(self) -> Quantity:
        """Bytes per row.

        Equation: width × bytes per value.
        """
        return (self.width * self.bytes_per_value).to("byte")

    @property
    def request_bytes(self) -> Quantity:
        """Bytes gathered per request.

        Equation: rows fetched × row size.
        """
        return (self.features * self.row_bytes).to("byte")

    @property
    def vectors(self) -> int:
        """Vectors entering the interaction layer.

        Equation: gathered rows + one dense network output.
        """
        return self.features + 1

    @property
    def pairs(self) -> int:
        """Distinct vector pairs.

        Equation: halve the product of vector count and the count of other vectors.
        """
        return self.vectors * (self.vectors - 1) // 2

    @property
    def interaction_macs(self) -> int:
        """Multiply-accumulates for interactions.

        Equation: pairs × width.
        """
        return self.pairs * self.width

    @property
    def intensity(self) -> Quantity:
        """Interaction FLOPs per byte.

        Equation: count a multiply and an add per interaction term and divide by gathered bytes.
        """
        return (Q_(2 * self.interaction_macs, "flop") / self.request_bytes).to("flop/byte")

    @property
    def device_rate(self) -> Quantity:
        """Requests per second from local memory.

        Equation: device bandwidth / bytes per request.
        """
        return (self.hardware.memory.bandwidth / self.request_bytes).to("1/s")

    @property
    def host_rate(self) -> Quantity:
        """Requests per second across the host link.

        Equation: one-way bandwidth / bytes per request.
        """
        return (self.hardware.interconnect.bandwidth_per_direction / self.request_bytes).to("1/s")

    @property
    def bandwidth_ratio(self) -> float:
        """Local rate relative to host rate.

        Equation: device rate / host rate.
        """
        return (self.device_rate / self.host_rate).to("").magnitude


class PrecomputeVersusOnDemandScenario(BaseScenario):
    """A service can prepare answers offline or compute them as requests arrive.

    Offline batches may finish the whole collection sooner. Read ``ratio`` to compare elapsed times.
    A faster offline pass can still waste work on items nobody requests.

    Notes
    -----
    Equation: Divide serial time for all items by items divided by offline throughput.

    Assumptions: Both paths cover the same collection.

    Excludes: Storage, freshness and lookup cost.

    References
    ----------
    Derivation: The item count cancels in the ratio because both paths process the same set.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.PhotoLibraryPrecomputeH100
    >>> value = case.ratio
    >>> print(f"{value:.3g}")
    316
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    items: int
    on_demand_time: Quantity  # one request at batch one
    offline_rate: Quantity  # requests per second at large batch
    latency_budget: Quantity  # the on-demand service's deadline

    @property
    def on_demand_total(self) -> Quantity:
        """Seconds to answer all items serially.

        Equation: items × time per item.
        """
        return (self.items * self.on_demand_time).to("second")

    @property
    def offline_total(self) -> Quantity:
        """Seconds to prepare all answers offline.

        Equation: items / offline rate.
        """
        return (self.items / self.offline_rate).to("second")

    @property
    def ratio(self) -> float:
        """Serial time relative to offline time.

        Equation: serial duration / offline duration.
        """
        return (self.on_demand_total / self.offline_total).to("").magnitude


class MM1CapacityPlanScenario(BaseScenario):
    """A fleet must serve peak traffic without making slow requests miss a deadline.

    Busy devices leave little time to drain their queues. Read ``accelerators_planned`` for the
    fleet after adding headroom. The plan uses the supplied tail multiplier even when the exact
    quantile gives another value.

    Notes
    -----
    Equation: Limit utilization so mean response time times the tail multiplier stays within budget.

    Assumptions: Each device has its own equally loaded queue with Poisson arrivals and exponential
    service.

    Excludes: Pooling and changes in the latency model under batching.

    References
    ----------
    Derivation: The idle fraction must cover the ratio of unloaded tail latency to the deadline. Its
    complement bounds utilization.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.ResNet50FleetPlanH100
    >>> value = case.accelerators_planned
    >>> print(value)
    36
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    service_time: Quantity
    tail_factor: float  # tail as a multiple of the mean
    tail_quantile: float = 0.99  # the tail the factor stands for
    tail_budget: Quantity  # queue-plus-service tail target
    peak_rate: Quantity  # requests per second across the fleet
    headroom: float  # multiplier on the rounded-up count
    utilization_points: List[float] = []  # loads at which to report time in system
    example_utilization: Optional[float] = None
    batched_rate: Optional[Quantity] = None  # requests per second per accelerator
    accelerator_price: Optional[Quantity] = None  # USD per accelerator-hour

    @property
    def service_rate(self) -> Quantity:
        """Requests per second per accelerator.

        Equation: reciprocal of service time.
        """
        return (1 / self.service_time).to("1/second")

    def time_in_system(self, utilization) -> Quantity:
        """Mean response time in ms.

        Equation: service time / idle fraction.
        """
        from ...physics.serving import calc_mm1_time_in_system

        return calc_mm1_time_in_system(self.service_time, utilization).to("ms")

    def tail_time(self, utilization) -> Quantity:
        """Tail response time in ms.

        Equation: mean response time × supplied multiplier.
        """
        return (self.tail_factor * self.time_in_system(utilization)).to("ms")

    @property
    def exact_tail_factor(self) -> float:
        """Exponential quantile as a multiple of the mean.

        Equation: negative natural log of the probability above the quantile.
        """
        from ...physics.serving import calc_exponential_quantile_factor

        return calc_exponential_quantile_factor(self.tail_quantile)

    @property
    def max_utilization(self) -> float:
        """Largest busy fraction meeting the budget.

        Equation: one minus service time × tail multiplier / budget.
        """
        from ...physics.serving import calc_mm1_max_utilization

        return calc_mm1_max_utilization(self.service_time, self.tail_budget, self.tail_factor)

    @property
    def required_rate(self) -> Quantity:
        """Fleet capacity needed in requests per second.

        Equation: peak traffic / maximum utilization.
        """
        return (self.peak_rate / self.max_utilization).to("1/second")

    @property
    def accelerators_exact(self) -> float:
        """Devices needed before rounding.

        Equation: required rate / service rate.
        """
        return (self.required_rate / self.service_rate).to("").magnitude

    @property
    def accelerators(self) -> int:
        """Whole devices needed.

        Equation: round up the fractional count.
        """
        return ceil_count(self.accelerators_exact)

    @property
    def accelerators_planned(self) -> int:
        """Devices including headroom.

        Equation: round up the whole count times the headroom multiplier.
        """
        return ceil_count(self.accelerators * self.headroom)

    @property
    def utilization_after_failure(self) -> float:
        """Busy fraction after losing a device.

        Equation: peak rate / remaining fleet capacity.
        """
        return (self.peak_rate / (self.service_rate * (self.accelerators_planned - 1))).to("").magnitude

    @property
    def saturated_accelerators_exact(self) -> float:
        """Device count before rounding at saturation.

        Equation: peak rate / service rate.
        """
        return (self.peak_rate / self.service_rate).to("").magnitude

    @property
    def batched_accelerators(self) -> int:
        """Devices at the supplied batch rate.

        Equation: round up peak rate / (batch rate × maximum utilization).
        """
        return ceil_count((self.peak_rate / (self.max_utilization * self.batched_rate)).to("").magnitude)

    @property
    def batched_accelerators_planned(self) -> int:
        """Batched devices including headroom.

        Equation: round up batched count times headroom.
        """
        return ceil_count(self.batched_accelerators * self.headroom)

    def cost_per_million(self, accelerators) -> Quantity:
        """Dollars per million requests before extra headroom.

        Equation: charge the whole required fleet for the time to serve a million requests at peak.
        """
        return (accelerators * self.accelerator_price / self.peak_rate * 1e6).to("dollar")


class MM1ServiceSpeedupScenario(BaseScenario):
    """A server gets faster while traffic stays the same.

    At the same arrival rate, faster service cuts both mean service time and mean wait.
    Compare ``time_gain`` with ``service_gain``. Near saturation, most of the savings can come
    from shorter queues.

    Notes
    -----
    Equation: Mean response time equals service time divided by the idle fraction.

    Assumptions: Poisson arrivals and exponential service at a stable single server.

    Excludes: Changes in demand after the speedup.

    References
    ----------
    Derivation: At unchanged traffic, the busy fraction falls in proportion to service time. A
    larger idle fraction then reduces queueing as well.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.ResNet50FasterModelAt80PctH100
    >>> value = case.time_gain
    >>> print(f"{value:.3g}")
    5.87
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    slow_service: Quantity
    fast_service: Quantity
    utilization: float  # load with the slow service

    @property
    def arrival_rate(self) -> Quantity:
        """Requests per second in both runs.

        Equation: original utilization / slow service time.
        """
        return (self.utilization / self.slow_service).to("1/second")

    @property
    def fast_utilization(self) -> float:
        """Busy fraction after speedup.

        Equation: arrival rate × fast service time.
        """
        return self.utilization * (self.fast_service / self.slow_service).to("").magnitude

    @property
    def slow_time(self) -> Quantity:
        """Original mean latency in ms.

        Equation: slow service time / original idle fraction.
        """
        from ...physics.serving import calc_mm1_time_in_system

        return calc_mm1_time_in_system(self.slow_service, self.utilization).to("ms")

    @property
    def fast_time(self) -> Quantity:
        """New mean latency in ms.

        Equation: fast service time / new idle fraction.
        """
        from ...physics.serving import calc_mm1_time_in_system

        return calc_mm1_time_in_system(self.fast_service, self.fast_utilization).to("ms")

    @property
    def slow_wait(self) -> Quantity:
        """Original mean queue wait in ms.

        Equation: original latency minus slow service time.
        """
        return (self.slow_time - self.slow_service).to("ms")

    @property
    def fast_wait(self) -> Quantity:
        """New mean queue wait in ms.

        Equation: new latency minus fast service time.
        """
        return (self.fast_time - self.fast_service).to("ms")

    @property
    def service_gain(self) -> float:
        """Service speedup factor.

        Equation: slow service time / fast service time.
        """
        return (self.slow_service / self.fast_service).to("").magnitude

    @property
    def time_gain(self) -> float:
        """Response speedup factor.

        Equation: original latency / new latency.
        """
        return (self.slow_time / self.fast_time).to("").magnitude

    @property
    def wait_gain(self) -> float:
        """Waiting time reduction factor.

        Equation: original wait / new wait.
        """
        return (self.slow_wait / self.fast_wait).to("").magnitude


class BatchWindowScenario(BaseScenario):
    """A server collects arrivals in windows of equal duration.

    Longer windows fill larger batches but make requests wait longer. Compare ``seen_batch_mean``
    with ``mean_arrivals``. A window chosen by following a request always contains that request,
    even when most windows are empty.

    Notes
    -----
    Equation: Multiply arrival rate by window length and add the tagged request for the mean it
    sees.

    Assumptions: Poisson arrivals and periodic windows.

    Excludes: Batch caps and worker backlog.

    References
    ----------
    Derivation: A random arrival sees the other arrivals in its window plus itself. A randomly
    chosen window has no such guaranteed member.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.BatchWindow10ms
    >>> value = case.mean_wait
    >>> print(f"{value:.3g~}")
    5 ms
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    window: Quantity
    arrival_rates: List[Quantity] = []  # requests per second
    latency_budget: Optional[Quantity] = None
    tail_quantile: float = 0.99

    def mean_arrivals(self, arrival_rate) -> float:
        """Mean requests per window.

        Equation: arrival rate × duration.
        """
        return (arrival_rate * self.window).to("").magnitude

    def arrival_spread(self, arrival_rate) -> float:
        """Standard deviation in requests.

        Equation: square root of mean count.
        """
        return _math.sqrt(self.mean_arrivals(arrival_rate))

    def empty_share(self, arrival_rate) -> float:
        """Probability a window is empty.

        Equation: exponential of the negative mean count.
        """
        return _math.exp(-self.mean_arrivals(arrival_rate))

    def count_at_least(self, arrival_rate, at_least: int) -> float:
        """Probability of reaching the chosen count.

        Equation: sum Poisson probabilities from that count upward.
        """
        from ...physics.statistics import calc_poisson_tail

        return calc_poisson_tail(self.mean_arrivals(arrival_rate), at_least)

    @property
    def mean_wait(self) -> Quantity:
        """Mean wait in ms until the window closes.

        Equation: half the window duration.
        """
        return (self.window / 2).to("ms")

    @property
    def budget_share(self) -> float:
        """Fraction spent on formation when a latency budget is supplied.

        Equation: mean wait / budget.
        """
        return (self.mean_wait / self.latency_budget).to("").magnitude

    def seen_batch_mean(self, arrival_rate) -> float:
        """Mean batch size seen by a request.

        Equation: one plus mean arrivals.
        """
        return 1 + self.mean_arrivals(arrival_rate)

    def seen_batch_tail(self, arrival_rate) -> int:
        """Batch threshold in requests seen by a tagged arrival.

        Equation: find the smallest count for which the probability of at least that many other
        arrivals falls below the allowed tail.
        """
        from ...physics.statistics import calc_poisson_reserve

        return calc_poisson_reserve(self.mean_arrivals(arrival_rate), 1 - self.tail_quantile)


class BatchDispatchScenario(BaseScenario):
    """A batch timer expires while the worker may still be busy.

    The oldest request waits for both the timer and the worker, then for service and delivery. In
    the example, counting only timeout and service gives 15.63 ms. The oldest request actually takes
    25.63 ms in the model. Use ``slack`` to check the deadline.

    Notes
    -----
    Equation: Start at the later of timer expiry and worker release, then add service and response
    time.

    Assumptions: The first arrival is oldest and batch membership is supplied.

    Excludes: Early dispatch at a size cap.

    References
    ----------
    Derivation: The worker cannot start before either constraint clears. Only the part of the worker
    delay after timer expiry adds to formation time.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.DualTriggerBatchFourRequests
    >>> value = case.oldest_latency
    >>> print(f"{value:.3g~}")
    25.6 ms
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    arrivals: List[Quantity]  # offsets from the oldest request
    timeout: Quantity
    worker_free: Quantity  # when the worker finishes its current batch
    response_path: Quantity  # time after the batch finishes
    deadline: Quantity
    service: BatchingKneeScenario

    @property
    def formation_end(self) -> Quantity:
        """Timer expiry in ms.

        Equation: oldest arrival + timeout.
        """
        return (self.arrivals[0] + self.timeout).to("ms")

    @property
    def dispatch(self) -> Quantity:
        """Batch start in ms.

        Equation: later of timer expiry and worker release.
        """
        return max(self.formation_end, self.worker_free.to("ms"))

    @property
    def backlog_wait(self) -> Quantity:
        """Extra wait for the worker in ms.

        Equation: dispatch minus timer expiry.
        """
        return (self.dispatch - self.formation_end).to("ms")

    @property
    def batch_time(self) -> Quantity:
        """Batch service duration in ms.

        Equation: startup + arrival count × incremental service time.
        """
        return self.service.service_time(len(self.arrivals))

    @property
    def oldest_latency(self) -> Quantity:
        """Oldest request's latency in ms.

        Equation: dispatch + service + response path minus oldest arrival.
        """
        return (self.dispatch + self.batch_time + self.response_path - self.arrivals[0]).to("ms")

    @property
    def slack(self) -> Quantity:
        """Milliseconds left before the deadline.

        Equation: deadline minus oldest latency.
        """
        return (self.deadline - self.oldest_latency).to("ms")

    @property
    def timer_only_latency(self) -> Quantity:
        """Latency in ms ignoring backlog and response delivery.

        Equation: timeout + batch service.
        """
        return (self.timeout + self.batch_time).to("ms")


class BatchCapChoiceScenario(BaseScenario):
    """A server waits for a full batch before starting work.

    A larger cap spreads startup time over more requests but delays the earliest arrivals. Compare
    ``throughput_gain`` with the change in ``formation_wait``. The smaller cap may already keep up.

    Notes
    -----
    Equation: Compare full batch rates and average the remaining arrivals needed by each position.

    Assumptions: Each gap within a batch averages the reciprocal of the arrival rate.
    Requests arriving in full batches skip that wait even at the same long-run rate.

    Excludes: Timeouts and a backlog of ready batches.

    References
    ----------
    Derivation: The first member waits for all remaining arrivals and the last waits for none.
    Averaging over positions gives half the fill time.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.BatchCap16Or32At500Qps
    >>> value = case.throughput_gain
    >>> print(f"{value:.3g}")
    0.769
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    service: BatchingKneeScenario
    arrival_rate: Quantity
    small_cap: int
    large_cap: int

    def formation_wait(self, cap) -> Quantity:
        """Mean wait in ms for a full batch.

        Equation: half the number of other slots divided by arrival rate.
        """
        from ...physics.serving import calc_batch_formation_wait

        return calc_batch_formation_wait(cap, self.arrival_rate).to("ms")

    @property
    def throughput_gain(self) -> float:
        """Fractional throughput improvement.

        Equation: large batch rate / small batch rate minus one.
        """
        return (self.service.throughput(self.large_cap) / self.service.throughput(self.small_cap)).to("").magnitude - 1

    @property
    def capacity_over_load(self) -> float:
        """Small batch capacity relative to demand.

        Equation: small batch rate / arrival rate.
        """
        return (self.service.throughput(self.small_cap) / self.arrival_rate).to("").magnitude


class ReplicaStartupScenario(BaseScenario):
    """A replica starts with some resources ready or with everything to load.

    A warm start can skip entire phases. Compare ``warm_total`` with ``cold_total``. A long phase
    common to both paths limits the savings.

    Notes
    -----
    Equation: Sum durations along each named startup path.

    Assumptions: Phases run in sequence.

    Excludes: Overlap and sampling from phase ranges.

    References
    ----------
    Derivation: Each path selects its own sequence of phases from the same duration table.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.ResNet50ReplicaStartup
    >>> value = case.warm_total
    >>> print(f"{value:.3g~}")
    1.5 s
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    phases: Dict[str, Quantity]
    ranges: Dict[str, List[Quantity]] = {}  # stated low and high for phases given as a range
    warm_path: List[str]
    cold_path: List[str]

    @property
    def warm_total(self) -> Quantity:
        """Warm startup seconds.

        Equation: sum durations on the warm path.
        """
        return sum((self.phases[p] for p in self.warm_path), Q_(0, "second")).to("second")

    @property
    def cold_total(self) -> Quantity:
        """Cold startup seconds.

        Equation: sum durations on the cold path.
        """
        return sum((self.phases[p] for p in self.cold_path), Q_(0, "second")).to("second")


class TrafficSurgeScenario(BaseScenario):
    """A service faces a sudden rise in arrivals.

    Higher load leaves less spare capacity to absorb a burst. Read ``surge_factor`` for the traffic
    multiplier. Both latency values are inputs, so their change need not follow the same ratio.

    Notes
    -----
    Equation: Divide surge arrival rate by normal arrival rate.

    Assumptions: Both rates describe the same service.

    Excludes: Predicting latency from the load.

    References
    ----------
    Derivation: Expressing both rates in requests per second cancels the time unit and leaves a
    traffic multiple.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.RecommenderTrafficSurge
    >>> value = case.surge_factor
    >>> print(f"{value:.3g}")
    10
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    normal_rate: Quantity
    surge_rate: Quantity
    normal_latency: Quantity
    surge_latency: Quantity  # stated latency once the queue has grown

    @property
    def surge_factor(self) -> float:
        """Traffic multiplier.

        Equation: surge rate / normal rate.
        """
        return (self.surge_rate / self.normal_rate).to("").magnitude


class BatchEnergyPerImageScenario(BaseScenario):
    """A batch of images shares a read of the model weights.

    A larger batch lowers the cost of moving weights per image. Read ``energy`` for the combined
    cost of movement and arithmetic. Even a very large batch still pays for each image's
    activations.

    Notes
    -----
    Equation: Add bytes per image times energy per byte to operations per image times energy per
    operation.

    Assumptions: Each batch reads the weights once.

    Excludes: Idle power and cooling.

    References
    ----------
    Derivation: Dividing batch traffic by image count reduces the weight term alone because
    activation traffic grows with the batch.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.ResNet50BatchEnergyPerImage
    >>> value = case.energy(1)
    >>> print(f"{value:.3g~}")
    39.2 mJ
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    workload: Workload
    weight_bytes_per_param: Quantity
    activation_bytes: Quantity  # one image's activation footprint
    activation_passes: int  # transfers of each image’s activations
    byte_energy: Quantity
    flop_energy: Quantity

    @property
    def weights(self) -> Quantity:
        """Model storage in bytes.

        Equation: parameters × bytes per parameter.
        """
        return self.workload.size_in_bytes(self.weight_bytes_per_param)

    def weight_per_image(self, batch_size) -> Quantity:
        """Weight bytes per image.

        Equation: weight size / batch size.
        """
        return self.weights / batch_size

    def bytes_per_image(self, batch_size) -> Quantity:
        """Bytes moved per image.

        Equation: weight share + passes × activation bytes.
        """
        return self.weight_per_image(batch_size) + self.activation_passes * self.activation_bytes

    def intensity(self, batch_size) -> Quantity:
        """FLOPs per byte.

        Equation: inference work / bytes per image.
        """
        return (self.workload.inference_flops / self.bytes_per_image(batch_size)).to("flop/byte")

    def movement_energy(self, batch_size) -> Quantity:
        """Movement energy per image in mJ.

        Equation: bytes moved × energy per byte.
        """
        return (self.bytes_per_image(batch_size) * self.byte_energy).to("mJ")

    @property
    def compute_energy(self) -> Quantity:
        """Arithmetic energy per image in mJ.

        Equation: inference work × energy per FLOP.
        """
        return (self.workload.inference_flops * self.flop_energy).to("mJ")

    def energy(self, batch_size) -> Quantity:
        """Total energy per image in mJ.

        Equation: movement energy + arithmetic energy.
        """
        return self.movement_energy(batch_size) + self.compute_energy

    def movement_share(self, batch_size) -> float:
        """Fraction of energy spent moving data.

        Equation: movement energy / total energy.
        """
        return (self.movement_energy(batch_size) / self.energy(batch_size)).to("").magnitude


def _batch_floor(estimate: float, budget: Quantity, required: Callable[[int], Quantity]) -> int:
    """Check the nearest integer against the forward model in the budget's units.

    Inverting the step equation can leave an exact fit just below an integer.
    A direct comparison distinguishes equality from a slightly smaller budget.
    """
    candidate = max(0, round(estimate))
    if required(candidate).m_as(budget.units) <= budget.magnitude:
        return candidate
    return max(0, candidate - 1)


class KvDecodeBatchScenario(BaseScenario):
    """A decoder reads the weights and each conversation's history at every step.

    Adding requests spreads the weight read but adds a cache read for each new request. Read
    ``rate_ceiling`` for the limiting token rate. Memory capacity or a token deadline can stop
    batching much earlier.

    Notes
    -----
    Equation: Divide batch size times bandwidth by weights plus all cache bytes.

    Assumptions: Every sequence advances one token at peak bandwidth.

    Excludes: Decode arithmetic and queueing.

    References
    ----------
    Implementation references: ``mlsysim.physics.transfer_time``.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> scenario = Scenarios.Gpt2XlChatDecodeBatchesH100
    >>> value = scenario.weights
    >>> str(value.units)
    'GB'
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    workload: Workload
    hardware: HardwareNode
    weight_bytes_per_param: Quantity
    kv_bytes_per_value: Quantity
    context_tokens: int
    batch_sizes: List[int]
    prompt_tokens: int
    prefill_efficiency: float  # fraction of peak arithmetic rate
    peak_precision: str = "fp16_dense"

    @property
    def weights(self) -> Quantity:
        """Weight storage in GB.

        Equation: parameters × bytes per parameter.
        """
        return self.workload.size_in_bytes(self.weight_bytes_per_param).to("GB")

    @property
    def kv_per_token(self) -> Quantity:
        """Cache bytes per position.

        Equation: sum key and value bytes across layers.
        """
        return self.workload.get_kv_cache_size(1, 1, self.kv_bytes_per_value).to("byte")

    @property
    def kv_per_sequence(self) -> Quantity:
        """Cache MB per sequence.

        Equation: context tokens × cache bytes per token.
        """
        return (self.kv_per_token * self.context_tokens).to("MB")

    @property
    def bandwidth(self) -> Quantity:
        """Peak memory bandwidth in TB per second.

        Equation: use the device memory rating.
        """
        return self.hardware.memory.bandwidth

    def step_bytes(self, batch_size: int) -> Quantity:
        """GB read per step.

        Equation: weights + batch size × cache per sequence.
        """
        return (self.weights + batch_size * self.kv_per_sequence).to("GB")

    def step_time(self, batch_size: int) -> Quantity:
        """Minimum milliseconds per step.

        Equation: step bytes / bandwidth.
        """
        from ...physics import transfer_time

        return transfer_time(self.step_bytes(batch_size), self.bandwidth).to("ms")

    def token_rate(self, batch_size: int) -> Quantity:
        """Aggregate tokens per second.

        Equation: batch size / step duration.
        """
        return (batch_size / self.step_time(batch_size)).to("1/second")

    def cache_share(self, batch_size: int) -> float:
        """Fraction of reads spent on history.

        Equation: all cache bytes / step bytes.
        """
        return (batch_size * self.kv_per_sequence / self.step_bytes(batch_size)).to("").magnitude

    @property
    def rate_ceiling(self) -> Quantity:
        """Limiting tokens per second.

        Equation: bandwidth / cache bytes per sequence.
        """
        return (self.bandwidth / self.kv_per_sequence).to("1/second")

    def max_batch_within(self, tpot: Quantity) -> int:
        """Whole batch limit under the token deadline.

        Equation: round down (deadline × bandwidth minus weights) / cache per sequence, checking
        exact fits.
        Zero means that not even one request meets the deadline.
        """
        estimate = ((tpot * self.bandwidth - self.weights) / self.kv_per_sequence).m_as("")
        return _batch_floor(estimate, tpot, self.step_time)

    @property
    def max_batch_in_memory(self) -> int:
        """Whole batch limit in memory.

        Equation: round down (capacity minus weights) / cache per sequence, checking exact fits.
        Zero means that not even one request fits.
        """
        capacity = self.hardware.memory.capacity
        estimate = ((capacity - self.weights) / self.kv_per_sequence).m_as("")
        return _batch_floor(estimate, capacity, self.step_bytes)

    @property
    def peak_rate(self) -> Quantity:
        """Peak arithmetic rate in TFLOPs per second.

        Equation: look up the device rate for the selected format.
        """
        return self.hardware.registered_rate(self.peak_precision)

    @property
    def ridge(self) -> Quantity:
        """Arithmetic intensity at the compute limit in FLOPs per byte.

        Equation: peak rate / bandwidth.
        """
        return (self.peak_rate / self.bandwidth).to("flop/byte")

    @property
    def prefill_ops(self) -> Quantity:
        """Prompt work in FLOPs.

        Equation: forward work per token × prompt length.
        """
        return (self.workload.inference_flops * self.prompt_tokens).to("flop")

    @property
    def prefill_time(self) -> Quantity:
        """Compute time for the prompt in ms.

        Equation: prompt work / (peak rate × efficiency).
        """
        return (self.prefill_ops / (self.peak_rate * self.prefill_efficiency)).to("ms")


class SingleAcceleratorLlmServiceScenario(BaseScenario):
    """A chat service runs on one accelerator.

    Processing prompts limits how fast requests enter, while cache space limits how many can stay.
    In the example, cache turnover allows 1,304.88 requests per second, but prefill admits
    only 10 per second. The lower rate sets ``request_rate``.
    The first output arrives with prefill, so only gaps between outputs add decode time.
    Long replies can demand more decode bandwidth than the chip provides at that rate.

    Notes
    -----
    Equation: Take the smaller of prompt throughput divided by prompt length and resident requests
    divided by request duration.

    Assumptions: Each decode step reads the final context. Choose a cache reserve that
    fits after weights and runtime allocations.

    Excludes: Queueing, changes in speed with batch size and competition for compute and
    bandwidth across requests and phases.

    References
    ----------
    Implementation references: ``mlsysim.physics.serving.calc_littles_law_rate``,
    ``mlsysim.physics.transfer_time``, ``mlsysim.solvers.ServingModel``.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> scenario = Scenarios.Llama3_8BInt4ChatServiceH100
    >>> value = scenario.total_tokens
    >>> round(float(value), 3)
    1256.0
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    workload: Workload
    hardware: HardwareNode
    precision: str  # weight precision for ServingModel
    kv_bytes_per_value: Quantity
    prompt_tokens: int
    decode_tokens: int
    prefill_efficiency: float  # fraction of peak arithmetic rate
    kv_reserve: Quantity  # memory available for cached tokens
    prefill_rate: Quantity  # prompt tokens per second
    price: Quantity  # USD per accelerator-hour
    ttft_target: Optional[Quantity] = None  # target time to first output
    tpot_target: Optional[Quantity] = None  # target time between output tokens
    # HardwareNode.substituted_rate uses this format for the compute rate only.
    rate_substitution: Optional[str] = None

    @property
    def total_tokens(self) -> int:
        """Tokens in the complete conversation.

        Equation: prompt length + output length.
        """
        return self.prompt_tokens + self.decode_tokens

    def _serve(self, seq_len: int):
        from ..solvers import ServingModel

        with self.hardware.substituted_rate(self.precision, self.rate_substitution):
            return ServingModel().solve(
                self.workload,
                self.hardware,
                seq_len=seq_len,
                batch_size=1,
                precision=self.precision,
                efficiency=self.prefill_efficiency,
            )

    @property
    def ttft(self) -> Quantity:
        """Milliseconds to first output.

        Equation: ServingModel takes the slower of prompt arithmetic and memory transfer
        before adding overhead.
        """
        return self._serve(self.prompt_tokens).ttft.to("ms")

    @property
    def weights(self) -> Quantity:
        """Resident weights in GB.

        Equation: ServingModel multiplies stored parameters by bytes per weight.
        """
        return self._serve(self.total_tokens).model_weights_size

    @property
    def bandwidth(self) -> Quantity:
        """Peak bandwidth in TB per second.

        Equation: use the device memory rating.
        """
        return self.hardware.memory.bandwidth

    @property
    def kv_per_token(self) -> Quantity:
        """Cache bytes per token.

        Equation: sum key and value storage across layers.
        """
        return self.workload.get_kv_cache_size(seq_len=1, batch_size=1, precision=self.kv_bytes_per_value)

    @property
    def kv_per_request(self) -> Quantity:
        """Cache bytes per request.

        Equation: full length × bytes per token.
        """
        return self.workload.get_kv_cache_size(
            seq_len=self.total_tokens, batch_size=1, precision=self.kv_bytes_per_value
        )

    @property
    def weight_floor(self) -> Quantity:
        """Seconds to read the weights.

        Equation: weight bytes / bandwidth.
        """
        from ...physics import transfer_time

        return transfer_time(self.weights, self.bandwidth)

    @property
    def dispatch_cost(self) -> Quantity:
        """Milliseconds beyond the solver's memory floor, including any excess compute time.

        Equation: solver token interval minus solver memory bytes / bandwidth.
        """
        from ...physics import transfer_time

        res = self._serve(self.total_tokens)
        return res.itl - transfer_time(res.total_memory_required, self.bandwidth)

    @property
    def tpot(self) -> Quantity:
        """Seconds between outputs.

        Equation: (weights + request cache) / bandwidth + solver residual.
        """
        from ...physics import transfer_time

        return transfer_time(self.weights + self.kv_per_request, self.bandwidth) + self.dispatch_cost

    @property
    def decode_time(self) -> Quantity:
        """Seconds from first to last output.

        Equation: token interval × number of outputs after the first.
        """
        return (max(0, self.decode_tokens - 1) * self.tpot).to("second")

    @property
    def kv_capacity_tokens(self) -> int:
        """Whole token slots in the reserve.

        Equation: round down reserve / bytes per token.
        """
        from ...physics.memory import calc_kv_resident_fit

        return calc_kv_resident_fit(self.kv_reserve, self.kv_per_token)

    @property
    def resident_requests(self) -> int:
        """Whole requests that fit in the supplied cache reserve.

        Equation: round down token slots / total tokens per request.
        The reserve is not checked against ``remaining_memory``.
        """
        return self.kv_capacity_tokens // self.total_tokens

    @property
    def request_time(self) -> Quantity:
        """Seconds through the last output.

        Equation: first-token time + decode duration.
        """
        return (self.ttft + self.decode_time).to("second")

    @property
    def prefill_request_rate(self) -> Quantity:
        """Requests admitted per second by prefill.

        Equation: supplied prompt tokens per second / tokens per prompt. Choose the rate
        for the intended batch and hardware. Changing ``prefill_efficiency`` changes the
        first-token estimate but leaves this input alone.
        """
        return (self.prefill_rate / self.prompt_tokens).to("1/second")

    @property
    def residency_request_rate(self) -> Quantity:
        """Requests per second from cache turnover.

        Equation: resident requests / request time.
        """
        from ...physics.serving import calc_littles_law_rate

        return calc_littles_law_rate(self.resident_requests, self.request_time).to("1/second")

    @property
    def request_rate(self) -> Quantity:
        """Upper bound in requests per second from prompt processing and cache occupancy.

        Equation: lower of prefill and turnover rates.
        Neither rate checks the work of decoding all active requests.
        """
        return min(self.prefill_request_rate, self.residency_request_rate)

    @property
    def tokens_per_hour(self) -> float:
        """Prompt and output tokens per hour at the request rate bound.

        Equation: requests per hour × total tokens per request.
        """
        return (self.request_rate * Q_(1, "hour")).to("").magnitude * self.total_tokens

    @property
    def cost_per_million_tokens(self) -> Quantity:
        """Dollars per million tokens if the service reaches the rate bound.

        Equation: hourly price / millions of tokens per hour.
        """
        return (self.price * Q_(1, "hour") / (self.tokens_per_hour / 1e6)).to("dollar")

    @property
    def remaining_memory(self) -> Quantity:
        """GB left before reserving the cache.

        Equation: device capacity minus weights.
        """
        return (self.hardware.memory.capacity - self.weights).to("GB")
