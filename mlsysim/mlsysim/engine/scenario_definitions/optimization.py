"""Where a machine spends its time and what an optimization can save.

Start with PipelineSpeedupScenario. Follow a request from stage to stage, shorten one
stage, then compare the time saved there with the time saved on the whole request.

For a single device, RooflinePointScenario compares arithmetic with memory traffic.
The kernel examples count the bytes that tiling, fusion and narrower weights can save.
HostDispatchScenario and CompileBreakevenScenario add the work of starting those kernels.

For a cluster, ClusterTrainingTimeScenario connects work to days, energy and rent.
The scheduling examples ask which jobs fit, who can borrow idle devices and how much
progress a restart costs. The deployment examples put predictions up against a camera's
frame interval, an upload window, a flash budget or an accuracy requirement.

Import these scenarios from ``mlsysim.engine.scenario_types``.
"""

from __future__ import annotations
from typing import Any, Dict, List, Optional, Tuple
from ...core.types import Quantity
from ...core.units import Q_
from ...hardware.types import HardwareNode
from ...models.types import Workload
from ...systems.types import Fleet
from ...datasets.types import DatasetProfile
from .base import BaseScenario, _usd_per_hour
from .reliability import CheckpointIntervalScenario
from mlsysim.core._rounding import at_most, ceil_count


class AcceleratorComparison(BaseScenario):
    """A training job moves to a faster accelerator.

    Compare ``peak_ratio`` with ``tdp_ratio`` to see what the extra rated power buys. If both
    rise in proportion, ``efficiency_ratio`` stays flat. The example uses each device's headline
    peak, which can refer to different arithmetic formats.

    Notes
    -----
    Equation: Peak work per watt improves by ``peak_ratio`` / ``tdp_ratio``.

    Assumptions: To estimate job speedup, choose a ``precision`` both devices support and assume
    comparable utilization. Rated TDP supplies the power comparison.

    Excludes: Memory limits, communication, and measured workload power.

    References
    ----------
    Derivation: At equal utilization the same work takes time inversely proportional to peak rate.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.V100ToB200
    >>> round(case.peak_ratio, 4)
    18.0
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    baseline: HardwareNode
    candidate: HardwareNode
    precision: Optional[str] = None  # arithmetic format, or the device default
    baseline_device_hours: Optional[float] = None  # a job's size measured on the baseline

    def _peak(self, hw: HardwareNode) -> Quantity:
        if self.precision is None:
            return hw.compute.peak_flops
        return hw.compute.precision_flops[self.precision]

    @property
    def peak_ratio(self) -> float:
        """Candidate peak rate as a multiple of baseline peak.

        Equation: candidate peak / baseline peak.
        """
        return (self._peak(self.candidate) / self._peak(self.baseline)).to("").magnitude

    @property
    def tdp_ratio(self) -> float:
        """Candidate rated power as a multiple of baseline power.

        Equation: candidate TDP / baseline TDP.
        """
        return (self.candidate.tdp / self.baseline.tdp).to("").magnitude

    @property
    def efficiency_ratio(self) -> float:
        """Gain in peak operations per rated watt.

        Equation: peak ratio / rated power ratio.
        """
        return self.peak_ratio / self.tdp_ratio

    def equivalent_hours(self, baseline_hours: float) -> float:
        """Candidate device-hours for the same ideal arithmetic work.

        Equation: baseline hours / peak ratio.
        """
        return baseline_hours / self.peak_ratio

    @property
    def candidate_device_hours(self) -> float:
        """Candidate device-hours for a supplied ``baseline_device_hours`` budget.

        If the scenario has no budget, call ``equivalent_hours`` with the baseline hours.

        Equation: baseline device-hours / peak ratio.
        """
        return self.equivalent_hours(self.baseline_device_hours)


class InputSpaceScenario(BaseScenario):
    """An image classifier faces more possible pictures than its validation set can cover.

    Each pixel channel adds an independent choice. Compare ``digits`` with the length of
    ``test_examples`` written in decimal to see the scale of the gap.

    Notes
    -----
    Equation: ``log10_inputs`` = elements × log10(levels).

    Assumptions: Every image channel element independently takes one of the stated discrete levels.

    Excludes: Correlations between nearby pixels and how often each image occurs.

    References
    ----------
    Derivation: Multiplying the choices across positions adds their logarithms.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.ImageNetInputSpace
    >>> round(case.elements, 4)
    150528
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    dataset: DatasetProfile
    levels: int  # possible values per channel element

    @property
    def elements(self) -> int:
        """Independent channel values in one image.

        Equation: width × height × channels.
        """
        d = self.dataset
        return d.image_width * d.image_height * d.image_channels

    @property
    def log10_inputs(self) -> float:
        """Base-ten logarithm of the discrete image input space.

        Equation: elements × log10(levels).
        """
        import math

        return self.elements * math.log10(self.levels)

    @property
    def digits(self) -> int:
        """Decimal digits required to write the number of possible images.

        Equation: floor of log10_inputs plus one.
        """
        import math

        return math.floor(self.log10_inputs) + 1

    @property
    def test_examples(self) -> int:
        """Registered validation-set size as an integer.

        Equation: use the dataset's validation example count.
        """
        return int(self.dataset.validation_examples.to("count").magnitude)


class ClusterTrainingTimeScenario(BaseScenario):
    """A cluster trains a model with a known amount of arithmetic.

    The devices split the work, so ``training_time`` falls as their combined rate rises. At
    unchanged efficiency, adding devices saves days but leaves ``device_hours`` unchanged.
    Supply ``tokens_per_step`` for step counts, work, time and energy, and ``hourly_price`` for
    ``rental_cost``.

    Notes
    -----
    Equation: Training time = training operations / (devices × peak rate per device × efficiency).

    Assumptions: The registered training work is compute bound at a constant aggregate delivered
    rate. The supplied efficiency must already absorb any intended end-to-end losses.

    Excludes: Memory capacity and explicit communication scheduling are not checked. TDP energy is
    modeled, not measured.

    References
    ----------
    Derivation: ``calc_transformer_training_flops`` counts 6 FLOPs per active parameter per token.
    Each weight contributes a multiply and an add in the forward pass and again for each gradient
    (weights and inputs). This estimate omits attention between tokens and recomputation.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.Gpt3TrainingTime1KA100
    >>> str(case.peak_rate)
    '312.0 TFLOPs/s'
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    workload: Workload
    hardware: HardwareNode
    n_devices: int
    efficiency: float  # fraction of peak arithmetic rate sustained
    tokens_per_step: Optional[int] = None
    hourly_price: Optional[Quantity] = None  # USD per device-hour
    # Choose a format from hardware.compute.precision_flops. None uses the headline peak.
    peak_precision: Optional[str] = None

    @property
    def peak_rate(self) -> Quantity:
        """Peak arithmetic rate per device in FLOPs/s.

        Equation: use the selected precision's peak or the hardware default.
        """
        if self.peak_precision is None:
            return self.hardware.compute.peak_flops
        return self.hardware.compute.precision_flops[self.peak_precision]

    def _time(self, ops) -> Quantity:
        from ...physics.performance import dTime

        return dTime(
            total_ops=ops,
            num_devices=self.n_devices,
            peak_flops_per_device=self.peak_rate,
            efficiency_eta=self.efficiency,
        )

    @property
    def training_time(self) -> Quantity:
        """Time to finish training in days.

        Equation: training operations / delivered rate.
        """
        return self._time(self.workload.training_ops).to("day")

    @property
    def delivered_rate(self) -> Quantity:
        """Combined rate after losses in TFLOPs/s.

        Equation: devices × peak rate × efficiency.
        """
        return (self.n_devices * self.peak_rate * self.efficiency).to("TFLOP/s")

    @property
    def training_tokens(self) -> Quantity:
        """Token count implied by the training work budget.

        Equation: training operations / operations per token at the effective parameter count.
        """
        from ...physics.transformer import calc_transformer_training_flops

        per_token = calc_transformer_training_flops(self.workload.effective_compute_parameters, 1)
        return Q_((self.workload.training_ops / per_token).to("").magnitude, "count")

    @property
    def step_operations(self) -> Quantity:
        """Arithmetic per step in TFLOPs.

        Equation: operations per token × tokens per step.
        """
        from ...physics.transformer import calc_transformer_training_flops

        return calc_transformer_training_flops(self.workload.effective_compute_parameters, self.tokens_per_step).to("TFLOP")

    @property
    def step_time(self) -> Quantity:
        """Time per training step in seconds.

        Equation: step operations / delivered rate.
        """
        return self._time(self.step_operations).to("second")

    @property
    def steps(self) -> float:
        """Steps in the run, including any fractional step.

        Equation: training operations / step operations.
        """
        return (self.workload.training_ops / self.step_operations).to("").magnitude

    @property
    def energy(self) -> Quantity:
        """Training energy in kWh at rated power.

        Equation: devices × TDP × training time.
        """
        return (self.n_devices * self.hardware.tdp * self.training_time).to("kWh")

    @property
    def step_energy(self) -> Quantity:
        """Energy per step in joules at rated power.

        Equation: devices × TDP × step time.
        """
        return (self.n_devices * self.hardware.tdp * self.step_time).to("joule")

    @property
    def device_hours(self) -> Quantity:
        """Total device-hours reserved for the run.

        Equation: device count × elapsed hours.
        """
        return (self.n_devices * self.training_time).to("hour")

    @property
    def rental_cost(self) -> Quantity:
        """Cost of renting all devices in USD.

        Equation: device-hours × price per device-hour.
        """
        return (self.device_hours * self.hourly_price).to("USD")


class IronLawScenario(BaseScenario):
    """A machine can move data faster or do arithmetic faster.

    Read ``result`` to see which upgrade shortens a step. A faster memory can save the entire time
    difference in a serial schedule and nothing when computation hides the reads.

    Notes
    -----
    Equation: IronLawModel adds overhead to the sum of the times for serial work or their maximum
    for full overlap.

    Assumptions: Explicit stage durations take precedence over work/rate reconstruction. The solver
    combines the three supplied timing terms under its stated overlap model.

    Excludes: Partial overlap, changes to overhead and delays outside the stated stages.

    References
    ----------
    Derivation: Divide each duration by its own speedup before combining them. Use
    ``memory_time_stated`` and ``compute_time_stated`` to override the work and rate estimates.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.IronLawMemoryBoundExample
    >>> str(case.memory_time)
    '20.0 ms'
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    overhead: Quantity  # time unchanged by either upgrade
    memory_time_stated: Optional[Quantity] = None
    data_volume: Optional[Quantity] = None  # bytes moved per task
    bandwidth: Optional[Quantity] = None
    compute_time_stated: Optional[Quantity] = None
    operations: Optional[Quantity] = None
    effective_rate: Optional[Quantity] = None  # sustained operations per second
    memory_speedup: float = 1.0
    compute_speedup: float = 1.0

    @property
    def memory_time(self) -> Quantity:
        """Time spent moving data in the supplied time units.

        Equation: use memory_time_stated if supplied, otherwise bytes / bandwidth.
        """
        if self.memory_time_stated is not None:
            return self.memory_time_stated
        return (self.data_volume / self.bandwidth).to(self.overhead.units)

    @property
    def compute_time(self) -> Quantity:
        """Arithmetic duration in the supplied time units.

        Equation: use compute_time_stated if supplied, otherwise operations / effective rate.
        """
        if self.compute_time_stated is not None:
            return self.compute_time_stated
        return (self.operations / self.effective_rate).to(self.overhead.units)

    @property
    def upgraded_bandwidth(self) -> Quantity:
        """Upgraded transfer rate in the original bandwidth units.

        Equation: original bandwidth × memory speedup.
        """
        return self.bandwidth * self.memory_speedup

    @property
    def result(self):
        """Step times before and after the upgrade in the input time units.

        Equation: IronLawModel adds overhead to the sum or maximum of memory and compute times.
        """
        from ..solvers import IronLawModel

        return IronLawModel().solve(
            self.memory_time, self.compute_time, self.overhead, self.memory_speedup, self.compute_speedup
        )


class OffloadDeadlineScenario(BaseScenario):
    """A camera sends frames to a remote processor before the next frame arrives.

    Compression cuts the upload time. If the network delay and remote computation already fill the
    frame interval, ``deadline_ratio`` cannot fall below unity even with a tiny payload.

    Notes
    -----
    Equation: Deadline ratio = (upload time + network delay + remote compute time) × frame rate.

    Assumptions: Transmission, remote network time, and remote compute add in sequence. One frame
    period is the deadline.

    Excludes: Compression compute, queueing not already in the inputs, and return-payload
    serialization.

    References
    ----------
    Derivation: The reciprocal of frame rate gives the time available for each response.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.Drone4KObstacleOffload
    >>> str(case.transmit_time)
    '1990.656 ms'
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    payload: Quantity  # frame bytes before compression
    uplink_bandwidth: Quantity
    network_latency: Quantity
    remote_compute_time: Quantity
    frame_rate: Quantity  # target frames per second
    compression: float = 1.0  # payload bytes divided by this before sending

    @property
    def transmit_time(self) -> Quantity:
        """Time to upload a compressed frame in milliseconds.

        Equation: payload / (compression factor × uplink bandwidth).
        """
        return (self.payload / self.compression / self.uplink_bandwidth).to("millisecond")

    @property
    def remote_response(self) -> Quantity:
        """Network and processing delay in milliseconds after upload.

        Equation: network delay + remote compute time.
        """
        return (self.network_latency + self.remote_compute_time).to("millisecond")

    @property
    def remote_lower_bound(self) -> Quantity:
        """Earliest response in milliseconds from the start of upload.

        Equation: upload time + remote response time.
        """
        return (self.transmit_time + self.remote_response).to("millisecond")

    @property
    def deadline(self) -> Quantity:
        """Time available per frame in milliseconds.

        Equation: reciprocal of frame rate.
        """
        return (1 / self.frame_rate).to("millisecond")

    @property
    def deadline_ratio(self) -> float:
        """Fraction of a frame interval needed for the remote path.

        Equation: remote lower bound / frame interval.
        """
        return (self.remote_lower_bound / self.deadline).to("").magnitude


class SingleNodeInferenceScenario(BaseScenario):
    """An accelerator runs a batch of predictions.

    Compare ``intensity`` with ``ridge`` to see what limits the batch. Below the ridge, memory
    takes longer than arithmetic. Sharing weight reads across predictions raises intensity.

    Notes
    -----
    Equation: ``SingleNodeModel`` overlaps arithmetic and memory transfers. Batch latency is
    the longer of the two times plus overhead.

    Assumptions: SingleNodeModel estimates traffic for a forward pass. Optional precision and
    efficiency override its defaults.

    Excludes: Tracking how cached keys and values grow during generation.

    References
    ----------
    Derivation: Work divided by bytes gives demand in FLOPs per byte. Divide the arithmetic
    rate after applying efficiency by bandwidth to find where the two times match.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.ResNet50A100Batch1
    >>> type(case.result).__name__
    'PerformanceProfile'
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    workload: Workload
    hardware: HardwareNode
    batch_size: int = 1
    precision: Optional[str] = None  # None: the solver's default
    efficiency: Optional[float] = None  # fraction of peak arithmetic rate sustained
    rate_substitution: Optional[str] = None  # rate source for HardwareNode.substituted_rate

    @property
    def result(self):
        """Batch profile with compute and memory durations and the limiting resource.

        Equation: SingleNodeModel compares arithmetic time with the time to move the batch's data.
        """
        from ..solvers import SingleNodeModel

        kw = {}
        if self.precision is not None:
            kw["precision"] = self.precision
        if self.efficiency is not None:
            kw["efficiency"] = self.efficiency
        with self.hardware.substituted_rate(self.precision, self.rate_substitution):
            return SingleNodeModel().solve(self.workload, self.hardware, batch_size=self.batch_size, **kw)

    @property
    def traffic(self) -> Quantity:
        """Bytes moved for the batch.

        Equation: memory time × profile bandwidth.
        """
        p = self.result
        return (p.latency_memory * p.peak_bw_actual).to("byte")

    @property
    def intensity(self) -> Quantity:
        """Batch work in FLOPs per byte moved.

        Equation: work per prediction × batch size / traffic.
        """
        return (self.workload.inference_flops * self.batch_size / self.traffic).to("flop/byte")

    @property
    def ridge(self) -> Quantity:
        """Intensity in FLOPs/byte where compute and memory times match.

        Equation: effective compute rate / memory bandwidth.
        """
        p = self.result
        return (p.peak_flops_actual / p.peak_bw_actual).to("flop/byte")


class AmdahlScenario(BaseScenario):
    """A request passes through several stages and one gets faster.

    The other stages take just as long as before. Read ``result`` for the gain across the entire
    request, which can be small even when the chosen stage all but disappears.

    Notes
    -----
    Equation: AmdahlModel divides the original time by the sum of unchanged time and stage time /
    speedup.

    Assumptions: Stages run in sequence. Only the selected duration changes.

    Excludes: Overlap and any change to neighboring stages.

    References
    ----------
    Derivation: Only time spent in the selected stage can be saved.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.ModelSpeedupRequestPath
    >>> type(case.result).__name__
    'AmdahlResult'
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    stages: Dict[str, Quantity]  # elapsed time by stage name
    stage: str  # name of the stage to shorten
    speedup: float

    @property
    def result(self):
        """Request times in the stage time units and their speedup ratio.

        Equation: AmdahlModel compares the original total with the total after dividing stage time
        by speedup.
        """
        from ..solvers import AmdahlModel

        return AmdahlModel().solve(self.stages, self.stage, self.speedup)


class RooflinePointScenario(BaseScenario):
    """A kernel needs a stream of data to keep the arithmetic units busy.

    The ridge gives the work per byte needed to reach peak speed. Below it, attainable rises with
    reuse. Above it, moving fewer bytes no longer raises the ceiling.

    Notes
    -----
    Equation: Attainable rate = min(peak rate, bandwidth × operations per byte).

    Assumptions: Attainable arithmetic throughput is bounded by catalog compute peak and line-rate
    bandwidth times intensity.

    Excludes: Dispatch time, idle arithmetic units and changes in cache reuse.

    References
    ----------
    Derivation: Each byte delivered can feed only the operations that use it.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.LayerNormMeasuredH100
    >>> str(case.point_intensity)
    '1.7857142857142858 flop/B'
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    hardware: HardwareNode
    intensity: Optional[Quantity] = None  # FLOPs per byte moved
    precision: Optional[str] = None  # arithmetic format, or the device default
    achieved_rate: Optional[Quantity] = None  # observed FLOPs per second
    achieved_bandwidth: Optional[Quantity] = None  # bytes per second over the same interval

    @property
    def point_intensity(self) -> Quantity:
        """Work per byte moved in FLOPs/byte.

        Equation: use the stated intensity or divide achieved FLOPs/s by achieved bytes/s.
        """
        if self.intensity is not None:
            return self.intensity
        return (self.achieved_rate / self.achieved_bandwidth).to("flop/byte")

    @property
    def bandwidth_utilization(self) -> float:
        """Fraction of peak bandwidth used.

        Equation: achieved bandwidth / rated bandwidth.
        """
        return (self.achieved_bandwidth / self.hardware.memory.bandwidth).to("").magnitude

    @property
    def peak(self) -> Quantity:
        """Peak compute rate in FLOPs/s at the chosen precision.

        Equation: use the requested precision's peak or the device default.
        """
        if self.precision is None:
            return self.hardware.compute.peak_flops
        return self.hardware.compute.precision_flops[self.precision]

    @property
    def ridge(self) -> Quantity:
        """Intensity in FLOPs/byte where the two rate limits meet.

        Equation: peak arithmetic rate / memory bandwidth.
        """
        return (self.peak / self.hardware.memory.bandwidth).to("flop/byte")

    @property
    def attainable(self) -> Quantity:
        """Highest possible rate in FLOPs/s at this intensity.

        Equation: min(peak rate, bandwidth × intensity).
        """
        return min(
            self.peak.to("flop/second"), (self.hardware.memory.bandwidth * self.point_intensity).to("flop/second")
        )

    @property
    def peak_fraction(self) -> float:
        """Fraction of peak compute reachable at this intensity.

        Equation: attainable rate / peak rate.
        """
        return (self.attainable / self.peak).to("").magnitude


class AcceleratorPodScenario(BaseScenario):
    """A pod connects identical accelerator chips.

    Read ``peak_flops`` for the combined arithmetic rate and ``chip_memory_total`` for the space
    across chips. Neither sum tells you whether a large tensor fits on the chip that needs it.

    Notes
    -----
    Equation: Pod peak = chip count × peak per chip.

    Assumptions: The pod envelope contains identical chips. Capacities and peaks add arithmetically.

    Excludes: Aggregate local memory is not a unified address space, and aggregate peak does not
    imply achieved scaling.

    References
    ----------
    Derivation: Each chip contributes its own arithmetic units and local memory.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.TPUv4Pod4096
    >>> str(case.peak_flops)
    '1126400.0 TFLOPs/s'
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    pod: object  # systems PodEnvelope
    accelerator: HardwareNode

    @property
    def peak_flops(self) -> Quantity:
        """Combined arithmetic peak in FLOPs/s.

        Equation: chip count × peak rate per chip.
        """
        return self.pod.chips * self.accelerator.compute.peak_flops

    @property
    def chip_memory_total(self) -> Quantity:
        """Combined memory capacity across chips in bytes.

        Equation: chip count × memory per chip.
        """
        return self.pod.chips * self.accelerator.memory.capacity


class GrowthGapScenario(BaseScenario):
    """Arithmetic and memory bandwidth improve at different rates.

    The gap tracks how much more work each byte must support to keep up. Even a modest annual
    difference compounds over the whole horizon.

    Notes
    -----
    Equation: Gap = (annual compute factor / annual bandwidth factor) raised to the elapsed years.

    Assumptions: The supplied doubling period and annual bandwidth growth remain constant over the
    horizon.

    Excludes: Technology forecasts, saturation, and uncertainty are not estimated.

    References
    ----------
    Derivation: Divide the compounded growth factors to cancel the starting rates.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.IllustrativeMemoryWall
    >>> round(case.compute_annual_factor, 4)
    1.5874
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    compute_doubling_period: Quantity
    bandwidth_growth: float  # fractional growth per year
    horizon: Quantity  # time over which growth compounds

    @property
    def compute_annual_factor(self) -> float:
        """Yearly compute-growth multiplier implied by a doubling interval.

        Equation: two raised to the number of doubling periods in a year.
        """
        return 2 ** (Q_(1, "year") / self.compute_doubling_period).to("").magnitude

    @property
    def bandwidth_annual_factor(self) -> float:
        """Yearly bandwidth multiplier from a fractional growth rate.

        Equation: unity plus fractional annual bandwidth growth.
        """
        return 1 + self.bandwidth_growth

    @property
    def gap(self) -> float:
        """Growth in the compute-to-bandwidth ratio over the horizon.

        Equation: annual compute factor divided by annual bandwidth factor, compounded over the
        horizon.
        """
        years = self.horizon.to("year").magnitude
        return (self.compute_annual_factor / self.bandwidth_annual_factor) ** years


class WakeWordFleetScenario(BaseScenario):
    """Voice assistants can listen locally or stream all audio to the cloud.

    Local detection sends only the speech following a wake word. Read ``upload_reduction`` for the
    traffic saved, then ``datacenters_peak`` for the capacity still needed when queries cluster in
    waking hours.

    Notes
    -----
    Equation: Upload reduction = duration of a day / total daily query audio per device.

    Assumptions: Devices have identical daily query activity. Reference datacenters provide full
    accelerator-time capacity. Peak load follows the supplied waking-window model.

    Excludes: Admission queues, spare capacity, site placement and wake word accuracy.

    References
    ----------
    Derivation: At the same sample rate and width, the byte ratio equals the duration ratio.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.VoiceAssistantBillionDevices
    >>> str(case.stream_rate)
    '32000.0 B/s'
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    devices: float
    audio_sample_rate: Quantity  # samples per second per device
    audio_sample_bits: Quantity  # bits per sample
    queries_per_day: float  # per device
    query_audio: Quantity  # audio uploaded per post-wake query
    accelerator_time_per_query: Quantity
    accelerators_per_datacenter: int
    waking_hours: Quantity  # queries cluster in these hours of the day
    peak_multiplier: float  # peak over waking-hours average
    cloud_detection_cost: Quantity  # per device per year
    local_power_low: Optional[Quantity] = None  # on-device detector power range
    local_power_high: Optional[Quantity] = None
    local_detection_cost: Optional[Quantity] = None  # per device per year

    @property
    def stream_rate(self) -> Quantity:
        """Audio bytes per second from a device that streams continuously.

        Equation: sample rate × bits per sample, converted to bytes per second.
        """
        return (self.audio_sample_rate * self.audio_sample_bits).to("byte/second")

    @property
    def fleet_stream_rate(self) -> Quantity:
        """Audio bytes per second if every device streams.

        Equation: devices × stream rate.
        """
        return (self.devices * self.stream_rate).to("byte/second")

    @property
    def upload_reduction(self) -> float:
        """Factor by which local detection reduces daily audio uploads.

        Equation: duration of a day / (queries per day × clip duration).
        """
        return (Q_(1, "day") / (self.queries_per_day * self.query_audio)).to("").magnitude

    @property
    def fleet_query_rate(self) -> Quantity:
        """Fleet upload rate in bytes/s averaged over the day.

        Equation: continuous fleet rate / upload reduction.
        """
        return (self.fleet_stream_rate / self.upload_reduction).to("byte/second")

    @property
    def cloud_detection_cost_per_year(self) -> Quantity:
        """Cloud detection cost for the fleet in USD per year.

        Equation: devices × annual cloud cost per device.
        """
        return (self.devices * self.cloud_detection_cost).to("USD/year")

    @property
    def queries_per_fleet_day(self) -> float:
        """Queries per day across all devices.

        Equation: devices × daily queries per device.
        """
        return self.devices * self.queries_per_day

    @property
    def accelerator_hours_per_day(self) -> float:
        """Accelerator-hours needed per day.

        Equation: daily fleet queries × accelerator time per query.
        """
        return (self.queries_per_fleet_day * self.accelerator_time_per_query).to("hour").magnitude

    @property
    def datacenter_hours_per_day(self) -> float:
        """Accelerator-hours available per site per day.

        Equation: accelerators per site × hours per day.
        """
        return (self.accelerators_per_datacenter * Q_(1, "day")).to("hour").magnitude

    @property
    def datacenters_average(self) -> float:
        """Reference datacenter equivalents required by daily average query work.

        Equation: required accelerator-hours / available accelerator-hours per site.
        """
        return self.accelerator_hours_per_day / self.datacenter_hours_per_day

    @property
    def peak_ratio(self) -> float:
        """Peak-to-daily-average load multiplier under the stated waking window.

        Equation: peak multiplier × day length / waking duration.
        """
        return self.peak_multiplier * (Q_(1, "day") / self.waking_hours).to("").magnitude

    @property
    def datacenters_peak(self) -> float:
        """Reference datacenter equivalents required at the modeled peak.

        Equation: average sites × peak ratio.
        """
        return self.datacenters_average * self.peak_ratio


class PipelineSpeedupScenario(BaseScenario):
    """A team speeds up one stage of a processing pipeline.

    Compare ``overall_speedup`` with limit before investing in a faster stage. Once that stage takes
    little time, the rest of the pipeline sets the pace.

    Notes
    -----
    Equation: Overall speedup = original total / (unchanged time + accelerated stage time).

    Assumptions: The baseline stages are serial and only one stage changes duration. Optional
    overlap shares are budget ratios rather than a scheduler simulation.

    Excludes: Parallel critical paths and dependencies beyond the named serial stages.

    References
    ----------
    Derivation: ``calc_amdahls_speedup`` weights the improvement by the stage's original share of
    elapsed time.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.PhoneCameraPipeline
    >>> str(case.total)
    '200 ms'
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    stages: Dict[str, Quantity]  # elapsed time by stage name
    accelerated: str  # stage whose duration changes
    speedup: float = 1.0  # default: the path as it is

    @property
    def total(self) -> Quantity:
        """Total serial time in milliseconds.

        Equation: sum of stage durations.
        """
        return sum(self.stages.values(), Q_(0, "millisecond")).to("millisecond")

    @property
    def fraction(self) -> float:
        """Baseline latency fraction belonging to the accelerated stage.

        Equation: selected stage time / total time.
        """
        return (self.stages[self.accelerated] / self.total).to("").magnitude

    @property
    def accelerated_stage(self) -> Quantity:
        """Shortened stage time in milliseconds.

        Equation: original stage time / speedup.
        """
        return (self.stages[self.accelerated] / self.speedup).to("millisecond")

    @property
    def accelerated_total(self) -> Quantity:
        """Request time after the upgrade in milliseconds.

        Equation: unchanged time + shortened stage time.
        """
        return (self.total - self.stages[self.accelerated] + self.accelerated_stage).to("millisecond")

    @property
    def overall_speedup(self) -> float:
        """End-to-end Amdahl speedup for the single-stage upgrade.

        Equation: original total / accelerated total.
        """
        from ...physics.performance import calc_amdahls_speedup

        return calc_amdahls_speedup(self.fraction, self.speedup)

    @property
    def limit(self) -> float:
        """Amdahl ceiling when the selected stage becomes instantaneous.

        Equation: original total / time outside the selected stage.
        """
        from ...physics.performance import calc_amdahls_speedup

        return calc_amdahls_speedup(self.fraction, float("inf"))

    # Stage groups and overlap.
    def subtotal(self, *names) -> Quantity:
        """Combined duration of the named stages in milliseconds.

        Equation: sum the durations of the named stages.
        """
        return sum((self.stages[n] for n in names), Q_(0, "millisecond")).to("millisecond")

    def share(self, *names) -> float:
        """Selected stages' share of baseline serial duration.

        Equation: selected subtotal / total duration.
        """
        return (self.subtotal(*names) / self.total).to("").magnitude

    def overlapped_share(self, stage: str, *feeders) -> float:
        """Fraction of feeder time that can cover the named stage, capped at one.

        Equation: stage time / combined feeder time, capped at a full share.
        """
        return min(1.0, (self.stages[stage] / self.subtotal(*feeders)).to("").magnitude)


class DominantShareScenario(BaseScenario):
    """Tenants share a cluster but request different mixes of resources.

    Each tenant's largest fraction of any resource determines its turn. Inspect result for the
    grants. A tenant using few processors can still wait because it holds much of the memory.

    Notes
    -----
    Equation: ``dominant_resource_fairness`` grants the next bundle to the tenant with the lowest
    dominant share among those that fit.

    Assumptions: Tenants request whole bundles of resources from a common pool.

    Excludes: Job durations, placement within nodes and changing demand.

    References
    ----------
    Derivation: Divide each allocation by that resource's capacity and take the largest fraction.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.DrfTwoTenantExample
    >>> type(case.result).__name__
    'dict'
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    capacity: Dict[str, float]  # available amount of each resource
    bundles: Dict[str, Dict[str, float]]  # resources needed per grant, by tenant

    @property
    def result(self) -> Dict[str, Any]:
        """Bundle counts and resource shares by tenant, with the sequence of grants.

        Equation: dominant_resource_fairness ranks tenants by their largest allocated fraction and
        grants whole bundles that fit.
        """
        from ...labs.experiments.v2_08_experiments import dominant_resource_fairness

        return dominant_resource_fairness(self.capacity, self.bundles)


class NodePackingScenario(BaseScenario):
    """A job needs all its GPUs on the same node.

    Packing whole jobs can leave a few slots idle on every node. ``usable_share`` is the
    part of the fleet that whole jobs can fill. Give ``free_slots`` to compare it with
    ``free_share``, the slots idle right now.

    Notes
    -----
    Equation: Stranded GPUs per node = remainder after dividing node size by job size.

    Assumptions: Equal-sized indivisible jobs must fit wholly within identically sized nodes.

    Excludes: Cross-node placement, heterogeneous jobs, and fragmentation in other resource
    dimensions.

    References
    ----------
    Derivation: Only complete groups of ``job_gpus`` can start on a node.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.SixGpuJobsOnDgxH100Nodes
    >>> round(case.total_gpus, 4)
    512
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    nodes: int
    gpus_per_node: int
    job_gpus: int
    free_slots: Optional[int] = None  # idle GPUs across all nodes

    @property
    def total_gpus(self) -> int:
        """Accelerators physically available across the nodes.

        Equation: node count × GPUs per node.
        """
        return self.nodes * self.gpus_per_node

    @property
    def stranded_per_node(self) -> int:
        """Accelerators left after filling a node with indivisible jobs.

        Equation: remainder of GPUs per node divided by GPUs per job.
        """
        return self.gpus_per_node - (self.gpus_per_node // self.job_gpus) * self.job_gpus

    @property
    def usable_share(self) -> float:
        """Fraction of each node usable under whole-job packing.

        Equation: usable GPUs on a node / GPUs per node.
        """
        return 1 - self.stranded_per_node / self.gpus_per_node

    @property
    def free_share(self) -> float:
        """Currently free slots as a fraction of fleet accelerator capacity.

        Equation: free slots / total GPUs.
        """
        return self.free_slots / self.total_gpus


class PreemptionTaxScenario(BaseScenario):
    """A scheduler stops a running training job to free its devices.

    The job must restore a checkpoint and repeat discarded work. Read ``result`` for the cost per
    stop. Every device pays for the same delay, even if little work was lost.

    Notes
    -----
    Equation: PreemptionTaxModel charges the device count times the hourly price times hours lost
    per stop.

    Assumptions: Every device restarts together. Reload uses checkpoint write bandwidth.

    Excludes: Failure detection and time waiting for a new allocation.

    References
    ----------
    Derivation: A stop costs the sum of discarded work, restart, reload and warmup time.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.ForcedPreemption175BFineTune64
    >>> round(float(case.result.lost_work.to('min').magnitude), 3)
    15.0
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    n_devices: int
    checkpoint_bytes: Quantity
    lost_work: Quantity  # time since the last usable checkpoint
    preemption_rate: Quantity  # forced preemptions per unit time
    recovery: Any  # RecoveryProfile (Systems.Reliability.Recovery)
    device_hour_rate: Quantity  # USD per device-hour

    @property
    def result(self):
        """Time lost per interruption and the corresponding device cost in USD.

        Equation: PreemptionTaxModel adds rework and recovery time and charges all reserved devices.
        """
        from ..solvers import PreemptionTaxModel

        return PreemptionTaxModel().solve(
            self.n_devices,
            self.checkpoint_bytes,
            self.lost_work,
            self.preemption_rate,
            self.recovery,
            self.device_hour_rate,
        )


class ElasticResizeScenario(BaseScenario):
    """A training team can start small, wait for more GPUs or resize midrun.

    The early start earns epochs while the larger job waits. Compare ``step_up_epochs`` with
    ``wait_epochs``. The pause to resize can erase the lead while the larger allocation is already
    on the clock.

    Notes
    -----
    Equation: Epochs = sum of throughput × productive hours over the phases.

    Assumptions: Throughputs are constant epochs per hour and enough window remains for each chosen
    phase. The larger reservation includes the resize pause.

    Excludes: Convergence differences, variable scaling efficiency, and a scheduler that predicts
    future queue availability.

    References
    ----------
    Derivation: Subtract the resize pause from productive time but include it in reserved GPU-hours.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.ElasticResizeDecision
    >>> round(float(case.window_h), 3)
    24.0
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    window: Quantity  # total time available
    queue_wait: Quantity
    rescale_overhead: Quantity  # time reserved without training
    small_gpus: int
    step_up_gpus: int
    full_gpus: int
    small_throughput: float  # epochs per hour before resizing
    step_up_throughput: float  # epochs per hour after resizing
    full_throughput: float  # epochs per hour after waiting

    def _h(self, q) -> float:
        return q.to("hour").magnitude

    @property
    def window_h(self) -> float:
        """Scheduling decision window in hours.

        Equation: express the full window in hours.
        """
        return self._h(self.window)

    @property
    def wait_h(self) -> float:
        """Queue delay before the larger allocation becomes available, in hours.

        Equation: convert the queue delay to hours.
        """
        return self._h(self.queue_wait)

    @property
    def rescale_h(self) -> float:
        """Resize pause expressed in hours.

        Equation: express the resize pause in hours.
        """
        return self.rescale_overhead.to("minute").magnitude / 60

    @property
    def start_small_epochs(self) -> float:
        """Epochs completed by the small allocation at its constant throughput throughout the
        window.

        Equation: window hours × small allocation throughput.
        """
        return self.window_h * self.small_throughput

    @property
    def wait_run_h(self) -> float:
        """Hours remaining after waiting for the full allocation.

        Equation: window minus queue delay.
        """
        return self.window_h - self.wait_h

    @property
    def wait_epochs(self) -> float:
        """Epochs completed at full throughput after the queue delay.

        Equation: hours after waiting × full throughput.
        """
        return self.wait_run_h * self.full_throughput

    @property
    def step_up_phase1_epochs(self) -> float:
        """Epochs completed on the small allocation before resizing begins.

        Equation: queue delay in hours × small allocation throughput.
        """
        return self.wait_h * self.small_throughput

    @property
    def step_up_phase2_h(self) -> float:
        """Productive hours remaining after both queue delay and resize pause.

        Equation: window minus queue delay and resize pause.
        """
        return self.window_h - self.wait_h - self.rescale_h

    @property
    def step_up_phase2_epochs(self) -> float:
        """Epochs completed at the larger allocation's throughput after resizing.

        Equation: remaining hours after resize × resized throughput.
        """
        return self.step_up_phase2_h * self.step_up_throughput

    @property
    def step_up_epochs(self) -> float:
        """Total completed epochs from the two productive phases.

        Equation: epochs before resize + epochs after resize.
        """
        return self.step_up_phase1_epochs + self.step_up_phase2_epochs

    @property
    def step_up_trails_wait(self) -> float:
        """Fractional epoch shortfall of step-up relative to waiting. Negative means step-up wins.

        Equation: (wait epochs minus step-up epochs) / wait epochs.
        """
        return (self.wait_epochs - self.step_up_epochs) / self.wait_epochs

    @property
    def step_up_over_small(self) -> float:
        """Completed-epoch ratio of step-up to keeping the small allocation.

        Equation: step-up epochs / small allocation epochs.
        """
        return self.step_up_epochs / self.start_small_epochs

    @property
    def rescale_break_even_h(self) -> float:
        """Resize pause in hours at which step-up completes as many epochs as staying small.

        Equation: hours after waiting minus hours needed at the new rate to match the remaining
        small run.
        """
        return (
            self.window_h
            - self.wait_h
            - (self.start_small_epochs - self.step_up_phase1_epochs) / self.step_up_throughput
        )

    @property
    def step_up_efficiency(self) -> float:
        """Throughput scaling relative to ideal linear growth from the small allocation, as a ratio.

        Equation: resized throughput per GPU / small throughput per GPU.
        """
        return self.step_up_throughput / (self.step_up_gpus / self.small_gpus * self.small_throughput)

    @property
    def full_efficiency(self) -> float:
        """Full-allocation throughput divided by linear scaling of the small allocation's
        throughput.

        Equation: full throughput per GPU / small throughput per GPU.
        """
        return self.full_throughput / (self.full_gpus / self.small_gpus * self.small_throughput)

    @property
    def gpu_hours(self) -> Dict[str, float]:
        """Device-hours by policy. Step-up reserves the larger allocation during its resize pause.

        Equation: sum GPUs × reserved hours over all phases, including the resize pause.
        """
        return {
            "start_small": self.small_gpus * self.window_h,
            "wait": self.full_gpus * self.wait_run_h,
            "step_up": self.small_gpus * self.wait_h + self.step_up_gpus * self.wait_run_h,
        }

    @property
    def epochs_per_gpu_hour(self) -> Dict[str, float]:
        """Completed epochs per reserved device-hour for each policy, including idle reservations.

        Equation: divide each policy's completed epochs by its GPU-hours.
        """
        epochs = {"start_small": self.start_small_epochs, "wait": self.wait_epochs, "step_up": self.step_up_epochs}
        return {k: epochs[k] / h for k, h in self.gpu_hours.items()}


class ServingConsolidationScenario(BaseScenario):
    """Small models share GPUs while large models keep dedicated groups.

    Packing tenants together recovers space that each small model leaves idle. Read ``saved_gpus``
    for the saving across the fleet. The large models dilute the percentage saved.

    Notes
    -----
    Equation: Saved GPUs = small model count minus the number of full tenant groups.

    Assumptions: Check that ``shared_unused`` is nonnegative before using the savings. Each
    tenant group must fit in device memory. The small model count must divide evenly into
    groups because the calculation drops any remainder.

    Excludes: Partial tenant groups, interference, latency-tail guarantees, and workspace in the
    large-model weight-only floor.

    References
    ----------
    Derivation: Large model allocations cancel when the two totals are subtracted.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.ServingConsolidationA100
    >>> round(float(case.exclusive_unused), 3)
    0.675
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    device_memory: Quantity  # branded decimal budget per device
    partition_memory: Optional[Quantity] = None  # a hardware partition (MIG profile) for comparison
    small_model: Workload
    small_footprint: Quantity  # memory occupied per tenant
    tenants: int  # small models per shared GPU
    n_small: int  # number of small models
    large_model: Workload
    n_large: int  # number of large models
    gpus_per_large: int
    bytes_per_param: Quantity
    device_hour_rate: Quantity  # USD per device-hour

    def _ratio(self, a, b) -> float:
        return (a / b).to("").magnitude

    @property
    def exclusive_unused(self) -> float:
        """Unused fraction of a device reserved for one small model.

        Equation: unused bytes after one model / device capacity.
        """
        return self._ratio(self.device_memory - self.small_footprint, self.device_memory)

    @property
    def shared_footprint(self) -> Quantity:
        """Combined memory required by the small models on a device.

        Equation: tenants × footprint per small model.
        """
        return self.tenants * self.small_footprint

    @property
    def shared_unused(self) -> float:
        """Unused fraction after packing the declared tenants. Negative indicates a memory overrun.

        Equation: remaining bytes after sharing / device capacity.
        """
        return self._ratio(self.device_memory - self.shared_footprint, self.device_memory)

    @property
    def partition_unused(self) -> float:
        """Unused fraction of a partition after placing a small model.

        Equation: unused partition bytes / partition capacity.
        """
        return self._ratio(self.partition_memory - self.small_footprint, self.partition_memory)

    @property
    def large_weights(self) -> Quantity:
        """Large-model weight memory, parameter count times stored bytes per parameter.

        Equation: large model parameters × bytes per parameter.
        """
        return self.large_model.parameters * self.bytes_per_param

    @property
    def min_devices_large(self) -> int:
        """Minimum GPU count for large model weights alone.

        Equation: round weight bytes / device capacity up to whole devices.
        """

        return ceil_count(self._ratio(self.large_weights, self.device_memory))

    @property
    def large_gpus(self) -> int:
        """Devices reserved for all large models at their declared tensor-parallel degree.

        Equation: large models × assigned GPUs per large model.
        """
        return self.n_large * self.gpus_per_large

    @property
    def exclusive_gpus(self) -> int:
        """GPUs required when small models run separately.

        Equation: small model count + large model GPUs.
        """
        return self.n_small + self.large_gpus

    @property
    def shared_small_gpus(self) -> int:
        """Device count for small models grouped into complete tenant sets. Partial sets are
        truncated.

        Equation: count complete groups of tenants, discarding any remainder.
        """
        return self.n_small // self.tenants

    @property
    def shared_gpus(self) -> int:
        """Total device count with shared small models and unchanged large-model allocation.

        Equation: shared small model GPUs + large model GPUs.
        """
        return self.shared_small_gpus + self.large_gpus

    @property
    def saved_gpus(self) -> int:
        """Devices released by sharing, relative to exclusive allocation.

        Equation: exclusive GPUs minus shared GPUs.
        """
        return self.exclusive_gpus - self.shared_gpus

    @property
    def saved_share(self) -> float:
        """Fraction of the exclusive device allocation released by sharing.

        Equation: saved GPUs / exclusive GPUs.
        """
        return self.saved_gpus / self.exclusive_gpus

    @property
    def exclusive_utilization(self) -> float:
        """Memory occupancy fraction for one small model, not a compute-utilization estimate.

        Equation: single footprint / device capacity.
        """
        return self._ratio(self.small_footprint, self.device_memory)

    @property
    def shared_utilization(self) -> float:
        """Memory occupancy fraction for the declared tenant group, not a throughput measurement.

        Equation: combined footprint / device capacity.
        """
        return self._ratio(self.shared_footprint, self.device_memory)

    @property
    def annual_value(self) -> float:
        """Annual USD value of released devices at the scenario's constant hourly rate.

        Equation: saved GPUs × price per GPU-hour × hours per year.
        """
        from ...core.units import HOURS_PER_YEAR

        return self.saved_gpus * _usd_per_hour(self.device_hour_rate) * HOURS_PER_YEAR


class DiurnalLendingScenario(BaseScenario):
    """Training borrows idle serving GPUs between traffic peaks.

    Serving keeps a buffer for sudden demand. Read ``lent`` for the GPUs training can borrow.
    Zero means that average load and the buffer already use the whole reservation, or more.

    Notes
    -----
    Equation: Lent GPUs = reservation minus average serving demand minus surge buffer, never
    below zero.

    Assumptions: Demand and reservation counts describe one common fleet and the average lent
    capacity can be reclaimed.

    Excludes: A time-series demand simulation, reclaim delay, and preemption losses.

    References
    ----------
    Derivation: The active count rises by the loan while the fleet size stays the same.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.DiurnalServingLending1K
    >>> round(float(case.peak_demand), 3)
    283.0
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    fleet_gpus: int
    serving_reservation: int  # GPUs reserved including the surge buffer
    serving_average: int  # GPUs needed at average load
    surge_buffer: int  # GPUs held back from loans
    training_base: int  # GPUs dedicated to training
    device_hour_rate: Quantity  # USD per device-hour

    @property
    def peak_demand(self) -> int:
        """Serving device demand before adding the reservation's surge buffer.

        Equation: reservation minus surge buffer.
        """
        return self.serving_reservation - self.surge_buffer

    @property
    def serving_reclaimable(self) -> int:
        """Reserved devices above average serving demand, before preserving the buffer.

        Equation: reservation minus average demand.
        """
        return self.serving_reservation - self.serving_average

    @property
    def lent(self) -> int:
        """Average devices lent to training after keeping the surge buffer available.

        Equation: reclaimable GPUs minus surge buffer, never below zero.
        """
        return max(0, self.serving_reclaimable - self.surge_buffer)

    @property
    def headroom(self) -> int:
        """Devices outside both the serving reservation and the training base allocation.

        Equation: fleet minus serving reservation and base training allocation.
        """
        return self.fleet_gpus - self.serving_reservation - self.training_base

    @property
    def static_active(self) -> int:
        """Active device-equivalents under the constant allocation: average serving plus base
        training.

        Equation: average serving demand + base training GPUs.
        """
        return self.serving_average + self.training_base

    @property
    def dynamic_active(self) -> int:
        """Active device-equivalents after adding the lent capacity to training.

        Equation: static active GPUs + lent GPUs.
        """
        return self.static_active + self.lent

    @property
    def static_utilization(self) -> float:
        """Active fraction of the fleet with no lending.

        Equation: static active GPUs / fleet GPUs.
        """
        return self.static_active / self.fleet_gpus

    @property
    def dynamic_utilization(self) -> float:
        """Active fraction of the fleet under the assumed lending policy.

        Equation: dynamic active GPUs / fleet GPUs.
        """
        return self.dynamic_active / self.fleet_gpus

    @property
    def annual_value(self) -> float:
        """Annual USD value of average lent device capacity at the constant hourly price.

        Equation: lent GPUs × hourly device price × hours per year.
        """
        from ...core.units import HOURS_PER_YEAR

        return self.lent * _usd_per_hour(self.device_hour_rate) * HOURS_PER_YEAR


class QuotaLendingScenario(BaseScenario):
    """One team can lend the unused part of its GPU quota.

    Read ``lendable`` for the available pool. The borrower's guarantee does not determine the loan,
    and rounding the lender's use can consume the last spare device.

    Notes
    -----
    Equation: Lendable GPUs = guarantee minus rounded usage.

    Assumptions: Usage share describes the guaranteed pool and rounds with Python nearest integer
    semantics.

    Excludes: Borrower demand, fairness policy, and reclaim latency.

    References
    ----------
    Derivation: Round the occupied part to whole GPUs before subtracting it.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.TeamQuotaLending500
    >>> round(float(case.used), 3)
    300.0
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    guarantee: int  # GPUs reserved for the lender
    used_share: float  # fraction of the guarantee in use
    borrower_guarantee: Optional[int] = None  # borrower's own quota for comparison

    @property
    def used(self) -> int:
        """Used device count, rounding guarantee times the declared usage share to the nearest
        integer.

        Equation: round guarantee × used share to the nearest integer, breaking ties toward even.
        """
        return round(self.guarantee * self.used_share)

    @property
    def lendable(self) -> int:
        """Guaranteed devices remaining after rounded usage. Borrower demand is not modeled.

        Equation: guaranteed GPUs minus rounded usage.
        """
        return self.guarantee - self.used


class SelfContainedReplicaScenario(BaseScenario):
    """A training replica spreads model state across nodes until it fits.

    GPUs within a node split tensors. Pipeline stages split the model across nodes. Read
    ``replica_gpus`` for the size of a complete copy. A small memory shortfall can force the
    pipeline depth to double.

    Notes
    -----
    Equation: Choose the smallest power of two for pipeline depth such that state bytes /
    ``replica_gpus`` fits per GPU.

    Assumptions: Training-state bytes per parameter are supplied. Every shard receives an equal
    share and tensor parallelism spans one node.

    Excludes: Activations, runtime workspace, communication buffers, and ranking layouts by speed.

    References
    ----------
    Derivation: Multiply GPUs per node by pipeline depth to count the devices sharing the state.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.Gpt3SelfContainedReplicaDgxH100
    >>> round(float(case.tensor_parallel), 3)
    8.0
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    workload: Workload
    fleet: Fleet
    bytes_per_param: Quantity

    @property
    def tensor_parallel(self) -> int:
        """Tensor-parallel degree equal to the accelerator count in one node.

        Equation: use all accelerators in a node.
        """
        return self.fleet.node.accelerators_per_node

    @property
    def pipeline_depth(self) -> int:
        """Smallest power-of-two pipeline depth whose equal training-state shards fit device memory.

        Equation: double the stage count until the per-device training state fits.
        """
        hbm = self.fleet.node.accelerator.memory.capacity
        state = self.workload.parameters.to("param").magnitude * self.bytes_per_param
        pp = 1
        while (state / (self.tensor_parallel * pp)).to("GiB") > hbm:
            pp *= 2
        return pp

    @property
    def replica_gpus(self) -> int:
        """Devices per complete replica: tensor-parallel degree times pipeline depth.

        Equation: tensor parallel degree × pipeline depth.
        """
        return self.tensor_parallel * self.pipeline_depth


class ScreeningRequirementsScenario(BaseScenario):
    """A screening model must catch enough positive cases in each group.

    A good overall score can hide missed cases in a subgroup. Read ``failing_slices`` for the groups
    below the sensitivity floor. Passing that check says nothing about false alarms or memory fit.

    Notes
    -----
    Equation: A group passes when its sensitivity reaches the required minimum.

    Assumptions: Slice sensitivities are externally supplied evaluation values. Power limits come
    from the device record.

    Excludes: A clinical validation study, uncertainty intervals, and enforcement of specificity or
    memory through passes().

    References
    ----------
    Derivation: Compare each group's sensitivity separately so that a large group cannot mask
    another.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.RetinopathyScreenerRequirements
    >>> round(float(case.power_low.to('W').magnitude), 3)
    7.0
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    sensitivity_floor: float
    specificity_floor: float  # separate requirement outside the slice test
    memory_budget: Quantity
    device: HardwareNode
    slice_sensitivity: Dict[str, float] = {}
    field_operating_point: Optional[Tuple[float, float]] = None

    @property
    def power_low(self) -> Quantity:
        """Minimum rated device power in watts.

        Equation: use the device's minimum TDP.
        """
        return self.device.tdp_min

    @property
    def power_high(self) -> Quantity:
        """Maximum rated device power in watts.

        Equation: use the device's maximum TDP.
        """
        return self.device.tdp_max

    def passes(self, slice_name: str) -> bool:
        """Whether the group meets the sensitivity requirement.

        Equation: test whether the named group's sensitivity reaches the floor.
        """
        return at_most(self.sensitivity_floor, self.slice_sensitivity[slice_name])

    @property
    def failing_slices(self) -> List[str]:
        """Names of groups that miss the sensitivity requirement.

        Equation: collect names of groups below the sensitivity floor.
        """
        return [k for k in self.slice_sensitivity if not self.passes(k)]


class LateConstraintScenario(BaseScenario):
    """A team discovers a device memory limit after building its model.

    The ``overrun_ratio`` measures the size mismatch. Compare ``work_discarded`` with
    ``repair_elapsed`` to separate time spent on the abandoned approach from time needed to recover.

    Notes
    -----
    Equation: Discarded days = discard day minus request day. Repair time = sum of task durations.

    Assumptions: Tasks execute sequentially with immediately available staff and compute. Dates
    share one day origin.

    Excludes: Parallel repairs, resource queues, and a prediction of when engineers discover a
    requirement.

    References
    ----------
    Derivation: The discard clock starts with the request, even if the mismatch surfaces much later.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.RetinopathyScreenerLateMemoryLimit
    >>> round(float(case.overrun_ratio), 3)
    8.0
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    model_memory: Quantity
    memory_budget: Quantity
    device_memory_low: Quantity
    device_memory_high: Quantity
    request_day: int
    validation_sensitivity: Dict[int, float]  # sensitivity by day
    handoff_day: int
    discovery_day: int
    check_day: int
    discard_day: int
    repair_tasks: Dict[str, Quantity]  # duration of each serial task

    @property
    def overrun_ratio(self) -> float:
        """Model memory divided by deployment budget, a dimensionless residency ratio.

        Equation: model memory / budget.
        """
        return (self.model_memory / self.memory_budget).to("").magnitude

    @property
    def work_discarded(self) -> Quantity:
        """Elapsed days from the request to discarding the incompatible work.

        Equation: discard day minus request day.
        """
        return Q_(self.discard_day - self.request_day, "day")

    @property
    def repair_elapsed(self) -> Quantity:
        """Sequential repair duration in days, adding every listed task without overlap.

        Equation: sum the repair task durations.
        """
        total = Q_(0, "day")
        for duration in self.repair_tasks.values():
            total = total + duration
        return total.to("day")


class IterationBudgetScenario(BaseScenario):
    """Two teams have the same time to improve a model but different experiment speeds.

    Read ``final_gap`` for the accuracy difference after both scores face the same ceiling.
    Shorter cycles raise ``fast_possible_runs``, but only the supplied ``fast_effective_runs``
    count toward the fast team's score. Check that these runs fit in the window.

    Notes
    -----
    Equation: Final score = min(ceiling, starting score + useful runs × gain per run).

    Assumptions: Accuracy values are percentages and gains are percentage points. Run gains and
    effective fast runs are illustrative inputs, not learned response curves.

    Excludes: A statistical learning-curve model and a causal claim that faster experiments improve
    accuracy by this amount.

    References
    ----------
    Derivation: The fast team uses the supplied effective run count. The slow team gets the window
    divided by its cycle time.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.SlowVersusFastIteration
    >>> round(float(case.slow_runs), 3)
    26.0
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    window: Quantity  # total time available
    slow_cycle: Quantity  # time per slow experiment
    slow_start: float  # initial accuracy in percent
    slow_gain: float  # percentage points per run
    fast_cycle: Quantity  # time per fast experiment
    fast_start: float  # initial accuracy in percent
    fast_gain: float  # percentage points per useful run
    fast_effective_runs: int  # ideas that improve the model
    ceiling: float  # maximum accuracy in percent

    @property
    def slow_runs(self) -> float:
        """Slow runs that fit in the window, including fractional runs.

        Equation: window / slow cycle time.
        """
        return (self.window / self.slow_cycle).to("").magnitude

    @property
    def slow_final(self) -> float:
        """Slow team's final accuracy in percent.

        Equation: min(ceiling, slow start + slow runs × gain per run).
        """
        return min(self.slow_start + self.slow_runs * self.slow_gain, self.ceiling)

    @property
    def fast_possible_runs(self) -> float:
        """Fast runs that fit in the window, including fractional runs.

        Equation: window / fast cycle time.
        """
        return (self.window / self.fast_cycle).to("").magnitude

    @property
    def fast_uncapped(self) -> float:
        """Illustrative accuracy in percent from the stipulated number of useful fast runs.

        Equation: fast start + effective fast runs × gain per run.
        """
        return self.fast_start + self.fast_effective_runs * self.fast_gain

    @property
    def fast_final(self) -> float:
        """Fast team's illustrative accuracy in percent after applying the shared ceiling.

        Equation: min(ceiling, uncapped fast score).
        """
        return min(self.fast_uncapped, self.ceiling)

    @property
    def ideas_ratio(self) -> float:
        """Useful fast experiments per slow run-equivalent, a dimensionless opportunity ratio.

        Equation: effective fast runs / slow runs.
        """
        return self.fast_effective_runs / self.slow_runs

    @property
    def final_gap(self) -> float:
        """Absolute difference in final illustrative accuracy, in percentage points.

        Equation: absolute difference between final scores.
        """
        return abs(self.fast_final - self.slow_final)


class DailyUploadScenario(BaseScenario):
    """A site must upload a day's files during a short transfer window.

    Compare ``window_share`` with a full window before scheduling the upload. Sending a summary per
    case saves more as the number of files per case rises.

    Notes
    -----
    Equation: Window share = total upload bytes / (uplink rate × window duration).

    Assumptions: The uplink sustains the supplied bandwidth and summaries contain one payload per
    case.

    Excludes: Protocol overhead, retransmissions, compression work, and quality differences between
    raw files and summaries.

    References
    ----------
    Derivation: The link can carry its rate times the available duration.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.RuralClinicRetinalUpload
    >>> round(float(case.daily_volume.to('MB').magnitude), 3)
    2000.0
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    cases_per_day: int
    files_per_case: int
    file_size: Quantity
    uplink: Quantity  # sustained transfer rate
    window: Quantity  # total time available
    summary_size: Quantity  # one summary per case

    @property
    def daily_volume(self) -> Quantity:
        """Bytes generated per day before summarization.

        Equation: daily cases × files per case × file size.
        """
        return self.cases_per_day * self.files_per_case * self.file_size

    @property
    def upload_time(self) -> Quantity:
        """Time in seconds to send the raw daily files.

        Equation: daily volume / uplink rate.
        """
        from ...physics.quantities import transfer_time

        return transfer_time(self.daily_volume, self.uplink)

    @property
    def window_share(self) -> float:
        """Fraction of the working window consumed by the ideal daily upload.

        Equation: upload time / available time.
        """
        return (self.upload_time / self.window).to("").magnitude

    @property
    def file_upload_time(self) -> Quantity:
        """Seconds to send a single file.

        Equation: file size / uplink rate.
        """
        from ...physics.quantities import transfer_time

        return transfer_time(self.file_size, self.uplink)

    @property
    def summary_volume(self) -> Quantity:
        """Summary bytes per day.

        Equation: daily cases × summary size.
        """
        return self.cases_per_day * self.summary_size

    @property
    def reduction(self) -> float:
        """Raw bytes divided by summary bytes, a dimensionless data-volume reduction factor.

        Equation: raw volume / summary volume.
        """
        return (self.daily_volume / self.summary_volume).to("").magnitude


class HostDispatchScenario(BaseScenario):
    """A host prepares operations and launches kernels on an accelerator.

    Operations and kernel launches can have different counts. Read ``host_share`` for the time spent
    submitting work. The shorter the device work, the more the same host delay matters.

    Notes
    -----
    Equation: Host time = operations × dispatch time + launches × launch time.

    Assumptions: Constant overhead per event and serial host/device timing.

    Excludes: Asynchronous overlap, graph capture, and measured interpreter or driver behavior.

    References
    ----------
    Derivation: Count Python calls and kernel launches separately because their counts can differ.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> s = Scenarios.Gpt2XlEagerDecodeDispatch
    >>> s.host_time == s.dispatch_time+s.launch_time
    True
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    ops_per_block: int
    blocks: int = 1
    launches_per_block: Optional[int] = None
    dispatch: Quantity  # host time per operation
    launch: Quantity  # host time per kernel launch
    device_time: Quantity  # total time spent on the device

    @property
    def operations(self) -> int:
        """Count of Python-level operations across all blocks.

        Equation: blocks × operations per block.
        """
        return self.blocks * self.ops_per_block

    @property
    def launches(self) -> int:
        """Kernel launch count across blocks. Defaults to one launch per operation.

        Equation: blocks × launches per block, defaulting to a launch per operation.
        """
        per = self.ops_per_block if self.launches_per_block is None else self.launches_per_block
        return self.blocks * per

    @property
    def per_op_cost(self) -> Quantity:
        """Host time in microseconds for an operation with a single launch.

        Equation: dispatch time + launch time for a single kernel.
        """
        return (self.dispatch + self.launch).to("microsecond")

    @property
    def dispatch_time(self) -> Quantity:
        """Total Python-side dispatch time in microseconds.

        Equation: operation count × dispatch cost.
        """
        return (self.operations * self.dispatch).to("microsecond")

    @property
    def launch_time(self) -> Quantity:
        """Total kernel-launch overhead in microseconds.

        Equation: launch count × launch cost.
        """
        return (self.launches * self.launch).to("microsecond")

    @property
    def host_time(self) -> Quantity:
        """Serial dispatch-plus-launch time in microseconds.

        Equation: dispatch time + launch time.
        """
        return (self.dispatch_time + self.launch_time).to("microsecond")

    @property
    def overhead_ratio(self) -> float:
        """Host time over device time (the dispatch overhead ratio).

        Equation: host time / device time.
        """
        return (self.host_time / self.device_time).to("").magnitude

    @property
    def launch_ratio(self) -> float:
        """Kernel launches alone over device time.

        Equation: launch time / device time.
        """
        return (self.launch_time / self.device_time).to("").magnitude

    @property
    def host_share(self) -> float:
        """Host time as a share of the serial step, host plus device.

        Equation: host time / (host time + device time).
        """
        return (self.host_time / (self.host_time + self.device_time)).to("").magnitude

    @property
    def speedup_limit(self) -> float:
        """Serial step over device time: the most removing all host work could gain.

        Equation: total serial time / device time.
        """
        return ((self.host_time + self.device_time) / self.device_time).to("").magnitude


class KernelFusionScenario(BaseScenario):
    """A chain of array operations runs as separate kernels or as a single kernel.

    Fusion keeps intermediate values on the chip. Compare ``traffic_ratio`` with
    ``overhead_speedup``. Both improve as the chain grows, even though the arithmetic stays the
    same.

    Notes
    -----
    Equation: Traffic ratio = all separate reads and writes / the fused input read and output write.

    Assumptions: All intermediates fit on chip and the complete chain can be fused.

    Excludes: Register pressure, extra arithmetic, occupancy changes, and end-to-end speedup
    prediction.

    References
    ----------
    Derivation: Each internal boundary adds a write and a read. Fusion also removes a launch at that
    boundary.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> s = Scenarios.ElementwisePairFusion
    >>> s.traffic_ratio == s.chain_length
    True
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    chain_length: int  # operations applied to the same array
    dispatch: Quantity  # host time per operation
    launch: Quantity  # host time per kernel launch

    @property
    def unfused_trips(self) -> int:
        """Number of whole-array read/write trips when each operation is a separate kernel.

        Equation: count a read and a write per operation.
        """
        return 2 * self.chain_length

    @property
    def fused_trips(self) -> int:
        """Whole-array read/write trips for one fused kernel retaining intermediates on chip.

        Equation: count the initial read and final write.
        """
        return 2

    @property
    def unfused_launches(self) -> int:
        """Kernel launch count before fusion, one per elementwise operation.

        Equation: count a launch per operation.
        """
        return self.chain_length

    @property
    def fused_launches(self) -> int:
        """Kernel launch count after fusion into one kernel.

        Equation: count a single launch for the chain.
        """
        return 1

    @property
    def traffic_ratio(self) -> float:
        """Unfused-to-fused whole-array traffic ratio.

        Equation: separate transfers / fused transfers.
        """
        return self.unfused_trips / self.fused_trips

    @property
    def unfused_overhead(self) -> Quantity:
        """Total dispatch-plus-launch overhead in microseconds before fusion.

        Equation: chain length × (dispatch + launch).
        """
        return (self.unfused_launches * (self.dispatch + self.launch)).to("microsecond")

    @property
    def fused_overhead(self) -> Quantity:
        """Dispatch-plus-launch overhead in microseconds for the fused kernel.

        Equation: dispatch + launch.
        """
        return (self.fused_launches * (self.dispatch + self.launch)).to("microsecond")

    @property
    def overhead_speedup(self) -> float:
        """Factor by which fusion reduces dispatch and launch time alone.

        Equation: separate overhead / fused overhead.
        """
        return (self.unfused_overhead / self.fused_overhead).to("").magnitude


class CompileBreakevenScenario(BaseScenario):
    """A faster compiled program takes time to build before it can run.

    Read ``breakeven_items`` for the work needed to repay a compilation. Repeated builds can make a
    short experiment slower even when every compiled item runs faster.

    Notes
    -----
    Equation: Break-even count = compile time / time saved per item.

    Assumptions: Item rates stay constant and compiled items run faster. Count every build
    in ``recompiles``, including the initial build if it occurs during the experiment.

    Excludes: Warmup, cache effects, and rate changes during the experiment.

    References
    ----------
    Derivation: Each item repays the difference between the reciprocals of the two processing rates.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> scenario = Scenarios.ResNet50CompileBreakeven
    >>> round(float(scenario.eager_item_time.magnitude), 4)
    0.6897
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    eager_rate: Quantity  # items per second
    compiled_rate: Quantity  # items per second
    compile_time: Quantity
    experiment_items: Optional[int] = None
    recompiles: Optional[int] = None  # total compile charges in the experiment

    @property
    def eager_item_time(self) -> Quantity:
        """Time per eager item in milliseconds, the inverse of the eager item rate.

        Equation: reciprocal of eager rate.
        """
        return (1 / self.eager_rate).to("ms")

    @property
    def compiled_item_time(self) -> Quantity:
        """Time per compiled item in milliseconds, the inverse of the compiled rate.

        Equation: reciprocal of compiled rate.
        """
        return (1 / self.compiled_rate).to("ms")

    @property
    def saving_per_item(self) -> Quantity:
        """Milliseconds saved per item by compilation. A nonpositive value cannot repay compilation.

        Equation: eager item time minus compiled item time.
        """
        return (self.eager_item_time - self.compiled_item_time).to("ms")

    @property
    def breakeven_items(self) -> float:
        """Items needed to recover a single compilation cost at positive savings.

        Equation: time to compile once / time saved per item.
        """
        return (self.compile_time / self.saving_per_item).to("").magnitude

    @property
    def speedup(self) -> float:
        """Compiled-to-eager throughput ratio for identical items.

        Equation: compiled rate / eager rate.
        """
        return (self.compiled_rate / self.eager_rate).to("").magnitude

    @property
    def experiment_eager(self) -> Quantity:
        """Seconds for all experiment items at the eager rate, excluding compilation.

        Equation: item count / eager rate.
        """
        return (self.experiment_items / self.eager_rate).to("second")

    @property
    def experiment_compiled_running(self) -> Quantity:
        """Seconds executing all experiment items after compilation, excluding compile costs.

        Equation: item count / compiled rate.
        """
        return (self.experiment_items / self.compiled_rate).to("second")

    @property
    def experiment_compiled_total(self) -> Quantity:
        """Total experiment time in seconds including all charged builds.

        Equation: build count × compile time + compiled running time.
        """
        return (self.recompiles * self.compile_time + self.experiment_compiled_running).to("second")

    @property
    def experiment_slowdown(self) -> float:
        """Total compiled-experiment time divided by eager-experiment time.

        Equation: total compiled time / eager time.
        """
        return (self.experiment_compiled_total / self.experiment_eager).to("").magnitude


class JacobianScenario(BaseScenario):
    """A program stores every output's derivative with respect to every input.

    Read ``size`` before allocating the full derivative matrix, called the Jacobian. Widening both
    the input and output multiplies their storage costs even when most derivatives vanish.

    Notes
    -----
    Equation: Jacobian bytes = input width × output width × bytes per entry.

    Assumptions: A dense rectangular Jacobian with one stored scalar per input-output pair.

    Excludes: Sparse structure and vector-Jacobian product implementations.

    References
    ----------
    Derivation: Each output contributes a row with an entry for every input.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> scenario = Scenarios.Dense100kLayerJacobianFp32
    >>> round(float(scenario.elements), 4)
    10000000000.0
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    input_width: int
    output_width: int
    bytes_per_value: Quantity

    @property
    def elements(self) -> int:
        """Scalar entry count of the dense output-by-input Jacobian.

        Equation: input width × output width.
        """
        return self.input_width * self.output_width

    @property
    def size(self) -> Quantity:
        """Bytes required to materialize every Jacobian entry at the declared value width.

        Equation: entry count × bytes per entry.
        """
        return (self.elements * self.bytes_per_value).to("byte")


class HostInputPipelineScenario(BaseScenario):
    """Workers prepare batches on the host and copy them to a device.

    Prefetching keeps more batches ready but cannot shorten a transfer. Read ``copy_share``
    to compare copy time with the step budget. For the small model in the example, the copy
    alone takes longer than the step. Raw files and prepared tensors can differ in size.

    Notes
    -----
    Equation: Copy share = prepared batch bytes / (host link bandwidth × step time).

    Assumptions: Constant consumption rate and ideal bandwidth for complete model-tensor copies.

    Excludes: Worker scheduling, contention, and copy/compute overlap.

    References
    ----------
    Derivation: The storage feed carries raw samples while the link carries model inputs.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> scenario = Scenarios.ImageNetBatch64HostFeed
    >>> round(float(scenario.batches_in_flight), 4)
    8.0
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    batch_size: int
    workers: int
    prefetch_factor: int  # batches per worker
    raw_sample: Quantity  # bytes per sample before preparation
    model_sample: Quantity  # bytes per sample sent to the device
    consume_rate: Quantity  # samples per second
    host_link: Quantity  # bandwidth
    device_memory: Quantity  # bandwidth
    step_times: Dict[str, Quantity] = {}  # step durations by name

    @property
    def batches_in_flight(self) -> int:
        """Prefetched batch count, with an independent prefetch allowance for each worker.

        Equation: workers × prefetched batches per worker.
        """
        return self.workers * self.prefetch_factor

    @property
    def raw_feed(self) -> Quantity:
        """Raw input rate in MB/s needed to sustain consumption.

        Equation: samples per second × raw sample bytes.
        """
        return (self.consume_rate * self.raw_sample).to("MB/second")

    @property
    def batch_bytes(self) -> Quantity:
        """Bytes transferred per prepared batch.

        Equation: batch size × prepared sample bytes.
        """
        return (self.batch_size * self.model_sample).to("byte")

    @property
    def copy_time(self) -> Quantity:
        """Shortest host transfer time in milliseconds.

        Equation: batch bytes / host link bandwidth.
        """
        from ...physics import transfer_time

        return transfer_time(self.batch_bytes, self.host_link).to("ms")

    @property
    def device_copy_time(self) -> Quantity:
        """Device-memory transfer floor in microseconds for the same batch payload.

        Equation: batch bytes / device memory bandwidth.
        """
        from ...physics import transfer_time

        return transfer_time(self.batch_bytes, self.device_memory).to("microsecond")

    def copy_share(self, step: str) -> float:
        """Required copy time as a multiple of the named step time.

        Equation: host copy time / named step time.
        """
        return (self.copy_time / self.step_times[step]).to("").magnitude


_MLP_FORWARD_OPS = ("matmul1", "relu", "matmul2", "loss")


_MLP_BACKWARD_OPS = ("grad_w2", "grad_h", "grad_w1", "relu_backward", "loss_backward")


class MlpTrainingStepScenario(BaseScenario):
    """A small neural network runs a forward pass and then computes gradients.

    Compare ``compute_time`` and ``memory_time`` with the dispatch and launch times in ``host``.
    Backpropagation needs weight gradients for both layers but stops before computing an input
    gradient, so counting a full reverse multiply for every input overstates the work.

    Notes
    -----
    Equation: Device time in the host comparison = total FLOPs / peak rate + total bytes /
    bandwidth.

    Assumptions: Each layer runs separate kernels. A multiply and an add both count toward
    the work of a matrix product. The loss has a supplied cost per output score.

    Excludes: Cross-operator fusion, cache reuse, optimizer FLOPs, and measured utilization.
    Biases count toward parameter storage, but the operator tables omit bias additions,
    bias gradients and transfers of bias vectors.

    References
    ----------
    Derivation: Count each operator's inputs and outputs separately. The optimizer moves additional
    state outside these totals.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> scenario = Scenarios.MnistTwoLayerTrainingStepOnH100
    >>> round(float(scenario.op_flops['matmul1'].magnitude), 4)
    6422528.0
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    batch_size: int
    input_width: int
    hidden_width: int
    output_width: int
    bytes_per_value: Quantity
    label_bytes: Quantity  # bytes per training label
    loss_flops_per_logit: int
    optimizer_values_moved: int  # values read and written per parameter by one optimizer step
    hardware: HardwareNode
    precision: str = "fp32"  # arithmetic format, or the device default
    forward_ops: int  # forward operations dispatched by the host
    backward_ops: int  # kernels launched during the backward pass
    dispatch: Quantity  # host time per operation
    launch: Quantity  # host time per kernel launch

    def _values(self, n: int) -> Quantity:
        return (n * self.bytes_per_value).to("byte")

    @property
    def op_flops(self) -> Dict[str, Quantity]:
        """Arithmetic by operator in FLOPs.

        Equation: count each multiply and add in a matrix product. ReLU costs one operation
        per hidden value in each pass. Each score costs ``loss_flops_per_logit`` in the forward
        pass and two operations for its gradient.
        """
        b, i, h, o = self.batch_size, self.input_width, self.hidden_width, self.output_width
        f = {
            "matmul1": 2 * b * i * h,
            "relu": b * h,
            "matmul2": 2 * b * h * o,
            "loss": self.loss_flops_per_logit * b * o,
            "grad_w2": 2 * h * b * o,
            "grad_h": 2 * b * o * h,
            "grad_w1": 2 * i * b * h,
            "relu_backward": b * h,
            "loss_backward": 2 * b * o,
        }
        return {k: Q_(v, "flop") for k, v in f.items()}

    @property
    def op_bytes(self) -> Dict[str, Quantity]:
        """Bytes read and written by each operator.

        Equation: multiply the number of values read and written by their width. Each matrix
        product reads both inputs and writes the output. ReLU reads and writes a hidden array.
        Its backward pass also reads the saved activations. Each loss pass transfers two arrays
        of scores or gradients. Only the backward pass adds the label bytes.
        """
        b, i, h, o = self.batch_size, self.input_width, self.hidden_width, self.output_width
        v = self._values
        return {
            "matmul1": v(b * i + i * h + b * h),
            "relu": v(2 * b * h),
            "matmul2": v(b * h + h * o + b * o),
            "loss": v(2 * b * o),
            "grad_w2": v(b * h + b * o + h * o),
            "grad_h": v(b * o + h * o + b * h),
            "grad_w1": v(b * i + b * h + i * h),
            "relu_backward": v(3 * b * h),
            "loss_backward": (v(2 * b * o) + b * self.label_bytes).to("byte"),
        }

    def _sum(self, table, keys) -> Quantity:
        return sum((table[k] for k in keys[1:]), table[keys[0]])

    @property
    def forward_flops(self) -> Quantity:
        """FLOPs summed over the declared forward operators in ``op_flops``.

        Equation: sum forward operator FLOPs.
        """
        return self._sum(self.op_flops, _MLP_FORWARD_OPS)

    @property
    def backward_flops(self) -> Quantity:
        """FLOPs summed over the declared backward operators in ``op_flops``.

        Equation: sum gradient operator FLOPs.
        """
        return self._sum(self.op_flops, _MLP_BACKWARD_OPS)

    @property
    def forward_bytes(self) -> Quantity:
        """Bytes summed over the forward operators in ``op_bytes`` without cross-operator cache
        reuse.

        Equation: sum forward operator traffic.
        """
        return self._sum(self.op_bytes, _MLP_FORWARD_OPS)

    @property
    def backward_bytes(self) -> Quantity:
        """Bytes summed over the backward operators in ``op_bytes`` without fusion.

        Equation: sum gradient operator traffic.
        """
        return self._sum(self.op_bytes, _MLP_BACKWARD_OPS)

    @property
    def total_flops(self) -> Quantity:
        """Forward plus backward FLOPs per batch. Optimizer update work is not included.

        Equation: forward work + backward work.
        """
        return self.forward_flops + self.backward_flops

    @property
    def total_bytes(self) -> Quantity:
        """Forward plus backward bytes per batch. Optimizer traffic is accounted separately.

        Equation: forward traffic + backward traffic.
        """
        return self.forward_bytes + self.backward_bytes

    @property
    def dense_training_ratio(self) -> float:
        """Training matrix work as a multiple of forward matrix work.

        Equation: (forward products + gradient products) in FLOPs / forward product FLOPs.
        """
        f = self.op_flops
        fwd = f["matmul1"] + f["matmul2"]
        return ((fwd + f["grad_w2"] + f["grad_h"] + f["grad_w1"]) / fwd).to("").magnitude

    @property
    def parameters(self) -> int:
        """Trainable scalar count including both dense weight matrices and their bias vectors.

        Equation: sum both weight matrix sizes and both bias vector lengths.
        """
        i, h, o = self.input_width, self.hidden_width, self.output_width
        return i * h + h + h * o + o

    @property
    def optimizer_step_bytes(self) -> Quantity:
        """Bytes moved by one optimizer update, using the supplied values-moved count per parameter.

        Equation: parameters × values moved per parameter × bytes per value.
        """
        return (self.parameters * self.optimizer_values_moved * self.bytes_per_value).to("byte")

    @property
    def peak_rate(self) -> Quantity:
        """Hardware peak FLOP/s for the selected precision, without an efficiency derating.

        Equation: look up the hardware rate at the training precision.
        """
        return self.hardware.compute.precision_flops[self.precision]

    @property
    def compute_time(self) -> Quantity:
        """Ideal microseconds for forward and backward work at the selected peak FLOP/s.

        Equation: total work / precision peak.
        """
        return (self.total_flops / self.peak_rate).to("microsecond")

    @property
    def memory_time(self) -> Quantity:
        """Ideal microseconds for eager tensor traffic at peak memory bandwidth.

        Equation: total traffic / memory bandwidth.
        """
        return (self.total_bytes / self.hardware.memory.bandwidth).to("microsecond")

    @property
    def host(self) -> HostDispatchScenario:
        """Host timing scenario with device time in microseconds.

        Equation: count forward calls plus a backward call, launch every operator and add compute
        and memory times.
        """
        return HostDispatchScenario(
            name=f"Host work of: {self.name}",
            description="Python entries and kernel launches of the step.",
            ops_per_block=self.forward_ops + 1,
            launches_per_block=self.forward_ops + self.backward_ops,
            dispatch=self.dispatch,
            launch=self.launch,
            device_time=self.compute_time + self.memory_time,
        )


class ClusterExpansionScenario(BaseScenario):
    """A training job adds GPUs and encounters failures more often.

    A faster step helps only while the job makes progress. Read ``breakeven_speedup`` for the gain
    needed to offset extra checkpointing and repeated work. Saving GPU-hours requires a still larger
    gain.

    Notes
    -----
    Equation: Break-even step speedup = original productive fraction / expanded productive fraction.

    Assumptions: GPUs fail independently and the work stays constant. Choose a factor that
    gives a whole device count. Failure rates use the rounded count, but accelerator-hours
    use the supplied factor.

    Excludes: Non-GPU failures, changing failure distributions, and prediction of the supplied step
    speedup.

    References
    ----------
    Derivation: ``calc_mtbf_cluster`` shortens the mean time between failures as devices join.
    A failure loses half a checkpoint interval on average. Saving more often reduces that
    loss but spends more time writing. ``CheckpointIntervalModel`` balances the two costs.
    Divide useful work time by the fraction retained at each size.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.Gpt3ClusterDoubling1K
    >>> value = case.breakeven_speedup
    >>> round(value, 3)
    1.007
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    checkpoint: CheckpointIntervalScenario
    component_mtbf: Quantity  # mean time between failures of one GPU
    n_devices: int
    factor: float  # multiplier for the device count

    @property
    def expanded_devices(self) -> int:
        """Expanded accelerator count rounded to the nearest integer.

        Equation: round original device count × growth factor.
        """
        return round(self.n_devices * self.factor)

    def at(self, n_devices: int) -> CheckpointIntervalScenario:
        """Checkpoint scenario with mean time between independent GPU failures at the supplied
        device count.

        Equation: replace checkpoint mean time between failures with component lifetime / device
        count.
        """
        from ...physics.reliability import calc_mtbf_cluster

        return self.checkpoint.variant(mtbf=calc_mtbf_cluster(self.component_mtbf, n_devices).to("hour"))

    @property
    def mtbf(self) -> Quantity:
        """Mean hours between failures before expansion.

        Equation: component lifetime / original device count.
        """
        return self.at(self.n_devices).mtbf

    @property
    def expanded_mtbf(self) -> Quantity:
        """Mean hours between failures after expansion.

        Equation: component lifetime / expanded device count.
        """
        return self.at(self.expanded_devices).mtbf

    @property
    def interval(self) -> Quantity:
        """Optimal interval in seconds between checkpoints at the original size.

        Equation: square root of twice the write time times the original mean failure interval.
        """
        return self.at(self.n_devices).result.interval

    @property
    def expanded_interval(self) -> Quantity:
        """Optimal interval in seconds between checkpoints at the larger size.

        Equation: square root of twice the write time times the expanded mean failure interval.
        """
        return self.at(self.expanded_devices).result.interval

    @property
    def overhead(self) -> float:
        """Original fleet checkpoint-and-rework waste fraction.

        Equation: write time / checkpoint interval + half that interval / mean time to failure.
        """
        return self.at(self.n_devices).result.waste

    @property
    def expanded_overhead(self) -> float:
        """Expanded fleet checkpoint-and-rework waste fraction.

        Equation: write time / checkpoint interval + half that interval / mean time to failure.
        """
        return self.at(self.expanded_devices).result.waste

    @property
    def overhead_growth(self) -> float:
        """Expanded-to-original waste ratio.

        Equation: expanded waste / original waste.
        """
        return self.expanded_overhead / self.overhead

    @property
    def retained(self) -> float:
        """Original fleet productive-time fraction, one minus waste.

        Equation: subtract original waste from a full run.
        """
        return 1 - self.overhead

    @property
    def expanded_retained(self) -> float:
        """Expanded fleet productive-time fraction, one minus waste.

        Equation: subtract expanded waste from a full run.
        """
        return 1 - self.expanded_overhead

    @property
    def breakeven_speedup(self) -> float:
        """Step speedup needed for equal constant-work completion time after reliability overhead.

        Equation: original productive fraction / expanded productive fraction.
        """
        return self.retained / self.expanded_retained

    @property
    def superlinear_threshold(self) -> float:
        """Step speedup needed to keep accelerator-hours constant after the expansion.

        Equation: expanded devices / original devices × break-even speedup.
        """
        return self.expanded_devices / self.n_devices * self.breakeven_speedup

    def run_time_change(self, step_speedup: float) -> float:
        """Fractional wall-time change for the supplied positive step speedup.

        Equation: divide break-even speedup by step speedup and subtract unity.
        """
        return self.breakeven_speedup / step_speedup - 1

    def accelerator_hours_change(self, step_speedup: float) -> float:
        """Fractional accelerator-hour change for the supplied positive step speedup.

        Equation: divide the GPU-hour threshold by step speedup and subtract unity.
        """
        return self.superlinear_threshold / step_speedup - 1


class ExpertWeightTrafficScenario(BaseScenario):
    """A model keeps many experts in memory but selects only some for each token.

    Compare ``resident_bytes`` with ``active_bytes``. Sparse routing can cut the bytes read for a
    token while leaving the full set of weights too large for the device.

    Notes
    -----
    Equation: Resident to active ratio = total parameters / active parameters.

    Assumptions: Resident storage uses total MoE parameters while per-token expert traffic uses
    active parameters.

    Excludes: Routing skew, expert-cache behavior, activation traffic, and communication.

    References
    ----------
    Derivation: Both counts use the same bytes per parameter, so the width cancels.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.DeepSeekV3WeightTraffic
    >>> value = case.resident_bytes
    >>> print(f"{value:.3f~P}")
    1342.000 GB
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    workload: Workload
    dense_parameters: Quantity
    bytes_per_param: Quantity

    @property
    def resident_bytes(self) -> Quantity:
        """Resident MoE weight storage in GB across all experts.

        Equation: all parameters × bytes per parameter.
        """
        from ...physics.quantities import memory_from_params

        return memory_from_params(self.workload.parameters, self.bytes_per_param).to("GB")

    @property
    def active_bytes(self) -> Quantity:
        """Active MoE weight traffic in GB using active parameter count.

        Equation: active parameters × bytes per parameter.
        """
        from ...physics.quantities import memory_from_params

        return memory_from_params(self.workload.active_parameters, self.bytes_per_param).to("GB")

    @property
    def dense_bytes(self) -> Quantity:
        """Dense comparison-model weight traffic in GB.

        Equation: dense parameters × bytes per parameter.
        """
        from ...physics.quantities import memory_from_params

        return memory_from_params(self.dense_parameters, self.bytes_per_param).to("GB")

    @property
    def resident_to_active(self) -> float:
        """Resident-to-active MoE weight ratio.

        Equation: resident bytes / active bytes.
        """
        return (self.resident_bytes / self.active_bytes).to("").magnitude

    @property
    def dense_to_active(self) -> float:
        """Dense-to-active MoE weight ratio.

        Equation: dense bytes / active bytes.
        """
        return (self.dense_bytes / self.active_bytes).to("").magnitude


class WeightReadScenario(BaseScenario):
    """A decoder reads model weights to produce the next token.

    Start with ``read_time`` for weights alone. Set ``context_tokens`` and ``kv_bytes_per_value``
    to include cached keys and values in ``token_time``. Narrow weights help less as the cache
    grows. Set ``unpacked_bytes_per_weight`` to charge a separate pass that writes and rereads
    the wider weights in ``separate_unpack_time``.

    Notes
    -----
    Equation: Token time = (weight bytes + cache bytes) / memory bandwidth.

    Assumptions: Weights and optional full KV state stream once at the registered peak memory
    bandwidth.

    Excludes: Compute, runtime overhead, cache reuse, interdevice communication, and serving-latency
    validation.

    References
    ----------
    Derivation: Streaming the full context adds traffic even when the weights stay the same size.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.Llama2_7BTokenOnFlagshipPhone
    >>> value = case.read_time
    >>> print(f"{value:.3f~P}")
    273.438 ms
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    workload: Workload
    hardware: HardwareNode
    bytes_per_weight: Quantity
    energy_per_byte: Optional[Quantity] = None

    @property
    def weight_bytes(self) -> Quantity:
        """Workload weight storage at the supplied precision, in byte units.

        Equation: weight count × stored width.
        """
        return self.workload.size_in_bytes(self.bytes_per_weight)

    @property
    def read_time(self) -> Quantity:
        """Weight-only streaming lower bound in milliseconds.

        Equation: weight bytes / bandwidth.
        """
        return (self.weight_bytes / self.hardware.memory.bandwidth).to("millisecond")

    @property
    def read_energy(self) -> Quantity:
        """Energy in joules for one weight read. Requires energy_per_byte.

        Equation: weight bytes × energy per byte.
        """
        return (self.weight_bytes * self.energy_per_byte).to("joule")

    @property
    def read_power(self) -> Quantity:
        """Average read power in watts under the stated energy-per-byte assumption.

        Equation: read energy / read time.
        """
        return (self.read_energy / self.read_time).to("watt")

    # Optional: a decoder's KV cache read with the weights
    # every token, and weights unpacked to a wider format in a separate pass.
    context_tokens: Optional[int] = None  # tokens whose keys and values are read
    kv_bytes_per_value: Optional[Quantity] = None
    unpacked_bytes_per_weight: Optional[Quantity] = None

    @property
    def kv_cache_bytes(self) -> Quantity:
        """Batch-one KV storage in bytes. Requires transformer cache geometry and context settings.

        Equation: sum key and value bytes across all layers and context tokens for a single
        sequence.
        """
        return self.workload.get_kv_cache_size(
            seq_len=self.context_tokens, batch_size=1, precision=self.kv_bytes_per_value
        ).to("byte")

    @property
    def token_bytes(self) -> Quantity:
        """Bytes read per token, all weights plus the complete resident KV cache.

        Equation: weight bytes + cache bytes.
        """
        return (self.weight_bytes + self.kv_cache_bytes).to("byte")

    @property
    def token_time(self) -> Quantity:
        """Weight-plus-KV streaming lower bound in milliseconds per token.

        Equation: token bytes / bandwidth.
        """
        return (self.token_bytes / self.hardware.memory.bandwidth).to("millisecond")

    @property
    def token_rate(self) -> Quantity:
        """Reciprocal streaming time in tokens per second for one request.

        Equation: reciprocal of token time.
        """
        return (1 / self.token_time).to("1/second")

    @property
    def separate_unpack_bytes(self) -> Quantity:
        """Bytes moved by separate unpacking, including packed read, unpacked write/read, and KV
        read.

        Equation: packed read + unpacked write + unpacked read + cache read.
        """
        unpacked = self.workload.size_in_bytes(self.unpacked_bytes_per_weight)
        return (self.weight_bytes + 2 * unpacked + self.kv_cache_bytes).to("byte")

    @property
    def separate_unpack_time(self) -> Quantity:
        """Streaming lower bound in milliseconds including the separate unpack pass.

        Equation: separate unpack traffic / bandwidth.
        """
        return (self.separate_unpack_bytes / self.hardware.memory.bandwidth).to("millisecond")


class FrameCompressionScenario(BaseScenario):
    """A camera needs a prediction before the next frame arrives.

    Compare ``pruned_cpu_frame`` and ``pruned_accelerator_frame`` with ``frame_budget``. Removing
    weights saves storage in proportion to the parameter count, but time follows the operations
    removed.

    Notes
    -----
    Equation: Pruned frame time = original frame time × fraction of arithmetic retained.

    Assumptions: Pruning preserves dense kernels and frame time scales ideally with forward FLOP
    fraction.

    Excludes: Predicting accuracy, sparse execution, launch overhead, and empirical latency scaling.

    References
    ----------
    Derivation: A frame rate gives the reciprocal time budget. The device rates give the original
    processing times.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.MobileNetV2BlurPipelinePhone
    >>> value = case.frame_budget
    >>> print(f"{value:.3f~P}")
    33.333 ms
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    full: Workload
    pruned: Workload
    frame_rate: Quantity  # target frames per second
    cpu_rate: Quantity  # full model frames per second
    accelerator_rate: Quantity  # full model frames per second
    float_bytes: Quantity  # bytes per floating point weight
    int_bytes: Quantity  # bytes per integer weight

    @property
    def frame_budget(self) -> Quantity:
        """Available frame duration in milliseconds at the camera cadence.

        Equation: reciprocal of target frame rate.
        """
        return (1 / self.frame_rate).to("millisecond")

    @property
    def cpu_frame(self) -> Quantity:
        """Full-model CPU frame duration in milliseconds.

        Equation: reciprocal of CPU rate.
        """
        return (1 / self.cpu_rate).to("millisecond")

    @property
    def accelerator_frame(self) -> Quantity:
        """Full-model accelerator frame duration in milliseconds.

        Equation: reciprocal of accelerator rate.
        """
        return (1 / self.accelerator_rate).to("millisecond")

    @property
    def flop_fraction(self) -> float:
        """Pruned-to-full forward-FLOP ratio.

        Equation: pruned FLOPs / original FLOPs.
        """
        return (self.pruned.inference_flops / self.full.inference_flops).to("").magnitude

    @property
    def param_fraction(self) -> float:
        """Pruned-to-full parameter-count ratio.

        Equation: remaining parameters / original parameters.
        """
        return (self.pruned.parameters / self.full.parameters).to("").magnitude

    @property
    def full_bytes(self) -> Quantity:
        """Full-model floating-point weight storage in MB.

        Equation: original parameters × float width.
        """
        return self.full.size_in_bytes(self.float_bytes).to("MB")

    @property
    def pruned_bytes(self) -> Quantity:
        """Pruned-model floating-point weight storage in MB.

        Equation: remaining parameters × float width.
        """
        return self.pruned.size_in_bytes(self.float_bytes).to("MB")

    @property
    def pruned_int_bytes(self) -> Quantity:
        """Pruned-model integer weight storage in MB.

        Equation: remaining parameters × integer width.
        """
        return self.pruned.size_in_bytes(self.int_bytes).to("MB")

    @property
    def pruned_cpu_frame(self) -> Quantity:
        """Ideal pruned CPU frame duration in milliseconds, scaled only by FLOP fraction.

        Equation: CPU frame time × retained work fraction.
        """
        return (self.cpu_frame * self.flop_fraction).to("millisecond")

    @property
    def pruned_accelerator_frame(self) -> Quantity:
        """Ideal pruned accelerator frame duration in milliseconds, scaled only by FLOP fraction.

        Equation: accelerator frame time × retained work fraction.
        """
        return (self.accelerator_frame * self.flop_fraction).to("millisecond")


class ConvBnReluFusionScenario(BaseScenario):
    """A convolution feeds batch normalization and then an activation function.

    Folding normalization into the weights lets the kernel apply the activation before writing its
    output. Read ``traffic_cut`` for the saving. Large convolution filters still have to be read and
    can dilute the gain.

    Notes
    -----
    Equation: Traffic cut = fraction of separate kernel bytes absent from the fused convolution.

    Assumptions: Inference uses stored means and variances, so normalization can fold into
    the convolution. ReLU runs before the output write. All feature maps have the same size.
    The fused kernel reads the filters without a separate charge for folded biases.

    Excludes: Compute work, cache hits, workspace, and measured kernel-fusion speedup.

    References
    ----------
    Derivation: Each intermediate feature map costs a write and a read. Folding also removes the
    separate normalization parameters.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.ResNet50Conv256FusionH100
    >>> value = case.traffic_cut
    >>> round(value, 3)
    0.448
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    channels: int
    height: int
    width: int
    kernel_size: int  # side length of a square filter
    bytes_per_value: Quantity
    norm_params_per_channel: int
    hardware: HardwareNode

    @property
    def feature_map(self) -> Quantity:
        """One feature-map footprint in KB.

        Equation: channels × height × width × value width.
        """
        return (self.channels * self.height * self.width * self.bytes_per_value).to("KB")

    @property
    def conv_weights(self) -> Quantity:
        """Dense same-width convolution weight footprint in MB.

        Equation: channel pairs × kernel area × value width.
        """
        return (self.channels * self.channels * self.kernel_size**2 * self.bytes_per_value).to("MB")

    @property
    def norm_params(self) -> Quantity:
        """Batch-normalization parameter storage in KB.

        Equation: channels × normalization values per channel × value width.
        """
        return (self.channels * self.norm_params_per_channel * self.bytes_per_value).to("KB")

    @property
    def conv_traffic(self) -> Quantity:
        """Convolution traffic in MB, one feature-map read/write plus weights.

        Equation: input map + weights + output map.
        """
        return (2 * self.feature_map + self.conv_weights).to("MB")

    @property
    def norm_traffic(self) -> Quantity:
        """Normalization traffic in MB, one feature-map read/write plus norm parameters.

        Equation: input map + normalization parameters + output map.
        """
        return (2 * self.feature_map + self.norm_params).to("MB")

    @property
    def relu_traffic(self) -> Quantity:
        """ReLU traffic in MB, one feature-map read/write.

        Equation: input map + output map.
        """
        return (2 * self.feature_map).to("MB")

    @property
    def unfused_trips(self) -> int:
        """Activation-transfer count for separate convolution, normalization, and ReLU kernels.

        Equation: count a map read and write for each stage.
        """
        return 6

    @property
    def fused_trips(self) -> int:
        """Activation-transfer count after folding normalization and fusing ReLU.

        Equation: count only the first read and last write.
        """
        return 2

    @property
    def unfused_traffic(self) -> Quantity:
        """Total unfused traffic in MB across the three kernels.

        Equation: sum convolution, normalization and activation traffic.
        """
        return (self.conv_traffic + self.norm_traffic + self.relu_traffic).to("MB")

    @property
    def fused_traffic(self) -> Quantity:
        """Fused traffic in MB after folding norm parameters into convolution.

        Equation: use convolution traffic alone after folding normalization.
        """
        return self.conv_traffic

    @property
    def eliminated_activation_traffic(self) -> Quantity:
        """Activation traffic eliminated by fusion, four feature-map transfers in MB.

        Equation: eliminated map transfers × map bytes.
        """
        return ((self.unfused_trips - self.fused_trips) * self.feature_map).to("MB")

    @property
    def traffic_cut(self) -> float:
        """Fractional traffic reduction from fusion.

        Equation: subtract fused traffic / original traffic from unity.
        """
        return 1 - (self.fused_traffic / self.unfused_traffic).to("").magnitude

    @property
    def unfused_time(self) -> Quantity:
        """Unfused memory-bandwidth time floor in microseconds.

        Equation: unfused bytes / bandwidth.
        """
        return (self.unfused_traffic / self.hardware.memory.bandwidth).to("microsecond")

    @property
    def fused_time(self) -> Quantity:
        """Fused memory-bandwidth time floor in microseconds.

        Equation: fused bytes / bandwidth.
        """
        return (self.fused_traffic / self.hardware.memory.bandwidth).to("microsecond")

    @property
    def time_ratio(self) -> float:
        """Unfused-to-fused memory-time ratio.

        Equation: unfused time / fused time.
        """
        return (self.unfused_time / self.fused_time).to("").magnitude


class SparseFlashFitScenario(BaseScenario):
    """A pruned model must fit in flash memory.

    Each surviving weight needs an index to say where it belongs. Check ``fits`` after adding those
    indices. Even a model with fewer values can occupy more space than the dense original.

    Notes
    -----
    Equation: Stored bytes = surviving value count × (value width + index width).

    Assumptions: Each nonzero stores one value and one index. The ``surviving_bytes`` field counts
    only surviving values.

    Excludes: Sparse row pointers, alignment, runtime workspaces, and execution-speed prediction.

    References
    ----------
    Derivation: ``calc_sparse_bytes_per_nonzero`` adds the index to each stored value.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.WearableMobileNetV2SparseFlash
    >>> value = case.fits
    >>> value
    False
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    workload: Workload
    value_bytes: Quantity  # bytes per stored weight
    index_bytes: Quantity  # bytes to locate each surviving weight
    surviving_bytes: Quantity  # weight bytes before adding indices
    flash_budget: Quantity

    @property
    def dense_bytes(self) -> Quantity:
        """Original dense checkpoint size in MB.

        Equation: parameter count × value width.
        """
        return self.workload.size_in_bytes(self.value_bytes).to("MB")

    @property
    def pruned_share(self) -> float:
        """Fraction of dense value storage removed before accounting for sparse indices.

        Equation: removed value bytes / dense bytes.
        """
        return 1 - (self.surviving_bytes / self.dense_bytes).to("").magnitude

    @property
    def bytes_per_nonzero(self) -> Quantity:
        """Stored bytes per surviving nonzero, value plus index width.

        Equation: value width + index width.
        """
        from ...physics.memory import calc_sparse_bytes_per_nonzero

        return calc_sparse_bytes_per_nonzero(self.value_bytes, self.index_bytes)

    @property
    def stored_bytes(self) -> Quantity:
        """Sparse checkpoint size in MB including one index per surviving value.

        Equation: surviving value bytes × indexed width / value width.
        """
        return (self.surviving_bytes * (self.bytes_per_nonzero / self.value_bytes)).to("MB")

    @property
    def fits(self) -> bool:
        """Whether indexed sparse storage fits within the declared flash budget.

        Equation: test whether stored bytes are within the flash budget.
        """
        return at_most(self.stored_bytes, self.flash_budget)


class SpeedupCompositionScenario(BaseScenario):
    """A team combines optimizations tested separately.

    The product in ``paper`` assumes every gain survives the other changes. Read ``realized_share``
    to see how much of that product remains when the changes run together. Two changes may remove
    the same delay.

    Notes
    -----
    Equation: Realized share = combined speedup / product of individual speedups.

    Assumptions: The product assumes independent component speedups over compatible baselines.

    Excludes: Establishing independence or predicting end-to-end measured performance.

    References
    ----------
    Derivation: Multiplication assumes each factor applies to the time left after the preceding
    change.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.PrunedInt8PaperVsRealized
    >>> value = case.paper
    >>> round(value, 3)
    8.0
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    factors: Dict[str, float]  # speedup multiplier by optimization
    realized: float  # a supplied realized speedup

    @property
    def paper(self) -> float:
        """Product of supplied dimensionless speedup factors under independence.

        Equation: multiply all individual speedup factors.
        """
        out = 1.0
        for f in self.factors.values():
            out *= f
        return out

    @property
    def realized_share(self) -> float:
        """Realized speedup divided by the product of component factors.

        Equation: realized speedup / product of individual factors.
        """
        return self.realized / self.paper


class WorkLatencyGapScenario(BaseScenario):
    """A model does less arithmetic but still spends time moving data.

    Compare the fractional reductions in work and latency through ``delivered_share``. A small share
    means that removing operations saved little elapsed time. The ratio alone cannot identify the
    remaining delay.

    Notes
    -----
    Equation: Delivered share = latency reduction / work reduction.

    Assumptions: Both supplied reductions refer to the same workload and baseline, with nonzero work
    reduction.

    Excludes: Causal attribution or a universal relation between FLOPs and latency.

    References
    ----------
    Derivation: Compare reductions from the same starting point so their ratio has no units.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.IrregularSparsityLatencyTrace
    >>> value = case.delivered_share
    >>> round(value, 3)
    0.3
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    work_reduction: float  # fraction of original work removed
    latency_reduction: float  # fraction of original elapsed time saved

    @property
    def delivered_share(self) -> float:
        """Fraction of the work reduction reflected in latency.

        Equation: latency reduction / work reduction.
        """
        return self.latency_reduction / self.work_reduction


class StagedCompressionScenario(BaseScenario):
    """A smaller student model learns from a larger teacher and uses narrower weights.

    The ``compression_ratio`` counts both the missing parameters and the smaller values. Check
    ``final_loss`` separately. The intermediate accuracy scores need not fall steadily for the final
    model to lose accuracy.

    Notes
    -----
    Equation: Compression ratio = teacher parameters × float width / (student parameters ×
    integer width).

    Assumptions: Student size, precisions, and stage accuracies are supplied inputs.

    Excludes: Predicting accuracy, runtime speedup, or using intermediate accuracy fields in
    ``final_loss``.

    References
    ----------
    Derivation: Divide the original weight storage by the final storage. Accuracy comes from the
    supplied scores.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.BertBaseMobileCompression
    >>> value = case.full_bytes
    >>> print(f"{value:.3f~P}")
    440.000 MB
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    teacher: Workload
    student_params: Quantity
    float_bytes: Quantity  # bytes per floating point weight
    int_bytes: Quantity  # bytes per integer weight
    baseline_accuracy: float  # teacher accuracy as a fraction
    pruned_accuracy: float  # accuracy after pruning as a fraction
    distilled_accuracy: float  # student accuracy as a fraction
    final_accuracy: float  # compressed accuracy as a fraction
    mobile_speedup: float
    quantize_first_loss: float

    @property
    def full_bytes(self) -> Quantity:
        """Teacher floating-point checkpoint size in MB.

        Equation: teacher parameters × float width.
        """
        return self.teacher.size_in_bytes(self.float_bytes).to("MB")

    @property
    def student_float_bytes(self) -> Quantity:
        """Student floating-point checkpoint size in MB.

        Equation: student parameters × float width.
        """
        return (self.student_params.to("param").magnitude * self.float_bytes).to("MB")

    @property
    def compressed_bytes(self) -> Quantity:
        """Quantized student checkpoint size in MB.

        Equation: student parameters × integer width.
        """
        return (self.student_params.to("param").magnitude * self.int_bytes).to("MB")

    @property
    def parameter_reduction(self) -> float:
        """Fraction of teacher parameters removed in the student.

        Equation: removed parameters / teacher parameters.
        """
        return 1 - (self.student_params / self.teacher.parameters).to("").magnitude

    @property
    def compression_ratio(self) -> float:
        """Teacher-to-compressed-student storage ratio.

        Equation: teacher bytes / integer student bytes.
        """
        return (self.full_bytes / self.compressed_bytes).to("").magnitude

    @property
    def final_loss(self) -> float:
        """Accuracy lost as a fraction of all examples.

        Equation: baseline accuracy minus final accuracy.
        """
        return self.baseline_accuracy - self.final_accuracy


class ElementwiseOpScenario(BaseScenario):
    """A kernel applies the same operation to every element of an array.

    The intensity tells how much arithmetic each byte supports. Larger arrays spread the cost of
    shared parameters over more elements, but every element still needs its own reads and writes.

    Notes
    -----
    Equation: Intensity = total operations / (input bytes + output bytes + parameter bytes).

    Assumptions: An unfused kernel performs constant per-element work and reads parameters once.

    Excludes: Cache reuse, kernel fusion, vectorization, and measured execution latency.

    References
    ----------
    Derivation: Array traffic scales with element count while the parameter read occurs once.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.Gpt2XlLayerNormPrefill
    >>> value = case.intensity
    >>> round(value, 3)
    2.0
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    elements: int
    flops_per_element: float
    bytes_per_value: Quantity
    parameter_values: int = 0
    reads: int = 1  # input arrays read per invocation
    writes: int = 1  # output arrays written per invocation

    @property
    def flops(self) -> Quantity:
        """Arithmetic work in FLOPs, element count times FLOPs per element.

        Equation: elements × operations per element.
        """
        return Q_(self.elements * self.flops_per_element, "flop")

    @property
    def input_bytes(self) -> Quantity:
        """Input traffic in bytes, element footprint times read count.

        Equation: array reads × elements × value width.
        """
        return (self.reads * self.elements * self.bytes_per_value).to("byte")

    @property
    def output_bytes(self) -> Quantity:
        """Output traffic in bytes, element footprint times write count.

        Equation: array writes × elements × value width.
        """
        return (self.writes * self.elements * self.bytes_per_value).to("byte")

    @property
    def parameter_bytes(self) -> Quantity:
        """Parameter traffic in bytes, stored parameter values read once.

        Equation: shared parameter count × value width.
        """
        return (self.parameter_values * self.bytes_per_value).to("byte")

    @property
    def traffic_bytes(self) -> Quantity:
        """Total unfused traffic in bytes across inputs, outputs, and parameters.

        Equation: input bytes + output bytes + parameter bytes.
        """
        return self.input_bytes + self.output_bytes + self.parameter_bytes

    @property
    def intensity(self) -> float:
        """Arithmetic intensity in FLOPs per byte of modeled unfused traffic.

        Equation: operations / total traffic.
        """
        return (self.flops / self.traffic_bytes).to("flop/byte").magnitude


class AcceleratedFractionScenario(BaseScenario):
    """Only part of a program can use a faster processor.

    Compare gain for that part with speedup for the whole run. Even an arbitrarily fast processor
    leaves the other work in place, which sets ceiling.

    Notes
    -----
    Equation: Relative duration = unchanged fraction + accelerated fraction / gain. Speedup is its
    reciprocal.

    Assumptions: The fraction measures time on the original path. The two rates measure compatible
    work.

    Excludes: Changes to the unaccelerated path, contention, and overlap.

    References
    ----------
    Derivation: Amdahl's law weights the rate change by the time originally spent on the faster
    path.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.ResNet50InferenceH100OverServerCpu
    >>> value = case.speedup
    >>> print(f"{value:.3g}")
    18.6
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    fraction: float  # share of original time on the faster path
    accelerated_rate: Quantity
    baseline_rate: Quantity

    @property
    def gain(self) -> float:
        """Local speedup from accelerated rate divided by baseline rate.

        Equation: accelerated rate / baseline rate.
        """
        return (self.accelerated_rate / self.baseline_rate).to("").magnitude

    @property
    def speedup(self) -> float:
        """Speedup of the whole program as a ratio.

        Equation: reciprocal of (unchanged fraction + accelerated fraction / gain).
        """
        from ...physics import calc_amdahls_speedup

        return calc_amdahls_speedup(self.fraction, self.gain)

    @property
    def ceiling(self) -> float:
        """Amdahl ceiling with the accelerated portion taking no time.

        Equation: reciprocal of the unchanged fraction.
        """
        from ...physics import calc_amdahls_speedup

        return calc_amdahls_speedup(self.fraction, float("inf"))


class SystolicReuseEnergyScenario(BaseScenario):
    """An array of arithmetic units passes operands to neighboring cells.

    Sharing a load across cells cuts memory energy per multiply and accumulate. Read ``ratio`` for
    the saving. As the array grows, arithmetic takes a larger share of the remaining energy.

    Notes
    -----
    Equation: Energy per multiply and accumulate = arithmetic energy + accesses per operation ×
    access energy.

    Assumptions: Each edge operand is reused across ``array_dim`` MACs. Partial sums remain local.
    Access energies are constant.

    Excludes: Utilization loss, leakage, interconnect energy, and edge padding.

    References
    ----------
    Derivation: Divide loads at the edge by the number of cells that reuse each operand.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.SystolicArrayReuseEnergy
    >>> value = case.ratio
    >>> print(f"{value:.3g}")
    233
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    access_energy: Quantity  # energy per off-chip transfer
    mac_energy: Quantity  # energy per multiply and accumulate
    naive_accesses: int  # off-chip accesses per operation without reuse
    edge_loads: int  # operands entering at the edge before reuse
    array_dim: int  # cells along the reuse direction

    @property
    def naive_energy(self) -> Quantity:
        """Energy per MAC in pJ when every stated off-chip access is paid.

        Equation: naive accesses × energy per access + arithmetic energy.
        """
        return (self.naive_accesses * self.access_energy + self.mac_energy).to("pJ")

    @property
    def systolic_accesses(self) -> float:
        """Off-chip operand accesses per MAC after reuse across the array dimension.

        Equation: edge loads / array dimension.
        """
        return self.edge_loads / self.array_dim

    @property
    def systolic_energy(self) -> Quantity:
        """Energy per MAC in pJ after amortizing edge loads across the array.

        Equation: shared accesses × energy per access + arithmetic energy.
        """
        return (self.systolic_accesses * self.access_energy + self.mac_energy).to("pJ")

    @property
    def ratio(self) -> float:
        """Naive-to-systolic energy ratio. Larger values favor reuse.

        Equation: naive energy / array energy.
        """
        return (self.naive_energy / self.systolic_energy).to("").magnitude


class ParameterBandwidthGrowthScenario(BaseScenario):
    """Model weights grow while accelerators get faster at reading memory.

    Compare ``parameter_growth`` with ``bandwidth_growth`` to see whether the largest dense model
    strains the fastest link more than the baseline. The sparse series counts all stored weights,
    even those skipped for a token.

    Notes
    -----
    Equation: Each growth factor is the largest selected value divided by its own baseline.

    Assumptions: The supplied baseline is comparable to every member. Dense total parameters proxy a
    weight read.

    Excludes: Sparse active-parameter traffic and changes in numerical precision.

    References
    ----------
    Derivation: At unchanged precision, time for a dense weight read scales with parameter count
    divided by bandwidth.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.DenseParametersVsBandwidthSince2014
    >>> value = case.parameter_growth
    >>> print(f"{value:.3g}")
    3.9e+03
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    accelerators: List[HardwareNode]
    dense_models: List[Workload]
    sparse_models: List[Workload] = []
    baseline_accelerator: HardwareNode
    baseline_model: Workload

    @property
    def bandwidth_index(self) -> List[float]:
        """Each accelerator's bandwidth divided by the baseline bandwidth, dimensionless.

        Equation: divide each bandwidth by baseline bandwidth.
        """
        b0 = self.baseline_accelerator.memory.bandwidth
        return [(h.memory.bandwidth / b0).to("").magnitude for h in self.accelerators]

    @property
    def dense_index(self) -> List[float]:
        """Each dense model's parameter count divided by the baseline count, dimensionless.

        Equation: divide each dense count by baseline parameters.
        """
        p0 = self.baseline_model.parameters
        return [(m.parameters / p0).to("").magnitude for m in self.dense_models]

    @property
    def sparse_index(self) -> List[float]:
        """Total sparse-model parameters relative to baseline. Not active parameters per token.

        Equation: divide each sparse model's total count by baseline parameters.
        """
        p0 = self.baseline_model.parameters
        return [(m.parameters / p0).to("").magnitude for m in self.sparse_models]

    @property
    def bandwidth_growth(self) -> float:
        """Largest dimensionless bandwidth index in the selected accelerator series.

        Equation: take the largest bandwidth index.
        """
        return max(self.bandwidth_index)

    @property
    def parameter_growth(self) -> float:
        """Largest dense-model parameter index. Sparse models are excluded.

        Equation: take the largest dense parameter index.
        """
        return max(self.dense_index)


class AcceleratorGenerationsScenario(BaseScenario):
    """Successive accelerators gain arithmetic units and memory bandwidth at different rates.

    Read ``gap_growth`` to see how much more work each byte must support on the last chip. A kernel
    that used to keep up can become limited by reads even on a faster memory system.

    Notes
    -----
    Equation: Growth in the required operations per byte = compute growth / bandwidth growth.

    Assumptions: Input order defines the first and last generations. Compute and bandwidth are peak
    specifications.

    Excludes: Sustained utilization, kernel dispatch, capacity, and workload-specific traffic.

    References
    ----------
    Derivation: Divide the last chip's peak rate per unit bandwidth by the first chip's ratio.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.NvidiaGenerationsV100ToB200
    >>> value = case.gap_growth
    >>> print(f"{value:.3g}")
    2.02
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    accelerators: List[HardwareNode]

    @property
    def ridges(self) -> List[float]:
        """Peak-compute-to-bandwidth ratios in FLOP/byte, one per accelerator.

        Equation: divide each device's peak arithmetic rate by its bandwidth.
        """
        return [h.ridge_point().to("flop/byte").magnitude for h in self.accelerators]

    @property
    def compute_growth(self) -> float:
        """Last-to-first peak compute growth for the ordered series.

        Equation: last peak rate / first peak rate.
        """
        a, b = self.accelerators[0], self.accelerators[-1]
        return (b.compute.peak_flops / a.compute.peak_flops).to("").magnitude

    @property
    def bandwidth_growth(self) -> float:
        """Last-to-first memory bandwidth growth.

        Equation: last bandwidth / first bandwidth.
        """
        a, b = self.accelerators[0], self.accelerators[-1]
        return (b.memory.bandwidth / a.memory.bandwidth).to("").magnitude

    @property
    def gap_growth(self) -> float:
        """Compute growth divided by bandwidth growth, equal to ridge-point growth.

        Equation: compute growth / bandwidth growth.
        """
        return self.compute_growth / self.bandwidth_growth


class PeakRatioRangeScenario(BaseScenario):
    """A chip's peak rate is known but the comparison chip has a range of ratings.

    Use ``ratio_low`` and ``ratio_high`` to bracket the advantage. The fastest plausible baseline
    gives the smallest advantage because its rate is the denominator.

    Notes
    -----
    Equation: Divide the candidate rate by the upper baseline for the lower ratio and vice versa.

    Assumptions: Both baseline endpoints are positive rates measuring the same work as rate.

    Excludes: Uncertainty distributions within the range and sustained efficiency.

    References
    ----------
    Derivation: For positive rates, increasing the divisor decreases the quotient.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.H100OverReferenceCpu
    >>> value = case.ratio_low
    >>> print(f"{value:.3g}")
    494
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    rate: Quantity  # candidate peak operations per second
    baseline_low: Quantity  # lower baseline rate
    baseline_high: Quantity  # upper baseline rate

    @property
    def ratio_low(self) -> float:
        """Lower dimensionless rate ratio, using the highest baseline rate.

        Equation: candidate rate / highest baseline.
        """
        return (self.rate / self.baseline_high).to("").magnitude

    @property
    def ratio_high(self) -> float:
        """Upper dimensionless rate ratio, using the lowest baseline rate.

        Equation: candidate rate / lowest baseline.
        """
        return (self.rate / self.baseline_low).to("").magnitude


class MatmulTileScenario(BaseScenario):
    """A matrix multiply must keep its working tiles in fast memory.

    Each extra output row reuses B and each extra column reuses A. Growing either dimension
    while holding the other steady raises both ``tile_intensity`` and ``live_bytes``. A wider
    but shorter tile can lose reuse. Deeper reduction steps take more space without improving
    intensity.

    Notes
    -----
    Equation: Live bytes = buffered A and B tile bytes + the output accumulator tile bytes.

    Assumptions: Dense multiplication uses two FLOPs per MAC and constant-width
    operands/accumulators. Tile counts round up at the edges. Total useful work excludes padding.

    Excludes: Bank conflicts, cache effects, scheduling overhead, and precision-dependent arithmetic
    throughput.

    References
    ----------
    Derivation: Each A value serves every output column and each B value serves every output row.
    Buffering the next inputs leaves the accumulator count unchanged.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.Matmul4096Fp16Tile128
    >>> value = case.tile_intensity
    >>> print(f"{value:.3g}")
    64
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    m: int  # rows of A and the output
    n: int  # columns of B and the output
    k: int  # length of each dot product
    tile_m: int  # output rows per tile
    tile_n: int  # output columns per tile
    tile_k: int  # dot product terms per reduction step
    operand_bytes: Quantity  # bytes per input value
    accumulator_bytes: Quantity  # bytes per partial sum
    double_buffered: bool = False

    @property
    def macs(self) -> int:
        """Multiply-accumulate count for dense M-by-K times K-by-N multiplication.

        Equation: output rows × output columns × reduction length.
        """
        return self.m * self.n * self.k

    @property
    def flops(self) -> Quantity:
        """Dense multiplication work in FLOPs, two operations per MAC.

        Equation: count a multiply and an add per accumulation.
        """
        return Q_(2 * self.macs, "flop")

    @property
    def tiles_m(self) -> int:
        """Output tile-row count, rounding M up to a multiple of tile height.

        Equation: round m / tile_m up.
        """
        return -(-self.m // self.tile_m)

    @property
    def tiles_n(self) -> int:
        """Output tile-column count, rounding N up to a multiple of tile width.

        Equation: round n / tile_n up.
        """
        return -(-self.n // self.tile_n)

    @property
    def tiles_k(self) -> int:
        """Reduction tile count, rounding K up to a multiple of reduction width.

        Equation: round k / tile_k up.
        """
        return -(-self.k // self.tile_k)

    @property
    def output_tiles(self) -> int:
        """Number of output tiles, tile rows times tile columns.

        Equation: row tiles × column tiles.
        """
        return self.tiles_m * self.tiles_n

    @property
    def tile_products(self) -> int:
        """Tile products required, one per output tile and reduction slice.

        Equation: output tiles × reduction tiles.
        """
        return self.output_tiles * self.tiles_k

    @property
    def tile_product_flops(self) -> Quantity:
        """FLOPs for one full tile product. Edge padding is counted as full work.

        Equation: count a multiply and add for each output tile element at every reduction step
        within the tile.
        """
        return Q_(2 * self.tile_m * self.tile_n * self.tile_k, "flop")

    @property
    def tile_product_bytes(self) -> Quantity:
        """Operand bytes loaded for one full A-tile/B-tile product.

        Equation: combined elements in the A and B tiles × operand width.
        """
        return ((self.tile_m * self.tile_k + self.tile_k * self.tile_n) * self.operand_bytes).to("byte")

    @property
    def tile_intensity(self) -> float:
        """FLOP per operand byte loaded for a full tile, excluding output traffic.

        Equation: full tile work / tile input bytes.
        """
        return (self.tile_product_flops / self.tile_product_bytes).to("flop/byte").magnitude

    @property
    def unblocked_intensity(self) -> float:
        """FLOP/byte when every MAC loads both operands without reuse.

        Equation: work per multiply and accumulate / bytes for both operands.
        """
        return (Q_(2, "flop") / (2 * self.operand_bytes)).to("flop/byte").magnitude

    @property
    def compulsory_intensity(self) -> float:
        """FLOP/byte if each A, B, and C element moves exactly once at operand precision.

        Equation: total work / bytes for a single transfer of A, B and C at operand width.
        """
        moved = (self.m * self.k + self.k * self.n + self.m * self.n) * self.operand_bytes
        return (self.flops / moved).to("flop/byte").magnitude

    @property
    def buffer_copies(self) -> int:
        """Operand buffer-copy count: two for double buffering, otherwise one.

        Equation: add a second set of inputs when double buffering.
        """
        return 2 if self.double_buffered else 1

    @property
    def a_tile_bytes(self) -> Quantity:
        """Live A-tile operand buffers in bytes, including double buffering if enabled.

        Equation: copies × tile_m × tile_k × operand width.
        """
        return (self.buffer_copies * self.tile_m * self.tile_k * self.operand_bytes).to("byte")

    @property
    def b_tile_bytes(self) -> Quantity:
        """Live B-tile operand buffers in bytes, including double buffering if enabled.

        Equation: copies × tile_k × tile_n × operand width.
        """
        return (self.buffer_copies * self.tile_k * self.tile_n * self.operand_bytes).to("byte")

    @property
    def accumulator_tile_bytes(self) -> Quantity:
        """Output-tile accumulator storage in bytes at accumulator precision.

        Equation: tile_m × tile_n × accumulator width.
        """
        return (self.tile_m * self.tile_n * self.accumulator_bytes).to("byte")

    @property
    def operand_tile_bytes(self) -> Quantity:
        """Combined A and B operand-buffer bytes, excluding accumulators.

        Equation: buffered A bytes + buffered B bytes.
        """
        return self.a_tile_bytes + self.b_tile_bytes

    @property
    def live_bytes(self) -> Quantity:
        """Combined operand and accumulator bytes simultaneously resident.

        Equation: operand buffers + accumulators.
        """
        return self.operand_tile_bytes + self.accumulator_tile_bytes

    def fits(self, capacity: Quantity) -> bool:
        """Whether live bytes fit the supplied capacity quantity. Equality is feasible.

        Equation: test whether live bytes are within capacity.
        """
        return at_most(self.live_bytes, capacity)

    @property
    def a_bytes(self) -> Quantity:
        """Full A-matrix storage in bytes at operand precision.

        Equation: m × k × operand width.
        """
        return (self.m * self.k * self.operand_bytes).to("byte")

    @property
    def a_elements(self) -> int:
        """Number of elements in the M-by-K input matrix A.

        Equation: m × k.
        """
        return self.m * self.k

    @property
    def b_elements(self) -> int:
        """Number of elements in the K-by-N input matrix B.

        Equation: k × n.
        """
        return self.k * self.n

    @property
    def c_elements(self) -> int:
        """Number of elements in the M-by-N output matrix C.

        Equation: m × n.
        """
        return self.m * self.n

    @property
    def a_moves(self) -> int:
        """A-element reads when A is reloaded for every output tile column.

        Equation: A elements × output column tiles.
        """
        return self.a_elements * self.tiles_n

    @property
    def b_moves(self) -> int:
        """B-element reads when B is reloaded for every output tile row.

        Equation: B elements × output row tiles.
        """
        return self.b_elements * self.tiles_m

    @property
    def tiled_moves(self) -> int:
        """Total element transfers: tiled A and B reads plus one output write.

        Equation: A loads + B loads + C stores.
        """
        return self.a_moves + self.b_moves + self.c_elements

    @property
    def global_loads_per_mac(self) -> float:
        """Operand loads per MAC for a full tile, reciprocal tile dimensions summed.

        Equation: sum the reciprocals of tile_n and tile_m.
        """
        return 1 / self.tile_n + 1 / self.tile_m

    @property
    def partial_sum_moves(self) -> int:
        """Partial-sum transfers if each MAC reads and writes its sum.

        Equation: count a partial sum read and write per multiply and accumulate.
        """
        return 2 * self.macs

    @property
    def a_stationary_moves(self) -> int:
        """Element transfers when each cell retains A while B and partial sums stream.

        Equation: A elements + a B read per product + partial sum transfers.
        """
        return self.a_elements + self.macs + self.partial_sum_moves

    @property
    def output_stationary_moves(self) -> int:
        """Element transfers when output sums remain local and both operands stream.

        Equation: both operand reads per product + final C stores.
        """
        return 2 * self.macs + self.c_elements

    @property
    def b_stationary_moves(self) -> int:
        """Element transfers when each cell retains B while A and partial sums stream.

        Equation: B elements + an A read per product + partial sum transfers.
        """
        return self.b_elements + self.macs + self.partial_sum_moves

    def row_b_reads(self, cells: int) -> int:
        """B-element reads after reuse along ``cells`` cells. Integer division requires complete
        sharing groups.

        Equation: divide multiply count by sharing cells and discard the remainder.
        """
        return self.macs // cells


class MemoryRoundTripScenario(BaseScenario):
    """A layer writes a tensor to memory and the next layer reads it back.

    Read ``energy`` for the cost of all transfers. Keeping the intermediate on the chip can avoid
    both transfers without changing the arithmetic. The example charges only a read.

    Notes
    -----
    Equation: Energy = transfers × tensor bytes × energy per byte.

    Assumptions: trips counts charged transfers of ``tensor_bytes``, with constant energy per
    transferred byte.

    Excludes: Compute energy, standby power, and transfer setup overhead.

    References
    ----------
    Derivation: Count a write and the following read as separate transfers.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.ResNet50Stage2MapInt8ReadOnce
    >>> value = case.energy
    >>> print(f"{value.m_as('microjoule'):.3g} microjoule")
    32.1 microjoule
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    tensor_bytes: Quantity
    energy_per_byte: Quantity
    trips: int = 2  # individual reads or writes of the full tensor

    @property
    def energy(self) -> Quantity:
        """Transfer energy in microjoules, stated byte transfers times energy per byte.

        Equation: transfers × tensor bytes × energy per byte.
        """
        return (self.trips * self.tensor_bytes * self.energy_per_byte).to("microjoule")


class QuantizationGridScenario(BaseScenario):
    """A set of values must fit on a grid of integer codes.

    A wider range protects outliers but spaces codes farther apart. Compare ``errors`` with
    ``max_rounding_error`` after decoding. A clipped value can miss by more than half a step.

    Notes
    -----
    Equation: Reconstruction = (integer code minus zero point) × scale.

    Assumptions: All values share a grid with positive spacing. Symmetric grids use the
    larger absolute endpoint on both sides of zero. On affine grids, rounding the zero
    point can shift both representable limits.

    Excludes: Learned per-channel scales and accuracy effects beyond reconstruction error.

    References
    ----------
    Derivation: Rounding selects the nearest grid point before the code is limited to the available
    range.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.Uint8RangeMinusOneToThree
    >>> value = case.max_rounding_error
    >>> print(f"{value:.3g}")
    0.00784
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    values: List[float] = []
    bits: int  # bits per integer code
    alpha: Optional[float] = None  # lower endpoint for scale selection
    beta: Optional[float] = None  # upper endpoint for scale selection
    symmetric: bool = False
    signed: bool = False  # use signed codes on the affine grid

    @property
    def lo(self) -> float:
        """Lower endpoint used to set the scale, in input units.

        Equation: use alpha if supplied, otherwise the smallest input.
        """
        return min(self.values) if self.alpha is None else self.alpha

    @property
    def hi(self) -> float:
        """Upper endpoint used to set the scale, in input units.

        Equation: use beta if supplied, otherwise the largest input.
        """
        return max(self.values) if self.beta is None else self.beta

    @property
    def steps(self) -> int:
        """Interval count for the full affine grid, even when symmetric mode drops a code.

        Equation: subtract one from the number of bit patterns.
        """
        from ...physics.numerics import calc_int_levels

        return calc_int_levels(self.bits) - 1

    @property
    def qmin(self) -> int:
        """Minimum integer code under signed, unsigned, or symmetric mode.

        Equation: use negative qmax for symmetric codes, negative half the code count for signed
        affine, otherwise zero.
        """
        from ...physics.numerics import calc_int_max

        if self.symmetric:
            return -calc_int_max(self.bits)
        return -(calc_int_max(self.bits) + 1) if self.signed else 0

    @property
    def qmax(self) -> int:
        """Maximum integer code under signed, unsigned, or symmetric mode.

        Equation: use the signed positive maximum for signed or symmetric grids, otherwise all bits
        set.
        """
        from ...physics.numerics import calc_int_max

        return calc_int_max(self.bits) if (self.symmetric or self.signed) else self.steps

    @property
    def scale(self) -> float:
        """Value-space step per integer code, via affine or symmetric scale helpers.

        Equation: divide the affine span by steps or the largest absolute endpoint by qmax for
        symmetry.
        """
        from ...physics.numerics import calc_affine_scale, calc_symmetric_scale

        if self.symmetric:
            return calc_symmetric_scale(max(abs(self.lo), abs(self.hi)), self.bits)
        return calc_affine_scale(self.lo, self.hi, self.bits)

    @property
    def zero_point_exact(self) -> float:
        """Unrounded zero-point displacement, or zero for a symmetric grid.

        Equation: qmin minus lo / scale for affine grids, zero for symmetric grids.
        """
        from ...physics.numerics import calc_zero_point

        return 0.0 if self.symmetric else self.qmin + calc_zero_point(self.lo, self.scale)[0]

    @property
    def zero_point(self) -> int:
        """Integer offset for zero, which can fall outside the available codes.

        Equation: add the rounded offset from lo to qmin for affine grids and use zero for symmetry.
        """
        from ...physics.numerics import calc_zero_point

        return 0 if self.symmetric else calc_zero_point(self.lo, self.scale, self.qmin)[1]

    @property
    def codes(self) -> List[int]:
        """Quantized integer codes, clipped to the chosen code range by ``calc_quantize``.

        Equation: round (input / scale + zero point) to nearest, ties to even, then clip.
        """
        from ...physics.numerics import calc_quantize

        return [calc_quantize(x, self.scale, self.zero_point, self.qmin, self.qmax) for x in self.values]

    @property
    def readback(self) -> List[float]:
        """Reconstructed input-unit values from codes via ``calc_dequantize``.

        Equation: subtract the zero point from each code and multiply by scale.
        """
        from ...physics.numerics import calc_dequantize

        return [calc_dequantize(q, self.scale, self.zero_point) for q in self.codes]

    @property
    def errors(self) -> List[float]:
        """Absolute reconstruction error per input, in the same units as the input values.

        Equation: take the absolute difference between each decoded value and its input.
        """
        return [abs(r - x) for r, x in zip(self.readback, self.values)]

    @property
    def max_rounding_error(self) -> float:
        """Half a grid step in input units. Excludes clipping error outside the supported range.

        Equation: half the spacing between adjacent values.
        """
        return self.scale / 2


class OperationEnergyComparisonScenario(BaseScenario):
    """A processor multiplies narrow numbers but accumulates into a wider sum.

    Compare ``mul_ratio`` with ``mac_ratio`` to see how the wider addition changes the saving. A
    memory read can cost more energy than the operation it feeds.

    Notes
    -----
    Equation: Energy per multiply and accumulate = multiply energy + accumulator add energy.

    Assumptions: Supply arithmetic costs in pJ/FLOP and read energy in pJ. The registry
    counts a multiply and its accumulation as one MAC by adding their numerical costs.

    Excludes: Data reuse, clock gating, and whole-device energy.

    References
    ----------
    Derivation: The narrow product uses the accumulator's add cost, which can differ from the narrow
    add cost.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.Int8VsFp32OperationEnergy45nm
    >>> value = case.mac_ratio
    >>> print(f"{value:.3g}")
    15.3
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    wide_add: Quantity
    wide_mul: Quantity
    narrow_add: Quantity
    narrow_mul: Quantity
    accumulate_add: Quantity  # energy of the add after a narrow multiply
    memory_read: Quantity  # energy per read

    @property
    def wide_mac(self) -> Quantity:
        """Combined wide multiply and add cost in registry units of pJ/FLOP.

        Equation: wide multiply + wide add.
        """
        return self.wide_mul + self.wide_add

    @property
    def narrow_mac(self) -> Quantity:
        """Combined narrow multiply and wider add cost in registry units of pJ/FLOP.

        Equation: narrow multiply + accumulator add.
        """
        return self.narrow_mul + self.accumulate_add

    @property
    def add_ratio(self) -> float:
        """Wide-to-narrow add-energy ratio.

        Equation: wide add energy / narrow add energy.
        """
        return (self.wide_add / self.narrow_add).to("").magnitude

    @property
    def mul_ratio(self) -> float:
        """Wide-to-narrow multiply-energy ratio.

        Equation: wide multiply energy / narrow multiply energy.
        """
        return (self.wide_mul / self.narrow_mul).to("").magnitude

    @property
    def mac_ratio(self) -> float:
        """Wide-to-narrow multiply-accumulate energy ratio.

        Equation: wide MAC energy / narrow MAC energy.
        """
        return (self.wide_mac / self.narrow_mac).to("").magnitude

    @property
    def read_over_narrow_mac(self) -> float:
        """Narrow MACs that cost as much as a read under the registry's counting convention.

        Equation: read energy in pJ / numerical cost of a narrow MAC in pJ/FLOP.
        """
        return self.memory_read.to("pJ").magnitude / self.narrow_mac.to("pJ/flop").magnitude


class QuantizedDeploymentProfileScenario(BaseScenario):
    """A team tests whether an integer model can replace a floating point model.

    Compare ``latency_speedup`` for individual requests with ``throughput_gain`` for large batches.
    Accuracy measures how often the top prediction is right. Calibration error measures how
    closely confidence matches observed correctness. The scenario checks both supplied scores.
    A small accuracy drop alone cannot guarantee that the integer model passes.

    Notes
    -----
    Equation: Energy per prediction = rated power / large batch throughput. Both quality limits must
    hold for acceptance.

    Assumptions: Latency/throughput are supplied by the selected profile. Weight storage scales with
    bytes per parameter and energy uses TDP.

    Excludes: A fresh hardware measurement, KV/workspace memory, and measured per-request power.

    References
    ----------
    Derivation: At the same rated power, energy per prediction falls in inverse proportion to
    throughput.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.ResNet50Int8ProfileH100
    >>> value = case.latency_speedup
    >>> print(f"{value:.3g}")
    1.23
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    workload: Workload
    hardware: HardwareNode
    profile: Any  # latency and throughput model
    float_bytes: Quantity  # bytes per floating point weight
    int_bytes: Quantity  # bytes per integer weight
    float_top1_pct: float
    int_top1_pct: float
    float_calibration_error_pct: float
    int_calibration_error_pct: float
    top1_limit_pct: float  # minimum acceptable accuracy
    calibration_error_limit_pct: float  # maximum acceptable calibration error

    @property
    def top1_drop(self) -> float:
        """Float-minus-INT8 top-1 accuracy in percentage points.

        Equation: float accuracy minus integer accuracy.
        """
        return self.float_top1_pct - self.int_top1_pct

    @property
    def float_latency(self) -> Quantity:
        """Float latency per request in milliseconds at unit batch size.

        Equation: select the profile's single-request float TensorRT latency.
        """
        return self.profile.tensorrt("fp32", batch=1)

    @property
    def int_latency(self) -> Quantity:
        """Integer latency per request in milliseconds at unit batch size.

        Equation: select the profile's single-request integer TensorRT latency.
        """
        return self.profile.tensorrt("int8", batch=1)

    @property
    def latency_speedup(self) -> float:
        """Profiled FP32-to-INT8 batch-one latency ratio.

        Equation: float latency / integer latency.
        """
        return (self.float_latency / self.int_latency).to("").magnitude

    @property
    def float_throughput(self) -> float:
        """Profile's FP32 large-batch throughput in requests per second.

        Equation: select the large batch float rate.
        """
        return self.profile.large_batch_throughput("fp32")

    @property
    def int_throughput(self) -> float:
        """Profile's INT8 large-batch throughput in requests per second.

        Equation: select the large batch integer rate.
        """
        return self.profile.large_batch_throughput("int8")

    @property
    def throughput_gain(self) -> float:
        """INT8-to-FP32 large-batch throughput ratio.

        Equation: integer throughput / float throughput.
        """
        return self.int_throughput / self.float_throughput

    @property
    def float_size(self) -> Quantity:
        """Floating point weight size in bytes.

        Equation: parameters × floating point width.
        """
        return self.workload.size_in_bytes(self.float_bytes)

    @property
    def int_size(self) -> Quantity:
        """Integer weight size in bytes.

        Equation: parameters × integer width.
        """
        return self.workload.size_in_bytes(self.int_bytes)

    @property
    def size_reduction(self) -> float:
        """Float-to-quantized weight-memory ratio.

        Equation: float bytes / integer bytes.
        """
        return (self.float_size / self.int_size).to("").magnitude

    @property
    def float_energy(self) -> Quantity:
        """TDP-divided-by-throughput estimate in mJ per FP32 request, not measured energy.

        Equation: TDP / float throughput.
        """
        return (self.hardware.tdp / (self.float_throughput / Q_(1, "second"))).to("mJ")

    @property
    def int_energy(self) -> Quantity:
        """TDP-divided-by-throughput estimate in mJ per INT8 request, not measured energy.

        Equation: TDP / integer throughput.
        """
        return (self.hardware.tdp / (self.int_throughput / Q_(1, "second"))).to("mJ")

    @property
    def energy_improvement(self) -> float:
        """FP32-to-INT8 estimated energy ratio.

        Equation: float energy / integer energy.
        """
        return (self.float_energy / self.int_energy).to("").magnitude

    @property
    def passes_top1(self) -> bool:
        """Whether INT8 top-1 accuracy meets the preset percentage threshold.

        Equation: check integer accuracy against the minimum, including equality.
        """
        return at_most(self.top1_limit_pct, self.int_top1_pct)

    @property
    def passes_calibration(self) -> bool:
        """Whether integer calibration error is at or below the limit.

        Equation: check integer calibration error against the maximum, including equality.
        """
        return at_most(self.int_calibration_error_pct, self.calibration_error_limit_pct)
