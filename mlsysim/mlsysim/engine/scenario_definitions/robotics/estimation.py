"""How a robot estimates where things are and decides when that estimate expires.

Start with ``EpochGapScenario`` to turn a timestamp difference into travel. The fusion, replay and
drift cases follow uncertainty between observations. The expiry cases compare that uncertainty and
motion with the space left for a task.

The mapping cases ask how much memory, bandwidth and arithmetic it takes to keep the robot’s view
current.
"""

from __future__ import annotations
from typing import Any, Dict, List, Optional
from ....core.types import Quantity
from ..base import BaseScenario


class RangeFusionScenario(BaseScenario):
    """A robot estimates the distance to a rack using lidar and stereo cameras.

    The camera can narrow the reported uncertainty while pulling the estimate away from the rack’s
    true position. In ``result``, compare the shift from dating the image at arrival with the
    uncertainty after fusion. In the example, the reported standard deviation is 3.7 mm but the
    timing error shifts the estimate by 38.0 mm.

    Notes
    -----
    Equation: ``RangeFusionModel`` computes fused uncertainty and timing shift in mm. Shift = stereo
    update gain × travel during the observation delay. Divide the variance left after lidar by that
    variance plus the stereo measurement variance to get the gain. A precise camera therefore
    passes more of its timing error into the estimate.

    Assumptions: The sensor errors are independent and the range update is linear.

    Excludes: Common calibration errors.

    References
    ----------
    Implementation reference: ``mlsysim.solvers.RangeFusionModel.solve``.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> scenario = Scenarios.WarehouseRackEndRangeFusion
    >>> round(float(scenario.result.process_sigma.magnitude), 4)
    5.0
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    site: Any  # EmbodiedSiteScenario
    stereo: Any  # StereoDepthErrorScenario
    age: Any  # ObservationAgeScenario
    prior_sigma: Quantity  # mm
    speed_sigma: Quantity  # m/s
    comparison_scale: float = 2.0  # multiplier for the comparison sensor uncertainty

    @property
    def result(self):
        """Fused uncertainty and timing shift in mm.

        Equation: shift = stereo update gain × travel during the observation delay.
        """
        from ...solvers import RangeFusionModel

        lidar = self.site.machine.lidar
        return RangeFusionModel().solve(
            self.prior_sigma,
            self.speed_sigma,
            1 / lidar.scan_rate,
            lidar.range_precision_max,
            self.stereo.result.sigma_target,
            self.age.result.arrival_travel,
            self.comparison_scale,
        )


class EstimatorConsistencyScenario(BaseScenario):
    """A robot tests whether its range estimates are as precise as it claims.

    Averaging squared errors relative to their predicted variance tests consistency across runs. The
    detection probabilities in ``result`` show why a threshold that rarely rejects good readings can
    miss a single late image.

    Notes
    -----
    Equation: ``EstimatorConsistencyModel`` computes dimensionless consistency limits and detection
    probabilities. For a single reading, compare the squared prediction error divided by its
    predicted variance with a chi-square cutoff in ``result.gates``. Compare the average across
    trials with the interval from ``band_low`` to ``band_high``.

    Assumptions: Errors are independent and Gaussian. With more than one component, the late
    image biases only the range.

    Excludes: Correlated trials and varying timing bias.

    References
    ----------
    Implementation reference: ``mlsysim.solvers.EstimatorConsistencyModel.solve``.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> scenario = Scenarios.RackEndMisdatedUpdateConsistency
    >>> round(float(scenario.result.band_low), 4)
    0.6471
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    fusion: Any  # RangeFusionScenario
    runs: int  # batch runs by device name
    dimension: int = 1  # number of components in each residual
    confidence: float = 0.95  # confidence level as a fraction
    gate_confidences: List[float] = [0.95, 0.99]  # probabilities of accepting an unbiased update

    @property
    def result(self):
        """Dimensionless consistency limits and detection probabilities.

        Equation: the gate compares squared residuals normalized by their variance with a threshold
        from the chi-square distribution.
        """
        from ...solvers import EstimatorConsistencyModel

        # An unbiased residual averages one per component. The late image biases only the range.
        expected = self.dimension + self.fusion.result.noncentrality
        return EstimatorConsistencyModel().solve(
            self.runs, self.dimension, self.confidence, self.gate_confidences, expected
        )


class ReplayBufferScenario(BaseScenario):
    """A late image makes a robot rewind its motion estimate.

    Faster inertial sampling gives finer steps but fills the history sooner. The slot count in
    ``result`` rounds up because a partial interval still needs storage.

    Notes
    -----
    Equation: ``ReplayBufferModel`` computes buffer slots and sample period in ms. Slots =
    observation age × sample rate rounded up.

    Assumptions: Inertial samples arrive regularly.

    Excludes: Bytes per sample and replay time.

    References
    ----------
    Implementation reference: ``mlsysim.solvers.ReplayBufferModel.solve``.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> scenario = Scenarios.WarehouseObservationReplayBuffer
    >>> round(float(scenario.result.sample_period.magnitude), 4)
    1.0
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    site: Any  # EmbodiedSiteScenario

    @property
    def result(self):
        """Buffer slots and sample period in ms.

        Equation: slots = observation age × sample rate rounded up.
        """
        from ...solvers import ReplayBufferModel

        return ReplayBufferModel().solve(self.site.perception_age, self.site.machine.imu.sample_rate)


class InertialCoastScenario(BaseScenario):
    """A robot loses external position fixes and relies on its inertial sensors.

    Random noise accumulates, but a persistent acceleration offset pushes in the same direction
    throughout the gap. Compare the position terms in ``result`` and check how a heading error moves
    a distant rack sideways in the estimate.

    Notes
    -----
    Equation: ``InertialCoastModel`` computes position drift and lateral error in mm. Position bias
    = half the acceleration bias × elapsed time squared.

    Assumptions: Sensor offsets persist and noise is white.

    Excludes: External corrections and changing bias.

    References
    ----------
    Implementation reference: ``mlsysim.solvers.InertialCoastModel.solve``.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> scenario = Scenarios.WarehouseImuOneSecondCoast
    >>> round(float(scenario.result.heading_noise.magnitude), 4)
    0.014
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    site: Any  # EmbodiedSiteScenario
    duration: Quantity  # s

    @property
    def result(self):
        """Position drift and lateral error in mm.

        Equation: position bias = half the acceleration bias × elapsed time squared.
        """
        from ...solvers import InertialCoastModel

        imu, s = self.site.machine.imu, self.site
        return InertialCoastModel().solve(
            imu.gyro_noise_density,
            imu.gyro_zero_rate_offset,
            imu.accel_noise_density,
            imu.accel_zero_g_offset,
            self.duration,
            s.d_clear,
            s.delta_loc,
        )


class OdometryDriftScenario(BaseScenario):
    """A robot returns from a square drive and finds its wheels reported the wrong position.

    Calibration reduces that return error. Use the distances in ``result`` to see how far the robot
    could travel down an aisle before exhausting its position allowance at the same error per meter.

    Notes
    -----
    Equation: ``OdometryDriftModel`` computes travel in meters and seconds before the error limit.
    Distance to limit = allowable error × test path length / return error.

    Assumptions: Return error scales linearly with distance.

    Excludes: Cancellation around corners and differences in floor surface.

    References
    ----------
    Implementation reference: ``mlsysim.solvers.OdometryDriftModel.solve``.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> scenario = Scenarios.WarehouseUmbmarkOdometryDrift
    >>> round(float(scenario.path_length.magnitude), 4)
    16.0
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    site: Any  # EmbodiedSiteScenario
    square_side: Quantity  # m
    legs: int
    return_error_uncalibrated: Quantity  # mm
    return_error_calibrated: Quantity  # mm
    run_sigma: Quantity  # mm, for comparison only
    test_speed: Quantity  # m/s

    @property
    def path_length(self) -> Quantity:
        """Test distance in meters.

        Equation: leg count × side length.
        """
        return self.legs * self.square_side

    @property
    def result(self):
        """Travel in meters and seconds before the error limit.

        Equation: distance to limit = allowable error × test path length / return error.
        """
        from ...solvers import OdometryDriftModel

        s = self.site
        return OdometryDriftModel().solve(
            self.return_error_uncalibrated,
            self.return_error_calibrated,
            self.path_length,
            s.delta_loc,
            s.v_aisle,
            s.aisle_length,
            self.test_speed,
        )


class BeliefExpiryScenario(BaseScenario):
    """A robot must decide how long it can trust an old position estimate.

    Initial error already consumes some tolerance. The horizon in ``result`` shrinks further if the
    object can accelerate, even when its initial speed is unchanged.

    Notes
    -----
    Equation: ``BeliefExpiryModel`` computes useful lifetime in ms. Expiry occurs when initial error
    + speed × age + half the acceleration × age squared reaches tolerance.

    Assumptions: The error terms act in the same direction.

    Excludes: New measurements during the interval.

    References
    ----------
    Implementation reference: ``mlsysim.solvers.BeliefExpiryModel.solve``.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> scenario = Scenarios.ConveyorMugHandleBelief
    >>> round(float(scenario.result.initial_error.magnitude), 4)
    3.0
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    initial_error: Quantity  # mm
    growth_rate: Quantity  # initial speed of error growth, m/s
    tolerance: Quantity  # mm
    growth_acceleration: Optional[Quantity] = None  # change in error growth rate per second
    use_age: Optional[Quantity] = None  # ms
    age_bound: Optional[Quantity] = None  # ms

    @property
    def result(self):
        """Useful lifetime in ms.

        Equation: expiry occurs when initial error + speed × age + half the acceleration × age
        squared reaches tolerance.
        """
        from ...solvers import BeliefExpiryModel

        return BeliefExpiryModel().solve(
            self.initial_error, self.growth_rate, self.tolerance, self.growth_acceleration, self.use_age, self.age_bound
        )


class StaleTransformScenario(BaseScenario):
    """A moving wrist uses a camera pose from the preceding frame.

    Rotation sweeps the camera along an arc, so moving it farther from the joint magnifies the
    mismatch. Compare the lever and drift terms in ``result`` before blaming the position estimator.

    Notes
    -----
    Equation: ``StaleTransformModel`` computes combined position error in mm. Total error = initial
    error + drift over a frame + arc length swept by the camera. The arc bounds the straight-line
    displacement and nearly equals it for small turns.

    Assumptions: The wrist rotates at a steady rate.

    Excludes: Pose interpolation and cancellation between errors.

    References
    ----------
    Implementation reference: ``mlsysim.solvers.StaleTransformModel.solve``.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> scenario = Scenarios.LatchSlotStaleWristTransform
    >>> round(float(scenario.result.interval.magnitude), 4)
    16.6667
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    site: Any  # EmbodiedSiteScenario
    belief: Any  # BeliefExpiryScenario
    lever: Quantity  # m
    angular_rate: Quantity  # rad/s

    @property
    def result(self):
        """Combined position error in mm.

        Equation: total error = initial error + drift over a frame + lever length × angle turned in
        radians.
        """
        from ...solvers import StaleTransformModel

        return StaleTransformModel().solve(
            self.belief.result, self.lever, self.angular_rate, 1 / self.site.machine.wrist_camera.frame_rate
        )


class FreeSpaceExpiryScenario(BaseScenario):
    """A robot sees an empty aisle as it approaches a corner.

    A person can enter the narrow gap beside the robot before crossing the longer clear space ahead.
    In the example, the side margins already consume the entire gap. Check
    ``result.horizon_abreast`` separately. When supplied, the timeout is subtracted only from
    the forward horizon to give ``timeout_refused``.

    Notes
    -----
    Equation: ``FreeSpaceExpiryModel`` computes time in ms until each clear region expires. Lifetime
    = remaining depth / walking speed. Subtract localization error and protective clearance from
    observed depth, keeping at least zero. Robot speed affects stopping time separately.

    Assumptions: A person can approach immediately at walking speed.

    Excludes: Fresh observations and barriers to entry.

    References
    ----------
    Implementation reference: ``mlsysim.solvers.FreeSpaceExpiryModel``.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.WarehouseRackEndFreeSpace
    >>> value = case.result
    >>> print(f"{value.horizon_ahead:.3f~P}")
    593.750 ms
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    site: Any  # EmbodiedSiteScenario
    uniform_timeout: Optional[Quantity] = None  # ms

    @property
    def result(self):
        """Time in ms until each clear region expires.

        Equation: observation lifetime = usable depth / pedestrian speed.
        """
        from ...solvers import FreeSpaceExpiryModel

        s, rm = self.site, self.site.machine
        return FreeSpaceExpiryModel().solve(
            s.d_clear,
            s.side_clearance,
            s.delta_loc,
            s.delta_margin,
            s.v_human_approach,
            s.perception_age,
            1 / rm.nav_camera.frame_rate,
            rm.base.max_velocity,
            s.a_brake,
            s.tau_delay,
            self.uniform_timeout,
        )


class EpochGapScenario(BaseScenario):
    """A robot combines readings captured at different instants in a control cycle.

    Delivery in the same cycle can hide motion between exposures. The travel in ``result`` grows
    with acquisition gap even if processing finishes simultaneously.

    Notes
    -----
    Equation: ``EpochGapModel`` computes capture gap in ms and travel in mm. Travel = speed ×
    absolute difference in acquisition times.

    Assumptions: Speed stays constant between samples.

    Excludes: Motion compensation.

    References
    ----------
    Implementation reference: ``mlsysim.solvers.EpochGapModel``.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.ArmSensorEpochGap
    >>> value = case.result
    >>> print(f"{value.travel:.3f~P}")
    4.250 mm
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    epochs: Dict[str, Quantity]  # capture time by sensor
    pair: List[str]  # sensor names to compare
    speed: Quantity  # m/s

    @property
    def result(self):
        """Capture gap in ms and travel in mm.

        Equation: travel = speed × absolute difference in acquisition times.
        """
        from ...solvers import EpochGapModel

        a, b = self.pair
        return EpochGapModel().solve(self.epochs[a], self.epochs[b], self.speed)


class SkewedRecordsScenario(BaseScenario):
    """A robot and a pedestrian move toward each other between observations.

    After reserving room for localization error and the site margin, the robot has ``result.slack``
    left for motion. Compare it with ``result.travel``, the distance the pair closes during the gap.

    Notes
    -----
    Equation: ``EpochGapModel`` computes travel and available clearance in mm. Slack = separation −
    position allowance − margin. Travel = closing speed × absolute skew.

    Assumptions: The base travels at its drive limit and the pedestrian walks directly toward it.

    Excludes: Braking during the gap.

    References
    ----------
    Implementation reference: ``mlsysim.solvers.EpochGapModel``.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.WarehouseSkewedRecordPair
    >>> value = case.result
    >>> print(f"{value.travel:.3f~P}")
    62.000 mm
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    site: Any  # EmbodiedSiteScenario
    skew: Quantity  # ms
    separation: Quantity  # mm

    @property
    def closing_speed(self) -> Quantity:
        """Approach rate in m/s.

        Equation: maximum base speed + walking speed.
        """
        return self.site.machine.base.max_velocity + self.site.v_human_approach

    @property
    def result(self):
        """Travel and available clearance in mm.

        Equation: slack = separation − position allowance − margin. Travel = closing speed ×
        absolute skew.
        """
        from ...solvers import EpochGapModel

        s = self.site
        return EpochGapModel().solve(
            0 * self.skew, self.skew, self.closing_speed, self.separation, (s.delta_loc, s.delta_margin)
        )


class SensorBiasDriftScenario(BaseScenario):
    """A wrist sensor reports a steady force as its bias drifts.

    A rising offset can conceal a falling contact force. The inferred force in ``result`` depends on
    accumulated bias even if the estimator reports very little uncertainty.

    Notes
    -----
    Equation: ``SensorBiasDriftModel`` computes bias shift and inferred force in newtons for this
    force sensor. Inferred value = reading − drift rate × elapsed time.

    Assumptions: The sensor starts calibrated and drift is linear.

    Excludes: Random noise and corrections from breaking contact.

    References
    ----------
    Implementation reference: ``mlsysim.solvers.SensorBiasDriftModel``.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.WristForceBiasDrift
    >>> value = case.result
    >>> print(f"{value.shift:.3f~P}")
    3.000 N
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    reading: Quantity  # N
    reported_sigma: Quantity  # N, for comparison only
    drift_rate: Quantity  # N/min
    span: Quantity  # min
    excitation: Optional[Quantity] = None  # a deliberate contact break that would expose the bias

    @property
    def result(self):
        """Bias shift and inferred force in newtons for this force sensor.

        Equation: inferred value = reading − drift rate × elapsed time.
        """
        from ...solvers import SensorBiasDriftModel

        return SensorBiasDriftModel().solve(self.reading, self.drift_rate, self.span)


class FrozenTransformScenario(BaseScenario):
    """A camera loses a moving object but keeps publishing its last position.

    Faster publication can satisfy a timestamp check while the conveyor carries the object away.
    Compare the freshness and tolerance flags in ``result`` because the position error grows
    throughout the observation window.

    Notes
    -----
    Equation: ``FrozenTransformModel`` computes position error in mm and publication rate in Hz.
    Error = conveyor speed × time without a new pose.

    Assumptions: Each publication renews the timestamp on the same pose.

    Excludes: Motion prediction and reacquisition.

    References
    ----------
    Implementation reference: ``mlsysim.solvers.FrozenTransformModel``.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.ConveyorMugFrozenTransform
    >>> value = case.result
    >>> print(f"{value.error:.3f~P}")
    20.000 mm
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    site: Any  # EmbodiedSiteScenario
    republish_period: Quantity  # ms
    freshness_threshold: Quantity  # ms
    loss_time: Quantity  # ms, for comparison only
    window: Quantity  # ms

    @property
    def result(self):
        """Position error in mm and publication rate in Hz.

        Equation: error = conveyor speed × time without a new pose.
        """
        from ...solvers import FrozenTransformModel

        s = self.site
        return FrozenTransformModel().solve(
            s.v_conveyor, self.window, s.grasp_tolerance, self.republish_period, self.freshness_threshold
        )


class ClearanceQueryScenario(BaseScenario):
    """A controller checks the space around a robot before allowing motion.

    More spheres describe the robot more closely but leave less time to check each one. The
    ``reads_budget`` in ``result`` counts distance-field cells. For an occupancy grid, divide
    bandwidth × query time by bytes per occupancy cell before comparing with
    ``occupancy_reads``. For an octree, account for the bytes fetched at each level.

    Notes
    -----
    Equation: ``ClearanceQueryModel`` computes time per sphere in microseconds and map reads per
    query. Time per query = collision time allowance / sphere count.

    Assumptions: Each sphere receives an equal share of the controller budget.

    Excludes: Contention for memory and instruction timing.

    References
    ----------
    Implementation reference: ``mlsysim.solvers.ClearanceQueryModel``.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.WarehousePermissionClearanceQuery
    >>> value = case.result
    >>> print(f"{value.query_time.m_as('microsecond'):.3f} microsecond")
    2.000 microsecond
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    site: Any  # EmbodiedSiteScenario
    collision_allocation: Quantity  # μs
    hulls: int
    fewest_hulls: int  # comparison count only
    hull_radius: Quantity  # m
    esdf_cell_bytes: Quantity  # B
    occupancy_cell_bytes: Quantity  # B
    map_edge: Quantity  # m
    slab_height: Quantity  # m
    pitches: List[Quantity]  # candidate cell widths
    trilinear_reads: int  # neighboring cells read per interpolation

    @property
    def slab_volume(self) -> Quantity:
        """Stopping corridor volume in cubic meters.

        Equation: aisle width × clear distance × slab height.
        """
        return (self.site.aisle_width * self.site.d_clear * self.slab_height).to("m**3")

    @property
    def result(self):
        """Time per sphere in microseconds and map reads per query.

        Equation: time per query = collision time allowance / sphere count.
        """
        from ...solvers import ClearanceQueryModel

        s, rm = self.site, self.site.machine
        return ClearanceQueryModel().solve(
            rm.permission_rate,
            self.collision_allocation,
            self.hulls,
            self.hull_radius,
            s.delta_margin,
            rm.permission_mcu.memory.sram_bandwidth,
            self.esdf_cell_bytes,
            self.occupancy_cell_bytes,
            self.map_edge,
            self.slab_volume,
            self.pitches,
            self.trilinear_reads,
            s.enforcer_wcet,
        )


class HostMapSizingScenario(BaseScenario):
    """A robot builds a map of a workcell.

    A dense grid reserves memory even for empty air. The sparse map in ``result`` stores blocks near
    surfaces, so its size depends on surface area and band thickness as well as cell size.

    Notes
    -----
    Equation: ``HostMapSizingModel`` computes dense storage in GB and sparse storage in MB. Dense
    cells scale with workspace volume / cell volume, while band volume is surface area × full band
    thickness.

    Assumptions: The band fills blocks according to its estimated volume.

    Excludes: Hash metadata and irregular block occupancy.

    References
    ----------
    Implementation reference: ``mlsysim.solvers.HostMapSizingModel``.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.WorkcellHostMapSizing
    >>> value = case.result
    >>> print(f"{value.hashed_bytes:.3f~P}")
    76.800 MB
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    extent: List[Quantity]  # workcell side lengths
    pitch: Quantity  # m
    voxel_bytes: Quantity  # B
    surface_area: Quantity  # m²
    band_half_width: Quantity  # m
    block_edge: int  # voxels along each block edge

    @property
    def result(self):
        """Dense storage in GB and sparse storage in MB.

        Equation: dense cells scale with workspace volume / cell volume, while band volume is
        surface area × full band thickness.
        """
        from ...solvers import HostMapSizingModel

        return HostMapSizingModel().solve(
            self.extent, self.pitch, self.voxel_bytes, self.surface_area, self.band_half_width, self.block_edge
        )


class RaymarchTrafficScenario(BaseScenario):
    """A depth camera updates a map along every pixel’s line of sight.

    Finer cells mean more steps per ray even when the camera sends the same images. The bandwidth
    share in ``result`` counts these repeated accesses on the host.

    Notes
    -----
    Equation: ``RaymarchTrafficModel`` computes map traffic in GB/s and fraction of host bandwidth.
    Traffic = frames per second × pixels per frame × steps per ray × bytes per step.

    Assumptions: All rays traverse the same distance.

    Excludes: Cache reuse and early termination.

    References
    ----------
    Implementation reference: ``mlsysim.solvers.RaymarchTrafficModel``.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.WarehouseDepthRaymarchTraffic
    >>> value = case.result
    >>> print(f"{value.traffic:.3f~P}")
    7.373 GB/s
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    site: Any  # EmbodiedSiteScenario
    width_px: int
    height_px: int
    frame_rate: Quantity  # Hz
    ray_length: Quantity  # m
    pitch: Quantity  # m
    bytes_per_step: Quantity  # B

    @property
    def result(self):
        """Map traffic in GB/s and fraction of host bandwidth.

        Equation: traffic = frames per second × pixels per frame × steps per ray × bytes per step.
        """
        from ...solvers import RaymarchTrafficModel

        return RaymarchTrafficModel().solve(
            self.width_px,
            self.height_px,
            self.frame_rate,
            self.ray_length,
            self.pitch,
            self.bytes_per_step,
            self.site.machine.brain_soc.memory.bandwidth,
        )


class EncoderRateScenario(BaseScenario):
    """A robot encodes every navigation image on its onboard processor.

    A larger encoder leaves less room for other work at the same frame rate. The ratio in ``result``
    can rule out full-rate operation even before accounting for memory stalls.

    Notes
    -----
    Equation: ``EncoderRateModel`` computes required arithmetic rate in FLOPs per second and ratio
    to peak. Required rate = operations per frame × frames per second.

    Assumptions: The comparison uses dense half-precision peak throughput.

    Excludes: Skipping frames and memory traffic.

    References
    ----------
    Implementation reference: ``mlsysim.solvers.EncoderRateModel``.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> case = Scenarios.WarehouseFoundationEncoderAtCameraRate
    >>> value = case.result
    >>> print(f"{value.required:.3f~P}")
    180.000 TFLOPs/s
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    site: Any  # EmbodiedSiteScenario
    flop_per_frame: Quantity  # TFLOP
    keyframe_rate_low: Optional[Quantity] = None  # Hz, for comparison only
    keyframe_rate_high: Optional[Quantity] = None  # Hz, for comparison only

    @property
    def result(self):
        """Required arithmetic rate in FLOPs per second and ratio to peak.

        Equation: required rate = operations per frame × frames per second.
        """
        from ...solvers import EncoderRateModel

        rm = self.site.machine
        return EncoderRateModel().solve(
            self.flop_per_frame, rm.nav_camera.frame_rate, rm.brain_soc.compute.precision_flops["fp16"]
        )
