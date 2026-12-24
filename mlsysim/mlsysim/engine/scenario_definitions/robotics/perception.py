"""Start with ``ObservationAgeScenario`` and follow a frame from exposure to dispatch. Camera rows,
lidar sweeps and clock drift turn time into position error. Other cases connect stereo depth,
fog and thermal expansion to sensing range and show how delay and calibration data limit control
margins.
"""

from __future__ import annotations
from typing import Any, Optional
from ....core.types import Quantity
from ..base import BaseScenario


class ObservationAgeScenario(BaseScenario):
    """A robot moves while its camera frame travels to the controller.

    A longer exposure collects more light but ages the image. ``result.age`` runs from the
    exposure midpoint to dispatch. The oldest frame also waits for the rest of its batch. Use
    ``result.batched_age`` to include that wait.

    Notes
    -----
    Equation: add half the exposure to readout, transfer, processing and dispatch times. Each
    additional frame adds a frame period to the oldest frame’s age. Travel equals speed times
    age.

    Assumptions: The camera delivers frames at a steady rate.

    Excludes: Dropped frames and variable queue delays.

    References
    ----------
    Derivation: ``ObservationAgeModel`` computes frame age in ms and travel since capture.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> scenario = Scenarios.WarehouseNavCameraAge
    >>> round(float(scenario.exposure_time.magnitude), 4)
    16.0
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    site: Any  # EmbodiedSiteScenario
    speed: Quantity  # approach speed in m/s
    batch_frames: int = 1  # frames collected before processing
    exposure: Optional[Quantity] = None  # default: the navigation camera's exposure time

    @property
    def exposure_time(self) -> Quantity:
        """Camera exposure duration, normally in ms.

        Equation: use the override when present, otherwise the navigation camera setting.
        """
        return self.site.machine.nav_camera.exposure_time if self.exposure is None else self.exposure

    @property
    def result(self):
        """Frame age in ms and travel since mid-exposure in mm.

        Equation: distance traveled equals speed times frame age.
        """
        from ...solvers import ObservationAgeModel

        s, cam = self.site, self.site.machine.nav_camera
        return ObservationAgeModel().solve(
            self.exposure_time,
            cam.readout_time,
            s.t_transport,
            s.t_dma,
            s.t_isp,
            s.t_backbone,
            s.t_ipc,
            cam.frame_rate,
            self.speed,
            self.batch_frames,
        )


class RollingShutterScenario(BaseScenario):
    """A turning robot reads a camera image row by row.

    Shorter exposure reduces blur within a row. The first and last rows still see different
    poses because the sensor reads them at different times. ``result`` separates motion across
    rows from motion during exposure.

    Notes
    -----
    Equation: translation during readout equals speed times readout duration.

    Assumptions: Speed and turn rate hold throughout the frame.

    Excludes: Scene motion and image correction.

    References
    ----------
    Derivation: ``RollingShutterSkewModel`` computes the row interval in microseconds and motion
    in mm.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> scenario = Scenarios.WarehouseNavCameraRollingShutter
    >>> round(float(scenario.result.row_interval.magnitude), 4)
    5.4605
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    site: Any  # EmbodiedSiteScenario
    speed: Quantity  # approach speed in m/s

    @property
    def result(self):
        """The row interval in microseconds and motion in mm.

        Equation: translation during readout equals speed times readout duration.
        """
        from ...solvers import RollingShutterSkewModel

        s, cam = self.site, self.site.machine.nav_camera
        return RollingShutterSkewModel().solve(
            cam.resolution_height,
            cam.readout_time,
            cam.exposure_time,
            self.speed,
            s.yaw_rate_turn,
            s.d_clear,
            s.delta_loc,
            s.side_clearance,
        )


class TimingAttitudeErrorScenario(BaseScenario):
    """A moving sensor points slightly off target and reports the wrong time.

    A timestamp error shifts the sensor along its path. During a turn it also changes the
    viewing direction, so distant objects can appear farther out of place. Compare
    ``result.timing_travel`` with the sideways shift due to rotation.

    Notes
    -----
    Equation: translation equals speed times timing error and heading change equals yaw rate
    times timing error.

    Assumptions: Motion rates hold over the timing error.

    Excludes: Estimating calibration errors from observations.

    References
    ----------
    Derivation: ``TimingAttitudeErrorModel`` computes position errors in mm.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> scenario = Scenarios.WarehouseLidarExtrinsicShift
    >>> round(float(scenario.result.timing_travel.magnitude), 4)
    1.5
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    speed: Quantity  # approach speed in m/s
    yaw_rate: Quantity  # heading change in rad/s
    distance: Quantity  # target range (m)
    timing_error: Quantity  # timestamp offset (ms)
    angle_error: Quantity  # pointing offset (rad)
    reference: Optional[Quantity] = None  # comparison distance (mm)

    @property
    def result(self):
        """Position errors in mm.

        Equation: translation equals speed times timing error and heading change equals yaw rate
        times timing error.
        """
        from ...solvers import TimingAttitudeErrorModel

        return TimingAttitudeErrorModel().solve(
            self.speed, self.yaw_rate, self.distance, self.timing_error, self.angle_error, self.reference
        )


class LidarSweepAgeScenario(BaseScenario):
    """A spinning lidar looks down an aisle while the robot turns.

    Waiting for a full revolution makes the earliest returns stale. The controller can see the
    aisle sooner if it only waits for the sector ahead. ``result`` compares the age of streamed
    returns with the age after a full sweep.

    Notes
    -----
    Equation: a sector takes its fraction of a revolution times the reciprocal scan rate.

    Assumptions: The scanner rotates uniformly.

    Excludes: Occlusion and missed returns.

    References
    ----------
    Derivation: ``LidarSweepAgeModel`` computes sweep and sector times in ms and associated
    travel.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> scenario = Scenarios.WarehouseRackEndLidarAge
    >>> round(float(scenario.result.sweep_period.magnitude), 4)
    50.0
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    site: Any  # EmbodiedSiteScenario
    speed: Quantity  # approach speed in m/s

    @property
    def result(self):
        """Sweep and sector times in ms and associated travel.

        Equation: a sector takes its fraction of a revolution times the reciprocal scan rate.
        """
        from ...solvers import LidarSweepAgeModel

        s, lidar = self.site, self.site.machine.lidar
        return LidarSweepAgeModel().solve(
            lidar.scan_rate,
            lidar.nominal_latency,
            lidar.time_sync_accuracy,
            s.aisle_width,
            s.d_clear,
            self.speed,
            s.yaw_rate_turn,
            s.perception_age,
        )


class StereoDepthErrorScenario(BaseScenario):
    """A stereo camera estimates depth from the shift between images.

    Far objects shift less between the views. The same pixel error then costs more depth
    accuracy, even if the cameras stay perfectly aligned. Compare ``result.sigma_near`` with the
    uncertainty at the far target.

    Notes
    -----
    Equation: depth error scales as range squared times disparity error divided by focal length
    and camera spacing.

    Assumptions: Disparity errors are small and focal length is in pixels.

    Excludes: Gross errors matching objects across views.

    References
    ----------
    Derivation: ``StereoDepthErrorModel`` computes depth uncertainty in mm and limiting ranges
    in meters.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> scenario = Scenarios.WarehouseStereoRigDepthError
    >>> round(float(scenario.result.sigma_near.magnitude), 4)
    12.5
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    site: Any  # EmbodiedSiteScenario
    baseline: Quantity  # camera spacing (m)
    focal_length_px: float
    disparity_sigma_px: float  # standard deviation of image shift in pixels
    near_range: Quantity  # nearer target distance (m)
    far_range: Quantity  # farther target distance (m)
    ray_clearance: Quantity  # geometric clearance before depth uncertainty (mm)
    baseline_change: Quantity  # change in camera spacing (mm)
    bias_range: Quantity  # distance for the systematic error estimate (m)

    @property
    def result(self):
        """Depth uncertainty in mm and limiting ranges in meters.

        Equation: depth error scales as range squared times disparity error divided by focal
        length and camera spacing.
        """
        from ...solvers import StereoDepthErrorModel

        s = self.site
        return StereoDepthErrorModel().solve(
            self.baseline,
            self.focal_length_px,
            self.disparity_sigma_px,
            self.near_range,
            self.far_range,
            s.d_clear,
            self.ray_clearance,
            s.delta_loc,
            s.side_clearance,
            self.baseline_change,
            self.bias_range,
        )


class DelayPhaseMarginScenario(BaseScenario):
    """A feedback signal reaches the controller late.

    A delay shifts the timing of the correction. Faster loops lose more phase margin to the same
    delay and can exhaust it sooner. ``result.delay_ceiling`` gives the delay that uses the
    entire margin.

    Notes
    -----
    Equation: angular crossover frequency in rad/s times delay in seconds gives phase loss in
    radians. Divide the available margin in radians by that frequency for the delay ceiling.

    Assumptions: The crossover frequency stays constant.

    Excludes: Changes to loop gain and variable delay.

    References
    ----------
    Derivation: ``DelayPhaseMarginModel`` computes the delay ceiling in ms and the fraction
    used.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> scenario = Scenarios.VisualServoDelayPhaseMargin
    >>> round(float(scenario.result.phase_margin.magnitude), 4)
    0.7854
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    phase_margin: Quantity  # available phase lag (rad)
    crossover: Quantity  # angular crossover frequency (rad/s)
    delay: Quantity  # feedback delay (ms)

    @property
    def result(self):
        """The delay ceiling in ms and the fraction used.

        Equation: delay ceiling in seconds = phase margin in radians / crossover in rad/s.
        """
        from ...solvers import DelayPhaseMarginModel

        return DelayPhaseMarginModel().solve(self.phase_margin, self.crossover, self.delay)


class ConformalInsetScenario(BaseScenario):
    """A robot uses past errors to choose a clearance allowance.

    Higher coverage moves the cutoff toward larger errors. Sort the errors from smallest to
    largest and count from one to ``result.rank``. If the rank exceeds the sample size, the
    sample gives no finite cutoff.

    Notes
    -----
    Equation: with n calibration errors, the next error has n + 1 possible ranks.
    Round up (n + 1)(1 − α), where α is the allowed miss probability.

    Assumptions: Calibration and future errors are exchangeable.

    Excludes: Computing the clearance itself without the residuals.

    References
    ----------
    Derivation: ``ConformalInsetModel`` computes rank in the sorted errors and whether the
    sample reaches it.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> scenario = Scenarios.ClearanceInsetConformalRank
    >>> round(float(scenario.result.alpha), 4)
    0.01
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    alpha: float  # allowed miss probability
    calibration_count: int  # observations used to set the cutoff

    @property
    def result(self):
        """Rank in the sorted errors and whether the sample reaches it.

        Equation: round up (sample size + 1) × desired coverage. Subtract one for a Python
        index.
        """
        from ...solvers import ConformalInsetModel

        return ConformalInsetModel().solve(self.alpha, self.calibration_count)


class ClockConversionScenario(BaseScenario):
    """A sensor clock drifts between updates from the robot clock.

    Longer gaps make timestamps less certain. The dispatch limit adds the site clock allowance
    to the observation age even when calculated drift is smaller. Compare
    ``result.drift_per_interval`` with the site's clock allowance.

    Notes
    -----
    Equation: accumulated drift equals fractional clock error times time between updates.

    Assumptions: The rate error persists between synchronizations.

    Excludes: Clock jumps and lost synchronization messages.

    References
    ----------
    Derivation: ``ClockConversionModel`` computes clock drift in microseconds and the dispatch
    age limit in ms.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> scenario = Scenarios.WarehouseLidarClockConversion
    >>> round(float(scenario.result.drift_per_interval.magnitude), 4)
    10.0
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    site: Any  # EmbodiedSiteScenario
    drift_rate: Quantity  # clock error per second
    sync_interval: Quantity  # time between clock updates (s)
    speed: Quantity  # approach speed in m/s

    @property
    def result(self):
        """Clock drift in microseconds and the dispatch age limit in ms.

        Equation: accumulated drift equals fractional clock error times time between updates.
        """
        from ...solvers import ClockConversionModel

        s = self.site
        return ClockConversionModel().solve(
            self.drift_rate, self.sync_interval, s.clock_conversion_bound, s.perception_age, self.speed
        )


class VisibilityRangeScenario(BaseScenario):
    """Fog hides a dark obstacle as the robot looks farther ahead.

    Contrast falls exponentially with distance. Lowering the detector threshold buys range only
    logarithmically. ``result.visibility_range`` marks the last distance at which contrast meets
    the threshold.

    Notes
    -----
    Equation: range equals the negative natural log of the contrast threshold divided by
    extinction.

    Assumptions: Fog is uniform and the target starts at full contrast.

    Excludes: Glare and object recognition errors.

    References
    ----------
    Derivation: ``VisibilityRangeModel`` computes visibility range in meters.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> scenario = Scenarios.DenseFogVisibility
    >>> round(float(scenario.result.visibility_range.magnitude), 4)
    59.9146
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    extinction: Quantity  # attenuation per meter
    contrast_threshold: float  # minimum detectable contrast fraction

    @property
    def result(self):
        """Visibility range in meters.

        Equation: range equals the negative natural log of the contrast threshold divided by
        extinction.
        """
        from ...solvers import VisibilityRangeModel

        return VisibilityRangeModel().solve(self.extinction, self.contrast_threshold)


class ThermalExpansionScenario(BaseScenario):
    """A warm support changes the spacing between sensors.

    A longer support expands farther for the same temperature change. The mounts can shift even
    when neither sensor slips. ``result.expansion`` gives the change in spacing.

    Notes
    -----
    Equation: expansion equals original length times expansion coefficient times temperature
    rise.

    Assumptions: The support heats uniformly and expands freely.

    Excludes: Bending and constraints at the mounts.

    References
    ----------
    Derivation: ``ThermalExpansionModel`` computes thermal expansion in mm.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> scenario = Scenarios.AluminumLinkWarming
    >>> round(float(scenario.result.expansion.magnitude), 4)
    0.231
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    coefficient: Quantity  # fractional expansion per kelvin
    length: Quantity  # initial support length (m)
    temperature_rise: Quantity  # warming in kelvin

    @property
    def result(self):
        """Thermal expansion in mm.

        Equation: expansion equals original length times expansion coefficient times temperature
        rise.
        """
        from ...solvers import ThermalExpansionModel

        return ThermalExpansionModel().solve(self.coefficient, self.length, self.temperature_rise)
