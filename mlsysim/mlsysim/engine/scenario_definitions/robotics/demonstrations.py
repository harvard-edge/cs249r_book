"""How a robot collects demonstrations and what those recordings cover.

Start with ``CorrelatedLogScenario`` to see why a long log can carry little new information. The
timing and recording cases follow an operator’s action from the screen to storage. The campaign
counts the attempts and hardware wear behind usable examples.

The grids and tables count missing situations. The imitation bounds explain how errors compound
outside familiar states, and the gripper case shows what changes on another machine.
"""

from __future__ import annotations
from typing import Any, Dict, List, Optional
from ....core.types import Quantity
from ....core.units import Q_
from ..base import BaseScenario
from mlsysim.core._rounding import at_most, ceil_count, exceeds, floor_count, same


class CorrelatedLogScenario(BaseScenario):
    """A robot logs nearly identical readings on successive ticks.

    A faster logger produces more records, but neighboring readings can carry much the same
    information. Use ``effective_samples`` to estimate how many independent readings would give a
    mean with similar precision. The example’s 3,600,000 records carry about as much information
    about the mean as 1,801 independent samples.

    Notes
    -----
    Equation: effective count = records × (1 − correlation) / (1 + correlation).

    Assumptions: The mean and variance stay constant. Records k steps apart have correlation ρᵏ,
    where ρ is the correlation between neighbors. The log lasts much longer than it takes
    correlations to decay, so pairs near the ends have little effect on the mean’s precision.

    Excludes: Irregular sampling and longer memory.

    References
    ----------
    Implementation references: ``mlsysim.physics.statistics.calc_effective_sample_size``.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> scenario = Scenarios.PermissionTickTelemetryHour
    >>> round(scenario.effective_samples, 6)
    1800.90045
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    rate: Quantity  # Hz
    duration: Quantity  # h
    lag1_correlation: float  # correlation between adjacent records

    @property
    def records(self) -> float:
        """Number of records in the log.

        Equation: logging rate × duration.
        """
        return (self.rate * self.duration).to("").magnitude

    @property
    def record_interval(self) -> Quantity:
        """Time between records in ms.

        Equation: reciprocal of logging rate.
        """
        return (1 / self.rate).to("ms")

    @property
    def effective_samples(self) -> float:
        """Estimated independent readings with the same precision for a long log’s mean.

        Equation: records × (1 − correlation) / (1 + correlation).
        """
        from ....physics.statistics import calc_effective_sample_size

        return calc_effective_sample_size(self.records, self.lag1_correlation)

    @property
    def oversampling(self) -> float:
        """Records per independent sample.

        Equation: records / effective samples.
        """
        return self.records / self.effective_samples


class ImitationBoundScenario(BaseScenario):
    """A robot learns a task from an expert and then acts on its own.

    A mistake can carry it into states the expert never showed it. Collecting expert actions in
    those states can limit the cost of recovery. Compare ``capped_gap`` because the raw cloning
    bound can exceed the cost of getting every step wrong.

    Notes
    -----
    Equation: cloning bound = steps squared × error, and aggregation bound = steps × error ×
    recovery cost.

    Assumptions: Each step costs at most one unit. Recovery cost bounds the extra loss after a
    mistaken action. We use the same error rate on different sets of states. Cloning measures
    disagreement where the expert goes. Aggregation requires that rate where the learned policy
    goes, including after mistakes.

    Excludes: Measured policy performance.

    References
    ----------
    Implementation references: ``mlsysim.physics.statistics.calc_behavior_cloning_cost_bound``, ``mlsysim.physics.statistics.calc_dagger_cost_bound``.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> scenario = Scenarios.ImitationBoundsFiveSecondEpisode
    >>> round(scenario.cloning_capped, 6)
    250.0
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    episode: Optional[Quantity] = None  # s
    control_rate: Optional[Quantity] = None  # Hz
    per_step_error: float  # probability of a wrong action per decision
    recoverability: float = 1.0  # cost of recovering from a mistake
    # Optional: a horizon stated in decision steps (an agent's
    # turns), used when there is no episode duration and control rate.
    horizon: Optional[int] = None  # explicit decision count overrides episode timing

    @property
    def horizon_steps(self) -> int:
        """Decisions per episode.

        Equation: use the supplied horizon or round duration × control rate to the nearest step.
        """
        if self.horizon is not None:
            return self.horizon
        return int(round((self.episode * self.control_rate).to("").magnitude))

    # Capped bounds: with per-step cost in [0, 1], excess cost
    # never exceeds the horizon, so each bound is min(S, bound).
    @property
    def cloning_capped(self) -> float:
        """Cloning loss bound in steps after applying the episode limit.

        Equation: smaller of cloning bound and horizon.
        """
        return min(self.horizon_steps, self.cloning)

    @property
    def aggregation_capped(self) -> float:
        """Aggregation loss bound in steps after applying the episode limit.

        Equation: smaller of aggregation bound and horizon.
        """
        return min(self.horizon_steps, self.aggregation)

    @property
    def capped_gap(self) -> float:
        """Ratio of capped bounds, defined only for positive capped aggregation cost.

        Equation: capped cloning cost / capped aggregation cost.
        """
        return self.cloning_capped / self.aggregation_capped

    @property
    def matching_error(self) -> float:
        """Cloning error per step that matches the capped aggregation bound.

        Equation: capped aggregation cost / horizon squared.
        """
        return self.aggregation_capped / self.horizon_steps**2

    @property
    def saturation_horizon(self) -> float:
        """Steps until the cloning bound reaches the maximum episode cost for positive error.

        Equation: reciprocal of per-step error.
        """
        return 1.0 / self.per_step_error

    @property
    def open_loop(self) -> float:
        """Expected error count without compounding.

        Equation: steps × per-step error.
        """
        return self.horizon_steps * self.per_step_error

    @property
    def cloning(self) -> float:
        """Cloning loss bound in steps before capping.

        Equation: steps squared × per-step error.
        """
        from ....physics.statistics import calc_behavior_cloning_cost_bound

        return calc_behavior_cloning_cost_bound(self.horizon_steps, self.per_step_error)

    @property
    def aggregation(self) -> float:
        """Aggregation loss bound in steps before capping.

        Equation: recovery cost × steps × per-step error.
        """
        from ....physics.statistics import calc_dagger_cost_bound

        return calc_dagger_cost_bound(self.horizon_steps, self.per_step_error, self.recoverability)

    @property
    def vacuous_error(self) -> float:
        """Error per step where the cloning bound stops ruling out total loss.

        Equation: reciprocal of horizon in steps.
        """
        return 1.0 / self.horizon_steps

    @property
    def cloning_over_maximum(self) -> float:
        """Raw cloning bound as a fraction of the maximum episode loss.

        Equation: cloning bound / steps.
        """
        return self.cloning / self.horizon_steps


class PairingLagScenario(BaseScenario):
    """A moving robot pairs a camera frame with a later action.

    The same delay shifts the label farther along the path at higher speed. Compare
    ``lag_ceiling_fast`` with ``lag_ceiling_guarded`` to see how slowing the approach buys time.

    Notes
    -----
    Equation: travel = speed × pairing delay.

    Assumptions: Motion continues toward the clearance boundary at constant speed.

    Excludes: Acceleration and timestamp correction.

    References
    ----------
    Derivation: Constant-velocity kinematics gives displacement as velocity times elapsed lag.
    Solving that relation for lag at a supplied clearance gives the timing ceiling.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> scenario = Scenarios.LatchPairingLag
    >>> round((scenario.displacement_transit).to('mm').magnitude, 6)
    17.5
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    site: Any  # EmbodiedScenario (latch approach speeds)
    lag: Quantity  # ms
    clearance: Quantity  # mm
    transit_speed: Quantity  # m/s
    shutter_skew_low: Quantity  # full-frame rolling-shutter skew, fast readout
    shutter_skew_high: Quantity  # full-frame rolling-shutter skew, one frame

    @property
    def guarded_speed(self) -> Quantity:
        """Guarded approach speed in m/s.

        Equation: use the site’s normal latch speed.
        """
        return self.site.v_latch_approach

    @property
    def fast_speed(self) -> Quantity:
        """Fast approach speed in m/s.

        Equation: use the site’s high latch speed.
        """
        return self.site.v_latch_high

    def displacement(self, speed: Quantity, lag: Optional[Quantity] = None) -> Quantity:
        """Travel in mm during the given delay or the default pairing lag.

        Equation: speed × delay.
        """
        return (speed * (self.lag if lag is None else lag)).to("mm")

    def lag_ceiling(self, speed: Quantity) -> Quantity:
        """Time in ms until motion consumes the clearance.

        Equation: clearance / speed.
        """
        return (self.clearance / speed).to("ms")

    @property
    def displacement_transit(self) -> Quantity:
        """Transit travel in mm before the paired action.

        Equation: transit speed × lag.
        """
        return self.displacement(self.transit_speed)

    @property
    def displacement_guarded(self) -> Quantity:
        """Guarded travel in mm before the paired action.

        Equation: guarded speed × lag.
        """
        return self.displacement(self.guarded_speed)

    @property
    def displacement_fast(self) -> Quantity:
        """Fast approach travel in mm before the paired action.

        Equation: fast speed × lag.
        """
        return self.displacement(self.fast_speed)

    @property
    def transit_over_clearance(self) -> float:
        """Fraction of clearance used in transit.

        Equation: transit travel / clearance.
        """
        return (self.displacement_transit / self.clearance).to("").magnitude

    @property
    def fast_over_clearance(self) -> float:
        """Fraction of clearance used on fast approach.

        Equation: fast approach travel / clearance.
        """
        return (self.displacement_fast / self.clearance).to("").magnitude

    @property
    def lag_ceiling_guarded(self) -> Quantity:
        """Guarded delay allowance in ms.

        Equation: clearance / guarded speed.
        """
        return self.lag_ceiling(self.guarded_speed)

    @property
    def lag_ceiling_fast(self) -> Quantity:
        """Fast approach delay allowance in ms.

        Equation: clearance / fast speed.
        """
        return self.lag_ceiling(self.fast_speed)

    @property
    def skew_displacement_transit(self) -> Quantity:
        """Transit motion in mm during a slow shutter readout.

        Equation: transit speed × high shutter skew.
        """
        return self.displacement(self.transit_speed, self.shutter_skew_high)

    @property
    def skew_displacement_fast(self) -> Quantity:
        """Fast approach motion in mm during a slow shutter readout.

        Equation: fast speed × high shutter skew.
        """
        return self.displacement(self.fast_speed, self.shutter_skew_high)


class TeleopLoopScenario(BaseScenario):
    """An operator watches a screen and steers a robot back on course.

    The operator can react quickly and still wait for the machine. Subtract ``human`` from ``loop``
    for an instant reaction. Subtracting ``command_issued`` also removes display delay, leaving
    command travel and mechanical response.

    Notes
    -----
    Equation: loop time = display delay + reaction time + command transit + mechanical response.

    Assumptions: Each stage waits for its predecessor.

    Excludes: Prediction and overlapping commands.

    References
    ----------
    Derivation: The correction path is explicitly serial, so its display, human, command, and
    mechanical intervals add. Dividing one interval by their sum yields its contribution to total
    delay.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> scenario = Scenarios.TeleopCorrectionLoop
    >>> round((scenario.loop).to('ms').magnitude, 6)
    340
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    display: Quantity  # ms
    human: Quantity  # ms
    command: Quantity  # ms
    mechanical: Quantity  # ms

    @property
    def loop(self) -> Quantity:
        """Time in ms until the robot responds.

        Equation: display + human response + command transit + mechanical delay.
        """
        return (self.display + self.human + self.command + self.mechanical).to("ms")

    @property
    def command_issued(self) -> Quantity:
        """Time in ms before the command leaves.

        Equation: display delay + human response.
        """
        return (self.display + self.human).to("ms")

    @property
    def human_share(self) -> float:
        """Human fraction of the correction delay.

        Equation: human response / loop time.
        """
        return (self.human / self.loop).to("").magnitude


class TeleopIngestionScenario(BaseScenario):
    """A recorder must keep up with a robot’s cameras and joint sensors.

    A drive that handles the navigation camera alone may fall behind when depth and wrist images
    arrive. Use ``total_rate`` for the write speed and ``storage_per_shift`` for capacity. Joint
    records enter the navigation budget only once.

    Notes
    -----
    Equation: total rate = sum of pixel rates × bytes per pixel for each stream, plus joint bytes
    per second.

    Assumptions: Depth matches the external color frames in size and rate.

    Excludes: File headers, buffering and codec time.

    References
    ----------
    Implementation references: ``mlsysim.physics.robotics.perception.calc_teleop_ingestion_budget``.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> scenario = Scenarios.WarehouseTeleopIngestion
    >>> round((scenario.total_rate).to('MB/s').magnitude, 6)
    3121.6832
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    machine: Any  # EmbodiedMobileManipulator (cameras, axes, permission rate)
    external_camera: Any  # Sensors.Camera entry (RGB and aligned depth)
    external_cameras: int
    rgb_bytes_per_pixel: int
    depth_bytes_per_pixel: int
    values_per_axis: int
    bytes_per_value: int
    timestamp_bytes: int
    shift: Quantity  # h
    compression_ratio: float  # raw bytes divided by stored bytes
    slow_drive_bandwidth: Quantity  # MB/s
    fast_drive_bandwidth: Quantity  # GB/s, for comparison only

    @property
    def record_bytes(self) -> int:
        """Bytes in a timestamped joint record.

        Equation: axes × values per axis × bytes per value + timestamp bytes.
        """
        return self.machine.servo_axes * self.values_per_axis * self.bytes_per_value + self.timestamp_bytes

    @property
    def kinematic_rate(self) -> Quantity:
        """Joint traffic in MB/s.

        Equation: bytes per record × permission ticks per second.
        """
        return (self.record_bytes * Q_(1, "byte") * self.machine.permission_rate).to("MB/s")

    def _budget(self, camera, count, depth, kinematics=None):
        from ....physics.robotics.perception import calc_teleop_ingestion_budget

        fps = camera.frame_rate.to("Hz").magnitude
        extra = (
            dict(
                depth_width=camera.resolution_width,
                depth_height=camera.resolution_height,
                depth_fps=fps,
                depth_bytes_per_pixel=self.depth_bytes_per_pixel,
            )
            if depth
            else {}
        )
        return calc_teleop_ingestion_budget(
            num_cameras=count,
            rgb_width=camera.resolution_width,
            rgb_height=camera.resolution_height,
            rgb_fps=fps,
            rgb_bytes_per_pixel=self.rgb_bytes_per_pixel,
            kinematics_bytes_per_sec=kinematics,
            **extra,
        )

    @property
    def nav_budget(self) -> dict:
        """Navigation and joint traffic in MB/s and storage in TB per hour.

        Equation: navigation color rate + joint rate, integrated over an hour for storage.
        """
        return self._budget(self.machine.nav_camera, 1, False, self.kinematic_rate)

    @property
    def wrist_budget(self) -> dict:
        """Wrist traffic in MB/s and storage in TB per hour.

        Equation: wrist pixels per second × color bytes per pixel, integrated over an hour for
        storage.
        """
        return self._budget(self.machine.wrist_camera, 1, False)

    @property
    def external_budget(self) -> dict:
        """External traffic in MB/s and storage in TB per hour.

        Equation: camera count × combined color and depth rate per camera, integrated over an hour
        for storage.
        """
        return self._budget(self.external_camera, self.external_cameras, True)

    @property
    def nav_rate(self) -> Quantity:
        """Navigation color traffic in MB/s.

        Equation: navigation pixels per second × color bytes per pixel.
        """
        return self.nav_budget["bw_rgb"]

    @property
    def wrist_rate(self) -> Quantity:
        """Wrist color traffic in MB/s.

        Equation: wrist pixels per second × color bytes per pixel.
        """
        return self.wrist_budget["bw_rgb"]

    @property
    def external_rgb_rate(self) -> Quantity:
        """External color traffic in MB/s.

        Equation: external pixels per second × color bytes per pixel.
        """
        return self.external_budget["bw_rgb"]

    @property
    def external_depth_rate(self) -> Quantity:
        """External depth traffic in MB/s.

        Equation: external pixels per second × depth bytes per pixel.
        """
        return self.external_budget["bw_depth"]

    @property
    def external_rate(self) -> Quantity:
        """External camera traffic in MB/s.

        Equation: external color rate + external depth rate.
        """
        return self.external_budget["bw_vision"]

    @property
    def total_rate(self) -> Quantity:
        """Raw write rate in MB/s.

        Equation: navigation color + wrist color + external traffic + joint traffic.
        """
        return (self.nav_budget["bw_total"] + self.wrist_budget["bw_total"] + self.external_budget["bw_total"]).to(
            "MB/s"
        )

    @property
    def storage_per_hour(self) -> Quantity:
        """Raw data in TB per hour.

        Equation: total rate × one hour.
        """
        return (
            self.nav_budget["storage_per_hour"]
            + self.wrist_budget["storage_per_hour"]
            + self.external_budget["storage_per_hour"]
        ).to("TB")

    @property
    def storage_per_shift(self) -> Quantity:
        """Raw data in TB per shift.

        Equation: hourly storage × shift length in hours.
        """
        return (self.storage_per_hour * self.shift.to("hour").magnitude).to("TB")

    @property
    def nav_over_slow_drive(self) -> float:
        """Navigation traffic as a multiple of the slower drive’s capacity.

        Equation: navigation color rate / sustained drive bandwidth.
        """
        return (self.nav_rate / self.slow_drive_bandwidth).to("").magnitude

    @property
    def kinematic_share(self) -> float:
        """Fraction of raw traffic from joints.

        Equation: joint rate / total rate.
        """
        return (self.kinematic_rate / self.total_rate).to("").magnitude

    @property
    def compressed_rate(self) -> Quantity:
        """Compressed write rate in MB/s.

        Equation: total rate / compression ratio.
        """
        return (self.total_rate / self.compression_ratio).to("MB/s")

    @property
    def compressed_storage_per_hour(self) -> Quantity:
        """Compressed data in TB per hour.

        Equation: raw hourly storage / compression ratio.
        """
        return (self.storage_per_hour / self.compression_ratio).to("TB")


class DemonstrationCampaignScenario(BaseScenario):
    """A team needs enough usable demonstrations to train a robot.

    Resets take time, and failed attempts wear the hardware even though the team discards the
    recordings. Read ``campaign_time`` alongside ``cable_life_used`` to see how rejecting more
    attempts raises both costs. The example schedules 141.4 hours to keep 34.7 hours of motion.

    Notes
    -----
    Equation: campaign hours = attempts needed / complete cycles per session × session hours.

    Assumptions: Quality review rejects a fraction of successes and the last session can be
    prorated.

    Excludes: A guarantee of reaching the target and variation in component life.

    References
    ----------
    Derivation: Only whole cycles fit in a session. Multiply the chance of success by the chance of
    passing review given success to get the fraction kept.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> scenario = Scenarios.LatchDemonstrationCampaign
    >>> scenario.attempts_per_session
    52
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    session: Quantity  # scheduled session length
    startup: Quantity  # min
    calibration: Quantity  # min
    rest: Quantity  # min
    attempt: Quantity  # s
    reset: Quantity  # s
    failure_rate: float  # attempts that fail in the trial
    qa_rate: float  # surviving attempts discarded by quality filtering
    target_kept: int  # usable demonstrations needed
    gear_reversals_per_attempt: int
    cable_flexes_opening: int
    cable_flexes_return: int
    gear_rated_cycles: int
    cable_rated_cycles: int
    repeat_campaigns: int = 1  # campaigns compared against the rated lives

    @property
    def active(self) -> Quantity:
        """Minutes available for attempts and resets.

        Equation: session − startup − calibration − rest.
        """
        s = [q.to("second") for q in (self.session, self.startup, self.calibration, self.rest)]
        return (s[0] - s[1] - s[2] - s[3]).to("minute")

    @property
    def cycle(self) -> Quantity:
        """Seconds per complete cycle.

        Equation: attempt time + reset time.
        """
        return (self.attempt + self.reset).to("second")

    @property
    def attempts_per_session(self) -> int:
        """Complete cycles per session.

        Equation: round active time / cycle time down.
        """
        return floor_count((self.active / self.cycle).to("").magnitude)

    @property
    def idle(self) -> Quantity:
        """Unused seconds after the last reset.

        Equation: active time − complete cycles × cycle time.
        """
        return (self.active.to("second") - self.attempts_per_session * self.cycle.to("second")).to("second")

    @property
    def retention(self) -> float:
        """Fraction of attempts kept after both filters.

        Equation: success fraction × fraction of successes passing review.
        """
        return (1.0 - self.failure_rate) * (1.0 - self.qa_rate)

    @property
    def kept_per_session(self) -> float:
        """Expected usable demonstrations per session.

        Equation: attempts per session × retention.
        """
        return self.attempts_per_session * self.retention

    @property
    def kept_time(self) -> Quantity:
        """Expected minutes of usable motion per session.

        Equation: kept demonstrations × attempt duration.
        """
        return (self.kept_per_session * self.attempt).to("minute")

    @property
    def kept_share(self) -> float:
        """Fraction of scheduled time yielding usable motion.

        Equation: kept time / session length.
        """
        return (self.kept_time / self.session).to("").magnitude

    @property
    def reset_time(self) -> Quantity:
        """Seconds spent resetting per session.

        Equation: complete cycles × reset duration.
        """
        return (self.attempts_per_session * self.reset).to("second")

    @property
    def attempt_time(self) -> Quantity:
        """Seconds spent attempting the task per session.

        Equation: complete cycles × attempt duration.
        """
        return (self.attempts_per_session * self.attempt).to("second")

    @property
    def failed_time(self) -> Quantity:
        """Expected seconds lost to failures.

        Equation: failure fraction × total attempt time.
        """
        return (self.failure_rate * self.attempt_time).to("second")

    @property
    def qa_time(self) -> Quantity:
        """Expected seconds discarded in review.

        Equation: review rejection fraction × successful attempt time.
        """
        return (self.qa_rate * (self.attempt_time - self.failed_time)).to("second")

    @property
    def failed_episodes(self) -> float:
        """Expected failures per session.

        Equation: failure fraction × attempts per session.
        """
        return self.failure_rate * self.attempts_per_session

    @property
    def qa_episodes(self) -> float:
        """Expected review rejections per session.

        Equation: review rejection fraction × successful attempts.
        """
        return self.qa_rate * (self.attempts_per_session - self.failed_episodes)

    @property
    def campaign_attempts(self) -> int:
        """Attempts budgeted to reach the target on average.

        Equation: round target / retention up.
        """

        return int(ceil_count(self.target_kept / self.retention))

    @property
    def campaign_time(self) -> Quantity:
        """Scheduled hours including a prorated final session.

        Equation: campaign attempts / attempts per session × session hours.
        """
        return (self.campaign_attempts / self.attempts_per_session * self.session).to("hour")

    @property
    def kept_motion_time(self) -> Quantity:
        """Hours of motion in the target recordings.

        Equation: target count × attempt duration.
        """
        return (self.target_kept * self.attempt).to("hour")

    @property
    def overhead_factor(self) -> float:
        """Scheduled hours per hour of usable motion.

        Equation: campaign time / kept motion time.
        """
        return (self.campaign_time / self.kept_motion_time).to("").magnitude

    @property
    def cable_flexes_per_attempt(self) -> int:
        """Cable bends per attempt.

        Equation: opening bends + return bends.
        """
        return self.cable_flexes_opening + self.cable_flexes_return

    @property
    def gear_cycles(self) -> int:
        """Gear reversals over the campaign.

        Equation: campaign attempts × reversals per attempt.
        """
        return self.campaign_attempts * self.gear_reversals_per_attempt

    @property
    def cable_cycles(self) -> int:
        """Cable bends over the campaign.

        Equation: campaign attempts × bends per attempt.
        """
        return self.campaign_attempts * self.cable_flexes_per_attempt

    @property
    def gear_life_used(self) -> float:
        """Fraction of rated gear life used.

        Equation: gear reversals / rated gear cycles.
        """
        return self.gear_cycles / self.gear_rated_cycles

    @property
    def cable_life_used(self) -> float:
        """Fraction of rated cable life used.

        Equation: cable bends / rated cable cycles.
        """
        return self.cable_cycles / self.cable_rated_cycles

    @property
    def repeat_cable_life_used(self) -> float:
        """Fraction of cable life used across repeated campaigns.

        Equation: campaign count × cable life used per campaign.
        """
        return self.repeat_campaigns * self.cable_life_used


class StateGridScenario(BaseScenario):
    """A fleet tries to visit every combination of joint and sensor states.

    Each extra robot adds records, but each extra axis multiplies the number of cells. Even
    ``max_coverage`` gives every record credit for a new cell and can exceed one.

    Notes
    -----
    Equation: coverage bound = fleet records / (bins per axis raised to the number of axes).

    Assumptions: All axes use the same resolution.

    Excludes: Repeated visits and unreachable states.

    References
    ----------
    Derivation: Each new axis splits every existing cell. Each record can fill at most one of the
    resulting cells.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> scenario = Scenarios.WarehouseManipulatorStateGrid
    >>> scenario.dims
    28
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    state_components: Dict[str, int]  # axis count by state component
    bins: int  # coarse intervals per axis
    fine_bins: int  # fine intervals per axis
    fleet: int  # number of robots
    log_rate: Quantity  # Hz
    duration: Quantity  # years

    @property
    def dims(self) -> int:
        """Number of state axes.

        Equation: sum of component dimensions.
        """
        return sum(self.state_components.values())

    @property
    def cells(self) -> float:
        """Cells in the coarse grid.

        Equation: coarse bins per axis raised to the axis count.
        """
        return float(self.bins) ** self.dims

    @property
    def fine_cells(self) -> float:
        """Cells in the fine grid.

        Equation: fine bins per axis raised to the axis count.
        """
        return float(self.fine_bins) ** self.dims

    @property
    def records(self) -> float:
        """Number of fleet records.

        Equation: robot count × logging rate × duration.
        """
        return self.fleet * (self.log_rate * self.duration).to("").magnitude

    @property
    def max_coverage(self) -> float:
        """Uncapped upper bound on the fraction of cells visited.

        Equation: records / coarse cells.
        """
        return self.records / self.cells


class ContactGridScenario(BaseScenario):
    """A robot practices contact at different angles and forces.

    Recording more examples inside the same range leaves the same holes. Use ``empty_share`` to see
    what the archive misses, even when its supplied error on held-out actions is small.

    Notes
    -----
    Equation: occupied cells = angle bins in the archive × force bins in the archive.

    Assumptions: The archive fills a rectangle aligned with bin edges.

    Excludes: Holes within the rectangle and errors outside it.

    References
    ----------
    Derivation: Each covered angle bin pairs with every covered force bin. The archive supplies its
    error separately.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> scenario = Scenarios.ContactAngleCoverage
    >>> scenario.cells
    600
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    angle_min: Quantity  # deg
    angle_max: Quantity  # deg
    angle_bin: Quantity  # deg
    force_max: Quantity  # N
    force_bin: Quantity  # N
    records: int  # transitions each archive records
    record_rate: Quantity  # Hz, for comparison only
    archives: Dict[str, Any]  # angle limits, force limits, RMS error

    @property
    def angle_bins(self) -> int:
        """Number of angle bins.

        Equation: round (maximum angle − minimum angle) / angle bin width.
        """
        return int(round(((self.angle_max - self.angle_min) / self.angle_bin).to("").magnitude))

    @property
    def force_bins(self) -> int:
        """Number of force bins starting at zero.

        Equation: round maximum force / force bin width.
        """
        return int(round((self.force_max / self.force_bin).to("").magnitude))

    @property
    def cells(self) -> int:
        """Number of angle and force combinations.

        Equation: angle bins × force bins.
        """
        return self.angle_bins * self.force_bins

    def bin_span(self, name: str):
        """First index and count in bins for angle, then force.

        Equation: divide the lower edge’s offset and the interval width by the bin width, then round
        both.
        """
        a_lo, a_hi, f_lo, f_hi, _ = self.archives[name]
        first_a = int(round(((a_lo - self.angle_min) / self.angle_bin).to("").magnitude))
        n_a = int(round(((a_hi - a_lo) / self.angle_bin).to("").magnitude))
        first_f = int(round((f_lo / self.force_bin).to("").magnitude))
        n_f = int(round(((f_hi - f_lo) / self.force_bin).to("").magnitude))
        return first_a, n_a, first_f, n_f

    def occupied(self, name: str) -> int:
        """Cells inside the archive rectangle.

        Equation: covered angle bins × covered force bins.
        """
        _, n_a, _, n_f = self.bin_span(name)
        return n_a * n_f

    def share(self, name: str) -> float:
        """Fraction of cells in the archive.

        Equation: occupied cells / all cells.
        """
        return self.occupied(name) / self.cells

    def empty(self, name: str) -> int:
        """Cells outside the archive.

        Equation: all cells − occupied cells.
        """
        return self.cells - self.occupied(name)

    def empty_share(self, name: str) -> float:
        """Fraction of cells outside the archive.

        Equation: empty cells / all cells.
        """
        return self.empty(name) / self.cells

    def rms_error(self, name: str) -> Quantity:
        """Held-out root mean square action error in radians in the example.

        Equation: take the error stored after the angle and force limits.
        """
        return self.archives[name][4]


class ScenarioTableCoverageScenario(BaseScenario):
    """A test table pairs approach speeds with offsets from a latch.

    Recovery demonstrations add offsets at the practiced speed. The count in ``supported`` gives
    them no credit at other speeds, even at the same offset.

    Notes
    -----
    Equation: support requires the demonstrated speed and either an offset inside the logged range
    or a listed recovery offset.

    Assumptions: The logged interval extends equally to either side.

    Excludes: Interpolation between speeds.

    References
    ----------
    Derivation: Compare speeds and offsets within rounding tolerance. Subtract supported entries
    from the table size to find the gaps. Repeated speeds or offsets count again.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> scenario = Scenarios.LatchScenarioTable
    >>> scenario.supported
    1
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    offsets: List[Quantity]  # test positions relative to the latch
    speeds: List[Quantity]  # test approach velocities
    logged_offset: Quantity  # mm
    demonstrated_speed: Quantity  # m/s
    added_offsets: List[Quantity] = []  # recovery positions at the demonstrated speed

    @property
    def cells(self) -> int:
        """Number of test combinations.

        Equation: offset count × speed count.
        """
        return len(self.offsets) * len(self.speeds)

    def supported_cell(self, offset: Quantity, speed: Quantity) -> bool:
        """Whether the archive covers the requested pair.

        Equation: match the demonstrated speed and require an offset within the logged interval or
        among the added offsets.
        """
        if not same(speed, self.demonstrated_speed):
            return False
        return at_most(abs(offset), self.logged_offset) or any(same(offset, a) for a in self.added_offsets)

    @property
    def supported(self) -> int:
        """Number of demonstrated combinations.

        Equation: count supported pairs across all offsets and speeds.
        """
        return sum(self.supported_cell(d, v) for d in self.offsets for v in self.speeds)

    @property
    def absences(self) -> int:
        """Number of missing combinations.

        Equation: all pairs − supported pairs.
        """
        return self.cells - self.supported


class GripperTransferScenario(BaseScenario):
    """A robot replays a gripper command on a hand with less travel.

    At the same fraction of full travel, the new jaws open less. In ``result``, check clearance
    separately from force because a hand that opens wide enough can still lack holding force.

    Notes
    -----
    Equation: opening = command fraction × available stroke.

    Assumptions: Opening varies linearly with command and must exceed part width.

    Excludes: Compliance, slip and force control.

    References
    ----------
    Derivation: Each hand maps the full command range onto its own stroke. A jaw opening equal to
    the part width leaves no clearance.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> scenario = Scenarios.GripperStrokeTransfer
    >>> scenario.target_clears
    False
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    command: float  # normalized opening command, 0 to 1
    donor_stroke: Quantity  # mm
    target_stroke: Quantity  # mm
    part_width: Quantity  # mm
    donor_hold_force: Quantity  # N
    target_force_rating: Quantity  # N

    @property
    def donor_opening(self) -> Quantity:
        """Original jaw opening in mm.

        Equation: command fraction × donor stroke.
        """
        return (self.command * self.donor_stroke).to("mm")

    @property
    def target_opening(self) -> Quantity:
        """New jaw opening in mm.

        Equation: command fraction × target stroke.
        """
        return (self.command * self.target_stroke).to("mm")

    @property
    def stroke_excess(self) -> Quantity:
        """Distance in mm beyond the new hand’s full stroke, negative if it has room.

        Equation: donor opening − full target stroke.
        """
        return (self.donor_opening - self.target_stroke).to("mm")

    @property
    def force_ratio(self) -> float:
        """Required force as a multiple of the new hand’s rating.

        Equation: donor hold force / target continuous force rating.
        """
        return (self.donor_hold_force / self.target_force_rating).to("").magnitude

    @property
    def donor_clears(self) -> bool:
        """Whether the original jaws clear the part.

        Equation: donor opening must exceed part width.
        """
        return exceeds(self.donor_opening, self.part_width)

    @property
    def target_clears(self) -> bool:
        """Whether the new jaws clear the part.

        Equation: target opening must exceed part width.
        """
        return exceeds(self.target_opening, self.part_width)

    @property
    def result(self):
        """Openings in mm, clearance flags and a force ratio.

        Equation: opening = command fraction × available stroke.
        """
        from ...results import GripperTransferResult

        return GripperTransferResult(
            donor_opening=self.donor_opening,
            target_opening=self.target_opening,
            stroke_excess=self.stroke_excess,
            force_ratio=self.force_ratio,
            donor_clears=self.donor_clears,
            target_clears=self.target_clears,
        )
