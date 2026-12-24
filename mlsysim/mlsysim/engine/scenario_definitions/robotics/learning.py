"""How much experience a robot can collect and how quickly it must act.

Start with DiscountHorizonScenario to connect a decision count to time on the robot.
The decoder case asks how much work fits between commands. The campaign cases compare
simulated experience with time spent running and resetting hardware. The contact cases
show how a soft simulated surface or a late response can hide force on the machine.
"""

from __future__ import annotations
from typing import Any, Optional
from ....core.types import Quantity
from ....core.units import Q_
from ..base import BaseScenario
from mlsysim.core._rounding import floor_count


class DiscountHorizonScenario(BaseScenario):
    """A robot gets a reward at the end of a sequence of decisions.

    Each decision discounts that reward again. Shortening the step can shrink ``terminal_weight``
    even if the task takes just as long. Read ``retaining_discount`` for the per-step factor that
    preserves the desired final weight.

    Notes
    -----
    Equation: Terminal weight = discount raised to the decision count. The effective horizon
    sums the weights of equal rewards starting now. Each weight is the previous weight times
    the discount, so the geometric series sums to the reciprocal of one minus the discount.
    Rewards keep contributing beyond this horizon for any positive discount below one.

    Assumptions: The decision period stays constant. The discount ranges from zero to one.
    At one, the terminal reward keeps its full weight and ``horizon_steps`` raises ValueError.

    Excludes: Policy quality or a causal memory horizon implied by the discount alone.

    References
    ----------
    Implementation references: ``mlsysim.physics.robotics.learning.calc_discount_effective_horizon``, ``mlsysim.physics.robotics.learning.calc_discount_for_retained_weight``, ``mlsysim.physics.robotics.learning.calc_discounted_weight``.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> scenario = Scenarios.LatchOpeningDiscount
    >>> scenario.decisions
    320
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    step: Quantity  # time between commands
    rollout: Quantity  # duration of one trial
    discount: float  # reward multiplier per decision
    retained_weight: float = 0.5  # desired terminal reward fraction

    @property
    def decisions(self) -> int:
        """Decision intervals in a rollout.

        Equation: round rollout duration / step duration to the nearest integer.
        """
        return int(round((self.rollout / self.step).to("").magnitude))

    @property
    def terminal_weight(self) -> float:
        """Fraction of a terminal reward that reaches the start.

        Equation: discount raised to the decision count.
        """
        from ....physics.robotics.learning import calc_discounted_weight

        return calc_discounted_weight(self.discount, self.decisions)

    @property
    def horizon_steps(self) -> float:
        """Effective horizon in decision steps.

        Equation: reciprocal of one minus the discount.
        """
        from ....physics.robotics.learning import calc_discount_effective_horizon

        return calc_discount_effective_horizon(self.discount)

    @property
    def horizon_time(self) -> Quantity:
        """Effective horizon in seconds.

        Equation: horizon in steps × step duration.
        """
        return (self.horizon_steps * self.step).to("second")

    @property
    def retaining_discount(self) -> float:
        """Per-step discount that preserves the requested final fraction.

        Equation: take the decision-count root of the desired weight.
        """
        from ....physics.robotics.learning import calc_discount_for_retained_weight

        return calc_discount_for_retained_weight(self.decisions, self.retained_weight)


class IterativeDecoderBudgetScenario(BaseScenario):
    """A robot needs its next sequence of commands before the current one runs out.

    The decoder can refine its prediction repeatedly after reading the sensors once. Compare
    ``evaluations_within_step`` with ``evaluations_within_renewal``. A sequence buys more time than
    a single command, but timing variation consumes part of that gain.

    Notes
    -----
    Equation: Total time = encoding time + refinement count × time per refinement. Estimate
    the latter by spreading the time after encoding over the denoising steps.

    Assumptions: Equal sequential evaluation cost shared by compared decoder heads and a supplied
    jitter allowance.

    Excludes: Convergence/quality differences, overlap, and measured worst-case execution
    guarantees.

    References
    ----------
    Implementation references: ``mlsysim.physics.robotics.learning.calc_iterative_decoder_latency``, ``mlsysim.physics.robotics.learning.calc_max_decoder_evaluations``.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> scenario = Scenarios.LatchDecoderBudget
    >>> scenario.evaluations_within_renewal
    14
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    machine: Any  # EmbodiedMobileManipulator (chunk step, period, p99 latency)
    denoising_steps: int
    flow_steps: int
    encode: Quantity  # time to encode the observation once
    denoising_latency: Quantity
    renewal_jitter: Quantity  # time reserved for a late start

    @property
    def setpoint_step(self) -> Quantity:
        """Time between commands in ms.

        Equation: machine chunk step in milliseconds.
        """
        return self.machine.chunk_step.to("ms")

    @property
    def renewal_period(self) -> Quantity:
        """Time between command sequence updates in ms.

        Equation: machine chunk period in milliseconds.
        """
        return self.machine.chunk_period.to("ms")

    @property
    def one_pass_latency(self) -> Quantity:
        """Time to predict a sequence in one pass in ms.

        Equation: machine chunk inference latency in milliseconds.
        """
        return self.machine.chunk_inference_latency.to("ms")

    @property
    def per_evaluation(self) -> Quantity:
        """Average time per refinement in ms.

        Equation: (denoising time minus encoding time) / denoising steps.
        """
        return ((self.denoising_latency - self.encode) / self.denoising_steps).to("ms")

    @property
    def flow_latency(self) -> Quantity:
        """Time in ms for the flow decoder to finish.

        Equation: encoding time + flow steps × time per refinement.
        """
        from ....physics.robotics.learning import calc_iterative_decoder_latency

        return calc_iterative_decoder_latency(self.encode, self.per_evaluation, self.flow_steps)

    @property
    def one_pass_slack(self) -> Quantity:
        """Renewal period minus one-pass latency in ms. Negative values indicate an overrun.

        Equation: renewal period minus one-pass latency.
        """
        return (self.renewal_period - self.one_pass_latency).to("ms")

    @property
    def denoising_slack(self) -> Quantity:
        """Renewal period minus denoising latency in ms, without jitter reserve.

        Equation: renewal period minus denoising latency.
        """
        return (self.renewal_period - self.denoising_latency).to("ms")

    @property
    def one_pass_end_under_jitter(self) -> Quantity:
        """One-pass completion time in ms after adding the declared jitter allowance.

        Equation: one-pass latency + jitter allowance.
        """
        return (self.one_pass_latency + self.renewal_jitter).to("ms")

    @property
    def denoising_overrun_under_jitter(self) -> Quantity:
        """Milliseconds late after jitter, negative when early.

        Equation: denoising time + jitter minus renewal period.
        """
        return (self.denoising_latency + self.renewal_jitter - self.renewal_period).to("ms")

    @property
    def renewal_less_jitter(self) -> Quantity:
        """Usable renewal time in ms after reserving jitter.

        Equation: renewal period minus jitter.
        """
        return (self.renewal_period - self.renewal_jitter).to("ms")

    def evaluation_room(self, budget: Quantity) -> float:
        """Fractional refinements left after encoding, negative if encoding runs late.

        Equation: (budget minus encoding time) / time per refinement.
        """
        return ((budget - self.encode) / self.per_evaluation).to("").magnitude

    def max_evaluations(self, budget: Quantity) -> int:
        """Whole refinements that fit a nonnegative budget, zero if encoding runs late.

        Equation: round evaluation room down and clamp at zero.
        """
        from ....physics.robotics.learning import calc_max_decoder_evaluations

        return calc_max_decoder_evaluations(budget, self.encode, self.per_evaluation)

    def latency_at(self, evaluations: int) -> Quantity:
        """Time in ms for the requested number of refinements.

        Equation: encoding time + refinements × time per refinement.
        """
        from ....physics.robotics.learning import calc_iterative_decoder_latency

        return calc_iterative_decoder_latency(self.encode, self.per_evaluation, evaluations)

    @property
    def evaluations_within_step(self) -> int:
        """Whole refinements that fit between commands.

        Equation: apply max_evaluations to the command interval.
        """
        return self.max_evaluations(self.setpoint_step)

    @property
    def evaluations_within_renewal(self) -> int:
        """Whole refinements that fit before renewal with jitter.

        Equation: apply max_evaluations to the renewal period minus jitter.
        If jitter exceeds the period, the negative budget raises ValueError.
        """
        return self.max_evaluations(self.renewal_less_jitter)


class ParallelSimRunScenario(BaseScenario):
    """Many simulated robots collect experience together on a GPU.

    Each robot adds transitions to the same policy update. Read ``simulated_experience`` for the
    time a single robot would need to act that often. A ceiling on training time gives a floor on
    throughput.

    Notes
    -----
    Equation: Transitions per second = robots × steps per update × updates / training seconds.

    Assumptions: Uniform update sizes and a throughput representative of the requested
    extrapolation.

    Excludes: Reset overhead changes, simulator fidelity, and future hardware speedups.

    References
    ----------
    Derivation: Each update contains environment count times steps per environment. Multiplying by
    update count gives transitions. Dividing by wall time gives aggregate throughput, while dividing
    by policy frequency gives aggregate simulated experience.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> scenario = Scenarios.LeggedGymQuadrupedRun
    >>> scenario.batch
    98304
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    robots: int
    steps_per_update: int
    updates: int
    training_time: Quantity  # an upper bound ("under 20 minutes")
    policy_rate: Quantity  # decisions per simulated second per robot

    @property
    def batch(self) -> int:
        """Transitions in one policy update.

        Equation: robots × steps per robot per update.
        """
        return self.robots * self.steps_per_update

    @property
    def samples(self) -> int:
        """Transitions in the entire run.

        Equation: batch size × updates.
        """
        return self.batch * self.updates

    @property
    def throughput(self) -> Quantity:
        """Transitions per second, a lower bound for an upper time bound.

        Equation: total transitions / training seconds.
        """
        return (self.samples / self.training_time).to("1/s")

    @property
    def simulated_experience(self) -> Quantity:
        """Days of experience summed over all robots.

        Equation: total transitions / policy frequency, expressed in days.
        """
        return (self.samples / self.policy_rate).to("day")

    def time_for(self, steps: float) -> Quantity:
        """Minutes needed for the requested transitions.

        Equation: requested transitions / aggregate throughput, converted to minutes.
        """
        return (steps / self.throughput).to("minute")


class TrialCampaignScenario(BaseScenario):
    """A lab repeats a robot trial and resets the rig after every attempt.

    Compare ``manual_time`` with ``automated_time`` to see what faster resets buy. More rigs shorten
    the calendar but leave the total number of mechanical reversals unchanged. With a simulator,
    ``simulation_speedup`` compares equal decision counts. If the policies run at different
    rates, those decisions span different amounts of robot motion time.

    Notes
    -----
    Equation: Campaign time = trials × (rollout time + reset time) / rigs. Divide the same
    decision count by simulator throughput for the simulated run.

    Assumptions: Identical trials, resets after each trial, and ideal work division across rigs.

    Excludes: Rig failures, reset variability, and simulation-to-hardware validity.

    References
    ----------
    Implementation references: ``mlsysim.physics.robotics.learning.calc_trial_campaign_wall_time``.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> scenario = Scenarios.LatchTrialCampaign
    >>> scenario.seeded_trials
    750
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    trials: int
    rollout: Quantity  # duration of one trial
    decision_step: Quantity
    automated_reset: Quantity
    manual_reset: Quantity
    farm_rigs: int
    reversals_per_trial: int
    seeded_budget: Quantity  # hardware time available after demonstrations
    simulator: Optional[ParallelSimRunScenario] = None  # needed for simulated_time and speedup

    def _wall(self, reset, rigs=1) -> Quantity:
        from ....physics.robotics.learning import calc_trial_campaign_wall_time

        return calc_trial_campaign_wall_time(self.trials, self.rollout, reset, rigs)

    @property
    def execution_time(self) -> Quantity:
        """Seconds spent running trials on one rig without resets.

        Equation: trials × rollout time.
        """
        return self._wall(Q_(0, "s"))

    @property
    def automated_time(self) -> Quantity:
        """Seconds on one rig with automatic resets.

        Equation: trials × (rollout time + automatic reset time).
        """
        return self._wall(self.automated_reset)

    @property
    def manual_time(self) -> Quantity:
        """Seconds on one rig with manual resets.

        Equation: trials × (rollout time + manual reset time).
        """
        return self._wall(self.manual_reset)

    @property
    def farm_manual_time(self) -> Quantity:
        """Days of manual trials across equally busy rigs.

        Equation: single-rig manual time / rig count.
        """
        return self._wall(self.manual_reset, self.farm_rigs).to("day")

    @property
    def manual_reset_share(self) -> float:
        """Fraction of a rollout/reset cycle spent resetting manually.

        Equation: manual reset time / (rollout time + manual reset time).
        """
        return (self.manual_reset / (self.rollout + self.manual_reset)).to("").magnitude

    @property
    def reversals(self) -> int:
        """Mechanical reversal count over all requested trials.

        Equation: trials × reversals per trial.
        """
        return self.trials * self.reversals_per_trial

    @property
    def seeded_trials(self) -> int:
        """Whole automated-reset trials fitting the demonstration-seeded budget, rounded down.

        Equation: round down the time budget / (rollout time + automatic reset time).
        """
        return int(floor_count((self.seeded_budget / (self.rollout + self.automated_reset)).to("").magnitude))

    @property
    def seeded_reversals(self) -> int:
        """Reversal count in those budget-limited seeded trials.

        Equation: seeded trials × reversals per trial.
        """
        return self.seeded_trials * self.reversals_per_trial

    @property
    def trial_ratio(self) -> float:
        """Requested trial count divided by seeded trials. Undefined if no seeded trial fits.

        Equation: requested trials / seeded trials.
        """
        return self.trials / self.seeded_trials

    @property
    def decisions_per_trial(self) -> int:
        """Policy decision count per rollout, rounding duration divided by decision period.

        Equation: round rollout time / decision interval to the nearest integer.
        """
        return int(round((self.rollout / self.decision_step).to("").magnitude))

    @property
    def simulated_steps(self) -> int:
        """Policy transitions needed to simulate all requested trials.

        Equation: trials × decisions per trial.
        """
        return self.trials * self.decisions_per_trial

    @property
    def simulated_time(self) -> Quantity:
        """Minutes to simulate the requested decisions.

        Equation: simulated steps / simulator throughput, converted to minutes.
        """
        return self.simulator.time_for(self.simulated_steps)

    @property
    def simulation_speedup(self) -> float:
        """Hardware time as a multiple of simulator time.

        Equation: automatic campaign time / simulation time.
        """
        return (self.automated_time / self.simulated_time).to("").magnitude


class ContactDeadlineScenario(BaseScenario):
    """A robot presses into a latch until a force sensor trips.

    A faster approach reaches the tripwire sooner but also drives force up faster during the
    response delay. Compare ``time_left_guarded`` with ``time_left_fast``. A negative margin means
    force reaches the limit before braking even starts.

    Notes
    -----
    Equation: Force rises by stiffness × speed per unit time. Divide the force limit by
    that rate to get the deadline.

    Assumptions: Constant approach speed until brake onset, linear contact stiffness, and fixed
    response delay. Supply ``stall`` to compute stall travel, force and force relative to the limit.

    Excludes: Post-onset braking dynamics, nonlinear impact, and certified safety margins.

    References
    ----------
    Implementation references: ``mlsysim.physics.robotics.actuation.calc_contact_force``, ``mlsysim.physics.robotics.actuation.calc_contact_yield_deadline``.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> scenario = Scenarios.LatchContactDeadlines
    >>> round((scenario.time_left_guarded).to('ms').magnitude, 6)
    5.083333
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    site: Any  # EmbodiedScenario (latch stiffness, limit, tripwire, contact response)

    def deadline(self, speed: Quantity) -> Quantity:
        """Time in ms from contact to the force limit at unchanged speed.

        Equation: force limit / (plate stiffness × speed).
        """
        from ....physics.robotics.actuation import calc_contact_yield_deadline

        s = self.site
        return calc_contact_yield_deadline(s.f_latch_limit, s.k_latch, speed).to("ms")

    def tripwire_time(self, speed: Quantity) -> Quantity:
        """Time in ms to reach the tripwire force under the ramp ``stiffness * speed * time``.

        Equation: tripwire force / (plate stiffness × speed).
        """
        return (self.site.f_latch_tripwire / (self.site.k_latch * speed)).to("ms")

    def brake_onset(self, speed: Quantity) -> Quantity:
        """Time in ms from contact to the brake command.

        Equation: tripwire time + response delay.
        """
        return (self.tripwire_time(speed) + self.site.t_contact_response).to("ms")

    def time_left(self, speed: Quantity) -> Quantity:
        """Milliseconds left at brake onset, negative if already late.

        Equation: force deadline minus brake onset time.
        """
        return (self.deadline(speed) - self.brake_onset(speed)).to("ms")

    @property
    def guarded_speed(self) -> Quantity:
        """Guarded speed in m/s.

        Equation: site approach speed.
        """
        return self.site.v_latch_approach

    @property
    def fast_speed(self) -> Quantity:
        """Fast speed in m/s.

        Equation: site high approach speed.
        """
        return self.site.v_latch_high

    @property
    def deadline_guarded(self) -> Quantity:
        """Force-limit deadline in ms at guarded speed,.

        Equation: force limit / guarded force rise rate.
        """
        return self.deadline(self.guarded_speed)

    @property
    def deadline_fast(self) -> Quantity:
        """Force-limit deadline in ms at faster speed,.

        Equation: force limit / fast force rise rate.
        """
        return self.deadline(self.fast_speed)

    @property
    def tripwire_guarded(self) -> Quantity:
        """Tripwire crossing time in ms at guarded speed.

        Equation: tripwire force / guarded force rise rate.
        """
        return self.tripwire_time(self.guarded_speed)

    @property
    def tripwire_fast(self) -> Quantity:
        """Tripwire crossing time in ms at faster speed.

        Equation: tripwire force / fast force rise rate.
        """
        return self.tripwire_time(self.fast_speed)

    @property
    def brake_onset_guarded(self) -> Quantity:
        """Brake onset time in ms at guarded speed.

        Equation: guarded tripwire time + response delay.
        """
        return self.brake_onset(self.guarded_speed)

    @property
    def brake_onset_fast(self) -> Quantity:
        """Brake onset time in ms at faster speed.

        Equation: fast tripwire time + response delay.
        """
        return self.brake_onset(self.fast_speed)

    @property
    def time_left_guarded(self) -> Quantity:
        """Remaining response margin in ms at guarded speed.

        Equation: guarded deadline minus guarded brake onset.
        """
        return self.time_left(self.guarded_speed)

    @property
    def time_left_fast(self) -> Quantity:
        """Remaining response margin in ms at faster speed.

        Equation: fast deadline minus fast brake onset.
        """
        return self.time_left(self.fast_speed)

    @property
    def fast_margin_ratio(self) -> float:
        """Fast deadline as a multiple of time to brake onset.

        Equation: fast deadline / fast brake onset.
        """
        return (self.deadline_fast / self.brake_onset_fast).to("").magnitude

    # Without a local trip the drive keeps compressing the plate throughout the stall.
    stall: Optional[Quantity] = None  # time the drive continues without a local trip

    def force_rate(self, speed: Quantity) -> Quantity:
        """Force rise in N/ms before braking.

        Equation: plate stiffness × speed.
        """
        return (self.site.k_latch * speed).to("N/ms")

    def force_at_brake_onset(self, speed: Quantity) -> Quantity:
        """Contact force in N when braking begins.

        Equation: force rise rate × time to brake onset.
        """
        return (self.force_rate(speed) * self.brake_onset(speed)).to("N")

    @property
    def force_at_brake_onset_guarded(self) -> Quantity:
        """Brake-onset force in N at the guarded speed.

        Equation: guarded force rate × guarded brake onset time.
        """
        return self.force_at_brake_onset(self.guarded_speed)

    @property
    def compression_left_guarded(self) -> Quantity:
        """Compression left in mm at guarded brake onset, negative beyond the limit.

        Equation: (force limit minus onset force) / plate stiffness.
        """
        return ((self.site.f_latch_limit - self.force_at_brake_onset_guarded) / self.site.k_latch).to("mm")

    @property
    def stall_travel(self) -> Quantity:
        """Distance in mm traveled at guarded speed during a stall without braking.

        Equation: guarded speed × stall duration.
        """
        return (self.guarded_speed * self.stall).to("mm")

    @property
    def stall_force(self) -> Quantity:
        """Force in N if the drive continues through the stall.

        Equation: plate stiffness × stall travel.
        """
        from ....physics.robotics.actuation import calc_contact_force

        return calc_contact_force(self.site.k_latch, self.stall_travel).to("N")

    @property
    def stall_over_limit(self) -> float:
        """Stall force as a multiple of the limit.

        Equation: stall force / force limit.
        """
        return (self.stall_force / self.site.f_latch_limit).to("").magnitude


class SoftContactExploitScenario(BaseScenario):
    """A simulated arm can sink farther into a latch than the hardware allows.

    A softer spring spreads the stop over more travel and lowers ``simulated_peak``. Compare that
    with ``rigid_peak`` at the same speed. Flex in the arm can lower the peak again, and
    ``break_even_arm_stiffness`` gives the boundary.

    Notes
    -----
    Equation: The spring absorbs the moving arm’s kinetic energy. Peak force = speed ×
    square root of (moving mass × combined stiffness).

    Assumptions: Linear undamped springs, empty gripper, and the declared effective contact mass.

    Excludes: Damping, controller intervention, nonlinear contact, and any safety certification.

    References
    ----------
    Derivation: Conservation of kinetic energy against a linear spring gives F_peak =
    ``v*sqrt(m*k)``. Springs in series add their compliances. The implementation composes
    mlsysim.physics.robotics.actuation.calc_transient_impact_force with
    mlsysim.physics.robotics.learning.calc_series_stiffness and calc_complementary_series_stiffness.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> s = Scenarios.LatchSoftSpringExploit
    >>> s.penalty_timescale.to("second").magnitude > 0
    True
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    machine: Any  # EmbodiedMobileManipulator (arm contact mass, payload capacity)
    site: Any  # EmbodiedScenario (latch stiffness, limit, approach speeds)
    penalty_penetration: Quantity  # peak simulated compression at fast approach

    @property
    def moving_mass(self) -> Quantity:
        """Arm contact mass in kg after subtracting payload capacity for an empty gripper.

        Equation: effective contact mass minus payload capacity.
        """
        return (self.machine.arm_effective_contact_mass - self.machine.arm.payload_capacity).to("kg")

    @property
    def penalty_stiffness(self) -> Quantity:
        """Simulated spring stiffness in N/m.

        Equation: moving mass × (fast speed / penetration)².
        """
        from ....physics.robotics.learning import calc_penalty_stiffness_from_penetration

        return calc_penalty_stiffness_from_penetration(
            self.moving_mass, self.site.v_latch_high, self.penalty_penetration
        )

    def peak_force(self, stiffness: Quantity, speed: Optional[Quantity] = None) -> Quantity:
        """Peak force in N at the chosen speed, fast by default.

        Equation: speed × square root of (mass × stiffness).
        """
        from ....physics.robotics.actuation import calc_transient_impact_force

        v = self.site.v_latch_high if speed is None else speed
        return calc_transient_impact_force(v, self.moving_mass, stiffness).to("N")

    def chain_peak_force(self, arm_stiffness: Quantity) -> Quantity:
        """Fast impact peak in N with both springs in series.

        Equation: use peak_force with reciprocal stiffness equal to the sum of both reciprocals.
        """
        from ....physics.robotics.learning import calc_series_stiffness

        return self.peak_force(calc_series_stiffness(self.site.k_latch, arm_stiffness))

    @property
    def simulated_peak(self) -> Quantity:
        """Impact-force peak in N predicted by the penetration-derived penalty spring.

        Equation: fast speed × square root of (mass × penalty stiffness).
        """
        return self.peak_force(self.penalty_stiffness)

    @property
    def rigid_peak(self) -> Quantity:
        """Impact-force peak in N with the latch plate as the only compliance.

        Equation: fast speed × square root of (mass × plate stiffness).
        """
        return self.peak_force(self.site.k_latch)

    @property
    def guarded_rigid_peak(self) -> Quantity:
        """Impact-force peak in N at the guarded approach speed against the plate.

        Equation: guarded speed × square root of (mass × plate stiffness).
        """
        return self.peak_force(self.site.k_latch, self.site.v_latch_approach)

    @property
    def break_even_series_stiffness(self) -> Quantity:
        """Combined series stiffness in N/m whose impact peak reaches the latch-force limit.

        Equation: (force limit / fast speed)² / moving mass.
        """
        from ....physics.robotics.learning import calc_impact_stiffness_for_force

        return calc_impact_stiffness_for_force(self.site.f_latch_limit, self.site.v_latch_high, self.moving_mass)

    @property
    def break_even_arm_stiffness(self) -> Quantity:
        """Arm stiffness in N/m that, in series with the plate, reaches the force-limit stiffness.

        Equation: arm compliance = required series compliance minus plate compliance, where
        compliance is reciprocal stiffness. Springs in series are softer than either spring.
        If the plate is no stiffer than the required combination, no finite positive arm
        stiffness works and the calculation raises ValueError.
        """
        from ....physics.robotics.learning import calc_complementary_series_stiffness

        return calc_complementary_series_stiffness(self.break_even_series_stiffness, self.site.k_latch)

    @property
    def plate_over_penalty(self) -> float:
        """Dimensionless plate-to-penalty stiffness ratio, exposing artificially soft simulated
        contact.

        Equation: plate stiffness / penalty stiffness.
        """
        return (self.site.k_latch / self.penalty_stiffness).to("").magnitude

    @property
    def rigid_over_limit(self) -> float:
        """Dimensionless rigid-arm force peak divided by the permitted latch force.

        Equation: rigid peak / force limit.
        """
        return (self.rigid_peak / self.site.f_latch_limit).to("").magnitude

    @property
    def penalty_timescale(self) -> Quantity:
        """Simulated contact timescale in ms.

        Equation: square root of (mass / penalty stiffness).
        """
        from ....physics.robotics.learning import calc_contact_timescale

        return calc_contact_timescale(self.moving_mass, self.penalty_stiffness)

    @property
    def plate_timescale(self) -> Quantity:
        """Plate contact timescale in ms.

        Equation: square root of (mass / plate stiffness).
        """
        from ....physics.robotics.learning import calc_contact_timescale

        return calc_contact_timescale(self.moving_mass, self.site.k_latch)

    @property
    def timescale_ratio(self) -> float:
        """Simulated timescale as a multiple of the plate timescale.

        Equation: penalty timescale / plate timescale.
        """
        return (self.penalty_timescale / self.plate_timescale).to("").magnitude


class ForceRiseGapScenario(BaseScenario):
    """A drive pushes against a surface that responds differently in simulation.

    Compare ``physical_time_to_target`` with ``simulated_time_to_target`` for the effect of a
    different force slope. A separate delay lets the drive keep moving before correction. Only that
    delay difference enters ``unmodeled_travel`` at a given speed.

    Notes
    -----
    Equation: Target time is force/rise_rate. Missed travel is speed times the extra actuation
    delay.

    Assumptions: Constant force-rise rates and approach speed over the compared delay windows.

    Excludes: Closed-loop dynamics, statistical fitting of the supplied p99, and coupled reality-gap
    channels.

    References
    ----------
    Derivation: A constant force slope reaches a specified force after force/slope. A constant
    approach speed traverses ``speed*extra_delay`` during the omitted delay. The supplied simulated
    and physical rates define the comparison. The class does not estimate them.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> s = Scenarios.LinearDriveRealityGap
    >>> s.physical_time_to_target.to("ms").magnitude > 0
    True
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    approach_speed: Quantity
    target_force: Quantity
    simulated_rise_rate: Quantity
    physical_rise_rate: Quantity
    p99_delay: Quantity
    simulated_delay: Quantity
    simulator_step: Quantity  # integration period, not pipeline latency
    drive_delay: Quantity  # actuator response time
    overtravel: Quantity  # travel beyond the intended stop
    range_bias: Quantity  # distance measurement offset
    dropout_frames: int
    pixel_difference: float  # fraction of the image
    patch_shift: Quantity  # displacement of the contact patch
    chamfer_tolerance: Quantity

    @property
    def simulated_time_to_target(self) -> Quantity:
        """Time in ms to reach the target under the assumed simulated linear force-rise rate.

        Equation: target force / simulated rise rate.
        """
        return (self.target_force / self.simulated_rise_rate).to("ms")

    @property
    def physical_time_to_target(self) -> Quantity:
        """Time in ms to reach the target under the supplied hardware force-rise rate.

        Equation: target force / physical rise rate.
        """
        return (self.target_force / self.physical_rise_rate).to("ms")

    @property
    def unmodeled_travel(self) -> Quantity:
        """Extra travel in mm before the hardware responds.

        Equation: approach speed × (high-percentile delay minus simulated delay).
        """
        return (self.approach_speed * (self.p99_delay - self.simulated_delay)).to("mm")


class OnRobotFineTuneScenario(BaseScenario):
    """A robot collects commands on hardware to tune its policy.

    More interactions take more ``active_time`` and expose the machine to more chances to cross a
    force threshold. Read ``exceed_samples`` for the expected count above it. Consecutive samples
    can belong to the same contact.

    Notes
    -----
    Equation: Rate is 1/step, active time is ``count*step``, and expected exceedances are rounded
    ``count*fraction``.

    Assumptions: Commands are evenly spaced. The fraction above the tripwire is an input.

    Excludes: Training efficacy, convergence, and force-limit guarantees.

    References
    ----------
    Derivation: Equally spaced setpoints have frequency 1/step and consume ``count*step`` of active
    time. Multiplying the count by the supplied exceedance fraction gives an expected count, rounded
    to an integer for the displayed sample budget.

    Examples
    --------
    >>> from mlsysim import Scenarios
    >>> s = Scenarios.LatchResidualFineTune
    >>> s.active_time.to("second").magnitude > 0
    True
    """

    # Retain the public class identity used by Pydantic schemas and pickle.
    __module__ = "mlsysim.engine.scenario_types"
    step: Quantity  # time between commands
    interaction_steps: int
    exceed_fraction: float  # share of samples above the tripwire
    plate_offset: Quantity  # displacement of the physical plate

    @property
    def setpoint_rate(self) -> Quantity:
        """Command frequency in Hz.

        Equation: one cycle / command interval.
        """
        return (1 / self.step).to("Hz")

    @property
    def active_time(self) -> Quantity:
        """Interaction duration in seconds for the configured setpoint count.

        Equation: interaction steps × step duration.
        """
        return (self.interaction_steps * self.step).to("second")

    @property
    def exceed_samples(self) -> int:
        """Expected samples above the tripwire, rounded to a count.

        Equation: round interaction steps × exceedance fraction to the nearest integer.
        """
        return int(round(self.interaction_steps * self.exceed_fraction))
